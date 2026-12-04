"""Local source video resolution and authenticated file-server download."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any, Iterable, Optional
from urllib.parse import urljoin, urlparse

import cv2
import requests
from tqdm import tqdm

import common

DEFAULT_BASE_URL = "https://files.mobility-squad.com/"
DEFAULT_TIMEOUT_SECONDS = 300
DEFAULT_MAX_PAGES = 500
SOURCE_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
SERVER_ALIASES = ("tue4", "tue5", "tue3")


def _safe_config(key: str, default: Any = "") -> Any:
    try:
        value = common.get_configs(key)
    except Exception:
        return default
    return default if value is None or value == "" else value


def _safe_secret(key: str) -> str:
    try:
        value = common.get_secrets(key)
    except Exception:
        return ""
    return str(value or "").strip()


def _credential(environment_name: str, secret_key: str) -> str:
    return os.environ.get(environment_name, "").strip() or _safe_secret(secret_key)


def _project_path(value: str) -> str:
    path = Path(str(value or "").strip()).expanduser()
    if not path.is_absolute():
        path = Path(common.root_dir) / path
    return str(path)


def valid_source_video_id(source_video_id: str) -> bool:
    return bool(SOURCE_VIDEO_ID_PATTERN.fullmatch(str(source_video_id or "").strip()))


def video_is_usable(path: str) -> bool:
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
    except OSError:
        return False

    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            return False
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            return False
        ok, frame = capture.read()
        return bool(ok and frame is not None)
    finally:
        capture.release()


@dataclass(frozen=True)
class SourceVideoSettings:
    video_roots: tuple[str, ...]
    download_dir: str
    download_enabled: bool
    base_url: str
    username: str = ""
    password: str = ""
    token: str = ""
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    max_pages: int = DEFAULT_MAX_PAGES


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href = ""
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag.lower() != "a":
            return
        self._href = dict(attrs).get("href") or ""
        self._text = []

    def handle_data(self, data: str) -> None:
        if self._href:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href:
            self.links.append((self._href, "".join(self._text).strip()))
            self._href = ""
            self._text = []


class SourceVideoProvider:
    def __init__(self, settings: SourceVideoSettings, *, logger: Any) -> None:
        self.settings = settings
        self.logger = logger

    def _validated_id(self, source_video_id: str) -> str:
        source_id = str(source_video_id or "").strip()
        if not valid_source_video_id(source_id):
            self.logger.warning(f"Unsafe source video id ignored: {source_id!r}")
            return ""
        return source_id

    def find_local(self, source_video_id: str) -> str:
        source_id = self._validated_id(source_video_id)
        if not source_id:
            return ""
        roots = list(dict.fromkeys((self.settings.download_dir, *self.settings.video_roots)))
        for root in roots:
            if not os.path.isdir(root):
                continue
            for current_root, dirs, files in os.walk(root):
                dirs[:] = sorted(name for name in dirs if not name.startswith(".source-video-download-"))
                for name in sorted(files):
                    stem, extension = os.path.splitext(name)
                    if stem != source_id or extension.lower() not in VIDEO_EXTENSIONS:
                        continue
                    candidate = os.path.abspath(os.path.join(current_root, name))
                    if not os.path.islink(candidate) and video_is_usable(candidate):
                        return candidate
        return ""

    def _session(self) -> requests.Session:
        session = requests.Session()
        if self.settings.username and self.settings.password:
            session.auth = (self.settings.username, self.settings.password)
        session.headers.update({"User-Agent": "crowd-cycling-source-video/1.0"})
        return session

    def _params(self) -> Optional[dict[str, str]]:
        return {"token": self.settings.token} if self.settings.token else None

    def _same_origin(self, url: str) -> bool:
        expected = urlparse(self.settings.base_url)
        actual = urlparse(url)
        return (expected.scheme.lower(), expected.netloc.lower()) == (
            actual.scheme.lower(), actual.netloc.lower()
        )

    def _fetch(self, session: requests.Session, url: str, *, stream: bool = False) -> Optional[requests.Response]:
        if not self._same_origin(url):
            return None
        try:
            response = session.get(
                url,
                timeout=self.settings.timeout_seconds,
                params=self._params(),
                stream=stream,
            )
            if response.status_code == 404:
                response.close()
                return None
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            safe_text = str(error)
            if self.settings.token:
                safe_text = safe_text.replace(self.settings.token, "[redacted]")
            self.logger.warning(f"Source video request failed: {safe_text}")
            return None

    def _locate_url(self, session: requests.Session, filename: str) -> str:
        base = self.settings.base_url.rstrip("/") + "/"
        for alias in SERVER_ALIASES:
            direct = urljoin(base, f"v/{alias}/files/{filename}")
            response = self._fetch(session, direct, stream=True)
            if response is not None:
                response.close()
                return direct

        target = filename.lower()
        visited: set[str] = set()
        stack = [urljoin(base, f"v/{alias}/browse") for alias in SERVER_ALIASES]
        while stack and len(visited) < self.settings.max_pages:
            page = stack.pop()
            if page in visited:
                continue
            visited.add(page)
            response = self._fetch(session, page)
            if response is None:
                continue
            parser = _LinkParser()
            parser.feed(response.text)
            response.close()
            for href, anchor_text in parser.links:
                full = urljoin(page, href)
                path = urlparse(full).path
                if "/files/" in path:
                    tail = PurePosixPath(path).name.lower()
                    if tail == target or anchor_text.strip().lower() == target:
                        return full
                elif href.startswith("/v/") and "/browse" in href and self._same_origin(full):
                    stack.append(full)
        return ""

    def _stream_download(self, session: requests.Session, url: str, destination: str) -> bool:
        response = self._fetch(session, url, stream=True)
        if response is None:
            return False
        expected = int(response.headers.get("content-length", 0) or 0)
        written = 0
        try:
            with open(destination, "wb") as handle, tqdm(
                total=expected or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {Path(destination).name}",
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    written += len(chunk)
                    progress.update(len(chunk))
        finally:
            response.close()
        return written > 0 and (expected == 0 or written == expected)

    def download(self, source_video_id: str) -> str:
        source_id = self._validated_id(source_video_id)
        if not source_id or not self.settings.download_enabled:
            return ""
        existing = self.find_local(source_id)
        if existing:
            return existing

        parsed = urlparse(self.settings.base_url)
        if parsed.scheme.lower() not in {"http", "https"}:
            self.logger.warning("Source video server URL must use HTTP or HTTPS")
            return ""
        has_credentials = self.settings.username or self.settings.password or self.settings.token
        if has_credentials and parsed.scheme.lower() != "https":
            self.logger.warning("Refusing to send source video credentials over HTTP")
            return ""

        os.makedirs(self.settings.download_dir, exist_ok=True)
        filename = f"{source_id}.mp4"
        final_path = os.path.join(self.settings.download_dir, filename)
        with self._session() as session:
            url = self._locate_url(session, filename)
            if not url:
                self.logger.warning(f"Source video not found on server: {filename}")
                return ""
            with tempfile.TemporaryDirectory(
                prefix=f".source-video-download-{source_id}-",
                dir=self.settings.download_dir,
            ) as temporary_dir:
                temporary_path = os.path.join(temporary_dir, filename)
                if not self._stream_download(session, url, temporary_path):
                    self.logger.warning(f"Incomplete source video download: {filename}")
                    return ""
                if not video_is_usable(temporary_path):
                    self.logger.warning(f"Downloaded source video is unreadable: {filename}")
                    return ""
                os.replace(temporary_path, final_path)

        self.logger.info(f"Downloaded and verified source video: {final_path}")
        return final_path


def project_source_video_settings(video_roots: Iterable[str], *, download_enabled: bool) -> SourceVideoSettings:
    roots = tuple(_project_path(path) for path in video_roots if str(path or "").strip())
    if not roots:
        roots = (_project_path("videos"),)
    return SourceVideoSettings(
        video_roots=roots,
        download_dir=roots[0],
        download_enabled=bool(download_enabled),
        base_url=os.environ.get("FTP_BASE_URL", "").strip()
        or str(_safe_config("ftp_base_url", DEFAULT_BASE_URL)),
        username=_credential("FTP_USERNAME", "ftp_username"),
        password=_credential("FTP_PASSWORD", "ftp_password"),
        token=_credential("FTP_TOKEN", "ftp_token"),
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        max_pages=DEFAULT_MAX_PAGES,
    )


def build_source_video_provider(
    video_roots: Iterable[str],
    *,
    download_enabled: bool,
    logger: Any,
) -> SourceVideoProvider:
    return SourceVideoProvider(
        project_source_video_settings(video_roots, download_enabled=download_enabled),
        logger=logger,
    )
