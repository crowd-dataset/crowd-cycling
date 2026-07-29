"""Safe local resolution and authenticated FTP download for source videos."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import tempfile
from typing import Any, Iterable
from urllib.parse import urlparse

import cv2

import common


DEFAULT_FTP_BASE_URL = "https://files.mobility-squad.com/"
DEFAULT_FTP_TIMEOUT_SECONDS = 20
DEFAULT_FTP_MAX_PAGES = 500
SOURCE_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
TEMP_DOWNLOAD_DIR_PREFIX = ".source-video-download-"


def _safe_config(key: str, default: Any = "") -> Any:
    try:
        value = common.get_configs(key)
    except Exception:
        return default
    return default if value is None or value == "" else value


def _safe_secret(key: str, default: str = "") -> str:
    getter = getattr(common, "get_secrets", None)
    if getter is None:
        return str(default)
    try:
        value = getter(key)
    except Exception:
        return str(default)
    return str(default) if value is None or value == "" else str(value).strip()


def _credential(env_name: str, config_key: str) -> str:
    """Resolve authentication without ever logging the resolved value."""
    environment = os.environ.get(env_name, "").strip()
    if environment:
        return environment
    secret = _safe_secret(config_key, "")
    if secret:
        return secret
    return str(_safe_config(config_key, "") or "").strip()


def _positive_int_config(key: str, default: int) -> int:
    try:
        value = int(float(_safe_config(key, default)))
    except (TypeError, ValueError):
        return int(default)
    return value if value > 0 else int(default)


def _repo_path(path: str) -> str:
    path = os.path.expanduser(str(path or "").strip())
    if os.path.isabs(path):
        return os.path.abspath(path)
    root = getattr(common, "root_dir", None) or os.getcwd()
    return os.path.abspath(os.path.join(str(root), path))


def valid_source_video_id(source_video_id: str) -> bool:
    return bool(SOURCE_VIDEO_ID_PATTERN.fullmatch(str(source_video_id or "").strip()))


def video_is_usable(path: str) -> bool:
    """Require a non-empty file, valid FPS, and at least one decodable frame."""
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
    except Exception:
        return False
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
    timeout_seconds: int = DEFAULT_FTP_TIMEOUT_SECONDS
    max_pages: int = DEFAULT_FTP_MAX_PAGES


def project_source_video_settings(
    video_roots: Iterable[str],
    *,
    download_enabled: bool,
) -> SourceVideoSettings:
    roots = tuple(
        _repo_path(path)
        for path in video_roots
        if str(path or "").strip()
    ) or (_repo_path("videos"),)
    configured_download_dir = str(
        _safe_config("convoy_context_video_download_dir", "") or ""
    ).strip()
    download_dir = _repo_path(configured_download_dir) if configured_download_dir else roots[0]
    base_url = os.environ.get("FTP_BASE_URL", "").strip() or str(
        _safe_config("ftp_base_url", DEFAULT_FTP_BASE_URL) or DEFAULT_FTP_BASE_URL
    ).strip()
    return SourceVideoSettings(
        video_roots=roots,
        download_dir=download_dir,
        download_enabled=bool(download_enabled),
        base_url=base_url,
        username=_credential("FTP_USERNAME", "ftp_username"),
        password=_credential("FTP_PASSWORD", "ftp_password"),
        token=_credential("FTP_TOKEN", "ftp_token"),
        timeout_seconds=_positive_int_config(
            "convoy_context_ftp_timeout_seconds",
            DEFAULT_FTP_TIMEOUT_SECONDS,
        ),
        max_pages=_positive_int_config(
            "convoy_context_ftp_max_pages",
            DEFAULT_FTP_MAX_PAGES,
        ),
    )


class SourceVideoProvider:
    """Resolve usable local videos and atomically promote verified downloads."""

    def __init__(
        self,
        settings: SourceVideoSettings,
        *,
        logger: Any,
        helper_class: Any = None,
    ) -> None:
        self.settings = settings
        self.logger = logger
        self.helper_class = helper_class

    def _validated_id(self, source_video_id: str) -> str:
        source_id = str(source_video_id or "").strip()
        if not valid_source_video_id(source_id):
            self.logger.warning(
                f"Refusing unsafe source video id {source_id!r}; expected letters, "
                "numbers, underscore, or hyphen."
            )
            return ""
        return source_id

    def find_local(self, source_video_id: str) -> str:
        source_id = self._validated_id(source_video_id)
        if not source_id:
            return ""
        search_roots = list(self.settings.video_roots)
        if self.settings.download_dir not in search_roots:
            search_roots.insert(0, self.settings.download_dir)
        for root in search_roots:
            if not os.path.isdir(root):
                continue
            for current_root, dirs, files in os.walk(root):
                dirs[:] = sorted(
                    name
                    for name in dirs
                    if not name.startswith(TEMP_DOWNLOAD_DIR_PREFIX)
                )
                for name in sorted(files):
                    stem, extension = os.path.splitext(name)
                    if stem != source_id or extension.lower() not in VIDEO_EXTENSIONS:
                        continue
                    candidate = os.path.abspath(os.path.join(current_root, name))
                    if not os.path.islink(candidate) and video_is_usable(candidate):
                        return candidate
                    self.logger.warning(
                        f"Ignoring unreadable local source video: {candidate}"
                    )
        return ""

    def _helper(self) -> Any:
        helper_class = self.helper_class
        if helper_class is None:
            from helper_script import Youtube_Helper

            helper_class = Youtube_Helper
        return helper_class.__new__(helper_class)

    @staticmethod
    def _inside_directory(path: str, directory: str) -> bool:
        try:
            return os.path.commonpath(
                [os.path.realpath(path), os.path.realpath(directory)]
            ) == os.path.realpath(directory)
        except ValueError:
            return False

    def download(self, source_video_id: str) -> str:
        source_id = self._validated_id(source_video_id)
        if not source_id or not self.settings.download_enabled:
            return ""

        existing = self.find_local(source_id)
        if existing:
            return existing
        if not self.settings.base_url:
            self.logger.warning(
                f"Cannot download {source_id}.mp4: FTP base URL is not configured."
            )
            return ""
        parsed_base_url = urlparse(self.settings.base_url)
        if parsed_base_url.scheme.lower() not in {"http", "https"}:
            self.logger.warning(
                f"Cannot download {source_id}.mp4: the file-server URL must use "
                "HTTP or HTTPS."
            )
            return ""
        has_credentials = bool(
            self.settings.username or self.settings.password or self.settings.token
        )
        if has_credentials and parsed_base_url.scheme.lower() != "https":
            self.logger.warning(
                f"Cannot download {source_id}.mp4: refusing to send file-server "
                "credentials over plaintext HTTP."
            )
            return ""

        os.makedirs(self.settings.download_dir, exist_ok=True)
        self.logger.info(
            f"Source video {source_id}.mp4 is missing; downloading it through FTP "
            f"to {self.settings.download_dir}."
        )
        try:
            with tempfile.TemporaryDirectory(
                prefix=f"{TEMP_DOWNLOAD_DIR_PREFIX}{source_id}-",
                dir=self.settings.download_dir,
            ) as temporary_dir:
                helper = self._helper()
                result = helper.download_videos_from_ftp(
                    filename=source_id,
                    base_url=self.settings.base_url,
                    out_dir=temporary_dir,
                    username=self.settings.username or None,
                    password=self.settings.password or None,
                    token=self.settings.token or None,
                    timeout=int(self.settings.timeout_seconds),
                    max_pages=int(self.settings.max_pages),
                )
                if not result:
                    self.logger.warning(
                        f"FTP did not find a usable source video for {source_id}."
                    )
                    return ""

                temporary_path = os.path.abspath(str(result[0]))
                expected_name = f"{source_id}.mp4"
                if (
                    not self._inside_directory(temporary_path, temporary_dir)
                    or os.path.basename(temporary_path) != expected_name
                    or os.path.islink(temporary_path)
                    or not os.path.isfile(temporary_path)
                ):
                    self.logger.warning(
                        f"FTP returned an unexpected path for {source_id}; ignoring it."
                    )
                    return ""
                if not video_is_usable(temporary_path):
                    self.logger.warning(
                        f"Downloaded source video {source_id}.mp4 is not readable."
                    )
                    return ""

                final_path = os.path.abspath(
                    os.path.join(self.settings.download_dir, expected_name)
                )
                if (
                    os.path.exists(final_path)
                    and not os.path.islink(final_path)
                    and video_is_usable(final_path)
                ):
                    return final_path
                os.replace(temporary_path, final_path)
                self.logger.info(f"Downloaded and verified source video: {final_path}")
                return final_path
        except Exception as exc:
            self.logger.warning(f"FTP video download failed for {source_id}: {exc}")
            return ""


def build_source_video_provider(
    video_roots: Iterable[str],
    *,
    download_enabled: bool,
    logger: Any,
    helper_class: Any = None,
) -> SourceVideoProvider:
    settings = project_source_video_settings(
        video_roots,
        download_enabled=download_enabled,
    )
    return SourceVideoProvider(
        settings,
        logger=logger,
        helper_class=helper_class,
    )
