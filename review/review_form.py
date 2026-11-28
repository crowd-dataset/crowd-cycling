"""Web form for the crowd-cycling ground-truth review (Pavlo, 2026-11-28).

Two reviewers each watch the 98 ground-truth clips and pick one cell of the 2x2 matrix (or none) per clip, with an
optional comment. Each answer is saved here on the server as soon as it is given, so a reviewer can stop and come back
later. A reviewer only ever gets their own answers back; both are only in the export, which is served only on the
direct address (TU/e network), never through the tunnel.

Data folder (REVIEW_DATA, default ~/crowd-cycling-review; not in git): videos/clip_NNN.mp4, ground_truth.xlsx and
README.md as shared in the Google folder; this writes answers_reviewer_1.json / answers_reviewer_2.json there (the
current answers) and answers_log.jsonl (every save, append only).

    python review/review_form.py            # http://0.0.0.0:8774 (REVIEW_PORT, REVIEW_HOST)

Pages: /  the form;  /admin  progress of both reviewers and the export links;  /export.xlsx  the shared
ground_truth.xlsx with both reviewers' answers filled in;  /export.csv  the same as CSV.
"""
import csv
import io
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser(os.environ.get('REVIEW_DATA', '~/crowd-cycling-review'))
HOST = os.environ.get('REVIEW_HOST', '0.0.0.0')
PORT = int(os.environ.get('REVIEW_PORT', '8774'))
XLSX = os.path.join(DATA, 'ground_truth.xlsx')
VIDEOS = os.path.join(DATA, 'videos')
LOG = os.path.join(DATA, 'answers_log.jsonl')
REVIEWERS = ('1', '2')
# the same words as the drop-down in ground_truth.xlsx
CHOICES = ('cyclist following', 'riding as a unit', 'independently cautious friends', 'incidental co-presence', 'none')
MAX_COMMENT = 2000

lock = threading.Lock()


def load_clips():
    ws = openpyxl.load_workbook(XLSX, read_only=True).active
    rows = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(rows)]
    clips = []
    for r in rows:
        r = dict(zip(head, r))
        if r.get('clip'):
            clips.append({'clip': str(r['clip']), 'city': r.get('city') or '', 'country': r.get('country') or ''})
    return clips


CLIPS = load_clips()
CLIP_NAMES = {c['clip'] for c in CLIPS}


def answers_path(rev):
    return os.path.join(DATA, f'answers_reviewer_{rev}.json')


def load_answers(rev):
    try:
        with open(answers_path(rev)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save_answer(rev, clip, choice, comment):
    with lock:
        ans = load_answers(rev)
        old = ans.get(clip, {})
        entry = {'choice': choice if choice is not None else old.get('choice', ''),
                 'comment': comment if comment is not None else old.get('comment', ''),
                 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        ans[clip] = entry
        tmp = answers_path(rev) + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(ans, f, indent=1, ensure_ascii=False)
        os.replace(tmp, answers_path(rev))
        with open(LOG, 'a') as f:
            f.write(json.dumps({'reviewer': rev, 'clip': clip, **entry}, ensure_ascii=False) + '\n')
        return entry


def export_rows():
    a = {r: load_answers(r) for r in REVIEWERS}
    for c in CLIPS:
        one, two = a['1'].get(c['clip'], {}), a['2'].get(c['clip'], {})
        yield [c['clip'], c['city'], c['country'], one.get('choice', ''), one.get('comment', ''),
               two.get('choice', ''), two.get('comment', '')]


def export_xlsx():
    wb = openpyxl.load_workbook(XLSX)  # the shared file itself, so its drop-down and layout stay
    ws = wb.active
    row_of = {str(ws.cell(i, 1).value): i for i in range(2, ws.max_row + 1)}
    for r in export_rows():
        i = row_of.get(r[0])
        if i:
            for col, v in zip((4, 5, 6, 7), r[3:]):
                ws.cell(i, col).value = v or None
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def export_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(['clip', 'city', 'country', 'reviewer_1', 'reviewer_1_comment', 'reviewer_2', 'reviewer_2_comment'])
    w.writerows(export_rows())
    return out.getvalue().encode('utf-8-sig')  # Excel opens it with the accents right


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        if not self.path.startswith('/videos/'):
            print(time.strftime('%F %T'), self.headers.get('Cf-Connecting-Ip') or self.client_address[0],
                  fmt % args, flush=True)

    def direct(self):
        """True on the direct address (TU/e network); False for requests through the Cloudflare tunnel (and the
        password gate in front of it, which passes cloudflared's headers on)."""
        return not any(h in self.headers for h in ('Cf-Connecting-Ip', 'Cf-Ray', 'X-Forwarded-For'))

    def send(self, code, body, ctype='text/plain; charset=utf-8', extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False), 'application/json; charset=utf-8')

    def send_video(self, name):
        path = os.path.join(VIDEOS, name)
        if name not in CLIP_NAMES or not os.path.isfile(path):
            return self.send(404, 'no such clip')
        size = os.path.getsize(path)
        start, end = 0, size - 1
        m = re.match(r'bytes=(\d*)-(\d*)$', self.headers.get('Range') or '')
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # the last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                return self.send(416, '', extra={'Content-Range': f'bytes */{size}'})
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Cache-Control', 'private, max-age=86400')
        self.end_headers()
        if self.command == 'HEAD':
            return
        try:
            with open(path, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/index.html'):
            with open(os.path.join(HERE, 'review_form.html'), 'rb') as f:  # re-read: edits show on reload
                return self.send(200, f.read(), 'text/html; charset=utf-8')
        if path.startswith('/videos/'):
            return self.send_video(path[len('/videos/'):])
        if path == '/api/clips':
            return self.send_json({'clips': CLIPS, 'choices': CHOICES})
        m = re.match(r'/api/answers/(\d)$', path)
        if m and m.group(1) in REVIEWERS:
            with lock:
                return self.send_json(load_answers(m.group(1)))
        if path in ('/admin', '/export.xlsx', '/export.csv'):
            if not self.direct():
                return self.send(403, f'The export is only on the direct address (TU/e network), port {PORT}{path}')
            stamp = time.strftime('%Y-%m-%d_%H%M')
            if path == '/export.xlsx':
                return self.send(200, export_xlsx(),
                                 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                                 {'Content-Disposition': f'attachment; filename="ground_truth_{stamp}.xlsx"'})
            if path == '/export.csv':
                return self.send(200, export_csv(), 'text/csv; charset=utf-8',
                                 {'Content-Disposition': f'attachment; filename="ground_truth_{stamp}.csv"'})
            return self.send(200, self.admin_page(), 'text/html; charset=utf-8')
        if path == '/favicon.ico':
            return self.send(204, b'')
        self.send(404, 'not found')

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != '/api/answer':
            return self.send(404, 'not found')
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if n > 20000:
                return self.send_json({'error': 'too long'}, 413)
            d = json.loads(self.rfile.read(n))
            rev, clip = str(d.get('reviewer')), str(d.get('clip'))
            choice, comment = d.get('choice'), d.get('comment')
            if rev not in REVIEWERS or clip not in CLIP_NAMES:
                raise ValueError('reviewer or clip')
            if choice is not None and choice not in CHOICES:
                raise ValueError('choice')
            if comment is not None:
                comment = str(comment)[:MAX_COMMENT]
        except (ValueError, json.JSONDecodeError) as e:
            return self.send_json({'error': f'bad request: {e}'}, 400)
        self.send_json({'ok': True, 'saved': save_answer(rev, clip, choice, comment)})

    def admin_page(self):
        a = {r: load_answers(r) for r in REVIEWERS}
        done = {r: sum(1 for c in CLIPS if a[r].get(c['clip'], {}).get('choice')) for r in REVIEWERS}
        both = sum(1 for c in CLIPS if all(a[r].get(c['clip'], {}).get('choice') for r in REVIEWERS))
        agree = sum(1 for c in CLIPS if a['1'].get(c['clip'], {}).get('choice')
                    and a['1'].get(c['clip'], {}).get('choice') == a['2'].get(c['clip'], {}).get('choice'))
        last = {r: max((v.get('time', '') for v in a[r].values()), default='-') for r in REVIEWERS}
        n = len(CLIPS)
        rows = ''.join(f'<tr><td>Reviewer {r}</td><td>{done[r]} of {n}</td><td>{last[r]}</td></tr>' for r in REVIEWERS)
        return f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Cycling review admin</title>
<style>body{{font:15px system-ui,sans-serif;max-width:640px;margin:24px auto;padding:0 16px}}
td,th{{padding:4px 12px 4px 0;text-align:left}}a{{color:#1d4ed8}}</style>
<h1>Cyclist following: review progress</h1>
<table><tr><th></th><th>answered</th><th>last answer</th></tr>{rows}</table>
<p>Both answered: {both} of {n}; same answer: {agree} of {both}.</p>
<p><a href="/export.xlsx">Download ground_truth.xlsx with both reviewers' answers</a> &middot;
<a href="/export.csv">CSV</a></p>
<p style="color:#666">Only on the TU/e network (not through the tunnel). Do not show this page to a reviewer
before both are done.</p>'''


if __name__ == '__main__':
    ThreadingHTTPServer.daemon_threads = True
    print(time.strftime('%F %T'), f'cycling review form on {HOST}:{PORT}, {len(CLIPS)} clips, data {DATA}', flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
