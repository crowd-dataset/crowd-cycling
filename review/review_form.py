"""Web form for the crowd-cycling ground-truth review (Pavlo, 2026-11-28).

Two reviewers each watch the 98 ground-truth clips and answer two yes/no questions per clip, with an optional comment
(Alexandros, 2026-11-30): Q1 does the Follower appear to take the Leader's traffic behaviour into consideration?
Q2 do the cyclists appear to know each other? The cell of the 2x2 matrix is derived from the two answers, only in the
export (Q1 yes + Q2 no = cyclist following, yes + yes = riding as a unit, no + yes = independently cautious friends,
no + no = incidental co-presence). Each answer is saved here on the server as soon as it is given, so a reviewer can stop and come back
later. A reviewer only ever gets their own answers back; both are only in the export, which is served only on the
direct address (TU/e network), never through the tunnel.

Data folder (REVIEW_DATA, default ~/crowd-cycling-review; not in git): videos/clip_NNN.mp4, ground_truth.xlsx and
README.md as shared in the Google folder; this writes answers_reviewer_1.json / answers_reviewer_2.json there (the
current answers) and answers_log.jsonl (every save, append only).

    python review/review_form.py            # http://0.0.0.0:8774 (REVIEW_PORT, REVIEW_HOST)

Pages: /  the form;  /admin  progress of both reviewers and the export links;  /export.xlsx  both reviewers' answers
and the derived matrix cell per clip;  /export.csv  the same as CSV.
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
QUESTIONS = {
    'q1': "Does the Follower appear to take the Leader's traffic behaviour into consideration?",
    'q2': 'Do the cyclists appear to know each other?',
}
ANSWERS = ('yes', 'no')
CELLS = {('yes', 'no'): 'cyclist following', ('yes', 'yes'): 'riding as a unit',
         ('no', 'yes'): 'independently cautious friends', ('no', 'no'): 'incidental co-presence'}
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


def cell(entry):
    """The matrix cell of one answer, or '' while a question is unanswered."""
    return CELLS.get((entry.get('q1'), entry.get('q2')), '')


def complete(entry):
    return bool(cell(entry))


def save_answer(rev, clip, fields):
    with lock:
        ans = load_answers(rev)
        old = ans.get(clip, {})
        entry = {k: fields[k] if fields.get(k) is not None else old.get(k, '') for k in ('q1', 'q2', 'comment')}
        entry['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
        ans[clip] = entry
        tmp = answers_path(rev) + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(ans, f, indent=1, ensure_ascii=False)
        os.replace(tmp, answers_path(rev))
        with open(LOG, 'a') as f:
            f.write(json.dumps({'reviewer': rev, 'clip': clip, **entry}, ensure_ascii=False) + '\n')
        return entry


EXPORT_HEAD = ['clip', 'city', 'country'] + [f'reviewer_{r}_{k}' for r in REVIEWERS
                                             for k in ('q1', 'q2', 'cell', 'comment')]


def export_rows():
    a = {r: load_answers(r) for r in REVIEWERS}
    for c in CLIPS:
        row = [c['clip'], c['city'], c['country']]
        for r in REVIEWERS:
            e = a[r].get(c['clip'], {})
            row += [e.get('q1', ''), e.get('q2', ''), cell(e), e.get('comment', '')]
        yield row


def export_xlsx():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Review'
    ws.append(EXPORT_HEAD)
    for r in export_rows():
        ws.append([v or None for v in r])
    for col, width in zip('ABCDEFGHIJK', (14, 16, 16, 8, 8, 30, 45, 8, 8, 30, 45)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = 'B2'
    ws2 = wb.create_sheet('Questions')
    ws2.append(['question', 'text'])
    for k, v in QUESTIONS.items():
        ws2.append([k, v])
    ws2.append([])
    ws2.append(['q1', 'q2', 'cell'])
    for (q1, q2), name in CELLS.items():
        ws2.append([q1, q2, name])
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def export_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(EXPORT_HEAD)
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
            return self.send_json({'clips': CLIPS, 'questions': QUESTIONS, 'answers': ANSWERS})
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
            if rev not in REVIEWERS or clip not in CLIP_NAMES:
                raise ValueError('reviewer or clip')
            fields = {}
            for q in QUESTIONS:
                if d.get(q) is not None:
                    if d[q] not in ANSWERS:
                        raise ValueError(q)
                    fields[q] = d[q]
            if d.get('comment') is not None:
                fields['comment'] = str(d['comment'])[:MAX_COMMENT]
        except (ValueError, json.JSONDecodeError, AttributeError) as e:
            return self.send_json({'error': f'bad request: {e}'}, 400)
        self.send_json({'ok': True, 'saved': save_answer(rev, clip, fields)})

    def admin_page(self):
        a = {r: load_answers(r) for r in REVIEWERS}
        done = {r: sum(1 for c in CLIPS if complete(a[r].get(c['clip'], {}))) for r in REVIEWERS}
        pairs = [(a['1'][c['clip']], a['2'][c['clip']]) for c in CLIPS
                 if complete(a['1'].get(c['clip'], {})) and complete(a['2'].get(c['clip'], {}))]
        both = len(pairs)
        same = {k: sum(1 for x, y in pairs if x[k] == y[k]) for k in ('q1', 'q2')}
        agree = sum(1 for x, y in pairs if cell(x) == cell(y))
        last = {r: max((v.get('time', '') for v in a[r].values()), default='-') for r in REVIEWERS}
        n = len(CLIPS)
        rows = ''.join(f'<tr><td>Reviewer {r}</td><td>{done[r]} of {n}</td><td>{last[r]}</td></tr>' for r in REVIEWERS)
        return f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Cycling review admin</title>
<style>body{{font:15px system-ui,sans-serif;max-width:640px;margin:24px auto;padding:0 16px}}
td,th{{padding:4px 12px 4px 0;text-align:left}}a{{color:#1d4ed8}}</style>
<h1>Cyclist following: review progress</h1>
<table><tr><th></th><th>answered</th><th>last answer</th></tr>{rows}</table>
<p>Both answered: {both} of {n}; same Q1: {same['q1']}, same Q2: {same['q2']}, same matrix cell: {agree} (of {both}).</p>
<p><a href="/export.xlsx">Download both reviewers' answers (xlsx, with the matrix cell)</a> &middot;
<a href="/export.csv">CSV</a></p>
<p style="color:#666">Only on the TU/e network (not through the tunnel). Do not show this page to a reviewer
before both are done.</p>'''


if __name__ == '__main__':
    ThreadingHTTPServer.daemon_threads = True
    print(time.strftime('%F %T'), f'cycling review form on {HOST}:{PORT}, {len(CLIPS)} clips, data {DATA}', flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
