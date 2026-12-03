"""Serve the local review site, including byte-range seeking for the clips."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re

SITE = Path(__file__).resolve().parent / 'site'

class ReviewHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.remaining = None
        path = Path(self.translate_path(self.path))
        requested_range = self.headers.get('Range')
        if not requested_range or path.suffix != '.mp4' or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        matched = re.fullmatch(r'bytes=(\d+)-(\d*)', requested_range)
        if not matched:
            return super().send_head()
        first = int(matched[1])
        last = min(int(matched[2]) if matched[2] else size - 1, size - 1)
        if first > last:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.end_headers()
            return None
        stream = path.open('rb')
        stream.seek(first)
        self.remaining = last - first + 1
        self.send_response(206)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Range', f'bytes {first}-{last}/{size}')
        self.send_header('Content-Length', str(self.remaining))
        self.end_headers()
        return stream

    def copyfile(self, source, output):
        if self.remaining is None:
            return super().copyfile(source, output)
        while self.remaining:
            chunk = source.read(min(self.remaining, 65536))
            if not chunk:
                break
            output.write(chunk)
            self.remaining -= len(chunk)

if __name__ == '__main__':
    handler = partial(ReviewHandler, directory=str(SITE))
    ThreadingHTTPServer(('127.0.0.1', 8876), handler).serve_forever()
