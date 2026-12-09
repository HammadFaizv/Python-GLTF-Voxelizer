import mimetypes
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit


class ViewerServer:
    def __init__(self, work_dir):
        self.work_dir = Path(work_dir).resolve()
        self.assets = Path(__file__).parent / 'viewer'
        self.token = secrets.token_urlsafe(24)
        self.models = {}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    path = owner.resolve(self.path)
                    if path is None or not path.is_file():
                        self.send_error(404)
                        return
                    self.send_response(200)
                    content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
                    if path.suffix == '.js':
                        content_type = 'text/javascript'
                    self.send_header('Content-Type', content_type)
                    self.send_header('Content-Length', str(path.stat().st_size))
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline' qrc:; img-src 'self' data: blob:; connect-src 'self' blob:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:;")
                    self.end_headers()
                    with path.open('rb') as stream:
                        while chunk := stream.read(1024**2):
                            self.wfile.write(chunk)
                except (OSError, ValueError):
                    pass

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.http.daemon_threads = True
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f'http://127.0.0.1:{self.http.server_port}/{self.token}/'

    def resolve(self, url):
        parts = unquote(urlsplit(url).path).strip('/').split('/')
        if not parts or parts[0] != self.token or len(parts) < 3:
            return None
        kind = parts[1]
        if kind == 'app':
            root, relative = self.assets, parts[2:]
        elif kind == 'textures':
            root, relative = Path(__file__).parent/'data', parts[2:]
        elif kind == 'preview':
            root, relative = self.work_dir, parts[2:]
        elif kind == 'model' and len(parts) >= 4 and parts[2] in self.models:
            root, relative = self.models[parts[2]], parts[3:]
        else:
            return None
        candidate = root.joinpath(*relative).resolve()
        return candidate if candidate.is_relative_to(root.resolve()) else None

    def model_url(self, filename):
        path = Path(filename).resolve()
        key = secrets.token_hex(8)
        self.models = {key: path.parent}
        return self.base_url + f'model/{key}/' + quote(path.name)

    def preview_url(self, filename):
        return self.base_url + 'preview/' + quote(Path(filename).name)

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=2)
