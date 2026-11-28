"""Local-only web/API runner. No training or NLTK downloads at startup."""
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from moderation.inference import classify,load_model

ROOT=Path(__file__).resolve().parent/"public"
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(ROOT),**kwargs)
    def log_message(self,*args):
        pass
    def reply(self,code,body):
        raw=json.dumps(body,allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(raw)
    def host_ok(self):
        return self.headers.get("Host") in ("localhost:7860","127.0.0.1:7860")
    def do_GET(self):
        if not self.host_ok():return self.reply(403,{"error":"Forbidden host"})
        return super().do_GET()
    def do_POST(self):
        if not self.host_ok() or self.headers.get("Origin") != "http://"+self.headers.get("Host",""):
            return self.reply(403,{"error":"Forbidden origin"})
        if self.path!="/api/classify":return self.reply(404,{"error":"Not found"})
        if self.headers.get_content_type()!="application/json":return self.reply(415,{"error":"JSON required"})
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=16000:return self.reply(413,{"error":"Invalid size"})
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):raise ValueError("JSON object required")
            self.reply(200,classify(body.get("text"),load_model()))
        except (ValueError,UnicodeError):self.reply(400,{"error":"Invalid text or JSON"})
        except OSError:self.reply(503,{"error":"Trained model unavailable"})
if __name__=="__main__":
    with ThreadingHTTPServer(("127.0.0.1",7860),Handler) as server:
        print("Moderation Lab: http://127.0.0.1:7860")
        server.serve_forever()
