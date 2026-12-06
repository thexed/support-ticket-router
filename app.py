"""Run the support-ticket demo with Python's standard library."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from router import ROOT, classify, load_model

ASSETS = {"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
EXAMPLES = [
    "The replacement card still hasn't arrived in the post.",
    "How do I attach my new physical card to the app?",
    "How much will my pounds be worth in euros?",
    "I can see a fee I don't recognize on my statement.",
    "Something went wrong and I need help with my account.",
]


def metadata():
    return {"threshold":load_model()["threshold"],"examples":EXAMPLES,
            "metrics":json.loads((ROOT/"output/metrics.json").read_text(encoding="utf-8"))}


class Handler(BaseHTTPRequestHandler):
    def respond(self, body, status=200, mime="application/json"):
        if isinstance(body,dict):
            body=json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ASSETS:
            name,mime=ASSETS[self.path]
            self.respond((ROOT/name).read_bytes(),mime=mime)
        elif self.path=="/api/meta":
            self.respond(metadata())
        else:
            self.respond({"error":"Route not found."},404)

    def do_POST(self):
        if self.path!="/api/route":
            self.respond({"error":"Route not found."},404)
            return
        try:
            size=int(self.headers.get("Content-Length",0))
            if not 1<=size<=16000:
                raise ValueError("Invalid request size.")
            payload=json.loads(self.rfile.read(size))
            if not isinstance(payload,dict):
                raise ValueError("Expected a JSON object.")
            self.respond(classify(payload["text"],payload.get("threshold")))
        except (ValueError,KeyError,TypeError) as error:
            self.respond({"error":str(error)},400)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    load_model()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}",flush=True)
        server.serve_forever()
