import argparse
from . import Twin
from .server import server

parser = argparse.ArgumentParser(description="JETANK PC observation viewer")
parser.add_argument("--root", help="H recording directory")
parser.add_argument("--session", default="e70c5bbb")
parser.add_argument("--three", help="local Three.js build directory")
parser.add_argument("--port", default=0, type=int)
args = parser.parse_args()
with server(Twin(), args.root, args.session, args.three, args.port) as http:
    print(f"http://127.0.0.1:{http.server_port}/", flush=True)
    http.serve_forever()
