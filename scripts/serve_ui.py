"""Serve the static dashboard: python scripts/serve_ui.py HOST PORT DIRECTORY

Unlike ``python -m http.server`` it accepts bursts of connections (that one queues only 5, so
pages lose scripts) and makes browsers revalidate files, so updates show without a hard refresh.
"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


class Server(ThreadingHTTPServer):
    request_queue_size = 128


def make_server(host: str, port: int, directory: str) -> Server:
    return Server((host, port), partial(Handler, directory=directory))


if __name__ == "__main__":
    make_server(sys.argv[1], int(sys.argv[2]), sys.argv[3]).serve_forever()
