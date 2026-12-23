"""The dashboard file server survives page-load bursts and prevents stale scripts."""
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from serve_ui import make_server  # noqa: E402


def test_burst_of_requests_all_succeed_and_must_revalidate(tmp_path) -> None:
    (tmp_path / "app.js").write_text("ok")
    server = make_server("127.0.0.1", 0, str(tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/app.js"

    def fetch(_):
        with urllib.request.urlopen(url, timeout=10) as reply:
            return reply.status, reply.headers["Cache-Control"], reply.read()

    try:
        with ThreadPoolExecutor(60) as pool:
            assert set(pool.map(fetch, range(120))) == {(200, "no-cache", b"ok")}
    finally:
        server.shutdown()
        server.server_close()
