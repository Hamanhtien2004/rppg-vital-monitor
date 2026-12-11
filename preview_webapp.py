"""Bấm nút ▶ ở góc trên bên phải để mở ngay Web App đo BPM & SpO2 trên trình duyệt máy tính."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import webbrowser


def main() -> None:
    docs_dir = Path(__file__).resolve().parent / "docs"
    port = 8080

    class DocsHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(docs_dir), **kwargs)

    server = ThreadingHTTPServer(("127.0.0.1", port), DocsHandler)
    url = f"http://localhost:{port}/"
    print(f"[OK] Web App đang chạy tại: {url}")
    print("[INFO] Nhấn Ctrl+C để dừng máy chủ preview cục bộ.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
