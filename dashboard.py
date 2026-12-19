"""Serve the results dashboard locally.

Run:  python dashboard.py
Then open http://localhost:8000 in a browser.
Uses only the Python standard library (no Flask needed).
"""
import http.server
import os
import socketserver

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=RESULTS, **kwargs)

    def do_GET(self):
        if self.path in ("/", ""):
            self.path = "/dashboard.html"
        super().do_GET()


if __name__ == "__main__":
    if not os.path.exists(os.path.join(RESULTS, "dashboard.html")):
        print("Dashboard not found. Run 'python main.py' first.")
        raise SystemExit(1)
    port = int(os.environ.get("PORT", "8000"))
    with socketserver.TCPServer(("0.0.0.0", port), Handler) as httpd:
        print(f"Dashboard running on port {port}  (Ctrl+C to stop)")
        httpd.serve_forever()
