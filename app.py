import argparse
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from analytics import CatalogAnalytics
from data_manager import ROOT, load_data
from visualizations import PAGE


def _send_bytes(handler, body, content_type, filename=None):
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    if filename:
        handler.send_header(
            "Content-Disposition", f'attachment; filename="{filename}"'
        )
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_json(handler, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _send_bytes(handler, body, "application/json; charset=utf-8")


def create_handler(analytics):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_HEAD(self):
            if urlparse(self.path).path != "/":
                self.send_error(404)
                return
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            if parsed.path == "/":
                body = PAGE.encode("utf-8")
                _send_bytes(self, body, "text/html; charset=utf-8")
                return

            if parsed.path == "/api/export":
                try:
                    frame = analytics.filtered_tracks(params)
                except ValueError as error:
                    self.send_error(400, str(error))
                    return
                buffer = io.StringIO()
                frame.to_csv(buffer, index=False)
                _send_bytes(
                    self,
                    buffer.getvalue().encode("utf-8"),
                    "text/csv; charset=utf-8",
                    "spotify_filtered.csv",
                )
                return
            if parsed.path == "/api/export-all":
                buffer = io.StringIO()
                analytics.tracks.to_csv(buffer, index=False)
                _send_bytes(
                    self,
                    buffer.getvalue().encode("utf-8"),
                    "text/csv; charset=utf-8",
                    "spotify_clean_tracks.csv",
                )
                return

            routes = {
                "/api/options": lambda: analytics.options(),
                "/api/summary": lambda: analytics.summary(params),
                "/api/track": lambda: analytics.track(params),
                "/api/insights": lambda: analytics.insights(params),
                "/api/evolution": lambda: analytics.evolution(params),
                "/api/genres": lambda: analytics.genres_summary(params),
                "/api/artists": lambda: analytics.artists_summary(params),
                "/api/audio": lambda: analytics.audio(params),
                "/api/scatter": lambda: analytics.scatter(params),
                "/api/tracks": lambda: analytics.tracks_page(params),
                "/api/quality": lambda: analytics.quality(),
            }
            route = routes.get(parsed.path)
            if route is None:
                self.send_error(404)
                return
            try:
                payload = route()
            except ValueError as error:
                self.send_error(400, str(error))
                return
            if parsed.path == "/api/track" and payload is None:
                self.send_error(404, "Track is not in the current selection")
                return
            _send_json(self, payload)

    return DashboardHandler


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run Spotify Data Intelligence")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="rerun ETL from data/raw before launching",
    )
    parser.add_argument("--host", default="127.0.0.1", help="local bind address")
    parser.add_argument("--port", type=int, default=8501, help="local server port")
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser automatically"
    )
    args = parser.parse_args(argv)

    data = load_data(ROOT, rebuild=args.rebuild)
    analytics = CatalogAnalytics(data.tracks, data.artists, data.genres, data.root)
    address = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), create_handler(analytics))
    print(f"Spotify Data Intelligence: {address}")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Spotify Data Intelligence.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
