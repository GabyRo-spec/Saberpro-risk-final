
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from api.app import handler


class LocalServer(BaseHTTPRequestHandler):

    def do_GET(self):
        event = {
            "requestContext": {"http": {"method": "GET"}},
            "rawPath": self.path
        }
        self.process_request(event)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")

        event = {
            "requestContext": {"http": {"method": "POST"}},
            "rawPath": self.path,
            "body": body
        }
        self.process_request(event)

    def process_request(self, event):
        try:
            result = handler(event, None)

            self.send_response(result["statusCode"])

            for key, value in result["headers"].items():
                self.send_header(key, value)

            self.end_headers()
            self.wfile.write(result["body"].encode("utf-8"))

        except Exception as error:
            self.send_response(500)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(str(error).encode("utf-8"))

    def log_message(self, format, *args):
        print(format % args)


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8001), LocalServer)

    print("Servidor local iniciado correctamente.")
    print("Abre en tu navegador: http://localhost:8001")
    print("Para detenerlo, presiona CTRL + C.")

    server.serve_forever()
