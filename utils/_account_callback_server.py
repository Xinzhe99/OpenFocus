"""Loopback callback server for account sign-in (browser OAuth and web handoff).

Imported lazily by utils.account_client so the http.server stack stays off
startup import paths; AccountError is the only account_client dependency.
"""
import http.server
import json
import secrets
import socketserver
import threading
import urllib.parse

from utils.account_client import AccountError


class _CallbackServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True
    block_on_close = False

    def __init__(self, server_address, handler, bind_and_activate=True):
        self.result_lock = threading.Lock()
        super().__init__(server_address, handler, bind_and_activate)

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(1)
        return connection, address

    def handle_error(self, request, client_address):
        pass


class _SilentRequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_response_bytes(self, status, body, *, content_type=None, headers=()):
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)


class _HandoffHandler(_SilentRequestHandler):
    """Release the one-use proof only to the account origin with the matching state."""

    def _allowed(self):
        parsed = urllib.parse.urlsplit(self.path)
        if (parsed.scheme or parsed.netloc or parsed.fragment or parsed.path != "/account-handoff"
                or self.headers.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"]
                or self.headers.get_all("Origin") != [self.server.allowed_origin]):
            return False
        try:
            values = urllib.parse.parse_qs(parsed.query, keep_blank_values=True, max_num_fields=2)
        except ValueError:
            return False
        states = values.get("state", [])
        if not (len(values) == 1 and len(states) == 1
                and secrets.compare_digest(states[0].encode("utf-8"), self.server.handoff_state.encode("ascii"))):
            return False
        try:
            self.server.check_handoff()
            return True
        except AccountError:
            return False

    def _cors_headers(self):
        return (("Access-Control-Allow-Origin", self.server.allowed_origin), ("Vary", "Origin"), ("Cache-Control", "no-store"))

    def do_OPTIONS(self):
        if (not self._allowed() or self.server.proof_served
                or self.headers.get_all("Access-Control-Request-Method") != ["GET"]):
            self.send_error(403)
            return
        self._send_response_bytes(204, b"", headers=(
            *self._cors_headers(), ("Access-Control-Allow-Methods", "GET"), ("Access-Control-Allow-Private-Network", "true")))

    def do_GET(self):
        if not self._allowed():
            self.send_error(403)
            return
        with self.server.result_lock:
            proof = self.server.handoff_proof
            self.server.handoff_proof = None
            if proof is not None:
                self.server.proof_served = True
        if proof is None:
            self.send_error(403)
            return
        self._send_response_bytes(200, json.dumps({"proof": proof}, separators=(",", ":")).encode("ascii"),
                                  content_type="application/json", headers=self._cors_headers())


class _CallbackHandler(_SilentRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if (parsed.path != "/callback" or parsed.scheme or parsed.netloc
                or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"):
            self.send_error(404)
            return
        try:
            values = urllib.parse.parse_qs(parsed.query, keep_blank_values=True, max_num_fields=8)
        except ValueError:
            self.send_error(400)
            return
        expected_state = getattr(self.server, "expected_state", None)
        if expected_state is not None:
            states = values.get("state", [])
            if len(states) != 1 or not secrets.compare_digest(states[0].encode("utf-8"), expected_state.encode("ascii")):
                self.send_error(400)
                return
        codes, errors = values.get("code", []), values.get("error", [])
        if errors:
            allowed = ("terms_required", "invalid_terms_version", "verified_email_required",
                       "email_required", "account_disabled", "sign_in_cancelled", "sign_in_expired")
            if expected_state is not None:
                allowed += ("not_signed_in",)
            error = errors[0] if not codes and len(errors) == 1 and errors[0] in allowed else "provider_error"
            code, outcome = None, "not_signed_in" if error == "not_signed_in" else "error"
        elif len(codes) == 1 and codes[0] and len(codes[0]) <= 4096:
            code, error, outcome = codes[0], None, "received"
        else:
            self.send_error(400)
            return
        with self.server.result_lock:
            accepted = self.server.code is None and self.server.error is None
            if accepted:
                self.server.code, self.server.error = code, error
        if not accepted:
            self.send_error(409)
            return
        from utils._account_callback_page import render
        self._send_response_bytes(200, render(outcome, getattr(self.server, "language", None)),
                                  content_type="text/html; charset=utf-8", headers=(
            ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"),
            ("Content-Security-Policy", "default-src 'none'; img-src data:; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"),
        ))
