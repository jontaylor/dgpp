#!/usr/bin/env python3
"""Opt-in loopback Responses bridge for OpenCodex -> DeepSeek DGPP.

Point the Codex provider's base_url at http://127.0.0.1:PORT/v1 and set its
capabilities.remote_compaction to "v2". Pass the real OpenCodex /v1/responses
URL and model to this process. Incoming requests supply their usual credentials.
Python < 3.14 needs the zstandard package for compressed requests.
"""

import argparse
import base64
import http.client
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BODY = 64 * 1024 * 1024
HANDOFF = (
    "Write a concise handoff for the assistant that will continue this conversation. "
    "Preserve the user's objective, constraints and approvals, decisions, critical evidence, "
    "completed work and concrete next steps. Prioritize the latest verified state. "
    "Skip the chronology and repeated checks. Use at most 600 words. "
    "Return only the handoff. Do not execute or request tools. "
)
HOP_HEADERS = {
    "host", "connection", "content-length", "content-encoding", "transfer-encoding",
    "accept-encoding", "keep-alive", "te", "trailer", "upgrade", "proxy-authorization",
}


def decompress_request(raw):
    try:
        from compression import zstd
    except ImportError:
        import zstandard

        try:
            with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                return reader.read(MAX_BODY + 1)
        except zstandard.ZstdError as err:
            raise ValueError("invalid zstd frame") from err
    import io

    with zstd.open(io.BytesIO(raw), "rb") as reader:
        return reader.read(MAX_BODY + 1)


def prepare_summary(body):
    # OpenCodex's ordinary route preserves the tool definitions and conversation
    # framing. Only the last input item changes. Its ocx1 envelope is portable.
    marker = "END-HANDOFF-" + uuid.uuid4().hex[:12]
    body["input"][-1] = {
        "type": "message", "role": "user",
        "content": [{"type": "input_text", "text": HANDOFF + "Finish with this line exactly: " + marker}],
    }
    body.pop("text", None)
    body.pop("tool_choice", None)
    # DGPP recognizes the DSML opener as a stop string before tool dispatch.
    # A stop at the opener cannot mint a partially written checkpoint.
    body["stop"] = ["<｜DSML｜"]
    body["max_output_tokens"] = min(body.get("max_output_tokens") or 8192, 8192)
    return marker


def make_checkpoint(response, marker):
    output = response.get("output", [])
    if response.get("status") != "completed" or any(item["type"] not in ("message", "reasoning") for item in output):
        raise ValueError("expected a completed assistant summary")
    parts = [part["text"] for item in output if item["type"] == "message" and item.get("role") == "assistant"
             for part in item["content"] if part["type"] == "output_text"]
    summary, separator, last_line = "\n".join(parts).rstrip().rpartition("\n")
    if not separator or last_line.strip() != marker or not summary.strip():
        raise ValueError("summary missing its completion marker")
    encoded = base64.b64encode(summary.strip().encode()).decode("ascii")
    return {"type": "compaction", "id": "cmp_" + uuid.uuid4().hex, "encrypted_content": "ocx1:" + encoded}


class Bridge(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def event(self, kind, **fields):
        data = json.dumps({"type": kind, **fields})
        self.wfile.write(f"event: {kind}\ndata: {data}\n\n".encode())
        self.wfile.flush()

    def stream_checkpoint(self, upstream, marker):
        last_ping = time.monotonic()
        created = None
        for line in upstream:
            if created is not None and time.monotonic() - last_ping >= 5:
                # Codex measures time between SSE data events. Comments alone time out.
                self.event("response.in_progress", response=created)
                last_ping = time.monotonic()
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            kind = event["type"]
            if kind == "response.created":
                created = event["response"]
                self.event(kind, response=created)
            elif kind == "response.completed":
                response = event["response"]
                item = make_checkpoint(response, marker)
                response["output"] = [item]
                self.event("response.output_item.added", output_index=0, item=item)
                self.event("response.output_item.done", output_index=0, item=item)
                self.event(kind, response=response)
                return
            elif kind in ("response.incomplete", "response.failed", "error"):
                if "response" in event:
                    event["response"]["output"] = []
                self.event(kind, **{k: v for k, v in event.items() if k != "type"})
                return
        raise ValueError("missing upstream terminal event")

    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                self.send_error(413)
                return
            raw = self.rfile.read(length)
            encoding = self.headers.get("Content-Encoding", "identity")
            if encoding == "zstd":
                raw = decompress_request(raw)
            elif encoding != "identity":
                self.send_error(415)
                return
            if len(raw) > MAX_BODY:
                self.send_error(413)
                return
            body = json.loads(raw)
            items = body.get("input")
            compact = (isinstance(items, list) and items and isinstance(items[-1], dict)
                       and items[-1].get("type") == "compaction_trigger")
            marker = None
            if compact:
                if body.get("model") != self.server.model or body.get("stream") is not True:
                    self.send_error(400, "Expected the configured DeepSeek model and streaming v2 compaction")
                    return
                marker = prepare_summary(body)
                raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        except (ValueError, AttributeError, KeyError, TypeError):
            self.send_error(400, "Invalid Responses request")
            return
        upstream = self.server.upstream
        transport = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
        conn = transport(upstream.hostname, upstream.port, timeout=620)
        started = False
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
            conn.request("POST", upstream.path, raw, headers)
            with conn.getresponse() as response:
                self.send_response(response.status)
                for name, value in response.getheaders():
                    if name.lower() not in HOP_HEADERS:
                        self.send_header(name, value)
                self.end_headers()
                started = True
                if marker and response.status == 200:
                    self.stream_checkpoint(response, marker)
                else:
                    while data := response.read1(65536):
                        self.wfile.write(data)
                        self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException):
            if not started:
                self.send_error(502)
            elif marker:
                self.event("error", code="compaction_failed", message="No complete text checkpoint was available")
        finally:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--upstream", required=True, help="OpenCodex Responses URL")
    parser.add_argument("--model", required=True, help="OpenCodex model alias for this DeepSeek route")
    args = parser.parse_args()
    upstream = urlsplit(args.upstream)
    if upstream.scheme not in ("http", "https") or not upstream.hostname or upstream.username or upstream.query or upstream.fragment:
        parser.error("expected a fixed HTTP(S) URL without credentials, a query or a fragment")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Bridge) as server:
        server.model = args.model
        server.upstream = upstream
        server.serve_forever()


if __name__ == "__main__":
    main()
