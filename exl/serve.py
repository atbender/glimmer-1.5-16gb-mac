"""Serial loopback OpenAI chat endpoint. One in-memory prefix, no conversation logs."""

import argparse
import hmac
import json
import os
import select
import sys
import time
import uuid
from http.server import HTTPServer, BaseHTTPRequestHandler

from wire import prepare, decode


from horizon import WINDOW, Window, engine, visible as public_text
from horizon import compact_caches

MODEL = "glimmer-mini"
LIMIT = 16384


class Chat:
    def __init__(self):
        self.e = engine()
        self.reset()

    def reset(self):
        self.ids = []
        self.cache, self.dc = compact_caches()

    def render(self, data):
        messages, tools, defs = prepare(data)
        text = self.e.tok.apply_chat_template(
            messages,
            tools=tools or None,
            reasoning_effort="low",
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = self.e.tok.encode(text, add_special_tokens=False)
        cap = int(data.get("max_completion_tokens") or data.get("max_tokens") or 768)
        if cap < 1 or cap > 2048 or len(ids) + cap + 8 > LIMIT:
            raise ValueError(
                f"Budget exceeded: {len(ids)} prompt + {cap} output + 8 reserve, limit {LIMIT}, max output 2048"
            )
        return ids, cap, defs

    def answer(self, ids, cap, defs, send):
        # Retain only complete blocks of the request, never generated reasoning.
        started = time.monotonic()
        stop = ((len(ids) - 1) // 32) * 32
        # Match full blocks, including the actual template and tool schemas.
        hit = 0
        while (
            hit + 32 <= min(stop, len(self.ids))
            and ids[hit : hit + 32] == self.ids[hit : hit + 32]
        ):
            hit += 32
        can_trim = all(
            not isinstance(c, Window) or c.start <= max(0, hit - WINDOW + 1)
            for c in self.cache
        )
        can_trim = can_trim and all(
            c.bank.offset - (c.offset - hit) >= min(hit, c.sink + c.tail)
            for c in self.dc
        )
        if not hit or not can_trim:
            self.reset()
            hit = 0
        else:
            for c in self.cache + self.dc:
                c.trim(c.offset - hit)
        if stop > hit:
            self.e.feed(ids[hit:stop], self.cache, self.dc, False)
        self.ids = ids[:stop]
        for c in self.cache:
            if isinstance(c, Window):
                c.hold = max(0, stop - WINDOW + 1)
        for c in self.dc:
            c.slack = cap + 128
        assert all(c.offset == stop for c in self.cache + self.dc)
        shown = ""
        latest = []

        def progress(tokens):
            nonlocal shown, latest
            latest = tokens
            visible = public_text(self.e.tok, tokens)
            if (
                visible.startswith(shown)
                and len(visible) > len(shown)
                and not visible.endswith("�")
            ):
                send(visible[len(shown) :])
                shown = visible

        pre = time.monotonic() - started
        r = self.e.answer(ids[stop:], self.cache, self.dc, cap, on_tokens=progress)
        for c in self.cache + self.dc:
            c.trim(c.offset - stop)
            if isinstance(c, Window):
                c.hold = None
            assert c.offset == stop
        stats = dict(
            input_tokens=len(ids),
            cached_tokens=hit,
            generated=r["generated"],
            first_token_s=round(pre + r["ttft_s"], 3),
            decode_s=round(r["decode_s"], 4),
            tok_s=round(r["tok_s"], 3),
            elapsed_s=round(time.monotonic() - started, 3),
            peak_MB=r["peak_MB"],
        )
        if not r["finished"]:
            answer, calls = shown, []
        else:
            answer, calls = decode(
                self.e.tok.decode(latest, skip_special_tokens=False), defs
            )
            if not answer and not calls:
                raise ValueError("No user answer or supported tool call")
        stats["tools"] = [t["function"]["name"] for t in calls]
        print("metrics", json.dumps(stats), file=sys.stderr, flush=True)
        return (
            answer,
            calls,
            stats,
            ("tool_calls" if calls else "stop" if r["finished"] else "length"),
        )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def output(self, status, obj):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def authorized(self):
        if self.headers.get("Origin") or not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), b"Bearer " + self.server.key
        ):
            self.output(
                401,
                {
                    "error": {
                        "message": "Bearer token required, browser origins unsupported"
                    }
                },
            )
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path != "/v1/models":
            return self.output(404, {})
        self.output(
            200,
            dict(
                object="list", data=[dict(id=MODEL, object="model", owned_by="local")]
            ),
        )

    def event(self, obj):
        s = obj if isinstance(obj, str) else json.dumps(obj)
        self.wfile.write(("data: " + s + "\n\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/chat/completions":
            return self.output(404, {})
        active = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2**20:
                raise ValueError("Invalid body size")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or data.get("model") != MODEL:
                raise ValueError("Use glimmer-mini")
            if data.get("n", 1) != 1:
                raise ValueError("One completion per request")
            ids, cap, defs = self.server.chat.render(data)
            stream = bool(data.get("stream"))
            common = dict(
                id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL
            )

            def delta(d, reason=None):
                self.event(
                    dict(
                        **common,
                        object="chat.completion.chunk",
                        choices=[dict(index=0, delta=d, finish_reason=reason)],
                    )
                )

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                active = True
                delta(dict(role="assistant"))
            answer, calls, s, reason = self.server.chat.answer(
                ids,
                cap,
                defs,
                lambda part: delta(dict(content=part)) if stream else None,
            )
            usage = dict(
                prompt_tokens=len(ids),
                completion_tokens=s["generated"],
                total_tokens=len(ids) + s["generated"],
                prompt_tokens_details={"cached_tokens": s["cached_tokens"]},
            )
            if stream:
                for i, tc in enumerate(calls):
                    delta({"tool_calls": [dict(index=i, **tc)]})
                delta({}, reason)
                if (data.get("stream_options") or {}).get("include_usage"):
                    self.event(
                        dict(
                            **common,
                            object="chat.completion.chunk",
                            choices=[],
                            usage=usage,
                        )
                    )
                self.event("[DONE]")
            else:
                msg = dict(role="assistant", content=answer or None)
                if calls:
                    msg["tool_calls"] = calls
                self.output(
                    200,
                    dict(
                        **common,
                        object="chat.completion",
                        choices=[dict(index=0, message=msg, finish_reason=reason)],
                        usage=usage,
                    ),
                )
        except Exception as err:
            self.server.chat.reset()
            print("request failed", type(err).__name__, file=sys.stderr, flush=True)
            error = {
                "error": {
                    "message": str(err)
                    if isinstance(err, ValueError)
                    else "Invalid request or local inference failure"
                }
            }
            if isinstance(err, (BrokenPipeError, ConnectionResetError)):
                return
            if active:
                self.event(error)
                self.event("[DONE]")
            else:
                self.output(400, error)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=19176)
    p.add_argument("--pipe", action="store_true")
    args = p.parse_args()
    key = (
        sys.stdin.buffer.readline().strip()
        if args.pipe
        else os.environ.get("GLIMMER_KEY", "").encode()
    )
    if len(key) < 24:
        sys.exit("Set GLIMMER_KEY to a random local bearer token, at least 24 bytes")
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.key = key
        server.chat = Chat()
        print("ready", args.port, flush=True)
        if args.pipe:
            while True:
                ready, _, _ = select.select([server, sys.stdin], [], [])
                if sys.stdin in ready:
                    break
                server.handle_request()
        else:
            server.serve_forever()
