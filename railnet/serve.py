"""An OpenAI-style HTTP API over the serving engine (railnet/runtime/serving.py).

    railnet serve compiled --port 8000 --max-batch 8

Endpoints (JSON; ``"stream": true`` answers with server-sent events, as OpenAI's do):

* ``POST /v1/completions``      -- ``prompt`` (text, or a list of token ids), ``max_tokens``
  (16), ``temperature`` (1.0; 0 is greedy), ``top_p`` (1.0), ``top_k`` (0: every token, a
  RailNet extension), ``seed``, ``stop`` (a string or a list of them), ``stream``;
* ``POST /v1/chat/completions`` -- ``messages`` through the model's chat template;
* ``GET /v1/models``, ``GET /health`` (the engine's load and counters).

Requests run together (continuous batching) and each gets exactly the tokens it would
alone. A sampled request without a ``seed`` is given one, returned in the response's
``railnet.seed``: sending it back reproduces the text, on this machine or any other (the
host math and the sampler are machine-independent: CLM-69, CLM-70).
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from railnet.runtime.serving import Engine, Request

DEFAULT_MAX_TOKENS = 16
MAX_TOP_LOGPROBS = 20  # as OpenAI's
MAX_BODY = 8 << 20


class BadRequest(ValueError):
    pass


def _stops(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(s, str) for s in value):
        return [s for s in value if s]
    raise BadRequest("stop must be a string or a list of strings")


class _Text:
    """A request's text so far: decoded from its tokens, cut at the first stop string, and
    released for streaming only where no stop string or half a character can still be."""

    def __init__(self, tokenizer, stops: list):
        self.tok = tokenizer
        self.stops = stops
        self.hold = max((len(s) for s in stops), default=1) - 1
        self.sent = 0
        self.text = ""
        self.stopped = False

    def update(self, tokens: list) -> str:
        """Feed the tokens so far; returns the new text that is safe to send."""
        if self.tok is None or self.stopped:
            return ""
        text = self.tok.decode(tokens)
        for s in self.stops:
            at = text.find(s)
            if at >= 0:
                text = text[:at]
                self.stopped = True
        self.text = text
        end = len(text) if self.stopped else max(self.sent, len(text) - self.hold)
        while end > self.sent and text[end - 1] == "�":  # half a character
            end -= 1
        out = text[self.sent : end]
        self.sent = end
        return out

    def rest(self) -> str:
        out = self.text[self.sent :]
        self.sent = len(self.text)
        return out


class RailNetServer:
    """The HTTP front of an Engine. ``tokenizer``: anything with ``encode(text) -> .ids``
    and ``decode(ids)`` (None: token-id prompts only, no text in the answers)."""

    def __init__(
        self,
        engine: Engine,
        tokenizer=None,
        model_name: str = "railnet",
        chat_template: Optional[str] = None,
        special_tokens: Optional[dict] = None,
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.chat_template = chat_template
        self.special_tokens = special_tokens or {}
        self.started = time.time()

    # -- prompts --------------------------------------------------------------

    def encode(self, prompt, special: bool = True) -> list:
        if isinstance(prompt, list) and all(isinstance(t, int) for t in prompt):
            return list(prompt)
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise BadRequest("this server has no tokenizer: send the prompt as token ids")
            try:
                enc = self.tokenizer.encode(prompt, add_special_tokens=special)
            except TypeError:  # a tokenizer without the flag
                enc = self.tokenizer.encode(prompt)
            return list(getattr(enc, "ids", enc))
        raise BadRequest("prompt must be a string or a list of token ids")

    def render_chat(self, messages) -> str:
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages must be a non-empty list")
        for m in messages:
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                raise BadRequest("every message needs a role and a content")
        if self.chat_template:
            try:

                def fail(msg):
                    raise BadRequest(str(msg))

                from jinja2.sandbox import ImmutableSandboxedEnvironment

                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
                env.globals["raise_exception"] = fail
                return env.from_string(self.chat_template).render(
                    messages=messages, add_generation_prompt=True, **self.special_tokens
                )
            except ImportError:
                pass
        # no template (or no jinja2): Gemma's turn markers
        out = self.special_tokens.get("bos_token", "")
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            out += f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n"
        return out + "<start_of_turn>model\n"

    def make_request(self, body: dict, ids: list, chat: bool = False) -> tuple[Request, dict]:
        def num(key, default, cast, lo=None):
            v = body.get(key, default)
            if v is None:
                v = default
            try:
                v = cast(v)
            except (TypeError, ValueError) as exc:
                raise BadRequest(f"{key} must be a number") from exc
            if lo is not None and v < lo:
                raise BadRequest(f"{key} must be >= {lo}")
            return v

        if int(body.get("n", 1) or 1) != 1:
            raise BadRequest("n must be 1")
        # log probabilities: chat's logprobs (bool) and top_logprobs; completions' logprobs
        # (the top count) and echo (the prompt's tokens too)
        if chat:
            top = num("top_logprobs", 0, int, 0) if body.get("logprobs") else None
            echo = False
        else:
            top = None if body.get("logprobs") is None else num("logprobs", 0, int, 0)
            echo = bool(body.get("echo"))
        if top is not None and top > MAX_TOP_LOGPROBS:
            raise BadRequest(f"at most {MAX_TOP_LOGPROBS} top log probabilities")
        if (top is not None or echo) and body.get("stream"):
            raise BadRequest("logprobs and echo are not supported with stream")
        scored = echo and top is not None  # the prompt's log probabilities: may generate none
        max_tokens = num("max_tokens", DEFAULT_MAX_TOKENS, int, 0 if scored else 1)
        if "max_completion_tokens" in body:
            max_tokens = num("max_completion_tokens", max_tokens, int, 1)
        temperature = num("temperature", 1.0, float, 0.0)
        top_p = num("top_p", 1.0, float)
        if not 0 < top_p <= 1:
            raise BadRequest("top_p must be in (0, 1]")
        top_k = num("top_k", 0, int, 0)
        seed = body.get("seed")
        if seed is not None and not isinstance(seed, int):
            raise BadRequest("seed must be an integer")
        if temperature > 0 and seed is None:
            seed = secrets.randbits(63)  # returned, so the text can be reproduced
        sampling = (
            {"temperature": temperature, "top_k": top_k, "top_p": top_p, "seed": seed}
            if temperature > 0
            else {}
        )
        req = Request(ids, max_tokens=max_tokens, logprobs=top, prompt_logprobs=scored, **sampling)
        meta = {
            "seed": seed if temperature > 0 else None,
            "temperature": temperature,
            "echo": echo,
        }
        return req, meta

    def token_text(self, tok: int) -> str:
        return self.tokenizer.decode([tok]) if self.tokenizer is not None else str(tok)

    def completion_logprobs(self, req: Request, echo: bool) -> Optional[dict]:
        """The legacy completions' ``logprobs``: tokens, their log probabilities, each
        position's top tokens and the tokens' offsets in the text."""
        if req.logprobs is None:
            return None
        ids = (list(req.prompt_ids) if echo else []) + list(req.tokens)
        lps = (list(req.prompt_token_logprobs) if echo else []) + list(req.token_logprobs)
        tops = (list(req.prompt_top_logprobs) if echo else []) + list(req.top_logprobs)
        texts = [self.token_text(t) for t in ids]
        offsets, at = [], 0
        for t in texts:
            offsets.append(at)
            at += len(t)
        return {
            "tokens": texts,
            "token_logprobs": lps,
            "top_logprobs": [
                None if top is None else {self.token_text(t): lp for t, lp in top} for top in tops
            ],
            "text_offset": offsets,
        }

    def chat_logprobs(self, req: Request) -> Optional[dict]:
        """Chat's ``logprobs``: each generated token with its log probability and top tokens."""
        if req.logprobs is None:
            return None

        def entry(t: int, lp: float) -> dict:
            text = self.token_text(t)
            return {"token": text, "logprob": lp, "bytes": list(text.encode("utf-8"))}

        return {
            "content": [
                {**entry(t, lp), "top_logprobs": [entry(u, ulp) for u, ulp in top]}
                for t, lp, top in zip(req.tokens, req.token_logprobs, req.top_logprobs)
            ]
        }

    def health(self) -> dict:
        return {
            "status": "ok",
            "model": self.model_name,
            "uptime_s": round(time.time() - self.started, 1),
            **self.engine.load,
            "stats": {k: round(v, 3) for k, v in self.engine.stats.items()},
        }


def _finish(req: Request, text: _Text) -> str:
    if req.finish_reason == "error":
        return "error"
    if text.stopped or req.finish_reason == "stop":
        return "stop"
    return "length" if req.finish_reason == "length" else (req.finish_reason or "stop")


def make_handler(server: RailNetServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "RailNetServe/1"

        def log_message(self, fmt, *args):  # quiet: the CLI prints its own line
            pass

        def _json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, msg: str, kind: str = "invalid_request_error") -> None:
            self._json(code, {"error": {"message": msg, "type": kind}})

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/v1/models":
                self._json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": server.model_name,
                                "object": "model",
                                "created": int(server.started),
                                "owned_by": "railnet",
                            }
                        ],
                    },
                )
            elif self.path.rstrip("/") in ("/health", "/v1/health"):
                self._json(200, server.health())
            else:
                self._error(404, f"no route {self.path}")

        def do_POST(self):  # noqa: N802
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    raise BadRequest("request body too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise BadRequest("the body must be a JSON object")
                path = self.path.rstrip("/")
                if path == "/v1/completions":
                    ids = server.encode(body.get("prompt", ""))
                    self._generate(body, ids, chat=False)
                elif path == "/v1/chat/completions":
                    prompt = server.render_chat(body.get("messages"))
                    self._generate(body, server.encode(prompt, special=False), chat=True)
                else:
                    self._error(404, f"no route {self.path}")
            except BadRequest as exc:
                self._error(400, str(exc))
            except json.JSONDecodeError:
                self._error(400, "the body is not JSON")
            except (BrokenPipeError, ConnectionResetError):
                pass

        @staticmethod
        def _submit(req: Request) -> None:
            try:  # a prompt past the model's context or the KV budget: the client's to fix
                server.engine.submit(req)
            except ValueError as exc:
                raise BadRequest(str(exc)) from exc

        def _generate(self, body: dict, ids: list, chat: bool) -> None:
            if not ids:
                raise BadRequest("the prompt is empty")
            req, meta = server.make_request(body, ids, chat=chat)
            text = _Text(server.tokenizer, _stops(body.get("stop")))
            stream = bool(body.get("stream"))
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            if not stream:
                if text.stops:

                    def stop_early(r, tok):  # no tokens past a stop string
                        text.update(r.tokens)
                        if text.stopped:
                            r.cancel()

                    req.on_token = stop_early
                self._submit(req)
                req.wait()
                text.update(req.tokens)
                if req.finish_reason == "error":
                    self._error(500, f"generation failed: {req.error}", "server_error")
                    return
                self._json(200, self._final(req, text, meta, rid, created, chat))
                return
            # streaming: the engine's thread hands tokens over; this one writes them out
            q: list = []
            ev = threading.Event()

            def on_token(r, tok):
                q.append(tok)
                ev.set()
                if text.stopped:
                    r.cancel()

            req.on_token = on_token
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self._submit(req)
            if chat:
                self._event(self._chunk(rid, created, chat, {"role": "assistant"}, None))
            try:
                while True:
                    ev.wait(0.05)
                    ev.clear()
                    done = req.done.is_set()
                    delta = text.update(list(req.tokens))
                    if text.stopped:
                        req.cancel()
                    if delta:
                        self._event(self._chunk(rid, created, chat, delta, None))
                    if done or (text.stopped and req.done.wait(5.0)):
                        break
                rest = text.update(list(req.tokens)) + text.rest()
                if rest:
                    self._event(self._chunk(rid, created, chat, rest, None))
                last = self._chunk(rid, created, chat, "", _finish(req, text))
                last["usage"] = self._usage(req)
                last["railnet"] = meta
                self._event(last)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                req.cancel()  # the client went away: its slot goes to the next request

        def _event(self, obj) -> None:
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

        def _chunk(self, rid, created, chat, delta, finish) -> dict:
            if chat:
                d = delta if isinstance(delta, dict) else ({"content": delta} if delta else {})
                choice = {"index": 0, "delta": d, "finish_reason": finish}
                obj = "chat.completion.chunk"
            else:
                choice = {"index": 0, "text": delta, "finish_reason": finish, "logprobs": None}
                obj = "text_completion"
            return {
                "id": rid,
                "object": obj,
                "created": created,
                "model": server.model_name,
                "choices": [choice],
            }

        @staticmethod
        def _usage(req: Request) -> dict:
            p, c = len(req.prompt_ids), len(req.tokens)
            return {
                "prompt_tokens": p,
                "completion_tokens": c,
                "total_tokens": p + c,
                # the prompt tokens whose keys and values came from the prefix cache
                "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
            }

        def _final(self, req, text, meta, rid, created, chat) -> dict:
            finish = _finish(req, text)
            if chat:
                choice = {
                    "index": 0,
                    "message": {"role": "assistant", "content": text.text},
                    "finish_reason": finish,
                    "logprobs": server.chat_logprobs(req),
                }
                obj = "chat.completion"
            else:
                echo = bool(meta.get("echo"))
                prompt_text = (
                    server.tokenizer.decode(list(req.prompt_ids))
                    if echo and server.tokenizer is not None
                    else ""
                )
                choice = {
                    "index": 0,
                    "text": prompt_text + text.text,
                    "finish_reason": finish,
                    "logprobs": server.completion_logprobs(req, echo),
                }
                obj = "text_completion"
            timing = {}
            if req.first_token_at is not None and req.finished_at is not None:
                timing = {
                    "time_to_first_token_s": round(req.first_token_at - req.submitted, 3),
                    "total_s": round(req.finished_at - req.submitted, 3),
                }
            return {
                "id": rid,
                "object": obj,
                "created": created,
                "model": server.model_name,
                "choices": [choice],
                "usage": self._usage(req),
                "railnet": {**meta, "tokens": list(req.tokens), **timing},
            }

    return Handler


def serve(server: RailNetServer, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """An HTTP server for ``server`` (not started: call serve_forever(), or run it in a thread)."""
    httpd = ThreadingHTTPServer((host, port), make_handler(server))
    httpd.daemon_threads = True
    return httpd


__all__ = ["RailNetServer", "make_handler", "serve"]
