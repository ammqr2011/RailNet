"""Continuous batching (railnet/runtime/serving.py): requests that join and leave at
different steps, greedy or sampled, each get exactly the tokens generate() gives them
alone."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from railnet.runtime.serving import Engine, Request
from railnet.runtime.transformer import RailNetModel


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    from railnet.compiler.model import compile_model
    from tests.exactness.test_end_to_end_runtime import _build_model

    root = tmp_path_factory.mktemp("serving")
    src, _ = _build_model(np.random.default_rng(5), root)
    out = root / "compiled"
    report = compile_model(
        str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
    )
    assert report["verdict"] == "PASS"
    return out


CASES = [
    ([3, 1, 4, 1, 5], dict(max_tokens=9)),
    ([9, 2, 6], dict(max_tokens=5, temperature=1.3, seed=11)),
    ([5, 3, 5, 8, 9, 7, 9, 3, 2, 3], dict(max_tokens=12, temperature=0.9, top_k=5, seed=3)),
    ([2, 7], dict(max_tokens=7, temperature=2.0, top_p=0.8, seed=99)),
    ([8, 4, 6, 2, 6, 4, 3], dict(max_tokens=3)),
]


def _alone(model, prompt, kw):
    sampling = {k: kw[k] for k in ("temperature", "top_k", "top_p", "seed") if k in kw}
    return model.generate(prompt, max_new_tokens=kw["max_tokens"], **sampling)["tokens"]


def test_every_request_gets_its_tokens_alone(compiled):
    model = RailNetModel.load(str(compiled), backend="cpp")
    want = [_alone(model, p, kw) for p, kw in CASES]
    engine = Engine(RailNetModel.load(str(compiled), backend="cpp"), max_batch=3)
    try:
        # two at once, the rest arriving while those run; three at most together
        reqs = [engine.submit(Request(p, **kw)) for p, kw in CASES[:2]]
        late = []

        def later():
            for p, kw in CASES[2:]:
                late.append(engine.submit(Request(p, **kw)))

        t = threading.Thread(target=later)
        t.start()
        t.join()
        for r in reqs + late:
            r.wait(120)
        got = [r.tokens for r in reqs + late]
    finally:
        engine.close()
    assert got == want
    assert all(r.finish_reason in ("stop", "length") for r in reqs + late)
    assert engine.stats["max_active"] <= 3
    assert engine.stats["max_active"] >= 2  # they did run together


def test_streaming_cancel_and_errors(compiled):
    engine = Engine(RailNetModel.load(str(compiled), backend="cpp"), max_batch=2)
    try:
        seen = []
        r = engine.submit(Request([3, 1, 4], max_tokens=20, on_token=lambda q, t: seen.append(t)))
        r.wait(120)
        assert seen == r.tokens and len(seen) >= 1

        def stop_after_two(q, t):
            if len(q.tokens) == 2:
                q.cancel()

        c = engine.generate([3, 1, 4], max_tokens=20, on_token=stop_after_two)
        assert c.finish_reason == "cancelled" and c.tokens == r.tokens[:2]
        bad = engine.generate([10**9], max_tokens=3)  # not a token id: this request fails
        assert bad.finish_reason == "error" and bad.error is not None
        ok = engine.generate([3, 1, 4], max_tokens=2)  # the engine goes on
        assert ok.tokens == r.tokens[:2]
        with pytest.raises(ValueError):
            engine.submit(Request([], max_tokens=2))
    finally:
        engine.close()


class _Tok:
    """Letters for token ids 0..22 (23 is the end of sequence)."""

    def encode(self, text, add_special_tokens=True):
        class E:
            ids = ([0] if add_special_tokens else []) + [1 + (ord(c) - 97) % 22 for c in text]

        return E()

    def decode(self, ids):
        return "".join(chr(96 + i) for i in ids if 0 < i < 23)


@pytest.fixture
def http(compiled):
    from railnet.serve import RailNetServer, serve

    model = RailNetModel.load(str(compiled), backend="cpp")
    engine = Engine(model, max_batch=4)
    httpd = serve(RailNetServer(engine, _Tok(), "tiny"), "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", compiled
    httpd.shutdown()
    httpd.server_close()
    engine.close()


def _post(url, body, stream=False):
    import json
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read().decode()
    if not stream:
        return json.loads(raw)
    events = [ln[6:] for ln in raw.split("\n") if ln.startswith("data: ")]
    assert events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]]


def test_the_http_api(http):
    import json
    import urllib.error
    import urllib.request

    base, compiled = http
    model = RailNetModel.load(str(compiled), backend="cpp")
    tok = _Tok()
    ids = tok.encode("cab").ids
    greedy = model.generate(ids, max_new_tokens=6)["tokens"]
    # greedy text completion: the tokens generate() gives
    out = _post(base + "/v1/completions", {"prompt": "cab", "max_tokens": 6, "temperature": 0})
    assert out["railnet"]["tokens"] == greedy
    assert out["choices"][0]["text"] == tok.decode(greedy)
    assert out["usage"]["completion_tokens"] == len(greedy)
    assert out["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    # the same prompt again: all but its last token's keys and values from the prefix cache
    rep = _post(base + "/v1/completions", {"prompt": "cab", "max_tokens": 6, "temperature": 0})
    assert rep["railnet"]["tokens"] == greedy
    assert rep["usage"]["prompt_tokens_details"]["cached_tokens"] == len(ids) - 1
    # sampled: the seed comes back, and sending it again gives the same tokens
    a = _post(base + "/v1/completions", {"prompt": [0, 3, 1, 2], "max_tokens": 8})
    seed = a["railnet"]["seed"]
    assert isinstance(seed, int)
    b = _post(base + "/v1/completions", {"prompt": [0, 3, 1, 2], "max_tokens": 8, "seed": seed})
    assert b["railnet"]["tokens"] == a["railnet"]["tokens"]
    want = model.generate([0, 3, 1, 2], max_new_tokens=8, temperature=1.0, seed=seed)["tokens"]
    assert a["railnet"]["tokens"] == want
    # streamed: the same text, piece by piece, then the finish reason and usage
    chunks = _post(
        base + "/v1/completions",
        {"prompt": "cab", "max_tokens": 6, "temperature": 0, "stream": True},
        stream=True,
    )
    assert "".join(c["choices"][0]["text"] for c in chunks) == out["choices"][0]["text"]
    assert chunks[-1]["choices"][0]["finish_reason"] == out["choices"][0]["finish_reason"]
    # a stop string cuts the text and ends the request
    text = out["choices"][0]["text"]
    if len(text) >= 3:
        s = _post(
            base + "/v1/completions",
            {"prompt": "cab", "max_tokens": 6, "temperature": 0, "stop": text[2]},
        )
        assert s["choices"][0]["text"] == text[: text.index(text[2])]
        assert s["choices"][0]["finish_reason"] == "stop"
    # chat (no template: Gemma's turn markers through the fake tokenizer)
    c = _post(
        base + "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0},
    )
    assert c["object"] == "chat.completion"
    assert c["choices"][0]["message"]["role"] == "assistant"
    # the rest of the API
    with urllib.request.urlopen(base + "/v1/models") as r:
        assert json.loads(r.read())["data"][0]["id"] == "tiny"
    with urllib.request.urlopen(base + "/health") as r:
        assert json.loads(r.read())["stats"]["requests"] >= 5
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(base + "/v1/completions", {"prompt": "x", "top_p": 0})
    assert err.value.code == 400


def test_concurrent_http_requests_get_their_own_tokens(http):
    from concurrent.futures import ThreadPoolExecutor

    base, compiled = http
    model = RailNetModel.load(str(compiled), backend="cpp")
    bodies = [
        {"prompt": [0, 1 + i, 2 + i % 3], "max_tokens": 5 + i % 4, "seed": 100 + i}
        for i in range(8)
    ]
    want = [
        model.generate(
            b["prompt"], max_new_tokens=b["max_tokens"], temperature=1.0, seed=b["seed"]
        )["tokens"]
        for b in bodies
    ]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda b: _post(base + "/v1/completions", b), bodies))
    assert [g["railnet"]["tokens"] for g in got] == want


def test_served_on_the_card_each_request_gets_its_card_tokens(compiled, tmp_path):
    """The engine in front of a card (here the exact card's emulator): every linear of a
    step goes to the card once with every sequence's rows, and each request's tokens are
    the card's tokens for it alone."""
    from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator

    src = compiled.parent / "model.safetensors"
    alone_model = RailNetModel.load(str(compiled))
    alone_model.attach_card(Bf16wCardEmulator(str(src)))
    want = [
        alone_model.generate(
            p,
            max_new_tokens=kw["max_tokens"],
            backend="card",
            **{k: kw[k] for k in ("temperature", "top_k", "top_p", "seed") if k in kw},
        )["tokens"]
        for p, kw in CASES
    ]
    model = RailNetModel.load(str(compiled))
    card = Bf16wCardEmulator(str(src))
    calls = []
    real = card.linear

    def counting(name, x):
        calls.append(np.atleast_2d(x).shape[0])
        return real(name, x)

    card.linear = counting
    model.attach_card(card)
    engine = Engine(model, backend="card", max_batch=5)
    try:
        reqs = [engine.submit(Request(p, **kw)) for p, kw in CASES]
        for r in reqs:
            r.wait(300)
    finally:
        engine.close()
    assert [r.tokens for r in reqs] == want
    assert max(calls) > max(len(p) for p, _ in CASES)  # several sequences' rows in one call


def test_stacked_sequences_get_their_rows_and_caches_alone(compiled):
    """``run_layers_multi``: several sequences' rows -- prompts and single tokens, at
    different positions -- through the layers as one block give each sequence the rows
    and the KV cache ``run_layers`` gives it alone, bit for bit."""
    model = RailNetModel.load(str(compiled), backend="cpp")
    seqs = [[3, 1, 4, 1, 5], [9, 2, 6], [5, 3, 5, 8, 9, 7, 9, 3, 2, 3], [2]]
    alone_rows, alone_caches = [], []
    for ids in seqs:  # the first two tokens as a prompt, then one token a step
        caches: list = [None] * model.n_layers
        rows = [model.run_layers(model.embed(ids[:2]), caches, 0)[0]]
        for p in range(2, len(ids)):
            rows.append(model.run_layers(model.embed(ids[p : p + 1]), caches, p)[0])
        alone_rows.append(np.concatenate(rows))
        alone_caches.append(caches)
    caches_all = [[None] * model.n_layers for _ in seqs]
    rows_all: list = [[] for _ in seqs]
    pos = [0] * len(seqs)
    feeds = [ids[:2] for ids in seqs]
    while any(feeds):
        live = [i for i, f in enumerate(feeds) if f]
        outs = model.run_layers_multi(
            [model.embed(feeds[i]) for i in live],
            [caches_all[i] for i in live],
            [pos[i] for i in live],
        )
        for i, h in zip(live, outs):
            rows_all[i].append(h)
            pos[i] += len(feeds[i])
            feeds[i] = seqs[i][pos[i] : pos[i] + 1]
    for i in range(len(seqs)):
        np.testing.assert_array_equal(np.concatenate(rows_all[i]), alone_rows[i])
        for a, b in zip(alone_caches[i], caches_all[i]):
            np.testing.assert_array_equal(a.k[:, : a.len], b.k[:, : b.len])
            np.testing.assert_array_equal(a.v[:, : a.len], b.v[:, : b.len])


def test_a_prompt_in_chunks_gets_the_bits_of_a_whole_prompt(compiled):
    """The host's softmax adds nothing for the keys a row does not see (hostmath.softmax),
    so a prompt run in chunks -- as the engine runs long ones, a few tokens a step --
    leaves the same KV cache and last row as run whole, bit for bit."""
    model = RailNetModel.load(str(compiled), backend="cpp")
    ids = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
    whole: list = [None] * model.n_layers
    h_whole, _ = model.run_layers(model.embed(ids), whole, 0, backend="rail")
    for chunk in (1, 2, 4, 7):
        parts: list = [None] * model.n_layers
        pos = 0
        while pos < len(ids):
            h, _ = model.run_layers(model.embed(ids[pos : pos + chunk]), parts, pos, backend="rail")
            pos += chunk
        np.testing.assert_array_equal(h[-1], h_whole[-1])
        for a, b in zip(whole, parts):
            np.testing.assert_array_equal(a.k[:, : a.len], b.k[:, : b.len])


def test_the_engine_prefills_long_prompts_in_chunks_with_the_same_tokens(compiled):
    model = RailNetModel.load(str(compiled), backend="cpp")
    want = [_alone(model, p, kw) for p, kw in CASES]
    engine = Engine(RailNetModel.load(str(compiled), backend="cpp"), max_batch=5, prefill_chunk=2)
    try:
        reqs = [engine.submit(Request(p, **kw)) for p, kw in CASES]
        for r in reqs:
            r.wait(300)
    finally:
        engine.close()
    assert [r.tokens for r in reqs] == want
    # the ten-token prompt took five steps before its first token
    assert engine.stats["steps"] >= 5 + len(reqs[2].tokens) - 1


def test_a_step_budget_keeps_tokens_coming_while_a_long_prompt_fills(compiled):
    """``max_step_tokens``: the decoding sequences' tokens first, the prompts' pieces in
    what is left. A request already generating gets a token every step while a long prompt
    is filled a few rows a step, and every request's tokens stay generate()'s."""
    model = RailNetModel.load(str(compiled), backend="cpp")
    long_prompt = [5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3]
    want_a = _alone(model, [3, 1, 4], dict(max_tokens=12))
    want_b = _alone(model, long_prompt, dict(max_tokens=4, temperature=0.7, seed=5))
    engine = Engine(RailNetModel.load(str(compiled), backend="cpp"), max_step_tokens=3)
    steps_a: list = []
    try:
        started = threading.Event()

        def on_a(q, t):
            steps_a.append(engine.stats["steps"])
            if len(q.tokens) == 2:
                started.set()

        a = engine.submit(Request([3, 1, 4], max_tokens=12, on_token=on_a))
        assert started.wait(120)
        b = engine.submit(Request(long_prompt, max_tokens=4, temperature=0.7, seed=5))
        a.wait(120)
        b.wait(120)
    finally:
        engine.close()
    assert a.tokens == want_a and b.tokens == want_b
    assert engine.stats["max_step_rows"] <= 3
    # a's tokens came one a step, through b's prefill (18 rows, two a step)
    assert steps_a == list(range(steps_a[0], steps_a[0] + len(steps_a)))


def test_the_prefix_cache_reuses_a_finished_requests_keys_and_values(compiled):
    """A prompt that starts with a finished request's tokens -- a chat's next turn, which
    sends the history again -- starts from that request's KV cache: only what is new runs,
    and the tokens are generate()'s for the whole prompt, greedy and sampled."""
    model = RailNetModel.load(str(compiled), backend="cpp")
    engine = Engine(RailNetModel.load(str(compiled), backend="cpp"), max_batch=2)
    try:
        first = engine.generate([3, 1, 4, 1, 5, 9, 2], max_tokens=6)
        assert first.cached_tokens == 0
        # the next turn: the history (prompt and reply) and something new
        turn = [3, 1, 4, 1, 5, 9, 2] + first.tokens + [8, 4]
        second = engine.generate(turn, max_tokens=5, temperature=0.9, seed=4)
        assert second.cached_tokens == 7 + len(first.tokens) - 1  # the reply's last never ran
        assert second.tokens == _alone(model, turn, dict(max_tokens=5, temperature=0.9, seed=4))
        # the very same prompt again: all but its last token from the cache
        again = engine.generate(turn, max_tokens=5, temperature=0.9, seed=4)
        assert again.cached_tokens == len(turn) - 1 and again.tokens == second.tokens
        # a prompt sharing only a part
        other = [3, 1, 4, 7, 7]
        third = engine.generate(other, max_tokens=4)
        assert third.cached_tokens == 3 and third.tokens == _alone(model, other, dict(max_tokens=4))
        assert engine.stats["prefix_hit_tokens"] == (
            second.cached_tokens + again.cached_tokens + third.cached_tokens
        )
    finally:
        engine.close()


def test_the_prefix_cache_stays_within_its_budget_and_can_be_off(compiled):
    model = RailNetModel.load(str(compiled), backend="cpp")
    off = Engine(RailNetModel.load(str(compiled), backend="cpp"), prefix_cache_mb=0)
    try:
        off.generate([3, 1, 4, 1, 5], max_tokens=3)
        r = off.generate([3, 1, 4, 1, 5, 6], max_tokens=3)
        assert r.cached_tokens == 0 and off.stats["prefix_hit_tokens"] == 0
    finally:
        off.close()
    # room for one finished request's caches: the older one goes
    small = Engine(RailNetModel.load(str(compiled), backend="cpp"))
    try:
        small.generate([3, 1, 4, 1, 5], max_tokens=3)
        assert small._prefix is not None and len(small._prefix) == 1
        small._prefix.budget = small._prefix.bytes * 3 // 2
        small.generate([9, 2, 6, 5, 3], max_tokens=3)
        assert len(small._prefix) == 1 and small._prefix.bytes <= small._prefix.budget
        b = small.generate([9, 2, 6, 5, 3, 8], max_tokens=3)
        a = small.generate([3, 1, 4, 1, 5, 8], max_tokens=3)
        assert (a.cached_tokens, b.cached_tokens) == (0, 5)
        assert a.tokens == _alone(model, [3, 1, 4, 1, 5, 8], dict(max_tokens=3))
        assert b.tokens == _alone(model, [9, 2, 6, 5, 3, 8], dict(max_tokens=3))
    finally:
        small.close()


def test_the_prefix_cache_on_disk_survives_a_restart(compiled, tmp_path):
    """A long prompt's keys and values go to disk too; a new engine -- a restarted server --
    with the same directory starts the prompt's next turn from them, with the tokens
    generate() gives the whole prompt; a short prompt is not written; the directory is per
    model, backend and host math."""
    from railnet.runtime.serving import _prefix_namespace

    model = RailNetModel.load(str(compiled), backend="cpp")
    prompt = [int(t) for t in np.random.default_rng(3).integers(1, 9, 40)]
    first = Engine(
        RailNetModel.load(str(compiled), backend="cpp"),
        prefix_cache_dir=str(tmp_path),
        prefix_cache_min_tokens=32,
    )
    try:
        r = first.generate(prompt, max_tokens=4)
        first.generate([3, 1, 4], max_tokens=2)  # short: memory only
    finally:
        first.close()
    assert len(list(tmp_path.glob("*/*.npz"))) == 1
    second = Engine(
        RailNetModel.load(str(compiled), backend="cpp"),
        prefix_cache_dir=str(tmp_path),
        prefix_cache_min_tokens=32,
    )
    try:
        turn = prompt + r.tokens + [5, 6]
        again = second.generate(turn, max_tokens=5, temperature=0.9, seed=4)
        assert again.cached_tokens == len(prompt) + len(r.tokens) - 1
        assert again.tokens == _alone(model, turn, dict(max_tokens=5, temperature=0.9, seed=4))
    finally:
        second.close()
    assert _prefix_namespace(model, "rail") != _prefix_namespace(model, "card")
    # an entry gone from the disk under a running engine: the prompt runs whole, as before
    third = Engine(
        RailNetModel.load(str(compiled), backend="cpp"),
        prefix_cache_dir=str(tmp_path),
        prefix_cache_min_tokens=32,
    )
    try:
        for f in tmp_path.glob("*/*.npz"):
            f.unlink()
        lost = third.generate(turn, max_tokens=5, temperature=0.9, seed=4)
        assert lost.cached_tokens == 0 and lost.tokens == again.tokens
    finally:
        third.close()


def test_log_probabilities_of_the_prompt_and_the_generated_tokens(compiled):
    """``logprobs`` / ``prompt_logprobs``: each token's log probability from the exact
    logits and the host's log softmax -- the prompt's computed piece by piece as the
    engine runs it are the whole prompt's, bit for bit, and a request's do not depend on
    what else is served."""
    from railnet import hostmath

    model = RailNetModel.load(str(compiled), backend="cpp")
    prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5]
    h, _ = model.run_layers(model.embed(prompt), [None] * model.n_layers, 0)
    z = model.logits_rows(h)
    want = hostmath.log_softmax(z)
    want_prompt = [None] + [float(want[j, prompt[j + 1]]) for j in range(len(prompt) - 1)]

    engine = Engine(
        RailNetModel.load(str(compiled), backend="cpp"), max_step_tokens=3, prefill_chunk=2
    )
    try:
        other = engine.submit(Request([7, 7, 2], max_tokens=6, temperature=1.1, seed=2))
        r = engine.submit(Request(prompt, max_tokens=4, logprobs=3, prompt_logprobs=True))
        s = engine.submit(Request(prompt, max_tokens=4, temperature=0.8, seed=9, logprobs=0))
        score = engine.submit(Request(prompt, max_tokens=0, prompt_logprobs=True))
        for q in (other, r, s, score):
            q.wait(120)
        alone = Engine(RailNetModel.load(str(compiled), backend="cpp"))
        try:
            r_alone = alone.generate(prompt, max_tokens=4, logprobs=3, prompt_logprobs=True)
        finally:
            alone.close()
    finally:
        engine.close()
    assert r.prompt_token_logprobs == want_prompt  # bit for bit, though run two rows a step
    assert score.prompt_token_logprobs == want_prompt and score.tokens == []
    assert score.finish_reason == "length"
    assert r.prompt_top_logprobs[0] is None and all(len(t) == 3 for t in r.prompt_top_logprobs[1:])
    # greedy: the token is the most likely one, its log probability the top one's
    assert r.tokens == _alone(model, prompt, dict(max_tokens=4))
    assert len(r.token_logprobs) == len(r.tokens)
    for tok, lp, top in zip(r.tokens, r.token_logprobs, r.top_logprobs):
        assert top[0] == (tok, lp) and lp <= 0.0
        assert [t[1] for t in top] == sorted((t[1] for t in top), reverse=True)
    assert r.token_logprobs[0] == float(want[-1].max())
    # sampled: the drawn token's own log probability, and no top list asked for
    assert s.tokens == _alone(model, prompt, dict(max_tokens=4, temperature=0.8, seed=9))
    assert len(s.token_logprobs) == len(s.tokens) and all(t == [] for t in s.top_logprobs)
    # served alone: the same values
    assert (r_alone.token_logprobs, r_alone.top_logprobs) == (r.token_logprobs, r.top_logprobs)
    assert r_alone.prompt_token_logprobs == r.prompt_token_logprobs


def test_log_probabilities_through_the_http_api(http):
    """The request lm-evaluation-harness's ``local-completions`` sends to score a
    continuation (token ids, ``echo``, ``logprobs: 1``, ``max_tokens: 1``), the same with
    ``max_tokens: 0``, and chat's ``logprobs`` / ``top_logprobs``."""
    import urllib.error

    from railnet import hostmath

    base, compiled = http
    model = RailNetModel.load(str(compiled), backend="cpp")
    prompt = [0, 3, 1, 4, 1, 5]
    h, _ = model.run_layers(model.embed(prompt), [None] * model.n_layers, 0)
    lp = hostmath.log_softmax(model.logits_rows(h))
    want = [None] + [float(lp[j, prompt[j + 1]]) for j in range(len(prompt) - 1)]
    out = _post(
        base + "/v1/completions",
        {"prompt": prompt, "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0},
    )
    got = out["choices"][0]["logprobs"]
    assert got["token_logprobs"][: len(prompt)] == want
    assert len(got["tokens"]) == len(got["token_logprobs"]) == len(prompt) + 1
    assert got["top_logprobs"][0] is None
    # lm-eval's is_greedy: a token is greedy when its log probability is its position's top
    greedy = [
        tok == max(top.values())
        for tok, top in zip(got["token_logprobs"][1:], got["top_logprobs"][1:])
    ]
    assert greedy == [int(np.argmax(lp[j])) == prompt[j + 1] for j in range(len(prompt) - 1)] + [
        True
    ]
    assert got["text_offset"][0] == 0
    scored = _post(
        base + "/v1/completions", {"prompt": prompt, "echo": True, "logprobs": 0, "max_tokens": 0}
    )
    assert scored["choices"][0]["logprobs"]["token_logprobs"] == want
    assert scored["usage"]["completion_tokens"] == 0
    # chat: the generated tokens with their top alternatives
    c = _post(
        base + "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 2,
        },
    )
    content = c["choices"][0]["logprobs"]["content"]
    assert len(content) == c["usage"]["completion_tokens"]
    for e in content:
        assert len(e["top_logprobs"]) == 2 and e["top_logprobs"][0]["logprob"] == e["logprob"]
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(base + "/v1/completions", {"prompt": "x", "logprobs": 1, "stream": True})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(base + "/v1/completions", {"prompt": "x", "logprobs": 21})
    assert err.value.code == 400
