"""Several sequences decoded together share the card's linear calls, token for token as alone.

railnet/runtime/batched_generation.py runs each sequence's forward pass in its own thread
and gathers their calls to ``card.linear`` into one call per linear per step. On the exact
card's software model (Bf16wCardEmulator, what the card returns bit for bit) every
sequence must get exactly the tokens ``generate`` gives it alone -- with prompts of
different lengths and a sequence that stops at EOS before the others.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.compiler.model import compile_model
from railnet.runtime.batched_generation import generate_batch
from railnet.runtime.bf16w_card_emulator import Bf16wCardEmulator
from railnet.runtime.transformer import RailNetModel
from tests.exactness.test_end_to_end_runtime import _build_model


class _Counting:
    """A card that counts its calls and the rows they carry."""

    def __init__(self, card):
        self.card, self.calls, self.rows = card, 0, []

    def linear(self, name, x):
        self.calls += 1
        self.rows.append(np.atleast_2d(x).shape[0])
        return self.card.linear(name, x)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    root = tmp_path_factory.mktemp("batched_generation")
    src, _ = _build_model(np.random.default_rng(0), root)
    out = root / "compiled"
    assert (
        compile_model(
            str(src), out_dir=str(out), rails=32, max_terms=4, max_iters=8, verbose=False
        )["verdict"]
        == "PASS"
    )
    return src, out


def _model(src, out):
    model = RailNetModel.load(str(out))
    model.attach_card(Bf16wCardEmulator(str(src)))
    return model


def test_sequences_generated_together_get_the_tokens_they_get_alone(compiled):
    src, out = compiled
    prompts = [[3, 1, 4, 1, 5], [9, 2], [6, 5, 3, 5, 8, 9, 7]]
    alone = [
        _model(src, out).generate(p, max_new_tokens=4, backend="card")["tokens"] for p in prompts
    ]
    model = _model(src, out)
    counting = _Counting(model._card)
    model.attach_card(counting)
    res = generate_batch(model, prompts, max_new_tokens=4)
    assert [r["tokens"] for r in res["results"]] == alone
    assert model._card is counting  # the card is back after the batch
    # one call per linear per step, carrying every sequence's rows: 2 layers x 7 linears
    steps = max(len(t) for t in alone)
    assert counting.calls == res["card_calls"] == 14 * steps
    # the prefill step carries the prompts' 14 tokens, a decode step one per sequence still
    # generating
    assert counting.rows[0] == sum(len(p) for p in prompts)
    assert res["rows"] == sum(counting.rows)
    # one LM head pass per step for every sequence (its table read once per step)
    assert res["lm_head_calls"] == steps


def test_a_sequence_that_stops_early_does_not_hold_the_others(compiled):
    src, out = compiled
    prompts = [[3, 1, 4], [2, 7], [5]]
    alone = [
        _model(src, out).generate(p, max_new_tokens=5, backend="card")["tokens"] for p in prompts
    ]
    # an EOS that ends one sequence early and no other: the first of its tokens the others
    # never produce
    others = {t for toks in alone[1:] for t in toks}
    eos = next((t for t in alone[0][1:] if t not in others), None)
    if eos is None:
        pytest.skip("no token ends the first sequence alone")
    expected = []
    for p in prompts:
        m = _model(src, out)
        m.config = dict(m.config, eos_token_id=[eos])
        expected.append(m.generate(p, max_new_tokens=5, backend="card")["tokens"])
    assert len(expected[0]) < 5 and all(len(t) == 5 for t in expected[1:])
    model = _model(src, out)
    model.config = dict(model.config, eos_token_id=[eos])
    res = generate_batch(model, prompts, max_new_tokens=5)
    assert [r["tokens"] for r in res["results"]] == expected


def test_an_eos_token_id_given_as_one_id_ends_generation_as_a_list_does(compiled):
    """Qwen2.5's config.json names one id (``"eos_token_id": 151645``), Gemma3's a list."""
    from railnet.runtime.generation import eos_token_ids

    assert eos_token_ids({"eos_token_id": 7}) == {7}
    assert eos_token_ids({"eos_token_id": [7, 9]}) == {7, 9}
    assert eos_token_ids({"eos_token_id": None}) == eos_token_ids({}) == frozenset()
    src, out = compiled
    full = _model(src, out).generate([3, 1, 4], max_new_tokens=5, backend="card")["tokens"]
    eos = full[2]
    ends = []
    for value in (eos, [eos]):
        m = _model(src, out)
        m.config = dict(m.config, eos_token_id=value)
        ends.append(m.generate([3, 1, 4], max_new_tokens=5, backend="card")["tokens"])
    assert ends[0] == ends[1] == full[: full.index(eos) + 1]


def test_an_error_on_the_card_reaches_every_sequence(compiled):
    src, out = compiled
    model = _model(src, out)

    class Broken:
        def linear(self, name, x):
            raise RuntimeError("card fell over")

    model.attach_card(Broken())
    with pytest.raises(RuntimeError, match="card fell over"):
        generate_batch(model, [[1, 2], [3]], max_new_tokens=2)


def test_sequences_generated_together_on_the_exact_cpu_path(compiled):
    """backend="rail": the exact CPU kernel takes every sequence's row in one call; each
    sequence gets the tokens generate() gives it alone on the CPU exact path."""
    src, out = compiled
    prompts = [[3, 1, 4, 1, 5], [9, 2], [6, 5, 3, 5, 8, 9, 7]]
    alone = [RailNetModel.load(str(out)).generate(p, max_new_tokens=4)["tokens"] for p in prompts]
    model = RailNetModel.load(str(out))
    res = generate_batch(model, prompts, max_new_tokens=4, backend="rail")
    assert [r["tokens"] for r in res["results"]] == alone
    assert getattr(model, "_card", None) is None  # nothing left attached
