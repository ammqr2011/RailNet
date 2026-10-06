# Serving RailNet: several users at once, each with the tokens it gets alone

`railnet serve` puts an OpenAI-style HTTP API in front of a compiled model and runs the
requests it receives together (continuous batching). On the exact CPU path the kernel takes
several sequences' rows for about the price of one; on a batched card (`ResidentWeightTop(
batch=B)`) one read of a weight word serves B of them -- the card's way past its
weight-bandwidth limit (ROADMAP.md, "Kızılelma", K1-K3).

```
railnet serve compiled --port 8000 --max-batch 8           # the exact CPU path
railnet serve compiled --litepcie /dev/litepcie0 /dev/litepcie1 csr.csv   # the exact card

curl -s localhost:8000/v1/completions -d '{"prompt": "The capital of Turkey is",
    "max_tokens": 16, "temperature": 0}'
curl -s localhost:8000/v1/chat/completions -d '{"messages": [{"role": "user",
    "content": "Write a haiku about the sea."}], "max_tokens": 48, "temperature": 0.8,
    "top_k": 40, "seed": 1234}'
```

Any OpenAI client works (`base_url="http://localhost:8000/v1"`).

## What it guarantees

* **Each request's tokens are the ones it gets alone.** A step runs one forward pass for
  every active sequence -- a request that just arrived its prompt, the others their last
  token -- and every linear they reach together runs once with all their rows. The exact
  kernel and the card compute every row on its own, and attention, norms and the LM head
  are per sequence, so a request's logits do not depend on what else is being served:
  greedy tokens and sampled ones (with their seed) are `generate()`'s for that request
  alone. Many batching servers do not have this property (their matrix products change
  their last bits with the batch); here it is by construction, and tested
  (`tests/unit/test_serving.py`: requests arriving at different steps, greedy and sampled,
  on the CPU path and on the exact card's emulator, and eight concurrent HTTP requests).
* **The same tokens on every machine.** The host's math is machine-independent (CLM-69)
  and the sampler is defined step by step on the exact logits with numpy's PCG64 (CLM-70).
  A sampled request without a `seed` is given one, returned in `railnet.seed`: sending it
  back reproduces the text, on this machine or another.

## The API

| Endpoint | |
|---|---|
| `POST /v1/completions` | `prompt` (text or token ids), `max_tokens` (16), `temperature` (1.0; 0 = greedy), `top_p` (1.0), `top_k` (0 = all; an extension), `seed`, `stop` (string or list), `stream` |
| `POST /v1/chat/completions` | `messages`, rendered with the model's chat template (sandboxed jinja2; without one, Gemma's turn markers); the same sampling fields |
| `GET /v1/models`, `GET /health` | the model's name; the engine's load and counters |

Responses carry `usage` and a `railnet` object: the `seed` used, the generated token ids,
time to first token and total time. `"stream": true` answers with server-sent events
(`data: {...}` chunks, then `data: [DONE]`); text is released only where no stop string
and no half character can still be. A stop string ends the request -- no tokens are
generated past it. `n` > 1 is not supported.

## How it works

`railnet/runtime/serving.py` (`Engine`): requests wait in arrival order; at each step up
to `--max-batch` of them run together. Each sequence's forward runs in its own thread;
their linear calls meet at a barrier (`batched_generation._Gather`) and go to the kernel or
the card as one call. The greedy sequences' LM head runs in one call (the int8 copy of the
table read once for all of them, CLM-67); sampled ones take their exact top-k from it
(CLM-70). A request that fails (say an out-of-range token id) finishes with an error;
the others go on. `railnet/serve.py` is the HTTP layer (the standard library's threading
HTTP server).

A prompt runs at most `prefill_chunk` (256) of its tokens a step, so a long one does not
hold up the others' steps; its rows still get the bits of a whole-prompt run, because the
host's softmax adds nothing for the keys a row does not see (`hostmath.softmax`, tested:
`tests/unit/test_serving.py`, chunks of 1, 2, 4 and 7 tokens). `max_batch` bounds the
sequences per step, not the queue.
