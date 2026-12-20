# Serving RailNet: several users at once, each with the tokens it gets alone

`railnet serve` puts an OpenAI-style HTTP API in front of a compiled model and runs the
requests it receives together (continuous batching). On the exact CPU path the kernel takes
several sequences' rows for about the price of one; on a batched card (`ResidentWeightTop(
batch=B)`) one read of a weight word serves B of them -- the card's way past its
weight-bandwidth limit (docs/project/ROADMAP.md, "Kızılelma", K1-K3).

```
railnet serve compiled --port 8000 --max-batch 8 --max-step-tokens 32   # the exact CPU path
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
  kernel, the card and the host's math compute every row on its own, and attention is per
  sequence, so a request's logits do not depend on what else is being served:
  greedy tokens and sampled ones (with their seed) are `generate()`'s for that request
  alone. Many batching servers do not have this property (their matrix products change
  their last bits with the batch); here it is by construction, and tested
  (`tests/unit/test_serving.py`: requests arriving at different steps, greedy and sampled,
  on the CPU path and on the exact card's emulator, and eight concurrent HTTP requests;
  the stacked rows and KV caches bit for bit; Llama and Qwen too).
* **The same tokens on every machine.** The host's math is machine-independent (CLM-69)
  and the sampler is defined step by step on the exact logits with numpy's PCG64 (CLM-70).
  A sampled request without a `seed` is given one, returned in `railnet.seed`: sending it
  back reproduces the text, on this machine or another.

## The API

| Endpoint | |
|---|---|
| `POST /v1/completions` | `prompt` (text or token ids), `max_tokens` (16), `temperature` (1.0; 0 = greedy), `top_p` (1.0), `top_k` (0 = all; an extension), `seed`, `stop` (string or list), `stream`, `logprobs` (0-20: each token's log probability and that many top tokens), `echo` (the prompt too; with `logprobs`, the prompt's tokens scored, and `max_tokens` may be 0) |
| `POST /v1/chat/completions` | `messages`, rendered with the model's chat template (sandboxed jinja2; without one, Gemma's turn markers); the same sampling fields; `logprobs` (true) and `top_logprobs` (0-20) |
| `GET /v1/models`, `GET /health` | the model's name; the engine's load and counters |

Responses carry `usage` and a `railnet` object: the `seed` used, the generated token ids,
time to first token and total time. `"stream": true` answers with server-sent events
(`data: {...}` chunks, then `data: [DONE]`); text is released only where no stop string
and no half character can still be. A stop string ends the request -- no tokens are
generated past it. `n` > 1, and `logprobs` or `echo` with `stream`, are not
supported.

**Log probabilities** come from the exact logits (the full LM head, not its int8 copy) and
the host's log softmax (`hostmath.log_softmax`: `(z - max) - log(sum exp(z - max))`, the sum
in the eight-lane order): the same values on every machine, and a prompt's -- scored piece
by piece as the engine runs it -- the whole prompt's, bit for bit. The top tokens are by
logit descending, id ascending on a tie. This is the request lm-evaluation-harness's
`local-completions` model sends to score a continuation (token ids, `echo`, `logprobs: 1`),
so its likelihood tasks can run against the exact model (`--model local-completions
--model_args base_url=http://localhost:8000/v1/completions,tokenized_requests=True,...`;
not run here: the harness's datasets come from huggingface.co, which this environment
cannot reach). A scored prompt does not use the prefix cache (every row's logits are
needed). Tested: `tests/unit/test_serving.py`.

## How it works

`railnet/runtime/serving.py` (`Engine`): requests wait in arrival order; at each step up
to `--max-batch` of them run together. Their rows are stacked into one block
(`RailNetModel.run_layers_multi`): every linear goes to the kernel or the card as one call,
the norms, activations and residual adds run once over all the rows, and only attention
is per sequence -- each sequence's rows over its own KV cache, at its own positions
(`railnet.transformer.Segments`; the same code for Gemma3, Llama and Qwen). One thread
does it all: no barrier, no lock traffic. The greedy sequences' LM head runs in one call
(the int8 copy of the table read once for all of them, CLM-67); sampled ones take their
exact top-k from it (CLM-70). A request whose prompt holds an out-of-range token id
finishes with an error and the others go on; an error inside the stacked forward ends
every request of that step. `railnet/serve.py` is the HTTP layer (the standard library's
threading HTTP server).

A step runs at most `--max-step-tokens` (32) rows: every decoding sequence's next token
first, then the prompts' next pieces in arrival order with what is left (at least one
row; at most `prefill_chunk`, 256, per prompt). A step's cost grows with its rows past
a few, so the budget bounds how long the users already generating wait for their next
token while a long prompt comes in; the prompt still takes about as long, its rows
spread over several steps. Its rows get the bits of a whole-prompt run, because the
host's softmax adds nothing for the keys a row does not see (`hostmath.softmax`, tested:
`tests/unit/test_serving.py`, chunks of 1, 2, 4 and 7 tokens, and a request that gets a
token every step while an 18-token prompt fills two rows a step). `max_batch` bounds
the sequences per step, not the queue.

## The prefix cache: a chat's next turn runs only what is new

OpenAI's API is stateless: every turn of a chat sends the whole conversation again. The
engine keeps finished requests' KV caches (`--prefix-cache-mb`, 1024 by default; 0 turns
it off; least recently used out first) by the tokens they hold -- the prompt and every
generated token but the last -- and starts a new request from the longest cached prefix
of its prompt, all of it but the last token, whose row gives the first logits. The tokens
are the ones the whole prompt would give: a token's keys and values depend only on the
tokens up to it, and a prompt run in pieces gets a whole run's bits (the host's softmax,
above). Responses say how many prompt tokens came from the cache
(`usage.prompt_tokens_details.cached_tokens`, as OpenAI's do). Tested
(`tests/unit/test_serving.py`): a next turn greedy and sampled, the same prompt again, a
prompt sharing only a part, eviction within the budget, the cache off, the HTTP field.

Measured (`research/serving_prefix_cache.py`, `results/serving_prefix_cache.json`, host 2):
a five-turn chat on Gemma3 1B through the model's chat template, 48 new tokens a turn.

| turn | prompt tokens | from the cache | first token, cache off | cache on |
|---:|---:|---:|---:|---:|
| 1 | 27 | 0 | 1.94 s | 1.66 s |
| 2 | 95 | 74 | 6.48 s | 1.46 s |
| 3 | 161 | 142 | 9.87 s | 1.51 s |
| 4 | 227 | 208 | 13.76 s | 1.34 s |
| 5 | 298 | 274 | 18.88 s | 1.51 s |

The five turns took 140.6 s without the cache and 93.2 s with it; every reply was the same
both ways, and the last turn's the same as `generate()` on its whole prompt. (The second
turn's 74 cached tokens are the first prompt and 47 of its 48 generated tokens: the
template's re-encoding of the reply gave back the generated ids.)

**On disk, across restarts** (`--prefix-cache-dir DIR`, `--prefix-cache-disk-mb`, 8192 by
default): prompts of 256 tokens or more are also written to `DIR` -- each layer's held keys
and values (a sliding-window layer's about a window, `docs/LONG_CONTEXT.md`), by a thread of
their own, the least recently used deleted past the budget -- and a prefix found only there
is loaded back. A long document asked about again costs its prefill once, even after the
server restarts or memory let it go. `DIR` holds one subdirectory per model (its artifact's
manifest and configuration, its source checkpoint's digest), backend (the card rounds each
linear to float32 once, the CPU path does not), host-math version and KV window: keys and
values computed any other way are never loaded. Tested: a new engine on the same directory
starts the next turn from the disk entry with the tokens `generate()` gives the whole prompt
(`tests/unit/test_serving.py`). Measured on Gemma3 1B (`research/serving_prefix_disk.py`,
`results/serving_prefix_disk.json`; 1,500 tokens of `docs/RAILS.md` and a question, then -- a new
engine on the same directory -- the same chat with a second question): the first question's
1,524 prompt tokens took 106.8 s to the first token; after the restart the second question's
1,578 found 1,555 on disk (the document, the first question and its reply) and its first token
came in **1.98 s**, with the tokens `generate()` gives the whole prompt. The disk entries: 144 MB.
(A 4-vCPU Xeon with 2 MB of L2 per core, one core busy with another job at low priority.)

## How fast (measured, CPU)

Gemma3 1B on the exact CPU path, 32 new tokens per request, greedy and sampled requests
alternating, all submitted at once (`research/serving_throughput.py`). Two 4-vCPU cloud
containers, which differ most in their per-core L2 -- the exact kernel reads its token
tables at random, and they fit a 2 MB L2 but not a 1 MB one:

| users | host 1 (Xeon 2.8 GHz, 1 MB L2): tok/s | host 2 (Xeon 2.1 GHz, 2 MB L2): tok/s | host 2: per user | host 2: median first token |
|---:|---:|---:|---:|---:|
| 1 | 2.24 | 2.75 | 2.75 | 0.50 s |
| 2 | 3.14 | 4.66 | 2.37 | 0.98 s |
| 4 | 5.91 | 8.74 | 2.19 | 1.74 s |
| 8 | 6.62 | **11.56** | 1.54 | 2.77 s |

(`results/serving_throughput_host1.json`, without the step budget, which does not change
the aggregate: on host 2, 11.87 tok/s without it, `results/serving_throughput_unbounded_host2.json`;
`results/serving_throughput.json`.) Every request's tokens were the ones `generate()`
gives it alone. Before the stacked forward (a thread per sequence) eight users got 4.1
tok/s on host 1. A decode step of eight sequences (`research/serving_step_profile.py`):
997 ms on host 1 -- linears 777, attention 101, LM head 86, the rest of the layers' host
work 39 -- and **566 ms on host 2** (linears 442, attention 51, LM head 54, rest 19), 14.1
tok/s in steady state. The linears are the limit: the exact kernel's cost per row falls
with the rows of a call while its token tables stay in the core's L2 (eight rows: 55 ms
a row on host 2 against 305 ms for one row alone). On a batched card the linears' cost
is one weight read per B tokens (docs/HARDWARE.md).

**While a long prompt comes in** (`research/serving_latency.py`, `results/serving_latency.json`, host 2):
four greedy requests generating, then a request with a 256-token prompt arrives.

| `--max-step-tokens` | longest gap between two tokens of the four | median gap | the long request's first token |
|---:|---:|---:|---:|
| unbounded (the whole prompt in one step) | 15.52 s | 0.41 s | 16.0 s |
| **32** (default) | **1.88 s** | 0.45 s | 17.1 s |
| 16 | 1.07 s | 0.91 s | 20.7 s |

Every request's tokens were the same at every budget and as alone.
