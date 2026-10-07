# Long context: a bounded KV cache, with every bit of the whole one

Gemma3 1B reads up to 32,768 tokens, and 22 of its 26 layers attend only to the last 512
(a sliding window; every sixth layer is global). Keeping every key of every layer costs
106 KB a token in the host's float64 -- 3.3 GB for one 32k-token conversation -- and every
decode step scores all of them. RailNet's KV cache keeps about a window of keys in the
local layers, and the attention still gives exactly the whole cache's bits.

## Why dropping keys does not change a bit

The host's attention is defined step by step (`railnet/hostmath.py`): a query's scores
against the keys, masked (`-inf` for a future key or one out of the window), a softmax whose
sum runs in eight lanes (key `j` in lane `j mod 8`, each lane in increasing `j`, then the
lanes combined in a fixed tree), and the weighted sum of the values in increasing key
order from `+0.0`. A key out of the window is masked in every row that would hold it: its
`exp` is `+0.0`, which leaves its lane's running sum as it was, and its weight times its
value is `±0.0`, which leaves the weighted sum's running total as it was. So the keys a
row cannot see can be left out -- provided the keys it can see stay in their lanes, which
they do when what is dropped is a multiple of eight positions. `KVCache.trim`
(`railnet/transformer.py`) drops the keys before `first_query - window + 1`, rounded down to
a multiple of 8, a block at a time (when a quarter window or more can go); the cache keeps
`start` (the absolute position of its first key) and the mask works in absolute positions.

Tested on a tiny Gemma3 with a window of 12 run far past it (`tests/unit/test_long_context.py`):
the rows bit-identical to the whole cache's whole, in pieces and token by token, the held
keys the whole cache's at the same positions; `generate()` greedy and sampled; speculative
decoding (which truncates the cache); a multi-turn chat through the engine's prefix cache
(which reuses a finished request's cache only where its window still holds what the next
queries see); long and short requests served together. `RAILNET_KV_WINDOW=0` keeps every
key (the reference those tests compare against).

## Measured: Gemma3 1B, one decode step at a context of N tokens

`research/long_context.py scaling` -> `results/long_context_scaling.json` (4-vCPU Xeon at
2.1 GHz, 2 MB L2 per core; the 26 layers' caches filled with N positions of random keys and
values -- prefilling 32k real tokens would take the CPU path hours, and the attention's cost
does not depend on the values):

| context | KV cache, windowed | KV cache, whole | step, windowed | step, whole | attention, windowed | attention, whole | same hidden state |
|---:|---:|---:|---:|---:|---:|---:|:-:|
| 1,024 | 67 MB | 111 MB | 389 ms | 367 ms | 19 ms | 31 ms | yes |
| 4,096 | 115 MB | 423 MB | 423 ms | 440 ms | 30 ms | 98 ms | yes |
| 8,192 | 179 MB | 839 MB | 376 ms | 527 ms | 45 ms | 174 ms | yes |
| 16,384 | 307 MB | 1,671 MB | 421 ms | 870 ms | 67 ms | 406 ms | yes |
| 32,768 | **563 MB** | 3,335 MB | **495 ms** | 1,146 ms | **123 ms** | 721 ms | **yes** |

At 32k the cache is 5.9x smaller and a token 2.3x faster; with the window a 32k-token context
costs a decode step a quarter more than a 1k one. What still grows is the 4 global layers'
16 KB a token.

## Long prompts

A prompt longer than 512 tokens is prefilled a piece at a time (`generate()`,
`PREFILL_CHUNK`; the engine: `prefill_chunk` and `max_step_tokens`): the attention's
scores for a piece are (heads, 512, keys) -- a whole 32k-token prompt's would be 32 GB --
with the bits of the whole prompt at once (the masked keys at the end of a row add
nothing either).

## Measured: real long prompts

`research/long_context.py prompts` -> `results/long_context_prompts.json` (the same host):
eight prompts cut from this repository's documents, 611 to 3,011 tokens, then an instruction
to summarize; 24 new tokens each, greedy and sampled (with a seed) alternating. Each was
generated twice -- with the windowed cache and with every key kept -- and then all eight were
served together through the engine:

| document | prompt | decoding | windowed | whole cache | same tokens |
|---|---:|:-:|---:|---:|:-:|
| `README.md` | 611 | greedy | 50.9 s | 46.8 s | yes |
| `docs/SERVING.md` | 1,211 | sampled | 89.8 s | 91.7 s | yes |
| `docs/HARDWARE.md` | 811 | greedy | 60.5 s | 61.8 s | yes |
| `docs/RAILS.md` | 2,011 | sampled | 144.7 s | 148.8 s | yes |
| `ARCHITECTURE.md` | 1,052 | greedy | 74.0 s | 77.8 s | yes |
| `CHANGELOG.md` | 3,011 | sampled | 213.4 s | 248.7 s | yes |
| `ROADMAP.md` | 1,011 | greedy | 76.4 s | 76.4 s | yes |
| `docs/CARD_INTERFACE.md` | 2,511 | sampled | 179.1 s | 201.8 s | yes |

Every prompt's 24 tokens were the same with both caches, and the same again when the eight
were served together (773.8 s for all eight, against 888.8 s one after another). At these
lengths the time is mostly the prefill's linears, which the window does not touch; what it
saves grows with the context (14 % at 3k tokens; the scaling table above for 32k).

## Serving long contexts

`railnet serve --kv-cache-mb N` bounds the memory the running requests' caches may reach: a
request is admitted when its cache at prompt + `max_tokens` (`Engine.kv_bytes`: a local
layer's about a window) fits beside the others' reservations, and otherwise waits its turn;
one longer than the model's context or than the budget alone is refused with a 400.
