# Exact checksums: every linear layer checked by an equality

## The idea

Before its one rounding, the exact tile holds each output as an integer,
S<sub>j</sub> = Σ<sub>i</sub> W<sub>ij</sub> x<sub>i</sub>. Here W<sub>ij</sub> is the weight as an
integer at the layer's rail scale (a signed sum of at most three rails) and x<sub>i</sub> is the
32-bit block-fixed activation. Because S is exact, a random linear combination of the outputs
must equal the same combination of the inputs, exactly:

  Σ<sub>j</sub> u<sub>j</sub> S<sub>j</sub> ≡ Σ<sub>i</sub> w<sub>i</sub> x<sub>i</sub> (mod p),
  with w<sub>i</sub> = Σ<sub>j</sub> u<sub>j</sub> W<sub>ij</sub> precomputed.

This is Freivalds' check [1] in the form of algorithm-based fault tolerance [2], with one
difference: the comparison is an equality, not a tolerance. A floating-point accelerator's outputs
carry rounding, so its checksums need thresholds. Errors below the threshold pass, and rounding
noise above it raises false alarms. Here every nonzero error is an inequality.

Two checks run, with p = 2<sup>31</sup> − 1 and p = 2<sup>31</sup> − 19 (both prime, tested) and
independent random u<sub>j</sub> ∈ [1, p). They cost n + m multiply-adds modulo p per token,
against Stage A's ~1.9 mn additions.

| Piece | File |
|---|---|
| Software checker: `LayerChecksum` (`verify_S`, `verify_G`, per token or batch), `exact_S`, `rounding_mismatches` | `railnet/verification/checksums.py` |
| Tests: clean pass, every bit of G and S, multi-output errors, the blind spot, wrong route, wrong activation, a real Qwen tensor, every wrong float32 result | `tests/unit/test_checksums.py` (11 tests) |
| RTL: `ExactChecksum` (one value a cycle), `ExactChecksumSerial` (digit-serial, optional float32 rounding check) | `hardware/rtl/exact_checksum.py` |
| RTL tests: modular arithmetic at 113 and 32 bits, five digit widths, cycles per value, clear mid-stream, a layer checked like the software, correct and wrong roundings, the checker on the real tile's outputs | `tests/hardware/test_exact_checksum.py` (14 tests) |
| Fault injection on real tensors | `research/checksum_faults.py` → `results/checksum_faults_qwen2_5_0_5b_layer0.json` |
| Area in sky130 cells | `research/checksum_area.py` → `results/checksum_area.json` |

## Guarantees (proved, and tested)

- **One wrong output is always detected** when its error e satisfies 0 < |e| < p<sub>1</sub>p<sub>2</sub>
  (about 2<sup>62</sup>). Such an e is nonzero modulo at least one of the primes, and u<sub>j</sub>
  is nonzero, so u<sub>j</sub>e is nonzero modulo that prime.
- **One flipped bit is always detected, whatever its size,** anywhere in S or in one Stage A
  accumulator. Its error is ±2<sup>b</sup>·sig·2<sup>k</sup>, with sig the rail's significand
  (< 2<sup>8</sup>), and no such number has a factor of either prime. The tests flip every bit
  0–51 of G at 40 positions and every bit 0–112 of S.
- **Errors in several outputs** escape one check only if Σ<sub>j</sub> u<sub>j</sub>e<sub>j</sub> ≡ 0 (mod p).
  Over the random u this has probability at most 1/p [1], so about 2<sup>−62</sup> with both primes.
  The tests inject 500 random multi-output errors and catch all of them.
- **The blind spot:** a single-output error that is an exact multiple of p<sub>1</sub>p<sub>2</sub>. A test
  shows that such an error passes, and that a multiple of p<sub>1</sub> alone fails.
- **No false alarms:** a correct layer always passes, since the arithmetic is exact on both sides.

## The rounding

The modular check vouches for S, but the tile hands on y, the float32 rounding of S. Each S has
exactly one correct y (round to nearest even), so the serial unit (`round_check=True`) latches the
tile's y together with S. It rounds its own copy of S and raises a sticky `round_err` if the two
differ. Together the two checks cover every result the tile produces.

The tile's converter is pipelined in four steps, and in an overclocked tile it runs at the higher
clock. The checker's copy is not pipelined, but its input (the held S) and y stay put from the
latch to the comparison, 14 cycles later at 4 bits a cycle. That makes it a multicycle path with
more than enough slack at any clock the tile can run, so the two copies do not fail together.
This is a property of the design; no timing analysis has been run on the checker.

The tests check the rounding check at its edges and against wrong answers:

- Correct roundings must pass: ties with the kept bit even and odd, carries into the next binade,
  sticky bits, exact small values, zero, and ±(2<sup>112</sup> − 1) and −2<sup>112</sup>.
- Wrong ones must be flagged: one flipped bit of y, or truncation in place of round to nearest
  even. The flag is raised at the bad value and held until `clear`.

Two mutations of the unit were tried: comparing the live y instead of the latched one, and
rounding a shifted S. Each made the rounding tests fail.

## Faults injected into real tensors (SIMULATED)

Qwen2.5-0.5B, layer 0, all seven linear layers. The inputs are random 32-bit activations, and
exact Stage A runs on the native kernel. There are 2,000 trials per fault kind and tensor. A trial
whose fault leaves S unchanged is not counted, which is why `late_carry` and `burst` have fewer
than 14,000 trials. Every 50th trial is also confirmed through the full `verify_S`.

| Fault | What it models | Injected | Detected |
|---|---|---:|---:|
| `g_bit` | one bit of one Stage A accumulator flipped (bits 0–43) | 14,000 | 14,000 |
| `s_bit` | one bit of one exact sum flipped (bits 0–111) | 14,000 | 14,000 |
| `late_carry` | an accumulator keeps its old value above bit k: a setup violation on the last add | 10,497 | 10,497 |
| `burst` | 2–64 accumulators of one row block hit at once: a supply droop | 13,981 | 13,981 |
| `route` | one weight read with another route id | 13,994 | 13,994 |
| `act` | one activation received by one tile with a bit flipped | 14,000 | 14,000 |
| **total** | | **80,472** | **80,472** |

The clean check passed on every tensor.

## Cost

**Operations** (counted, per token): the checker's modular multiplies relative to Stage A's additions.

| Tensor | Shape | Stage A adds | Checker mod-mults | Ratio |
|---|---|---:|---:|---:|
| q_proj, o_proj | 896 × 896 | 1.51 M | 3,584 | 0.36 % |
| k_proj, v_proj | 128 × 896 | 0.21 M | 2,048 | 1.1 % |
| gate_proj, up_proj | 4,864 × 896 | 8.24 M | 11,520 | 0.26 % |
| down_proj | 896 × 4,864 | 8.20 M | 11,520 | 0.16 % |

**Storage.** For Qwen2.5-0.5B, w and u take 22,912 words per layer per prime. With both primes
that is about 0.8 % of the coded weights (31-bit words against 11.4 bits a weight). Generating u
from a seeded generator on the tile instead of storing it saves about half. Linear layers that
share an input (q, k, v; gate, up) can also share one w.

**Area** (SYNTHESIZED in sky130_fd_sc_hd cells, typical corner, no placement). Each figure is
compared with the placed-and-routed exact tile's instance area of 1.30 mm², which includes its
SRAM macros. A placed block typically takes 1.5–2× its cell area.

| Unit | Primes | Cycles a value | Cell area | vs tile |
|---|---|---:|---:|---:|
| output side, one value a cycle (`ExactChecksum`, abc -fast) | 2 | 1 | 0.141 mm² | 10.8 % |
| output side, one value a cycle (abc -fast) | 1 | 1 | 0.065 mm² | 5.0 % |
| output side, serial, 1 bit a cycle (`ExactChecksumSerial`) | 2 | 38 | 0.028 mm² | 2.1 % |
| output side, serial, 4 bits a cycle | 2 | 15 | 0.034 mm² | 2.6 % |
| output side, serial, 4 bits a cycle | 1 | 15 | 0.018 mm² | 1.4 % |
| output side, serial, 4 bits a cycle, **with the rounding check** | 2 | 15 | 0.046 mm² | 3.5 % |
| output side, serial, 4 bits a cycle, **with the rounding check** | 1 | 15 | 0.029 mm² | 2.2 % |
| input side, 32-bit activations, one a cycle (abc -fast) | 2 | 1 | 0.110 mm² | once per card and token |

The one-value-a-cycle units are mapped with `abc -fast`, because the full ABC script's SAT sweeps
stall on their 31 × 31 multipliers. The serial units are mapped with the full script. Mapped
with `-fast` too, the serial two-prime unit at 4 bits a cycle is 0.052 mm² (0.065 mm² with the
rounding check), 2.7× (2.2×) smaller than the parallel unit. The rounding check costs about
0.9 % of the tile.

A tile yields one exact sum per Stage B walk: rails / rate cycles per token, at least 128 at rate
1. So a serial unit keeps up as long as its cycles per value fit in that walk; 4 bits a cycle
(15 cycles) covers 128 rails up to rate 8. The input side sees one activation a cycle per token,
so it needs the parallel unit, but only one per card and token rather than one per tile.

## What it buys: running faster than sign-off (MODELLED)

A chip is signed off at its slow corner, and most dies under nominal conditions are faster.
Timing speculation (Razor [3]) recovers that margin by detecting the errors it causes, but it
needs shadow latches in every critical flop. Here one equality per layer detects any error in the
linear layers' exact sums, and the rounding check any error in their float32 results, so a
failed check can simply re-run the pass at the sign-off clock.

The model takes the sky130 exact tile's static timing at three corners
(`results/sky130_exact_tile_sram.json`, 20 ns clock):

| Corner | Critical path | Clock | vs sign-off |
|---|---:|---:|---:|
| ss 100 °C 1.60 V (sign-off) | 19.97 ns | 50.1 MHz | 1× |
| tt 25 °C 1.80 V | 13.60 ns | 73.6 MHz | 1.469× |
| ff −40 °C 1.95 V | 12.45 ns | 80.3 MHz | 1.604× |

The time per pass, relative to sign-off, is f<sub>0</sub>/f + ε, where ε is the fraction of passes
that fail and re-run. The linear layers then run 1.448× faster at the typical clock with ε = 1 %,
and 1.281× with ε = 10 %. The overclock breaks even at ε = 32 % (tt) and 38 % (ff).

The layer unit (attention, norms) is not covered by the check and stays at the sign-off clock.
At the paper's design point it takes 34 / 52 / 81 % of a decode token's cycles at
256 / 4,096 / 32,768 keys, so by Amdahl's law the whole token gains:

| Clock | ε | 256 keys | 4,096 keys | 32,768 keys |
|---|---:|---:|---:|---:|
| tt (1.469×) | 0 | 1.27× | 1.18× | 1.065× |
| tt | 1 % | 1.26× | 1.17× | 1.06× |
| tt | 10 % | 1.17× | 1.12× | 1.04× |
| ff (1.604×) | 0 | 1.33× | 1.22× | 1.08× |
| ff | 1 % | 1.32× | 1.21× | 1.075× |

The failure rates are assumptions: there are no silicon measurements, and they depend on the die,
the temperature and the supply. The same check also gives a running card a fault detector at any
clock. A stuck bit fails every retry, and the card can then report a hardware fault instead of
returning wrong results.

## Not covered

- **The host's activation conversion,** since both sides of the check use its output.
- **The layer unit** (attention, softmax, norms), which is why it stays at the sign-off clock above.
- **The checker itself.** A fault in it shows as a mismatch and a safe re-run. It masks a real
  error only with probability about 1/p.
- **Timing of the checker units.** They are synthesized for area only, not timed. That includes
  the rounding check's multicycle path.
- **The checker in the card.** In simulation, one serial checker is wired to one exact tile's outputs
  (exact sum, float32 result, done): the tile computes a whole small layer row by row, and the
  check matches the input side with every rounding right. A wrong weight word in the tile's
  codebook makes it fail. The test also confirmed that feeding the checker a sum with one bit
  flipped fails the test. The card's grid and top do not yet instantiate checkers, and no driver
  reads them.

The check also extends to a K-split row. Its parts' exact sums add up to S, so each part can be
checked against its slice of w, or the merged sum against the whole w.

## References

1. R. Freivalds, "Probabilistic machines can use less running time," *IFIP Congress*, 1977.
2. K.-H. Huang and J. A. Abraham, "Algorithm-based fault tolerance for matrix operations,"
   *IEEE Trans. Computers*, C-33(6), 1984.
3. D. Ernst et al., "Razor: a low-power pipeline based on circuit-level timing speculation,"
   *MICRO-36*, 2003.
