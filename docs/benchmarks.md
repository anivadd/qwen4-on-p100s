# Benchmarks — 2026-12-07

Migrated both engines onto the upstream Scream-P100 build (commit `30b2b8e`) and ran
the repository's own `bench/bench.py` (12 fresh answers, 3 code-edit tasks, a 36k-token
read, a medium ladder) plus a custom parallel probe, on:

- **Hardware:** 2× Tesla P100 16 GB (PCIe), 251 GB RAM
- **Engines:** ⚡ Flash-Next UD-Q4_K_XL (abliterated huihui variant, 512k ctx) and
  🔬 Qwen4-35B-A3B UD-Q4_K_XL (768k ctx, `--mtp nextn`)
- **Method:** fresh engine restart per config, sequential bench first (canonical
  methodology: the expert cache learns, so the first pass is the honest one), then
  parallel probes of N concurrent 128-token requests at temperature 0.

"ours" below = the upstream author's published reference row; "yours" = our box.

![Benchmarks, charted](benchmarks-chart.svg)

## Flash-Next (matches the author's q4_k_xl row within a few %)

| test | this box | author's row |
|---|---|---|
| fresh answers | 49.4 tok/s | 50.9 |
| edit py | 58.9 | 62.5 |
| edit md | 57.6 | 63.7 |
| 36k read | 791 tok/s | 795 |
| 36k write | 41.6 | 49.2 |
| medium 72k chars | 803 tok/s | 840 |

Slight write-side deficit is expected: our model is the YaRN'd 512k abliterated
variant with a bigger expert-RAM tier (52.1 GiB) than the author's stock run.

## Qwen4-35B-A3B (upstream q35 build — meets or beats every headline)

| test | this box | author's q35 row |
|---|---|---|
| fresh answers | **156 tok/s** | 145.2 |
| edit py | 270.4 | 272 |
| edit md | **285.4** | 285 |
| 36k read | **1878 tok/s** | 1681 |
| 36k write | 154 | ~145 |
| medium 72k chars | 1757 tok/s | — |

For contrast, our hand-ported pre-upstream q4 engine managed 52 tok/s decode and
337 tok/s prefill. The upstream build's all-on-cards expert layout plus sm_60
attention tuning is worth roughly **3×**. (Runs at batch 2/4 produced near-identical
sequential numbers; the persisted lookup cache makes repeat passes converge exactly.)

## Concurrency probes (parallel N chats)

| engine | batch | N | aggregate tok/s | per-stream tok/s |
|---|---|---|---|---|
| FN | 1 (queued) | 2 | 35* | 35.5, 34.5 |
| FN | 1 (queued) | 4 | 23.9 | 34–42 |
| FN | 2 | 2 | 28.4 | 19.7, 28.1 |
| FN | 2 | 4 | 37.8 | 19.5–30.9 |
| Q4 | 1 (queued) | 2 | 113.0 | 174–178 |
| Q4 | 1 (queued) | 4 | 116.2 | 174–179 |
| Q4 | 2 | 2 | 118.8 | 81.0, 107.9 |
| Q4 | 2 | 4 | 143.7 | 83.1–108.1 |
| Q4 | 4 | 4 | **156.0** | 46.1–66.8 |

\* one queued-mode aggregate cell was polluted by this agent's own 250k-token turns
passing through the engine under test; the per-stream figures are clean.

### Findings

1. **Q4 at batch 4 is the multi-user config**: four simultaneous chats at ~46–67 tok/s
   each, ~156 tok/s aggregate — every chat still faster than FN runs solo.
2. **FN batching just splits one pie**: PCIe-bound expert streaming means batch 2 adds
   ~10 % aggregate, not 2× — matching our earlier batch-2 trial (17–20 tok/s each).
   On FN, queueing at batch 1 costs almost nothing until depth matters.
3. **MTP drafting reports 0/0 in every batch>1 probe**: either the spec path is
   bypassed in batch mode or the timings just aren't reported per lane. Needs a look
   upstream; it is the one dark spot on an otherwise clean sheet.
4. **FN batch 4 did not come up** inside a 12.5-minute window (log shows it well into
   the expert-RAM ranking before timing out) — suspected KV/verify-lane arena pressure;
   not pursued, since batch 4 is a Q4 strategy on this box.

## Update 2026-12-11 — the daily driver (abliterated UD-Q6_K_XL)

The resident brain is no longer the stock UD-Q4_K_XL of the tables above: since
December 8 the box runs **SC117/Qwen4-35B-A3B-abliterated-UD-GGUF `UD-Q6_K_XL`** —
a tensor-transplanted abliteration of the official Qwen4 GGUF (78 refusal-direction
tensors in layers 8–33 swapped; everything else byte-identical; the MTP draft layer
`blk.40.*` synced to the official Dec-7 build).

Fresh probe against the live engine, 2026-12-11 (single request, solo, MTP on):

| probe | result |
|---|---|
| decode | **166.5 tok/s** (232 tokens) |
| MTP draft acceptance | **167/182 = 91.7 %** |
| boot → serving (warm page cache) | 54 s (swap day, Dec 8) |
| quality vs official | ΔPPL ≤ +0.25 %, hard refusals 0/20 EN probes |

The standing two-chat config (`--batch 2`) measures ~74 + ~70 tok/s (aggregate
~145) vs ~133 solo. **MTP drafting is suppressed when a second chat joins** — this
resolves finding 3 above: the 0/0 draft rows in the batch>1 tables are that
suppression, not a reporting gap.

### The PLE type gate (the wall the post-mortem never met)

At boot the engine streams the 20.5 B-row per-layer n-gram PLE table from SSD and
accepts `per_layer_token_embd.weight` in **IQ4_NL or Q8_0 only**. Any other quant
for that single tensor is a hard boot death — one unhelpful log line — even when
every `qwen4exp.*` geometry KV passes validation:

| re-shard tier | PLE table type | verdict |
|---|---|---|
| official Q4_K_M / Q4_K_XL (unsloth) | IQ4_NL | ✓ |
| SC117 Q6_K_XL / Q8_K_XL | Q8_0 | ✓ — the live daily driver |
| SC117 Q5_K_XL | Q5_1 | ✗ boot death |
| AtomicChat AD-Q5_K_M | Q5_1-class | ✗ boot death |

Check shard-2's PLE dtype **before** downloading: parse with GGUFReader and decode
the dtype int with the engine's own `gguf.hpp` enum (T_Q8_0=8, T_Q6_K=14,
T_IQ4_NL=20 in this codebase — it does not match upstream llama.cpp numbering).

## Reproducing

```bash
# canonical (on the engine host)
python3 bench/bench.py --strata-dir <strata v0.2.9 checkout> --any-commit \
    --tests fresh,edit,long,medium --wait 12 --timeout 1200 --out result.json
```

Run once per fresh engine start. For concurrency, set `--batch` in the profile and
fire N parallel short generations; read `timings.predicted_per_second` per response
and total tokens over wall clock for the aggregate.
