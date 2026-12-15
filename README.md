# Qwen4-35B-A3B on two Tesla P100s

**How a 2016 GPU stack from a scrap-yard workstation learned to speak a December-2026 MoE model — and why it now decodes faster than the model it replaced.**

- **Model:** [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_XL` (33.8 GB, stock — not abliterated)
- **Hardware:** 2× NVIDIA Tesla P100 16 GB (Pascal, sm_60) + 251 GB RAM, one workstation
- **Engine:** [Scream-P100](https://github.com) `strata-split` — a bespoke multi-GPU CUDA inference engine (not llama.cpp), in the [Kmic-68 `p100-optimizations`](https://github.com/kmic-68/llama.cpp) lineage of "make old cards run new models" work
- **Result:** first token in ~3 minutes from cold, **52 tok/s decode** (faster than the previous resident model's solo speed), 262 144-token context, one-button model swap on a lab dashboard

This is the full post-mortem of the port: every wall, every root cause, every fix, with the arithmetic that mattered.

![Benchmarks, charted](docs/benchmarks-chart.svg)

---

## 1. Why this is hard (and interesting)

The P100 is compute capability 6.0. Between the model's release and this card, the ecosystem quietly assumed:

- shared-memory opt-in above 48 KB per block (CC ≥ 7.0 only),
- `bf16`/`fp8` paths, TMA, clusters, peer access (the P100 pair here exchanges through **page-locked host memory** — `HOSTRING` — because PCIe peer access is never enabled),
- CUDA ≥ 13 toolchains (which dropped sm_60 entirely — you must build with CUDA 12.x),
- quant layouts with 32-value blocks everywhere.

Qwen4-35B-A3B is a Mixture-of-Experts model (256 experts, top-8 → ~3 B active) with a exotic mix: **Gated Delta Net linear attention** on most layers, full attention every 4th layer with a QSA indexer (4 heads, key 128, top-k 2048), hyper-connections (count 4), and PLE (per-layer token embeddings, ~160 M rows across 16 heads). It wants 33.8 GB of weights — more than two P100s hold — so the engine splits layers across both cards *and* streams the rest of the experts from pinned host RAM, ranked by an offline routing profile.

The engine in production (`strata-split-2`) had exactly **two baked geometries**: Qwen3.8-27B dense (`FNX_27B`) and Flash-Next. Card count is baked at compile time; a previous single-card experiment failed to build and was abandoned. Adding a third model meant a new geometry profile — and then, one wall at a time.

---

## 2. The port: `FNX_MODEL=q4`

Model geometry is compile-time constants at the top of `engine/src/model.hpp`, with `#if FNX_27B` branches and validation in `model.cpp`. The q4 profile bakes:

| Constant | Flash-Next (production) | Qwen4-35B-A3B (port) |
|---|---|---|
| `N` (embedding) | 2560 | **2048** |
| `NL` (layers) | 48 | **40** (+1 MTP draft, blk.40) |
| experts / top-k | 512 / 10 | **256 / 8** |
| expert FF | 640 | **512** |
| low-rank | 320 | **256** |
| PLE | 16 heads × 160 = 2560 | **16 × 128 = 2048** ✓ |
| attention heads (per 2 cards) | 48 → 24/card | **32 → 16/card** |
| GDN group / state | — | 16 / 128, conv 4 |
| native context | 1 M | 1 M (engine profile caps at 262 144) |

The satisfying part: the PLE gather has a `static_assert(PLE_HEADS * PLE_DIM == N)` — 16 × 128 = 2048 tiles *exactly*, and the GGUF's 16-entry head-offset/vocab arrays (~10 M rows per head) line up with the existing 16-head gather loop. The QSA indexer geometry is **identical** to Flash-Next's (4 heads, key 128, top-k 2048), so those kernels port untouched. The first patch was ~181 insertions across 11 files, following the 27B precedent; ~29 `FNX_27B`-style conditional sites had q4 branches added. `FNX_NCARD=2` stayed.

The P100-specific attention kernels (`p100_attn`) were **stubbed off** for the trial (`p100_attn_on() → false`, `FNX_P100_ATTN=0`): q4 runs on the generic tile kernels. This matters for the speed numbers below — the trial is *not* using the engine's hand-tuned sm_60 attention path.

---

## 3. The five walls

### Wall 0 — "it compiles" ✓ (mostly free)

New geometry profile, constants, static asserts. Build with `CUDA=/usr/local/cuda-12.6 MODEL=q4 JOBS=8 bash build.sh` (~20 min; incremental relinks after that take 15–60 s).

### Wall 1 — `cudaSetDevice: out of memory` (not a bug!)

First live attempt died instantly. Cause: the production engine was already holding **15.9/16 GB of both cards**. The q4 engine had nowhere to init its primary context. This "bug" is what motivated the whole swap infrastructure (below): a `strata-q4.service` unit, a `fanctld /model?set=fn|q4` endpoint that stops one engine and starts the other, and buttons on the lab dashboard. The engine can only run one brain at a time on this box — full stop.

### Wall 2 — `card 0: card 1 failed` (the error that ate the error)

With both cards free, the engine died 18 s into load with a completely useless message. Root cause was in the *reporting*: per-card staging threads store their exceptions in `errs[c]`; card 1's real failure called `st.abort("card 1 failed")`, card 0's waiting thread re-threw that placeholder string, and the join loop threw at the **first** non-empty slot — card 0's — so the true message in `errs[1]` was silently discarded.

**Fix #1 (the meta-fix):** concatenate *every* non-empty `errs[c]` into the thrown message. One line of reporting hygiene, and the next attempt immediately named the real culprit:

```
card 1: blk.0.ffn_down_exps.weight: sliced by columns, which needs 32-value blocks, not 256
```

> Lesson: when a distributed loader says "peer failed", the peer's error is almost always the interesting one — and almost always swallowed.

### Wall 3 — Q5_K super-blocks vs the 32-value slicing law

The engine splits expert matrices **by columns** across the two cards, and its column-slicer (`block32()`, `model.cpp:301`) accepted only quant types whose block is exactly 32 values (Q8_0-style). But unsloth quantized Qwen4's `ffn_down_exps` as **Q5_K** on layers 0–15 — and Q5_K's block is a **256-value super-block** (176 B/row incl. scales). `32 % 256 ≠ 0` → throw, on both cards, during staging.

The delicious detail: the per-card FF slice is 256 columns — **exactly one Q5_K super-block**. And the *compute* side already supported Q5_K experts (`vec_dot_q5_K_q8_1`, `mmvq_t<Q5_K>`, `moe_launch<Q5_K>` all existed — the prompt path would later prove it). The load-time gate was the lone gap.

**Fix #2:** `block32(t, &sb)` now accepts any `ti.block % 32 == 0` and returns the super-block width `sb = ti.block / 32`. Slicing operates in the callers' 32-value index space throughout and requires **whole super-blocks** (`b0 % sb == 0`, `b1 % sb == 0`), copying them intact so scales ride inside. For `sb == 1` every arithmetic is byte-identical to before — the Flash-Next path is untouched.

### Wall 4 — `gdn_prompt: shared memory: invalid argument` (Pascal says no)

Model loaded fully, engine init passed, warmup started its 1100-token prompt path… and died launching the GDN (linear-attention) prompt kernel. The sub-chunk path (`FNX_PF_GDN_CHUNK`, **default-on**) requests `GCH_REC_SMEM = 74 372 B` of *dynamic* shared memory per block. A live device-attribute probe on the box:

```
cudaDevAttrMaxSharedMemoryPerBlockOptin = 49152   (both P100s)
```

The 48 KB → 64 KB+ opt-in exists only from CC ≥ 7.0. On sm_60, `cudaFuncSetAttribute` for more than 48 KB returns `invalid argument` — there is nothing to opt into. (The HIP 16-column variant needing 57 988 B would fail here too.) Flash-Next never hits this because every production profile sets `FNX_PF_GDN_CHUNK=0`; the q4 profile didn't set it, so the default bit it.

**Fix #3:** the chunked launcher now probes the device's opt-in cap once; when it's below `GCH_REC_SMEM`, it falls back to the row-by-row `k_gdn_pf_rec` + `k_gdn_pf_norm` path — the exact kernel sequence production runs on these same cards. An explicit `FNX_PF_GDN_CHUNK=1` on a too-small card now throws with the required/cap sizes instead of a cryptic launch error.

### Wall 5 — `moe_down: shape or type does not fit the units` (one more 32-vs-256)

Past warmup's prompt path, the MTP verify-window warmup died in the batched MoE decode kernel. The guard was `unit_ok<Q5_K>(DN_U=32)` where `unit_ok(type, U) = U % type_traits<type>::qk == 0` — for Q5_K, `qk = QK_K = 256`, so `32 % 256 ≠ 0` → throw. Flash-Next never trips it because all its downs are Q8_0 (`qk = 32`).

It's also not just a bad guard: `unit_dot<Q5_K, 32>` would `__trap()`, because the mmvq contract can only dot **whole blocks** — a Q5_K super-block needs 16 calls at `iqs ∈ {0,2,…,30}` (16 values each = 256 exactly). A 32-value unit is not dot-addressable for this type.

**Fix #4:** decouple the dot unit from the fixed 32-value h-quantization block. New `dn_unit_of<TA>() = max(qk, DN_U)`; the kernels keep 32-value h-quant blocks but compute dot units as `U = dn_unit_of`, with `nub = ffs/U` threads-per-row and a block reduction. For every `qk = 32` type, `U = 32` → `nub == nb` → **bit-identical to before** (Flash-Next path unchanged). For Q5_K, q4's 256-column slice is one super-block, `nub = 1`, one thread does the full 16-call block dot — same partial sums, deterministic.

---

## 4. First light

After Fix #4, the detached live-test script swapped brains and watched:

```
=== swap to q4 04:52:30
API up after 170s
{"id": "qwen4-35b-a3b-ud-q4_k_xl", "status": {"value": "loaded"}, "meta": {"n_ctx": 262144}}
RESULT: q4 HEALTHY, left running for the user
```

Boot log highlights (same engine, same cards, *cold* disk):

```
fnx: weights read in 33.2 s (18.1 GB from disk at 0.54 GB/s), placed in 34.8 s
fnx: 5186 of 10240 routed experts (12.0 GiB) in RAM, ranked by q4-routes.bin
fnx: 4094 experts (7.4 GiB) permanent in VRAM, 960 (2.0 GiB) dynamic
fnx: per_layer_token_embd.weight (10986 MiB) copied into RAM (PLE: ~160 M rows)
fnx: K/V pool: 2446 own pages (469 632 positions), up to 2499 (479 808) by lending
fnx: gdn_prompt: the sub-chunk path wants 74372 B ... device 0 caps at 49152: row by row
fnx: warm: prompt path done          ← first real inference the port ever ran
```

### Benchmarks (batch 1, generic attention path, no MTP drafter)

| Metric | Qwen4-35B-A3B (port) | Flash-Next (previous resident) |
|---|---|---|
| decode | **49–54 tok/s** (live samples incl. 52.3) | 36–46 tok/s solo |
| prefill, cold 103 k-token prompt | **337 tok/s** | — |
| prefill, small prompt | ~24 tok/s (latency-bound) | — |
| cold boot → API ready | ~170 s | ~2.5 min |
| context | 262 144 (profile cap; native 1 M) | 524 288 |
| expert RAM residency | 12.0 GiB pinned | ~70 GiB pinned |

The headline: **the new model decodes faster than the old one on the same cards, with a third of the host-RAM expert footprint** — before the MTP drafter (already downloaded, `mtp-Qwen4-35B-A3B-Q8_0.gguf`, 1.87 GB) is even wired in. The 3 B-active MoE design is simply a better fit for a bandwidth-starved Pascal pair than the 112 GB-class Flash-Next was.

Caveats, honestly stated:
- The P100-tuned attention kernels are **stubbed off** for this build — the tuned path is future work.
- Stock (non-abliterated) weights: expect refusals where the abliterated Flash-Next wouldn't refuse.
- MTP speculative decoding is **off** (`drafting: off`) — the 52 tok/s is the raw number.
- Quality comparison vs Flash-Next is in progress (the port was validated by *serving real agent traffic*, including its own operator's session, but nobody has sat down for a side-by-side yet).

---

## 5. The swap infrastructure (because one brain at a time)

Two engines can't share 32 GB of VRAM, so "switching models" became a first-class operation:

- **`strata-q4.service`** — systemd unit for the ported engine (own profile `/data/flash-next-abl/q4-profile.json`, own logs, port 8080, 262 k context).
- **`fanctld /model?set=fn|q4`** — a tiny root daemon endpoint: stop the other unit, start the chosen one, report `is-active` for both.
- **Lab dashboard** — an "LLM brain" card with ⚡ Flash-Next / 🧪 Qwen4 buttons; active engine gets the accent border.
- **Dual-engine metrics** — the dash collector parses *both* engine logs, tags every request record with `eng`, and builds chart/tile series for whichever engine fanctld reports active. Switch brains, and the speed dashboard follows within a minute.

The whole trial is reversible by design: production config, binary and shards are never touched by the q4 work; `rm -rf` the q4 folder and checkout and it's like it never happened.

---

## 6. P100 / sm_60 field notes (the reusable part)

1. **No smem opt-in above 48 KB.** Any kernel family that wants 64 KB+ dynamic shared memory must have a runtime device-cap probe and a fallback. The failure mode (`cudaFuncSetAttribute` → `invalid argument` at launch) is cryptic; probe `cudaDevAttrMaxSharedMemoryPerBlockOptin` and branch.
2. **CUDA 13 dropped sm_60.** Build with 12.x, forever.
3. **No PCIe peer access** on this pair — card-to-card exchange goes through page-locked host memory (`HOSTRING`). Plan your split-engine ring buffers accordingly.
4. **Q5_K/Q6_K are super-block quants** (256 values). Any loader or kernel that assumes "block == 32 values" will reject them — and the fix is usually to move *whole super-blocks*, not to re-quantize. Check `type_traits<t>::qk` before writing unit guards.
5. **Fix error reporting before debugging distributed loaders.** The single highest-leverage change of the whole port was making the join loop print every card's error instead of the first one's placeholder.
6. **Batching scales terribly on expert-streaming engines.** Measured on this box: batch 2 halves per-stream speed with flat aggregate throughput (expert-cache thrash over PCIe). Batch 1 is the sweet spot for interactive use.
7. **A 3 B-active MoE is the right shape for old GPUs.** 33.8 GB of weights, most experts streamed from cheap pinned RAM, ~52 tok/s on two 2016 cards — the architecture did more for us than any kernel tweak.

---

## 7. Reproducing this

```bash
# toolchain: CUDA 12.x (NOT 13), gcc, cmake
CUDA=/usr/local/cuda-12.6 MODEL=q4 JOBS=8 B=$HOME/Scream-P100-q4/build-q4 \
  bash build.sh                      # ~20 min cold, <1 min incremental

# profile (abridged) — engine binary + model shards + env knobs
{
  "exe": "~/Scream-P100-q4/build-q4/split/strata-split-2",
  "port": 8080, "gpu": "0,1",
  "drafting": "off",
  "args": ["--native", ".../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
           "--max-context", "262144", "--conversation-cache-mib", "200", "--batch", "1"],
  "env": {"FNX_EXPERT_RAM_GIB": "12", "FNX_EXPERT_PROFILE": "~/q4-routes.bin",
          "FNX_P100_ATTN": "0", "FNX_PLE_RAM": "1", "FNX_READ_WINDOWS": "32"}
}
```

The four source fixes live in `engine/src/model.cpp` (error join + `block32` super-blocks), `engine/src/kernels.cu` (GDN smem probe/fallback) and `engine/src/moe.cuh` (type-driven dot units) — each is ~10–25 lines, each keeps the existing model paths bit-identical.

---

## 8. Related work — the ecosystem this stands on

This port did not happen in a vacuum; several P100-enthusiast projects converge on the same question:

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — the upstream engine; v0.2.25 carries official Qwen4 support (PRs #7774, #7782, #7783, #7786).
- **[Megla123/Scream-P100](https://github.com/Megla123/Scream-P100)** — the P100-specialized multi-card lineage this port lives on (`strata-split`, HOSTRING, expert streaming, the two baked geometries we added a third to).
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — an independent, thoroughly documented Qwen4-on-P100 port on upstream Strata v0.2.25: full custom sm_60 kernel stack (XMAD dp4a, HFMA2 prefill GEMM, grouped-MoE experts, warp router) plus the **DFlash2** drafter, running on a **single** P100 at ~100–131 tok/s decode and ~1,100 tok/s prefill, everything parity-verified bit-exact. Their report doubles as our performance target: it shows the ceiling that tuned kernels (which our trial stubs off) can pull from Pascal.
- **The llama.cpp lineage** — [Kmic-68/llama.cpp `p100-optimizations`](https://github.com/kmic-68/llama.cpp) and its derivatives (long-context attention, pinned-host experts): same mission, different engine family — llama.cpp already speaks `qwen4exp` natively.

## 9. What's next (updated 2026-12-12)

Closed since the post-mortem:

- **MTP drafter** — wired and live on the daily-driver model: ~90 % draft acceptance
  solo (167/182 in a Dec-11 probe). It is suppressed by design when a second chat
  joins the batch — the 0/0 draft rows in the batch-mode tables are that, not a bug.
- **Abliterated Qwen4** — SC117 `UD-Q6_K_XL` has been the resident brain since
  December 8: ΔPPL ≤ +0.25 % vs official, 0/20 hard refusals on EN probes. It came
  in through a wall this post-mortem never met — the **PLE type gate**: the engine
  accepts only IQ4_NL/Q8_0 for the 20.5 B-row per-layer PLE table, and re-shards
  shipping a Q5_1 table die at boot. Quant matrix + verification recipe:
  [docs/benchmarks.md](docs/benchmarks.md).
- **Multi-variant brains, one button** — three abliterated Qwen4 variants
  (SC117 Q6, Unbound Q8, Unbound Q4_K_S) now swap on the lab dashboard in
  132–162 s warm, with auto-rollback armed. The second family arrived through a
  wall the PLE gate never did — the **mixed-quant stacking gate** (Epilogue III).

Still open:

- **Tuned attention** — port the `p100_attn` sm_60 kernels to q4's head geometry
  (the trial runs generic tiles). The biggest remaining lever toward the related
  work's single-P100 ceiling.
- **Honest A/B** — same prompts through both brains, scored by a human who cares.

---

## Epilogue: the upstream plot twist (same day)

Scream-P100 shipped native Qwen4 support while we were porting it by hand. We migrated
both brains onto the upstream build (`30b2b8e`) and re-ran the repo's own bench:
Qwen4 now decodes at **156 tok/s** and reads 36k context at **1,878 tok/s** on these
cards — matching or beating the author's headline numbers — and four parallel Q4 chats
at batch 4 aggregate **156 tok/s**. Full tables, concurrency probes and reproduction
notes: [docs/benchmarks.md](docs/benchmarks.md).

---

## Epilogue II: the daily driver (2026-12-08 → 11)

The post-mortem's subject stopped being what runs day-to-day three days after the
upstream migration. The resident brain is now a community abliterated re-shard —
SC117 `Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q6_K_XL` — tensor-transplanted from the
official Qwen4 GGUF (78 refusal-direction tensors in layers 8–33; the rest
byte-identical; the MTP draft layer synced to the official Dec-7 build). The swap met
a wall the port never did: the **PLE type gate**. The engine streams its 20.5 B-row
per-layer n-gram embedding table from SSD at boot and accepts only IQ4_NL or Q8_0 for
it — two popular abliterated tiers (Q5_1 PLE tables) die at boot with a single
unhelpful log line. Q6_K_XL ships Q8_0: it booted in 54 s on a warm page cache, and
quality held — ΔPPL ≤ +0.25 % vs official, 0/20 hard refusals on EN probes.

The same swap closed the MTP item above: the official draft-layer graft lands at
~90 % acceptance solo — 167/182 drafts accepted in a Dec-11 probe, decode measured
at **166.5 tok/s** on the live engine. The box settled into a two-chat standing
config (`--batch 2`: ~74 + ~70 tok/s per chat, aggregate ~145), with MTP drafting
suppressed by design once the second chat joins — which also explains the 0/0 draft
rows in the batch-mode tables. Failed boots now roll themselves back within ~7
minutes through a detached self-healing swap script (back up the profile, restart,
poll for the model id, restore on timeout) — because the swap happens while the
assistant's own inference lives on the same endpoint.

Headline numbers as of 2026-12-11: **166 tok/s decode, 92 % MTP acceptance, one
button**. The P100s continue to disagree.

---

## Epilogue III: three brains, one button (2026-12-12)

The daily driver stopped being a single model. A second abliterated family —
`nokeepai/Qwen4-35B-A3B-Unbound-GGUF` — arrived, and swapping it in met a wall
the PLE gate never did: the engine stacks each MoE block's gate and up expert
matrices into ONE buffer and throws when the two halves' quantization types
differ (`…ffn_gate_exps.weight and …ffn_up_exps.weight do not stack`, no env
escape). Community quants built for llama.cpp — which tolerates mixed types —
mix freely; this engine does not. Measured on the Unbound ladder: **Q6_K and
Q4_K_M mismatch in 10–11 of 41 blocks → dead at blk.0**; Q8_0, Q4_K_S and
IQ4_XS are uniform across all 41 blocks → boot as shipped. The Q4 tiers also
ship a Q5_0 PLE table (gate-fail) — fixed by hard-linking the stock Q8_0 PLE,
which is byte-identical across tiers and models.

Live set after the swap: **Unbound Q4_K_S** (20.2 GiB — every expert resident
on-card, **0 of 10 240 streamed from RAM** — ~140–145 tok/s) and **Unbound
Q8_0** (35.6 GiB, ~112 tok/s), both one dashboard button away from SC117 Q6
(166 tok/s, 92 % MTP acceptance). The ranking is the lesson: **draft acceptance
dominates effective speed more than VRAM fit does**. Swaps measure 132–162 s
warm, auto-rollback still armed, and the dashboard now reports which variant is
live. Every candidate tier is pre-verified before download — per-block expert
type histogram, PLE dtype, MTP presence — so a dead tier is skipped, not
discovered at boot.

---

*Built in one very long night, 2026-12-06 → 07, by a Hermes agent and its operator, on hardware most people had written off. The P100s disagree.*
