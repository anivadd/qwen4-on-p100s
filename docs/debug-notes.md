# q4 strata-split-2 startup failure — debug notes (2026-12-06)

Working repo: <ops-user>@<inference-box>:~/Scream-P100-q4 (ssh key <ssh-key-path>), build dir build-q4.

## 1. Error emitter — FOUND
- `sfnx: failed: %s` printed at `engine/tools/sfnx.cpp:1120` (main's catch, prints ex.what()).
- The ex is thrown at `engine/src/model.cpp:1720`:
  `if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);`
  with c=0 and errs[0] literally == "card 1 failed".

## 2. Swallowed error — FOUND (mechanism)
Per-card load threads (model.cpp ~1706-1720):
- card 1's `load_card()` throws real exception -> `errs[1] = e.what()` (REAL message, never printed),
  then `st.abort("card 1 failed")` sets the Stager's `error_`.
- card 0's thread, waiting in `Stager::t()` at gguf.cpp:561:
  `if (!error_.empty()) throw std::runtime_error(error_);` -> throws "card 1 failed" -> `errs[0] = "card 1 failed"`.
- After join, the loop throws at the FIRST non-empty errs (c=0): final line = "card 0: card 1 failed".
  **The true cause sits in errs[1] and is discarded.**
- FIX (minimal): after the join, report every non-empty errs[c] joined, so errs[1]'s real message rides along.

## 3. Timeline match
- 17:29 run: load got past gguf convert + choose_residency ('5186 of 10240 routed experts in RAM'), then died 18 s in
  during the per-card `load_card` staging threads — consistent with card 1 throwing inside load_card and card 0
  dying on the stager abort. FNX_EXPERT_DYN_GIB placement line (printed later, engine.cu) never reached.

## 4. Patch audit — in progress
q4 diff touches: build.sh, CMakeLists, card_split.hpp, engine.hpp, gguf.cpp, hc.cuh, model.cpp, model.hpp,
p100_attn.cuh, session.cpp, sfnx.cpp (181 insertions).

### 4a. hc.cuh tiles — check
FNX: H_SL=384, H_NS=28, H_R0=160. q4: H_SL=320, H_R0=128 (D=8192=28*320? 28*320=8960 != 8192 — but slices are per-unit; verify comment math).
H_ROWS = LR + HC = 256+4=260 q4 (652 fnx? no: fnx LR=320 -> 324). H_DT=((H_ROWS-H_R0)*4+31)/32*32: q4 = ((260-128)*4)=528 -> 544. assert H_SL<=H_DT: 320<=544 OK.

### 4b. card_split — q4 static_asserts replaced for 32/512 (NVH=32, FF=512), 2 cards OK.
### 4c. p100_attn — stubbed off (profile sets FNX_P100_ATTN=0).
### 4d. QSA — QSA_HEADS=4, QSA_TOP_K=2048 unchanged; QSA_TOP = 2048 over pool — pool sizes differ (NEXP*? rows). CHECK.
### 4e. PLE — PLE_DIM 160->128, PLE_HEADS stays 16 (8 heads/ngram, offsets 16 entries). CHECK gather tile sizing 8x256 vs dims.
### 4f. GDN/ssm NVH 48->32: rings sized NVH*HS etc. CHECK kernels.cu / engine.cu launch configs.
### 4g. Expert pools: q4 boot 'pools 4096/638/320' vs production '5923/384/384'.

## 5. Log forensics (final log lines, /home/<user>/q4-logs/strata-split-2.log)
- 17:04 (prod running, max-context 32768): printed the full DYN_GIB line:
  "4094 experts (7.4 GiB) permanent in VRAM, 960 (2.0 GiB) dynamic (by pool: 320 of 4096, 320 of 638, 320 of 320); RAM holds 14.0 GiB"
  then "card 0: cudaSetDevice: out of memory" (primary-context init, VRAM held by prod — expected).
- 17:29 (cards free, --max-context 262144): NO DYN_GIB line: the current /data/flash-next-abl/q4-profile.json env
  has NO FNX_EXPERT_DYN_GIB (it was set at 17:04; the ~17:15-17:20 profile edit dropped it). So the two runs took
  different residency paths — apples-to-oranges. 17:29 = dyn OFF: all 5054 VRAM experts go to staging pools
  (~6 GiB/card, fits 16 GB free) and card 1 threw something inside load_card.
- Pool sanity: classes (gu,dn)-stride: 4096 (16 layers' untouched-Q4_K downs, all VRAM-kept) + 638 + 320 = 5054 =
  10240 - 5186 (moved to RAM). Consistent. EC_POOLS=4 >= 3. floor 2*MAXT*TOPK=256 (q4 TOPK=8) < 320 taken per pool. OK.

## 6. Audit conclusions (load-time)
- load_card contains NO kernel launches (no <<< in model.cpp): only host conversion + cudaMalloc/cudaMemcpy via
  ck() (descriptive strings) + explicit shape throws ("q4: ... is X by Y, not ..."). So the card-1 failure is a
  malloc/memcpy CUDA error or a shape throw — its exact text lives in errs[1] and was discarded.
- gguf owned_ is std::deque -> per-element addresses stable across the 29 conversions: no dangling-buffer bug.
- hc.cuh: hc_col0 derives slices from D/32/H_NS (q4: 256 units / 28 -> 10-unit widest = 320 exactly, matching the
  patched H_SL; fnx 12 units = 384). Row math H_DT=544 >= 528 up-lanes; all asserts consistent. Engine-run-time anyway.
- card_split: q4 NVH=32/NKH=16/FF=512 at 2 cards: 16 vheads/card, key heads 0-7/8-15, FF [0,256)/[256,512).
  Generic all_sound() static_assert still runs for q4. OK.
- p100_attn: stubbed out (p100_attn_on()=false) + profile sets FNX_P100_ATTN=0 -> generic tile kernels (any split). OK.
- QSA rings: sized qsa_ring_rows()*128 symbolically; indexer geometry identical to FNX (4 heads, key 128). OK.
- PLE: PLE_HEADS=16, PLE_DIM=128 -> 16*128=2048=N tiles; offsets/vocab arrays read from GGUF at runtime. OK.
- Engine init (arena, HOSTRING, lane pages) runs AFTER Model load -> not the 18-s killer (but is the NEXT gate:
  FNX_ARENA_RESERVE_MIB=128 vs q4 pool layout gets tested only on the live re-run).
- Top suspects for the swallowed card-1 error, in order:
  1) a shape/range throw in Up:: for q4's fused/repacked tensors (fires identically per card; card 1 won the race),
  2) cudaMalloc/cudaMemcpy failure in the pool sizing for the converted-down layers (Q6_K->Q8_0 changed strides),
  3) "expert cache: pool N has X slots, a window needs 256" if a class ended with < 256 resident slots (dyn-off path).

## 7. Fix applied + build
- engine/src/model.cpp staging-join loop: now concatenates EVERY non-empty errs[c] into the thrown message
  ("card 0: card 1 failed, card 1: <REAL ERROR>"), so the stager-abort echo no longer hides the root cause.
- Incremental build: ~/q4-build2.log — 4% model.cpp.o -> link -> "[100%] Built target strata-split-2",
  binary rebuilt Dec 6 18:11. Only pre-existing warnings (unused helper funcs); no new ones. Ready for the
  parent-coordinated live re-test via the fanctld dash swap.

## 8. ROOT CAUSE + FIX (2026-12-06 19:23, q4-build3)
Real error (surfaced by the §7 reporting fix, deterministic x3):
  card 1: blk.0.ffn_down_exps.weight: sliced by columns, which needs 32-value blocks, not 256
- Check: block32() at engine/src/model.cpp:301 (was 'ti.block != 32'), used only by Up::cols() and Up::expert_cols().
- FACTS (shard-1 header parse, g4t-style stdlib script):
  q4 ffn_down_exps [512,2048,256]: layers 0..15 = dtype 13 (Q5_K, block 256), layers 16..39 = dtype 14 (Q6_K,
  converted to Q8_0 at load by the existing q4 patch); blk.40 (draft, unloaded) also Q5_K.
  gate/up_exps: layers 24..39 Q5_K (row-sliced => type-agnostic, fine), 0..23 Q4_K.
  attn_output Q5_K only in blk.40; trunk attn_output/ssm_out/shexp all Q8_0. ffn_gate_inp_shexp is F32 (rows path).
  => In the trunk, ONLY the 16 Q5_K down_exps layers tripped block32 — both cards; card 1 won the race.
  Also explains the 3 expert pools: classes (gu Q4_K, dn Q5_K)=16L, (gu Q4_K, dn Q8_0)=8L, (gu Q5_K, dn Q8_0)=16L.
- Compute side ALREADY supports Q5_K experts: vec_dot_q5_K_q8_1 + VDR_Q5_K_Q8_1_MMVQ (kernels.cu:156/175),
  mmvq_t<Q5_K> (1137), moe_launch<Q5_K> (2459), moe_launch_big<Q5_K> (2522), p100_moe_rows rows_launch<13>
  (p100_moe_rows.cuh:452), allowlist model.cpp:1491. Load-time gate was the lone gap.
- FIX (model.cpp): block32(t, sb) now accepts ti.block % 32 == 0 and returns super-block width sb = ti.block/32.
  expert_cols: works in the callers' 32-value index space throughout; requires slices whole super-blocks
  (b0%sb==0, b1%sb==0, bounds checked in values b1*32<=ne[0]); row_bytes=((b1-b0)/sb)*ti.bytes, src offset
  (b0/sb)*ti.bytes -> whole-intact super-block copy, scales ride inside. For sb==1 all arithmetic is byte-identical
  to before (n_in=(b1-b0)*32 == old *ti.block). cols(): same treatment for contiguous, aligned, whole-super-block
  lists; old gather path untouched for sb==1.
  q4 case: per-card FF slice 256 == exactly one Q5_K super-block (176 B) per row; placed matrix is plain
  contiguous Q5_K with ne0=256 (stride 2048*176) — what the Q5_K kernels expect.
- Build: attempt 1 of 2 clean — ~/q4-build3.log exit 0, 0 errors, binary relinked 19:23. No live run.
- next_expected_error: none foreseen on the load path; the run now proceeds to Engine init (FNX_ARENA placement +
  FNX_EXPERT_DYN_GIB line, FNX_READ_WINDOWS=32 PF buffers, generic attention). Watch for a Q5_K down_e stride
  complaint from the prompt-path if any kernel assumes 32-block rows there (mmvq/moe evidence says it does not).

(card 0 may pass; per-card slices differ: q-head split, vheads list, FF slice, vocab slice)
- `up.q8split(dv)` / `up.bf16(iv)` fused HC views: row offset math `iv.data += LR * di.row_bytes()` — per-card? no, shared.
- zrows gate offset math `z += (2*NKH + NVH)*HS` per-card row lists.
- f32_rows2 alpha offset `av.data += NVH * ba.row_bytes()`.
- Any kernel launched during load_card with grid sized by old constants.

## 9. Warmup crash 'gdn_prompt: shared memory: invalid argument' (2026-12-07)
- Root cause: the sub-chunk GDN prompt path (FNX_PF_GDN_CHUNK, **default on**) launches k_gdn_ch_rec with
  GCH_REC_SMEM = 4*(2*GCH*(HS+1) + HS*GCB + 4*GCH*GCB + GCH_PREP_FLOATS) dynamic smem. CUDA branch GCB=32, HS=128
  -> 74372 B (72.6 KB). Live probe (smprobe.cu on the box): both P100s report
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 49152 (opt-in above 48 KB only exists from CC >= 7.0; per-SM 64 KB
  does not raise the per-block cap on sm_60). So the cudaFuncSetAttribute in kernels.cu gdn_prompt() returns
  invalid argument — nothing to opt into; even the HIP 16-column variant (57988 B) cannot launch here.
- Why FNX never hits it: all /data/flash-next-abl/profile*.json set FNX_PF_GDN_CHUNK=0 -> row-by-row
  k_gdn_pf_rec + k_gdn_pf_norm (static smem, fits, proven in production). q4-profile.json sets no FNX_PF_GDN_CHUNK
  -> default on -> crash at warmup's 1100-token prompt. Model/GDN geometry (NVH=32 per model.hpp) is NOT the
  trigger; the smem formula is model-independent (HS=128 on both).
- Fix (attempt 1, q4 checkout only, engine/src/kernels.cu gdn_prompt()): the chunked lambda now probes
  cudaDevAttrMaxSharedMemoryPerBlockOptin for the current device; when it is under GCH_REC_SMEM it falls back to
  the row-by-row path (one stderr note when defaulted; explicit =1 on a too-small card throws with sizes instead
  of a cryptic launch error). FNX path unchanged where it runs (chunked stays default-on for CC >= 7.0 cards;
  production sm_60 builds used CHUNK=0 anyway).
- Build: ~/q4-build4.log exit 0, 0 errors (pre-existing warnings only), binary relinked Dec 07 03:38, sha256
  50625c5bd172f82f9794c07375363696ebeb43333f08e71fba2d1b2d6c198cc1. No live run (production holds both P100s).
- next_expected_error: none on the warmup path foreseen; fallback is the exact kernel sequence production runs.
  If the next gate appears, it is beyond gdn_prompt (PF pipeline completion or first decode window).

## 10. Warmup crash 'moe_down: shape or type does not fit the units' (2026-12-07)
- Emitter: engine/src/moe.cuh, moe_launch() down branch (was :924; also moe_launch_big :831 — same text, same fix).
  Called from engine.cu:1914 moe_down(L.down_e, ...) in verify()'s batch window (kernels.cu moe_mm, FNX_KPART==2;
  A.type T_Q5_K -> moe_launch<GGML_TYPE_Q5_K>, layers 0..15 down = plain contiguous Q5_K from the §8 super-block fix).
- The arithmetic of the mismatch: the check was `!unit_ok<TA>(DN_U)` with DN_U=32 and
  `unit_ok(type,U) = U % ggml_cuda_type_traits<type>::qk == 0`. For Q5_K qk = QK_K = 256 (a super-block, ggml-common.h
  :89; common.cuh:1088), so 32 % 256 = 32 != 0 -> throw. FNX never trips it: every FNX down is Q8_0 (qk = QK8_0 = 32,
  32 % 32 = 0). Not a geometry (FF/ncols) problem: q4's per-card ncols = 256 -> ncols/DN_U = 8 =< DN_MAXB passes;
  it is purely the down kernel's unit model. unit_dot<TA,32> would also __trap() for Q5_K: the mmvq (kbx, iqs)
  contract can only dot WHOLE blocks — with QI5_K=32, VDR_Q5_K_Q8_1_MMVQ=2 a super-block needs qi/vdr = 16 calls at
  iqs in {0,2,...,30} (bq8_offset = 2*((iqs/2)/(QI8_1/2)) walks the 4 sub-block pairs {0,2,4,6}, words ((iqs/2)%4)
  and +4 the 8 words of each q8_1 block; 16 calls x 16 values = 256 exactly). A 32-value unit is not dot-addressable.
- FIX (q4 checkout only, engine/src/moe.cuh, 24 insertions / 12 deletions): new
  `template <ggml_type TA> constexpr int dn_unit_of() { qk > DN_U ? qk : DN_U }` (:687). k_moe_down (:723-724) and
  k_moe_down_big (:803-804) keep the 32-value h-quantization blocks (nb = ffs/DN_U, hq/g_moe_hq/k_moe_h untouched)
  but decouple the DOT units: nub = ffs/U, rpb = DN_THREADS/nub, u = threadIdx.x % nub, unit_dot<TA, U>, block
  reduction sums k < nub. Launchers (:840-843, :934-937) check unit_ok<TA>(U) || w.ncols % U || w.ncols/DN_U > DN_MAXB
  and size rpb from w.ncols/U. For every qk=32 type U=32 -> nb == nub and all arithmetic/bit-identical to before
  (FNX path unchanged); for Q5_K U=256: q4's 256-column slice = exactly one super-block, nub=1, one thread per
  output row does the 16-call full-block dot (k_mmvq's per-block group folded into one thread — same partial sums,
  deterministic). IQ/K-quant downs (qk=256) are now accepted through the same generic contract instead of throwing;
  only Q5_K is exercised by q4.
- Sanity: PRE branch (T>8) k_moe_h + g_moe_hq[e][b] still per 32-value block, q4 nb=8 =< DN_MAXB=8, FNX nb=10 =< 10.
- Build: ~/q4-build5.log exit 0, 0 errors, 573 warnings == build4's (all pre-existing, none moe-related), binary
  build-q4/split/strata-split-2 relinked Dec 07 04:47, sha256 25d2668a97f769551e005bbe15c4d9e7bb1634a71b5f817dd7ad71426f8a3868.
  No live run (production :8080 holds both P100s).
- next_expected_error: none foreseen on the warmup path — after verify windows come the draft(MTP) loop
  (mtp_ && draft(): draft layer blk.40 is UNLOADED by design, so warm only touches trunk weights), the batched
  windows / precapture (same kernels, graph capture — watch smem at capture on sm_60), then first real generate.
  If the verify windows pass but produce wrong text, re-check the §8 placed-Q5_K row stride (2048x176 B) against
  L.down_e_stride on both cards — but the k_moe_down row addressing (row * w.row_a) is what the prompt path's
  Q5_K kernels already proved.

## 11. Mixed-quant stacking gate + PLE hardlink (2026-12-12, Unbound ladder)
- New wall on nokeepai/Qwen4-35B-A3B-Unbound-GGUF: the engine stacks each MoE block's
  `ffn_gate_exps` + `ffn_up_exps` into ONE matrix (model.cpp expert_rows2) and throws
  `blk.N.ffn_gate_exps.weight and blk.N.ffn_up_exps.weight do not stack` when the pair's
  quant TYPES differ — boot crash-loop even though every geometry KV passed and the PLE gate
  is satisfied. No env escape. llama.cpp tolerates mixed types; strata does not.
- Measured: Q6_K = 10+ mismatched blocks (e.g. blk.0 gate=Q6_K/up=Q8_0) → dead; Q4_K_M = 11
  mismatched (gate=Q4_K/up=Q6_K) → dead; Q8_0 = 41/41 uniform; Q4_K_S and IQ4_XS also uniform
  → all three boot as shipped. A whole-shard dtype histogram HIDES the mismatch (counts look
  plausible) — only per-block gate/up grouping exposes it (scripts/expert_types.py).
- PLE gate interaction: Q4_K_M/Q4_K_S ship a Q5_0 PLE (gate-fail) → hardlink the stock Q8_0
  PLE (sha 537fac73…, byte-identical across tiers AND models; PLE is untouched stock per the
  repo's README) into the shard-2 slot, named -00002-of-00002.gguf beside shard 1 (the engine
  discovers shards by naming).
- Pre-boot verification ritual (mandatory, before any full download): (1) repo MANIFEST.tsv at
  the HF root = exact bytes + sha256 per file (curl -sL — resolve URL 302s); (2) range-fetch
  shard-1 header (curl -sL -r 0-67108863; 8 MB overflows on the tokenizer KV) → gguf_kv.py for
  geometry KVs; (3) expert_types.py on the same window → per-block gate/up/down agreement;
  (4) shard-2 → per_layer_token_embd.weight ∈ {IQ4_NL, Q8_0}; shard-1 → confirm blk.40.nextn.*
  (MTP) present. A tier failing any check is SKIPPED, not downloaded-and-discovered-at-boot.
- Log-file rule: the profile's `log` key names the engine log — a candidate profile may point at
  a DIFFERENT file than the live one; read the file the CANDIDATE profile names, or you tail a
  log full of the old model's success and miss the crash. Grep the candidate's log for
  `sfnx: failed` FIRST. Crash-loop vs slow load: crash-loop = repeated `engine started` lines
  with an `sfnx: failed:` between them; slow load = progressive `fnx vram: prosto po …` lines.
- Live sets: /data/flash-next-abl/qwen4-unbound-q4ks/ (Q4_K_S 20.2 GiB — 0 of 10240 experts in
  RAM, ~140–145 tok/s, MTP ~66 %) and qwen4-unbound-q8/ (Q8_0 35.6 GiB, ~112 tok/s). SC117 Q6
  stays fastest (166 tok/s, MTP 92 %) — draft acceptance beats VRAM fit for effective speed.
- Dash: fanctld /brain?set=sc117|unbound-q8|unbound-q4ks (cp brain-<variant>.json →
  q4-profile.json, stop other units, restart strata-q4); /model returns a `variant` field;
  swaps measured 132–162 s warm. Profiles carry "reasoning_effort": "low" (shim steering
  sentence; reasoning ~90 chars vs ~2700 default on rich prompts).

