# Decode & prefill candidates — what's left (recon, nothing tested)

Written 2026-12-03 after a pure-recon pass: AGENT-HANDOFF.md (2026-12-02), all of
`hill-climb/PLAN.md`, `ledger.jsonl`, `THEORY.md`, `OPTIONS-REMAINING.md`, and the engine
source (knob inventory cross-checked against the experiment record). **Nothing in this file
was tested in the round that produced it.** It is the map of every lever not yet exhausted,
ranked, with the evidence each item is priced against.

This file **supersedes `OPTIONS-REMAINING.md`**, which is stale in two places (see §10).

Read AGENT-HANDOFF.md first (boxes, engine model, measurement discipline, identity gates).
This file assumes its contents.

---

## 1. Where the time goes — the numbers every candidate is priced against

### Windows (RTX 3060 Ti, `ik2-tuned` @ `4e9c3903`) — instrumented token (`IK2_TOKPROF`)

| group | shallow ms (%) | deep ms @54k (%) | rate | roofline / status |
|---|---|---|---|---|
| experts (gate_up+down) | 7.78 (26.9) | 7.97 (21.5) | 202–207 GB/s | **closed**: instruction-bound (8.98–10.7 instr/weight; pattern alone sustains 421; ILP/occupancy sweeps flat) |
| dense projections | 6.33 (21.9) | 6.41 (17.3) | GEMV part ~260 GB/s | **closed**: at the practical roofline; ~2.8 ms of the block is shortconv/conv_rec launches beside the GEMVs |
| attention | 2.12 (7.3) | **9.43 (25.4)** | latency-bound / **~103 GB/s** | **open**: 4× below the 421 GB/s the same access pattern reaches in isolation; grows ~0.18 ms per 1,000 tokens → ~18 ms at 100k. The largest off-roofline and growing term |
| routing round trip | 3.13 (10.8) | 3.19 (8.6) | 65 µs/visit, ~1 KB payload | **mostly closed** (exchange is already one 99-byte copy); the surviving sliver is `route_tables`, ~0.5 ms/token, under the bar |
| norms | 2.20 (7.6) | 2.26 (6.1) | 48 launches × 9 KB | **open, never priced**: should be ~0.2 ms — an order of magnitude off |
| LM head | 2.08–2.44 (7.2–7.8) | 2.20 (5.9) | 130–153 GB/s | head GEMV is 318.42 MB/call (Q5_K, mv1 N=201,024 rows); format-arithmetic bound; perfect-kernel ceiling 1.22 ms |
| combine + residual | 0.87 (3.0) | 0.85 (2.3) | — | launch-bound, small |
| embed | 0.03 | 0.04 | — | nothing |
| **residual (wall − sum)** | **4.40 (15.2)** | **4.77 (12.9)** | — | launch gaps, CPU-lane join, sampler, CLI — **partially open** (captured-visit/graph project) |
| wall (instrumented) | 28.92 | 37.11 | | |

Method note from the record: ablation deltas are a **ranking, not a set of costs** (removing a
group changes routing → cache locality; the head's ablation read 5.40 ms vs 2.44 real).
Trust instruments (`IK2_TOKPROF`-style event rings on `g_s`, sum-must-not-exceed-wall),
not ablations, when pricing a new build.

### Lab (GTX 1070, production) — headline

| metric | now | ceiling context |
|---|---|---|
| shallow decode | 23.3 tok/s | ~88% of its two-bus ceiling; serial spine dominates |
| 40k decode | 54.4 ms/token | |
| 100k decode | ~68 ms/token | attention is the growth term here too (AT4 already on) |
| 100k prefill | ~416 s (240 tok/s) | ~53% of the practical compute ceiling (6.85 TFLOPS FFMA → ~456 tok/s at 50%); cuBLAS fp16 at 69% of FFMA peak |

### The ceilings that frame decode

- **Two-bus ceiling (Windows)**: PCIe 24.5 GiB/s (measured DMA) + CPU lane 9.78 GB/s
  (AVX2, all-core; RAM is 42.4 GB/s) → ~36 tok/s ideal split. Measured 26.8–27.1 @131k
  ≈ **75% of ceiling**. Shallow 36.5 tok/s ≈ at ceiling.
- **The serial spine**: route+dense ≈ 18.7 ms/token is nearly half the 37 ms deep token —
  the engine is ~50% serial GPU compute, ~50% overlapped fetch. "Fetch would have to be
  free" to hit the ceiling; that is why launch-gap/routing work prices in ms even though
  the payload is bytes.
- Tier coverage: Windows 375 / lab ~301 of 3,072 expert slots (~12% / ~10%). Hit rate is
  the decode lever the campaign has been riding (cache bias 0.15, promotion, prefetch,
  warm fill).

---

## 2. Decode candidates — ranked by (ceiling gap × likelihood)

### D1. AT4 split-count P sweep — Windows first, then lab
**The record's own open item.** `attn_split_at4_kernel` lost on Windows (+1.35 ms at 54k)
only because the caller hands it P=128 — 128-way partial reduction of 422 keys each. The
lab's 3.26× win was at a different geometry. P is not an env knob today (caller reuses
`attn_decode_mma_blocks`' figure), so this needs a ~5-line env knob (`IK2_AT4_P`), then one
A/B: sweep P ∈ {8, 16, 32, 64, 128} at 54k and 100k, arms rotated, `IK2_ATTPROF`-style
ring to read the attention term directly. Numerics already measured safe (NLL +0.0004,
0 flips of 4,199). **Also sweep on the lab** (AT4 is on there; P was never varied on either
box). Expected: part of the 4× attention gap. Cost: a day.

### D2. Structural deep-attention rewrite (after D1)
9.43 ms at 54k, ~103 GB/s, proven **reduction-bound** — the pattern reaches 421 in
isolation. Design space: two-stage reduction, warp-level partials in registers/smem, P
chosen from nk (this is what D1 calibrates). At the owner's 100k prompts this term is
~18 ms and the largest by far. Do D1 first — it may buy most of it for free. Cost: days.

### D3. Norms — 2.20 ms that should be ~0.2
48 launches × 9 KB, an order of magnitude off roofline. Never priced. Instrument first
(event ring round the two `attn_res_rms`/`loop_gates` launches a visit), then the likely fix
is batching/folding the per-visit norm launches into neighbours (the `IK2_FUSE` family —
see E-candidates). Expected: up to ~2 ms/token, both depths. Cost: instrument + small
kernel work.

### D4. Launch gaps / residual 4.40 ms → captured-visit or graph-with-lane
Priced at 29–32 µs/visit × 48 ≈ 2.7% by the launch-count ceiling, **but** community
counter-evidence (RDNA4: +74% from 8,000 → 2,138 launches/token) says the price deserves
a re-measure with the ExactLoop microbench method before it is believed. Known design
conflict to solve: `IK2_CPU_FRAC>0` forces the host-DMA path (E7 beat the graph by +21%
*pre-lane*); a graph-with-lane design is the actual project. Bit-exact achievable
(launch-count reduction is lossless). Cost: days–weeks. Bar: ≥1 ms demonstrated.

### D5. Warm-profile refresh from accumulated real-chat captures — free, parked
`IK2_POP_OUT` writes a live expert profile at process exit (the lab config has it set;
the lab has served for weeks — the captures are sitting on disk). Explicitly parked at
PLAN.md:263 / :313 as "free, passive; needs the user's real workload accumulated".
Test: merge captures (`merge_profiles.py`), A/B `IK2_WARM` old vs merged, 12× medians.
Expected: tier hit-rate ↑; magnitude unknown until merged. Cost: half a day.

### D6. Shallow attention 2.12 ms at 65 keys — never priced
Latency-bound, not bandwidth. Candidates: fold `prep_qkv_r_fp8` + decode + `gate_mul`
into fewer launches, overlap prep with the previous visit's tail. Instrument first.
Expected: ≤~1 ms shallow. Cost: small.

### D7. CPU-lane throughput — the second bus, never attacked as its own lever
E6 built the lane; the frac sweep found 0.5 optimal (saturates). But the lane's **own**
bandwidth — 9.78 GB/s vs 42.4 GB/s RAM (23%) — was never optimised: AVX2 kernel
micro-tuning, thread affinity/pinning, NUMA, allocator. Every GB/s of lane raises the
two-bus ceiling directly (~36 tok/s ideal today). Also relevant on the lab (i7-7700K,
DDR4, no XMP — see H3). Cost: probe first (q3k_bench harness exists), then kernel work.
Unknown payoff, high ceiling.

### D8. IK2_ELASTIC / IK2_DECAY at depth — benched only shallow
Both measured **neutral at shallow** and deferred by their own verdicts to "deeper /
growing-KV workloads, long mixed conversations" (PLAN.md:420–421). The 100k regime was
never the test bed. Elastic re-lends tier space while hit rate is under target; decay
re-ranks promotion over long conversations. Lossless capacity management. Test: one A/B
each at 100k on the lab's geometry (needs owner downtime — lab is production). Cost:
config + bench round.

### D9. LM head requant Q5_K → Q4_K (lossy — owner authorisation)
The head GEMV is format-arithmetic bound at 130 GB/s; a perfect kernel only reaches
1.22 ms (HEADQ demonstrated 0.064 of it — a new kernel is priced out). The honest lever
is bytes: Q4_K rows cut ~18% of 318 MB **and** free ~0.1 GiB resident VRAM for the tier
(≈ +30 slots ≈ +10% tier coverage). Price the loss with `--score` (top-1 flips, NLL) and
greedy-40. Owner decides with numbers in hand.

### D10. Vocab-subset head — only for constrained/agent decoding
Best case 1.0–1.6 ms/token (bar was 3) and lossy on open text. Viable **only** if the
served workload is tool/agent traffic with a bounded output schema. Parked unless the
owner changes the workload contract.

### D11. N-gram / prompt-lookup speculative drafting — the one untried spec variant
Model-based drafting is **closed** (acceptance 0.30–0.36 vs break-even ~0.65; the DSpark
drafter is the model's own 3-layer block drafter — same weights, already measured). But
**lookup-based drafting was never tried**, and it targets exactly the traffic this server
sees: agent/tool turns that quote the prompt (JSON, schemas, cited context). The verify
infrastructure exists (offload branch handles T>1; adjacent-position pick overlap
measured high — prefill 386 vs decode 1,135 MiB/token). Lossless (verification against
the full model). Test: acceptance probe first — if lookup acceptance <0.4 on real traces,
the lever dies cheap, exactly like the MTP round did. Cost: medium. Payoff: 0 or large.

### D12. routing `route_tables` sliver — under the bar, listed for completeness
Host rebuild of the tier bias table: 11.2 µs/visit ≈ 0.5 ms/token. The round trip is
otherwise closed (99-byte D2H already minimal; sync absorbs host savings). Only reopen
with DROUTE counters if D3/D4 change the visit structure.

---

## 3. Prefill candidates

### P1. 64-row M-block grouped prefill kernel — the known structural lever
Prefill MoE is **M=1 by design** (one token per weight decode): 386 vs 1,135 MiB/token at
decode shows the redundancy. The grouped path caps at 8, the packer window at 64 slots;
a 64-token kernel halves weight decode per row. Skill evidence on other hardware:
**+7% end-to-end prefill, bit-exact**. Rejected only as "3–5 day rewrite", never on
merit. Lab sits at ~53% of its practical compute ceiling; Windows 781 tok/s @102k vs
~1,250 compute ceiling (per OPTIONS-REMAINING — treat as indicative). This is the one
lever that attacks the gap on both boxes. Cost: 3–5 days, prefill only.

### P2. Unlock the tensor-core expert path (`IK2_EXPERT_MMA`) — Windows
The engine already has an mma expert path, **default-on wherever `experts_mma_fits`**:
all three expert tensors NVFP4, C % 64 == 0, F % 64 == 0 (hidden 2304 fits). This
model's mixed expert types (NVFP4 for 32 role-tensors; the rest IQ3_XXS/IQ4_NL/IQ2_S/
IQ2_XS/Q3_K/Q5_K) keep most experts on the row-dot kernels. Never benched here (zero
PLAN hits). The lever is a **model-side requant** (unify expert tensors to NVFP4 — a
lossy trade, §4) which switches expert compute onto tensor cores for the window/resident
paths (prefill-side payoff on sm_86; decode T=1 wastes mma rows). Step 0 before anything:
confirm which role-tensors fit today and whether the mma branch actually fires on this
build. Cost: probe cheap; requant + A/B medium.

### P3. dp4a int8 prefill GEMM — second attempt, lab — only with a credible kernel design
Closed by gate at **0.87× (bar 1.4×)** — but the first cut ran at **15% of dp4a's own
peak**, i.e. it was a bad kernel, not a proven platform wall. cuBLAS fp16 sits at 69% of
the FFMA peak, so the only way past the compute ceiling on sm_61 is a dp4a kernel that
reaches a real fraction of its peak. A negative result is already on file — do not rerun
without a materially better design (tile/blocked layouts, dp4a-friendly quantisation
aligned to 4-lane dots). fp8 is a genuine platform wall (no fp8 MMA on sm_86/61) — do
not touch.

### P4. Prefill chunk / TTFT trade — already tuned, listed only to close it
Lab ships `--chunk 4096` (chosen by sweep; chunk-4096-for-live closed at −12.5% decode).
SC_MB=512 / A0 / PVSK=4 shipped on the lab. The remaining TTFT floor for cache-missing
prompts is physics (~0.4 s for a 96-token fresh prompt; prefix-cache hits are 4–5 ms).

### P5. Lab prefill attention micro — closed by measurement, do not reopen
Unpack 6.83 s @ 227 GB/s (89% of floor); softmax 38.4 s @ 172 GB/s; the fp16 score row
(199 KB) cannot fit the 48 KB sm_61 cap; the flash kernel needs 88 KB. PV split-K already
at 4,524 GFLOPS (was 1,484). Nothing left at this granularity on Pascal.

---

## 4. Model/quant trades — all lossy, owner authorisation with numbers in hand

| # | trade | status | note |
|---|---|---|---|
| Q1 | **Expert-only requant to GGML-native blocks (Q4_K/Q5_K)** | untested hypothesis | Experts are *instruction*-bound at 202–207 GB/s of 448 peak — bandwidth slack is 2.2×. Trading bytes (~+40–75%) for fewer decode instructions/weight could win where the full UD-Q4_K_M swap (lab: −4.6%) was judged. One Windows A/B decides; requant tooling required |
| Q2 | UD-Q4_K_M full swap on Windows | lab A/B exists (−4.6%), Windows never ran | The file is on disk, sha-verified 16.6 GB. One 12-median A/B. Low prior after the lab result, but Ampere's NVFP4 LUT decode is a different regime |
| Q3 | Unify expert tensors to NVFP4 → unlock P2 | untested | see P2 |
| Q4 | LM head Q5_K → Q4_K | untested | see D9 |
| Q5 | KV 4-bit capacity via **quality-metric acceptance** | the record's own named OPEN PATH (PLAN.md:496) | Token-exactness kills every KV4 form (knife-edge argmax; K8V4 = 3.6× slower prefill on lab). Swapping the gate for PPL/needle-recall reopens 1.26–1.75 GiB. Owner's call, labelled lossy |

Never enable a lossy knob yourself; defaults stay off.

---

## 5. Engine capabilities present but never benched (zero PLAN records)

- **E1. `IK2_EP` / `IK2_TP` two-GPU expert parallelism** — `--gpus 2` + env; EP deals
  each layer's experts across both cards (two PCIe links, two tiers); TP holds half of
  every expert on each. The engine warns "outside the preview" and needs `run_anyway`.
  Zero code; a second card + slot + PSU. This is the hardware path with engine support
  already shipped — see H1.
- **E2. `IK2_FUSE`** — combine + short conv + residual as one launch; default off,
  unbenched. Belongs to the D3/D4 launch-gap family; fold into that project rather than
  benching alone.
- **E3. `IK2_EXPERT_MMA` / `IK2_EXPERT_MMA_SPLIT`** — see P2. Probe before promoting.

---

## 6. System & hardware (ceiling-breakers)

- **H1. Second GPU via EP/TP (E1)** or a **12–16 GB card** — the only levers that change
  the ceiling itself. Tier coverage is the decode lever the whole campaign rides; a tier
  that triples ends the offload problem. Strata-fork scaling predicts ~25 tok/s+ on the
  lab class. Prefer Gen4/Gen5 link (offload is link-bound).
- **H2. WDDM → Linux on the Windows box** — a system explorer measured **+20–30% for
  H2D-heavy MoE offload (WDDM tax)**; skill gotchas concur. TCC/RBAR are dead on a
  GeForce 3060 Ti; dual-boot/WSL2 is the only route. Heavy, but the measured prior is the
  largest single number in this file. The lab box is already Linux — a same-GPU-class
  Linux bench would falsify/confirm cheaply before anyone dual-boots.
- **H3. Lab RAM** — production i7-7700K runs DDR4 **with XMP off**; the CPU lane (one of
  the lab's two buses, 9.78 GB/s) reads host RAM at 42.4 GB/s. Enabling XMP raises the
  lane's ceiling. Production box — owner's call, schedule downtime.
- **H4. Room reserve** — Windows `IK2_ROOM_MB=512` was the 0-free-VRAM stall fix; the lab
  never needed it (256 fine, 128 ≈ noise). Only revisit if a lever changes VRAM balance
  (e.g. Q4/D9 free memory; P2 changes residency).

---

## 7. Speculative decoding — closed forms, for the record

Closed: quantized MTP drafter (drafter is 4–5% of step cost; quantization only lowers
acceptance), BF16 drafter (0.353 vs 0.363), DSpark (= the same official 3-layer drafter,
measured at source precision). Break-even arithmetic: at w2 even a **zero-cost perfect**
drafter needs acceptance ~0.65; measured 0.30–0.36. The only live variant is D11
(n-gram/lookup), because its acceptance profile is workload-dependent, not model-dependent.

---

## 8. Closed doors — do not re-run without new evidence

KV 4-bit in every form (token-exactness at knife-edge argmax; kept as `IK2_KV4*` options,
default off) · fp8 prefill GEMM (platform wall: no fp8 MMA on sm_86/sm_61) · UD-Q4_K_M on
the **lab** (−4.6%) · Quest page-bounded sparse attention (0.0009% of pages skippable at
100k) · vocab subset for open text · `IK2_TIER_ORDER=layers` (−27%) · dense-projection
micro (at roofline; treat future claims as suspect) · expert instruction count EXPC
(converts 1:1 at issue floor, nothing to win) · expert load-shape EXPD (the 54 GB/s was
an accounting artefact; 202–207 GB/s real, pattern ceiling 421, ILP flat 1–8) · AT4 at
P=128 on Windows · AT4 smem staging (+9.7% slower) · routing device-table build (99-byte
exchange already minimal) · launch fusion as priced (11 µs/visit ceiling) ·
graph-vs-host-DMA (E7 settled: host +21%) · prefetch/prediction (WiSP + own) · early-exit
loops · skip-tail beyond 4 · cache bias beyond 0.15 · CPU_FRAC beyond 0.5 (saturates) ·
pool2 (−4.3%) · DPACK (−36% lab) · DCBATCH (no-op) · 8-warp tiling (falsified both
arches) · lab prefill micro (§P5) · model-based drafting (§7) · `IK2_E4LUT` on Pascal
(−4%, lab pins 0; byte-identical anyway) · `IK2_STALE` (−0.5% noise-negative in the old
17.5 tok/s regime — regime has changed; only worth revisiting bundled with D3/D4) ·
`IK2_SYNC_KILL`, `IK2_VWEIGHT`, UP_TUNE (all ≈0 in the E6-era arms).

---

## 9. Measurement discipline — the parts that most often bite

1. Medians of ≥6, controls bracketed **and rotated**; accept beyond ±1.3%; re-run
   surprises. The Windows box swings ±5–10% whole-session (an 11% session drift is on
   the record) — never compare numbers across sessions.
2. Prove enablement from `/proc/<engine>/environ` (lab) or config + behaviour (Windows);
   `--serve` prints no knob banners.
3. `--tokens` splits on **commas only**; `--score` needs its own `@file`; identity gates
   run with `IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0` (the lane is
   timing-driven and non-reproducible otherwise).
4. nsys is dead on the Windows box — use temporary cudaEvent rings on `g_s`, always
   reverted, with a sum-exceeds-wall check (a stream-0 ring once reported 46.7 ms against
   a 35.9 ms wall).
5. Ablation deltas are rankings, not costs (see §1 note). Instrument before pricing.
6. One change per experiment, own config file, derived from current best.
7. Never touch the lab while it serves without owner-approved downtime; kernel-test
   rounds cost ~44 min of it.
8. Lossy trades: owner authorisation with numbers in hand. Never enable one yourself.

---

## 10. Stale-document warning + suggested attack order

`OPTIONS-REMAINING.md` (older round) is superseded: its item 3 (UD-Q4_K_M "never
benched") has since been lab-benched (−4.6%); its item 7 (int8/fp8 prefill "untried")
has since gate-failed at 0.87×; its "graph-path re-test" framing predates the E7/E6
settlement. This file is the current map.

Suggested order when work is authorised (decode): **D1 (P sweep)** → **D3 (norms)** →
**D5 (profile refresh, free)** → **D2 (attention rewrite, informed by D1)** → **D4
re-price**. Prefill: **P1** is the structural item; P2's Step-0 probe is cheap and
parallelisable. D11 (lookup drafting) is a cheap acceptance probe worth running early
because it dies fast. Owner-decision items (Q1–Q5, D9/D10, H1–H3) can be priced in
parallel but never enabled unilaterally.

Debt owed (not levers): measure real device-copy bandwidth + large-GEMM TFLOPS on the
3060 Ti (ceilings currently use link numbers); needle run at ~100% context depth (only
51k was done); concurrent full-length soak is N/A while single-user.
