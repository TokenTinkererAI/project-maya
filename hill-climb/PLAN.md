# Inkling-2-Mini UD-Q3_K_XL hill-climb â€” RTX 3060 Ti 8 GB

## Lab port (GTX 1070, Pascal sm_61, 2026-11-22)

Port via STRATA_IK2_PASCAL: ik2_kernels.cu :924 guard `#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)`, mma884 shuffle+fmaf emulation :1082-1152, ik2_off.cu lane_pause spin (no __nanosleep on Pascal), ik2_main.cu :4685 device admission under MAYA_IK2_PASCAL, CMakeLists :899 option (default OFF). CUDA 12.8 at /opt/cuda-12.8 + g++-14 (13.4 can't target Pascal). ik2_kernels_test ALL PASSED on the 1070 (emulated mma, attn_flash skipped by design).

Bench env: ~/maya, model /home/lab/lab/inkling/models/Inkling-2-Mini-UD-Q3_K_XL.gguf, ctx 16384, IK2_KV=fp8, WARM=natural profile, ROOM_MB=64, bench tokens as Windows. Build: cmake -DSTRATA_ENABLE_CUDA=ON -DSTRATA_IK2_PASCAL=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=/opt/cuda-12.8/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14.

### Lane-on result (18 replicates, bench2 ctrl arms contaminated â€” env var leaked into all arms, so all 18 runs were IK2_CPU_FRAC=0.5): generation 18.31-18.49 â†’ median 18.40 tok/s Â±0.5%; tier 1201 slots / 4.6 GiB; cache ~87k hits / ~11k misses (~88% tier hit at 16K); lane split 0.35-0.50 of misses, 75 MiB/token offloaded, 0.32 ms/visit; prompt 22.7-23.2 tok/s. vs abandoned llama.cpp attempt: 12.3 t/s @16K â†’ +49%. No slot deaths, coherent, 18 clean exits. TRUE lane-off control pending (bench-nolane, env -u).

## E11 RESULT

### E11 width-long probe (2026-11-22, user question: dspark uses longer lengths)

Widths 5/6/7 with the Q3_K GGUF drafter, 16K ctx, live decode env + IK2_DRAFT_OFF=1, 2Ã— --gen 256 each (log e11-width-long.log): w5 12.73/13.51 tok/s (verify 142-143 ms), w6 11.81/12.36 (160-161 ms), w7 10.95/10.74 (177-181 ms) â€” monotonic decline. Acceptance by position (w5 histogram 59 34 21 11 5 0 0 0): positions 5+ accepted ~5 of ~125 windows; tok/step flat ~2.0 at all widths; each extra position â‰ˆ +18-20 ms verify for ~zero return. Optimum stays width 2 (17.0-17.4, E10 probe), 2Ã— under plain decode 33.7. DSpark's long-window design assumes a RESIDENT target (verify = compute only); on the offload path every position pays full PCIe. Engine's adaptive SpecCtl (decay 0.85) already converges toward short windows â€” E11 default-mode 15.4 vs pinned w5 ~13. Long-window lever CLOSED. (2026-11-22): quantized drafter capability â€” DONE (user request; economics unchanged)

User asked for the capability despite the proven negative (@E10/@b33@: drafting 2.3Ã— slower on offload, acceptance ~0.30).

- **Q3_K dspark GGUF built**: llama-quantize (vendored third_party/llama.cpp @3cf03257f, `tools/quantize/main.cpp`, CPU build) quantized the sha-verified unsloth BF16 dspark GGUF (606.4 MiB, 16 BPW) â†’ `C:\LLM models\Maya-data\models\inkling-2-mini\dspark-Inkling-2-Mini-Q3_K.gguf` (142.6 MiB weights, 3.76 BPW; 1 F16 fallback tensor `dspark_fuse` [4,4]). Tensor mix: Q3_KÃ—21, Q4_KÃ—7, Q5_KÃ—2, F32Ã—23 (norms/biases/mask), F16Ã—1; embeddings + LM head remain borrowed from target. Identity vs mtp.safetensors verified by content (norms max abs diff 0.0 under correct name pairing).
- **Engine GGUF-drafter support** (ik2_draft.cu): gg_open header reader :169, WMat blocks-or-BF16 :283, gemm_q :448 (activation widened to FP16 once per 512-row chunk â†’ k::decode_f16 â†’ existing FP16 GEMM; weights NEVER dequantized on device â€” blocks stay blocks), load_gguf :559 (GGUF names, gate+up concat gate-first, markov_w1 decoded once to BF16 for rnn_inputs row gathers), dispatch :730 (*.gguf â†’ load_gguf); ik2_main.cu :5667 ON-only stats line. Safetensors path untouched.
- **Gates**: BF16 regression 40-token greedy byte-identical prefix vs pre-change binary (fc, mtp.safetensors, IK2_DRAFT_OFF=1, ctx 16384) âœ”; Release rebuilt + re-copied (Releaseâ†’build gotcha); pre-df backup untouched.
- **Numbers (ctx 16384, IK2_DRAFT_OFF=1, gen 256)**: Q3_K drafter 437 MiB resident (BF16 809) â†’ tier 594 slots/2.3 GiB (BF16 499/2.0); drafting 15.38 tok/s (BF16 14.27); acceptance/drafted token 0.363 (BF16 0.353 â€” no material loss, slightly better within noise); coherent output; no slot deaths/OOM. Orchestrator spot (gen 64): loads, drafts, exits 0 â€” warm-in dominated short run as expected.
- **Verdict**: capability works â€” quantized drafter is smaller AND slightly faster while drafting, and the freed 372 MiB buys 95 tier slots. Drafting still loses to plain decode (~33.7) on the offload path; unchanged conclusion, now with the option usable on any GGUF drafter. Live config unchanged (no --draft).

## v1.1.74 comparison (2026-11-22): stock loses on this PC; our tree stays best

Cloned to `C:\LLM models\project-maya-new` (v1.1.74, 861e211/e8d4f29), built stock Release (BUILD_EXIT 0). Headline upstream changes: experts-out-before-cache + KV lending at long ctx; own offload CPU lane with 'decode mode: lane parity' auto-split; Windows officially supported; Answers at once (resident). Q3_K_XL still unsupported upstream (our kernels remain ours alone).

Q4_K_XL@131K bench, 6Ã— --gen 256, log newvsours.log:
- A stock defaults: FAILS AT LOAD (experts-not-held could not be pinned; no bench ran).
- B stock + our env knobs (KV fp8, WARM natural, ROOM 64, POP_OUT live): tier 439/1.8 GiB, prefill 38 tok/s, then `expert cache: no slot free` EVERY run â€” the E9 pool-floor bug (pmin=0, one-slot pool) is still upstream. Lane parity measured 495 us/visit with lane vs 814 without, tier 49% of profile picks â€” never got to decode.
- C ours full env: 27.4 tok/s median (27.11-27.61). D ours no-frac: 20.5.
- Verdict: our tuned v1.1.73 tree wins by default; stock 1.74 cannot complete one decode here. Our patch saved at hill-climb\our-v1173-tuned.patch (12 files, +1614).
- Open question: upstream's lane-parity system + KV lending may beat our E6/E9 once the pool-floor fix is applied â€” port direction (our fixes onto 1.74) pending user decision.

### Fixed-stock re-bench (2026-11-22, pool-floor fix ported to the clone; log new-fixed-q4.log)

Minimal fix ported by orchestrator to `project-maya-new\src\ik2\ik2_main.cu` (13-line delta): kPoolFloor=8 in EC::init (`pmin[p]=min(max(min_base,8),pmax[p])` + budget-guard die) and lazy retry 2â†’6. BUILD_EXIT=0.

Arm E â€” fixed stock, arm-B env exactly (no IK2_CPU_FRAC; upstream lane parity left to itself), Q4_K_XL@131K, 6Ã— --gen 256:
- Decode 19.73/19.98/20.06/20.02/19.89/19.94 â†’ **median 19.98 tok/s** (Â±0.8% tight, no slot deaths â€” fix holds in anger).
- Lane parity engaged: 10 avx2 threads, expert 155/206 Âµs CPU vs 172/324 over bus; calibration printed ~495 Âµs/visit with lane vs ~817 without; tier 433/1.8 GiB at 49% profile coverage; decode = CUDA-graph path ('resident path's launches, a CUDA graph each'). Prefill 37.5-38.0 tok/s.
- vs our tree arm C (same model/env semantics + IK2_CPU_FRAC 0.5): **27.4 tok/s â†’ our v1.1.73 tree wins by +37%** even against FIXED 1.74 machinery.
- Verdict: upstream's lane-parity + graph decode loses to our host-DMA + E9 adaptive CPU lane on this 8 GB card (their per-visit lane estimate ~495 Âµs vs actual ~1.04 ms/visit at 20 tok/s). Port direction CLOSED: keep our tree as the working engine; `project-maya-new` stays as a reference clone with the pool-floor fix in its tree. Revisit only if a future release changes the graph/laneparity architecture or reworks EC::init upstream.

## PREFILL PHASE (2026-11-22, opened after decode settled at ~29.7)

Targets: prefill tok/s at real prompt lengths; short-prompt TTFT secondary; decode env FIXED (IK2_UNSUPPORTED=1, IK2_KV=fp8, WARM natural profile, ROOM 64, POP_OUT live.bin, CPU_FRAC 0.5); 131072 ctx stays.

### Baselines (6Ã— --gen 8, fresh process each; make_prefill_prompts.py built natural 512/2048/8192-token prompts from docs text; bench-prefill.ps1)
- 22-token (decode bench prompt): 42-44 tok/s, 2211 misses, 8.4 GiB â€” fetch-dominated single pass (~0.34 s of 0.55 s).
- 512: **~457 tok/s** (444-465), 4112 misses, 15.8 GiB, ~1.12 s.
- 2048: **~1011 tok/s** (985-1030), 4528 misses, 17.4 GiB, ~2.03 s (experts 0.40 s, uploads 0.01).
- 8192: first attempt failed (45 KB command line > Windows limit) â€” engine supports `--tokens @FILE` (ik2_main.cu:4674).

### Structural facts (code-verified)
- Offload prefill = token-major chunk loop (:6695, forwardâ†’exec grouped-GEMM chunk branch); layer-major super-chunk (forward_prefill_sup) needs T_sup>0 â†’ â‰¥20 GiB free VRAM (:5633) â†’ OFF on 8 GB. IK2_SUP dead here.
- prefetch_layer returns immediately on g_off (:1807) â†’ IK2_PF_P irrelevant on this path.
- Per-chunk pick-union fetches essentially ALL experts once (17.4 GiB per 2048-chunk, content-independent) â†’ n-chunk prompt refetches nÃ—.
- CPU lane (IK2_CPU_FRAC) lives in the S<=64 token path (:3885) â†’ NOT engaged at prefill (S=TÂ·Kâ‰«64); grouped branch :3855-3883 runs GPU-only. **CORRECTED during P1 control run**: first c2048-a log shows the lane DOES engage at prefill with frac 0.5 (7 threads, 752 experts computed, **629 waited for**, 0.51 ms/visit, `cpu lane split: 0.50 â€¦ 2.95 experts a visit`) â€” the E9 adaptive split sits in the shared exec offload branch. Possible prefill regression source (GPU waits on late CPU experts). Isolate after P1 arms with a frac-0 arm at 8192.
- Compute ceiling empirically ~1000+ tok/s at 2048 (34 GFLOP/token Ã— 1011 â‰ˆ 34 TFLOPS effective â€” fp16 tensor fast paths); fetch floor at 2048: 17.4 GiB Ã· 24.5 GiB/s â‰ˆ 0.71 s.

### Planned levers (one change each)
- P1: --chunk 2048â†’8192 at 8192-token prompt: one 17.4 GiB union fetch instead of 4 (~2.1 s of ~8 s). Watch VRAM (Tm buffers + sliding KV window+chunk â‰ˆ +90 MiB fp8) for OOM/slot deaths.
- P2: short-prompt TTFT (22-512 tok): profile-weighted prefill prefetch (predict union from W.use before routing sync) â€” offload analogue of prefetch_layer, est âˆ’0.1-0.3 s.
- P3 (speculative): CPU-lane extension to prefill union â€” RAM-side compute â‰ˆ saved fetch time, likely a wash; only if P1/P2 leave fetch critical.

### P1 A/B result (8192-token prompt, 6Ã— each, chunk sweep)
- ctrl-a (chunk 2048): 1001.6-1045.4 â†’ median 1032; ctrl-b: 1016.5-1062.1 â†’ median 1056 (drift +2.3%).
- candidate (chunk 8192): 744.1, 1225.0, 1270.9, 1265.3, 1048.4, 811.4 â†’ median 1137 (+8-10% vs ctrls) â€” mechanism PROVEN: copied 69.7 â†’ 23.1 GiB, experts 1.55 â†’ 0.6-0.9 s, tier hits 5112â†’61 (big-chunk pass evicts tier), but **variance Â±25% disqualifies clean accept**; suspected CPU-lane contention at prefill (629 waits seen in ctrl).
- Isolation arms DONE (sh_203a8fed0001auMXEG68iiV75q): **lane OFF does NOT fix the variance â€” chunk 8192 itself is the problem.**
  - n2048 (chunk 2048, lane off): 1059.9/1059.8/1059.2/1024.5/1008.9/1017.6 â†’ median ~1021, Â±2.5% tight. Lane neutral at prefill/2048 (â‰ˆ lane-on ctrls 1032/1056).
  - n8192 (chunk 8192, lane off): 818.7/747.6/758.7/754.9/840.5/1181.8 â†’ median ~789, Â±25% persists.
  - **Structural find**: chunk 8192 collapses the tier to 32 experts / 0.1 GiB (vs 488 / 1.9 GiB) â€” chunk-scaled activation+KV buffers eat ~1.8 GiB of fr. Lane-on 8192 looked better (1137) only because the CPU lane covers the collapsed tier.
  - **Fetch dedup is real but compute-bound wall**: 23.1 vs 69.7 GiB copied, experts 0.6-1.2 s of 7-11 s total â€” long-prompt prefill is dense+attention compute-bound; saved fetch doesn't reach the wall clock.
  - Chunk 8192 REJECTED at lane-off (789 vs 1021). Middle arm chunk 4096 (2 fetch passes, ~half the tier shrink) benched before final P1 verdict.

### P1 FINAL VERDICT â€” chunk lever REJECTED for live config (prefill/decode tradeoff)

### P2 RESULT â€” REJECTED (2026-11-22)

IK2_PF_OFF implemented (ik2_main.cu only: g_pf_off/g_pf_n/g_pf_next_l :717-727, staged-slot consume :2008-2026, layer-ahead prefetch round :2033-2064, ring raise IK2_PF_SLOTS default 32 at :5810-5817). Default-off byte-identical to pre-df exe âœ” (40-token greedy). ON-mode results kill the lever:

- 22-token: 34.5 vs 40.5 tok/s off (âˆ’15%); copied 10.0 vs 6.3 GiB (+59%, stats: 1152 copies, 65.4% wasted).
- 512-token: 433.2 vs 449.0 (âˆ’3.5%); 17.1 vs 15.8 GiB.
- Decode regression: 27.0 vs 28.6 (âˆ’5.6%) â€” 32-slot ring took ~0.6 GiB from the tier (356 vs 440 slots).
- ON coherence FAILS at --gen 64 (text prefix diverges from drafting-off run) â€” staged-slot reuse hazard in core-layer repeat visits; not shippable even if speed had worked.

Why the max(fetch, compute) model was wrong: the 16-slot ring already pipelines a visit's fetch against its expert GEMMs â€” link idle is only the inter-visit gap (~4.4 of 11.5 ms/visit at T=22 â‰ˆ â‰¤4% of prompt wall). Staged bytes are waste at chunk scale (union â‰ˆ all experts; lowest-id choice is a bad pick proxy). The prefetch pays for staging out of the tier it tries to save. If ever revisited: no ring growth (stage â‰¤ st.nâˆ’8), rank by W.use, strict re-resolve rule â€” ceiling remains the inter-visit gap; not worth a round.

Verdict: IK2_PF_OFF stays default-off (inert). No config change. P1 chunk lever remains CLI-only conditional. Prefill phase closes at baseline: 22-tok 42-44 / 512-tok 457 / 2048-tok ~1011 / 8K ~1045 tok/s; long-prompt prefill is dense+attention compute-bound (34 TFLOPS effective), short-prompt is single-fetch-pass bound. P3 (CPU-lane prefill extension) dead per compute-bound wall.

## P2 (2026-11-22, dispatched): layer-ahead prefill prefetch (IK2_PF_OFF)

Rationale: at chunk scale the per-layer pick union â‰ˆ ALL experts (TÃ—K=176 picks vs E=128 at T=22) â†’ layer l+1's non-tier experts are needed with near-certainty; overlap fetch(l+1) with compute(l). Exec prefill serializes routeâ†’syncâ†’fetchâ†’compute per visit today (22-tok: 0.34 s fetch of 0.55 s; 512-tok: 15.8 GiB of 1.12 s). Est 22-tok 42-44 â†’ 55+ tok/s, 512-tok 457 â†’ 600+ (toward max(fetch, compute)). Dispatched to fixer (same session as E5-B/E6/E9/E10 machinery): env IK2_PF_OFF default 0 byte-identical; prefill branch only; ring/tag/used consume-don't-recopy; ring may be raised when ON (env-gated alloc); CPU-lane double-compute exclusion; gates = default-off byte-identical, prefill spots (22-tok vs 42-44, 512-tok via @prefill-tokens-512.txt vs 457), decode spot vs 29.7, no deaths, copied-GiB not 2Ã—, ON-only stats line. Orchestrator A/Bs after.

- Chunk 4096 prefill A/B (8192-token prompt, lane on, all 6Ã— arms): fresh ctrl 1044.5 (1020-1060), candidate arms 1318.7 + 1320.3 (1252-1332, Â±3%) â†’ +26% prefill, mechanism confirmed (40.5 vs 69.7 GiB, 2 passes vs 4, tier 1.0 GiB intact).
- BUT decode A/B (interleaved ctrl/c4096/ctrl, 3Ã— each, gen 256): ctrl 30.14/29.81, c4096 **26.37** (âˆ’12.5%) â€” `--chunk` scales activation buffers at INIT, permanently shrinking the tier (250 slots vs 488) for every request, including short-prompt decode. Cache hit rate 67.7% â†’ 51.8%.
- Decision: decode is the primary metric; global chunk change = net loss for chat workloads. NO live-config change. CLI-only conditional lever: `--chunk 4096` for one-shot long-document ingestion runs (~1320 vs ~1045 tok/s at 8K prompts).
- Chunk 8192 stays REJECTED (tier collapse to 32 slots, Â±25% variance, slower lane-off).

### E10 width probe (2026-11-22): drafter-precision levers (user proposals) closed

User proposed (a) quantized MTP drafter (Q3_K) to shrink resident cost, (b) DFlash drafter, same logic. Probe: 16K ctx, live decode env + IK2_DRAFT_OFF=1, mtp.safetensors, --gen 256 Ã—2 per width (log e10-width-probe.log):
- Width 2: 1.56-1.59 tok/step, drafting 4.6-5.2 ms, verify 85-89 ms â†’ 17.0-17.4 tok/s. Width 3: 1.83 tok/step, verify 105 ms â†’ 16.7 tok/s. (Width 4 earlier: 1.95 tok/step, 127 ms â†’ 14.7.)
- Acceptance ~0.30 at EVERY width (w2 histogram 64 96 = 96/160 steps accepted 1 of 2). Not width-limited â€” it is the drafterâ†”Q3-target rejection rate on natural text.
- Arithmetic: at w2, even a zero-cost perfect drafter gives 3 tok / ~90 ms â‰ˆ 33 tok/s = break-even vs drafting-off 33.7 (16K). Break-even needs acceptance ~0.65; measured 0.30.
- Verdict (a) quantized MTP drafter: NEGATIVE â€” drafter is 4-5% of step cost; quantization can only lower acceptance (noise alignment explains â‰¤ a few points of the 70% rejections); ceiling even at perfection is break-even. Not built.
- Verdict (b) DFlash: N/A â€” DFlash2 is Anbeeld's GLM-5.3-only drafter (CHANGELOG: upstream measured MTP faster everywhere); no Inkling-2-Mini drafter exists.
- Verdict (c) DSpark (user follow-up, 2026-11-22, pointing at unsloth/Inkling-2-Mini-GGUF `dspark/`): **SAME DRAFTER ALREADY TESTED.** Per unsloth's dspark README: "DSpark drafter modules converted from Inkling 2 Mini's own 3-layer block drafter (`mtp.safetensors`, block size 8)" â€” a GGUF format conversion of the identical weights for llama.cpp (`--spec-type draft-dspark`); maya-ik2 loads the original safetensors directly (ik2_draft.hpp: "maya-ik2's drafter: Inkling 2's DSpark draft model (the official checkpoint'sâ€¦)", borrows target LM head, taps looped layers â€” same design llama.cpp uses). The width probe above therefore measured DSpark at its best precision (BF16 source): acceptance ~0.30 at every width. The repo's Q8_0 conversion (worst 0.62% RMSE on projections) can only match or lower it. Lever closed without new work.
- Side observation: at 16K ctx the drafter fits fine (0.96 GiB resident + tier 494/2.0 GiB intact) â€” the 131K capacity wall is separate and moot.

### E10 RESULT â€” REJECTED (lever does not pay; abort rule fired, code stays default-off)

Fixer round-1 delivered a mechanically complete port (`IK2_DRAFT_OFF`, default 0 byte-identical: 40-token greedy vs pre-df exe âœ”). Spot-checked myself: spec_loop gate :6765 (drafter + g_fast||g_draft_off, loaded-but-unusable drafter decodes plainly) and floor-fits-budget guard :966-977 (NOTE + g_draft_off=false + floor back to 8).

- **Acceptance 0.32 per drafted token** (abort threshold 0.4): 65 windows, 1.95 tok/step, accepted histogram 30/15/12/8/0 (of 4 drafts) â€” real acceptances, healthy shape, but low.
- **Window byte cost ~3Ã— a token's picks-union** (worse than the 1.5-2Ã— prefill-overlap estimate): drafting 5.6 ms + verifying 127 ms/step â†’ **14.74 vs 33.70 tok/s** (16K ctx, width 4) = 2.3Ã— SLOWER.
- **At the live 131K ctx the drafter cannot run at all**: drafter 1.22 GiB + FP16 head copy 0.92 + KV fp8 2.23 + dense 0.9 â†’ tier budget 0.00 GiB â†’ NOTE fallback to plain decode (9.02 tok/s spot, 32-slot tier). Head copy added at :5585-5590 (offload layout keeps GGUF-block head).
- Divergence at 16K: coherent, prefix path diverges from plain greedy as disclosed (T>1 numerics ~1e-5).
- **Future revisit path (recorded, not done)**: (1) avoid the 0.92 GiB FP16 head copy (fold from GGUF blocks in place), (2) cut window byte cost (pick union ~3Ã— a token's). Acceptance must reach ~0.6+ AND window cost ~1.5Ã— before drafting pays on 8 GB. Resident-path drafting (24+ GB card) remains the clean unlock.

## E10 (2026-11-22, dispatched): MTP drafting on the offload path (IK2_DRAFT_OFF)

User question: give away expert slots to run mtp speculative drafting? Resident gate blocks it (:5041 â€” drafting needs every expert in VRAM), but a port is feasible: exec offload branch already handles T>1 (prefill), adjacent-position pick overlap measured high (prefill 386 vs decode 1135 MiB/token), host-path syncs amortize per STEP. Est +30-60% if MTP acceptance 0.6-0.75; drafter resident 0.64 GiB â†’ tier auto-shrinks (~-4-6% base). Risks: acceptance on Q3 target unknown (E5-B lesson: intra-token prediction weak â€” but MTP is the model predicting itself); T>1 numerics ~1e-5 off (engine warns at :2851) â†’ greedy may occasionally diverge, disclosed not hidden; same-visit slot pinning S=TÂ·K (pool floor 8 may need drafting-only raise).

Dispatched: env IK2_DRAFT_OFF=1 gates drafter load (before tier budget) + verify window through exec offload branch + taps wiring + SpecCtl reuse. Gates: default-off byte-identical; ON run reports acceptance â€” if <0.4/drafted token the lever dies cheap (code stays default-off). Orchestrator A/B after.

### E9 A/B results (7 arms, bench-e9.ps1, 6Ã— --gen 256 @131K, medians)

- Q3 ctrl-a 23.49 / ctrl-b 24.05 (lane off); **Q3 f05 (adaptive cap 0.5) 29.70** â€” +23-27% over controls, split held at cap; queue 0.34-0.60 ms vs link 0.59-1.05 ms â†’ CPU lane has slack at cap 0.5 â†’ extra arms q3-f075/q3-f09 launched to see if EMA finds a better share above 0.5 (static 0.75 collapsed to 22.18 in E6; adaptive should back off).
- Q4M ctrl 21.52/21.53 (131K CLEAN â€” pool-floor fix verified in anger); **Q4M f05 28.12 (link-bound at cap); Q4M f075 28.55** â€” EMA settled 0.59-0.75 exactly at queue/link balance â†’ adaptive split works as designed.
- Model-swap verdict pending q3-f075/f09: Q3 f05 29.70 vs Q4M f075 28.55 â†’ Q3 leads decode by ~4% (Q4M quality advantage stands, user's rule was swap-only-if-decodes-wins).

### E9 VERDICT (2026-11-22)

- **Extra arms**: q3-f075 median **29.45** (EMA 0.50-0.68), q3-f09 median **29.47** (EMA 0.55-0.73) â€” all Q3 caps 0.5/0.75/0.9 within Â±1.3% of each other; **static 0.75 collapse (22.18) is gone** â€” adaptive split delivers robustness, not speed. Live config keeps IK2_CPU_FRAC=0.5 (best arm 29.70, lowest thread pressure under desktop load).
- **Lever 1 (hand AVX2 kernels): NEGATIVE** â€” ggml auto-vectorized loop already at parity; left unwired behind IK2_CPU_BENCH=1.
- **Lever 5 (Q4_K_M): NO SWAP** â€” Q4M best 28.55 vs Q3 29.70 (âˆ’4%); per user rule swap only if decode wins. Q4_K_M stays downloaded+verified on disk; slot-death fix (pool floor 8) makes ANY Q4 usable at full context. Q4_K_M = quality-first option (+~1 GB VRAM/RAM, âˆ’4% decode).
- Net live-config change from E9: **none** (same env, same model). Session best remains ~29.5-30.1 CLI decode.
- Remaining ranked levers: thread-budget knob (deferred by user), live-profile swap (deferred; file exists), RAM XMP/3600 (+6-12%, BIOS-side), 12+ GB card (ceiling breaker).

## E9 (2026-11-22, dispatched): Q4@131K slot-death fix + CPU-lane round-2 (user-greenlit)

## E9 round-1 (fixer): Task A pool-floor fix + Task B lane round-2 â€” all gates green, A/B launched

### Task A â€” Q4@131K slot-death ROOT CAUSE + fix
- Cause: EC::init tier_only sizing (pmin=0) left pool 1 = ONE slot for 4 layers (Q4_K_XL@131K); a visit pins up to S=TÂ·K=8 slots of its pool at the same tick; evict skips used>=t â†’ second same-visit miss deadlocks (`no slot free`). Not the staging ring.
- Fix (ik2_main.cu): kPoolFloor=8 at :952-958 (every pool keeps â‰¥8 slots; value-based sizing fills the rest); lazy-copy retry 2â†’6 passes (:867-876); die prints pool diagnostics (:890-900). Q3 pools already â‰¥8 â†’ sizing byte-for-byte unchanged.
- Gates: Q4_K_XL@131K host path 3Ã— gen-256: exit 0, identical output, 19.63/19.59/19.73 tok/s coherent (no frac). Q3@131K spot unchanged (23.06 @room256 / 23.53 @room64).

### Task B â€” lane round-2
- Type mix on Q3 frac 0.5: nvfp4 55.5%, iq3_xxs 17.0%, iq2_s 11.5%, iq3_s 7.9%, q3_K 4.3%, iq2_xs 3.8% â†’ NVFP4 dominates; ggml's nvfp4 dot auto-vectorizes, hand AVX2 kernel (src/kernels/cpu/ik2_rows_avx2.cpp, selftest 7.9e-8) NOT faster â†’ NOT wired (honest negative; reachable via IK2_CPU_BENCH=1 selftest only).
- Threads: 11 workers (SMT all) = 17.1-23.9 tok/s vs 7 workers = 28.4 â†’ default threads-1 workers; `--threads N` sweeps.
- Adaptive split: g_cpu_share starts at IK2_CPU_FRAC cap, EMA feedback (over>1.35 â†’ âˆ’0.05 floor 0.1; over<1.05 â†’ +0.02 ceiling cap) at :3902-3910; n_cpu = clamp(round(shareÂ·n_miss), 0, cap). Stats line: `cpu lane split: â€¦ queue X ms against Y ms of the link`. Deterministic, not byte-identical when ON.
- Gates: default-off byte-identical vs pre-df exe âœ”; Q3 frac 0.5: 28.10 tok/s single (off 23.53), split held at cap (CPU 0.46 ms < link 1.00 ms); Q4_K_XL frac 0.5 gen 128: 26.92 tok/s, at balance point (1.22 vs 1.16 ms) âœ”.

### Q4_K_M downloaded + verified
- Inkling-2-Mini-UD-Q4_K_M.gguf 16,610,544,328 B, sha256 F90C5A4Dâ€¦F3CDF7E1 = HF LFS pin (ledger row). Type mix all-supported (F32 508, Q8_0 150, BF16 32, NVFP4 40, Q5_K 4) â€” Q8_0/NVFP4-heavy â†’ CPU dots ~2Ã— Q3_K.

### A/B IN FLIGHT (sh_203679f4f0014mUUfFXYTrtvSG, bench-e9.ps1 param Model/Frac/Tag, env room64+POP_OUT+natural profile)
Arms: Q3 ctrl-a / Q3 f05 / Q3 ctrl-b / Q4M ctrl-a / Q4M f05 / Q4M f075 / Q4M ctrl-b; 6Ã— gen 256 each. Acceptance: Q3 f05 vs E8 static 30.14 (same-session ctrls anchor); Q4M arms vs Q3 best â†’ model-swap decision.
Two sequential tasks to the E6 fixer session (same code area, no parallel writers):
- **Task A (bug fix, first)**: UD-Q4_K_XL@131072 dies `expert cache: no slot free` on host path (pre-existing, reproducible on pristine exe; works at 8192 ctx; tier ~394 slots). Same class as the original junk-token deadlock: eviction (:860-876) dies when a burst of misses in a starved pool finds no free slot while staging entries are busy. Fix = graceful degradation (bounded backoff / staging steal / pool minimums), gates: Q4@131K 3Ã— natural bench no-death, Q3@131K unchanged spot ~30.
- **Task B (performance)**: (1) hand-tuned AVX2 dequant-dot for the dominant Q3_K_XL expert types (batched dequant + FMA, ref 9.78 GB/s ggml baseline; selftests vs scalar decode_value), (2) verify 12-thread SMT pool (+35% probe), (3) dynamic queue-aware CPU/GPU split replacing static ceil(fracÃ—n_miss) â€” IK2_CPU_FRAC becomes master enable + max-share cap; motivation: static 0.75 collapsed (22.18, 0.61 ms/visit) so the true balance point needs adaptive scheduling; CPU lane is co-critical at 0.5 (310 MiB/token â‰ˆ token wall), every CPU GB/s buys tok/s until GPU-bus cap ~42.
- Gates: default-off byte-identical; frac 0.5 coherent on Q3 AND (post-A) Q4 @131K; no A/B by fixer â€” orchestrator benches: Q3 curve re-sweep (0.5/0.75/0.9) with new kernels, then Q4_K_M evaluation.
- Q4_K_M download started in parallel (background curl, sha256 to verify vs HF LFS pin; 16.6 GB â†’ Maya-data models dir). Q4_K_M promise: Q8_0/NVFP4-heavy types dot ~2Ã— faster on CPU (probe: Q4_K ~20 GB/s vs Q3_K 9.78) â†’ CPU lane ceiling ~2Ã—; possibly higher quality than Q3_K_XL. Was REJECTED earlier only as unrunnable (unsupported types) â€” now runnable after the E6 kernels exist.


Engine: maya-ik2 (project-maya, Windows port, Q3 kernel extension in working tree).
Skill: inference-optimisation. Started 2026-11-22.

## Targets & constraints (fixed for the whole run)
- Metric: c1 decode tok/s (primary); prefill tok/s (secondary).
- Memory cap: 8 GB VRAM / 32 GB RAM, offload path (experts 11.4 GiB pinned RAM, tier in VRAM, misses over PCIe).
- Context 131072 must stay.
- Quality: lossless preferred (KV already fp8 â€” that trade is already made and stays).
- Drafting: N/A (drafting window is resident-VRAM-only; off).
- One change per experiment; control/candidate/control; â‰¥6 decode samples, median; accept only if beats both neighbours, no regression >3%.

## Method
- Bench = engine CLI: `build\Release\maya-ik2.exe --model <Q3 gguf> --max-context 131072 --tokens "1,2,3,4,5" --gen 256`, env IK2_UNSUPPORTED=1, IK2_KV=fp8, IK2_WARM=data\expert-profile-ik2mini.bin. Prints tok/s per run. Server API (timings.predicted_per_second) as end-user spot check.
- Serialize all GPU jobs manually (no queue.sh on Windows). Host idle, AC power, no other GPU jobs.
- Longer gens (â‰¥256) for steady state: short 8-token runs overestimate (36 tok/s) vs server reality (10.5-15 tok/s).

## Machine inventory
- RTX 3060 Ti 8 GB (sm_86), PCIe 4.0 x16, 32 GB RAM (experts pinned), AVX2 CPU (no AVX-512, CPU lane NVFP4-only â†’ unusable here).
- Current best-known numbers: server 131K ctx: 15.0 tok/s (150-tok gen), 10.5-11 tok/s (741-tok gen), prefill 43.6 tok/s. CLI 40-tok greedy: 28.95 tok/s.

## Experiments

### 2026-11-22 â€” E8 RESULT: IK2_ROOM_MB 256 â†’ 64 ACCEPTED
- ctrl-a(256) median 28.38 (warm-in trend 26.15â†’29.67) / r64 median **30.14** (488 slots, 1.9 GiB) / r0 median 30.44 (505 slots, 2.0 GiB) / ctrl-b(256) median 29.31.
- r64 beats both controls +2.8-6.2% (beyond Â±1.3% noise). r0 only +1% over r64 (inside candidate noise) for 0.1 GiB that leaves zero VRAM margin under real UI load (user's browser at 7.8/8.0) â†’ r0 rejected; r64 accepted. Tier budget self-adapts (fr measured at init), so heavy-desktop starts get proportionally smaller tiers â€” safe.
- Applied to live config (env IK2_ROOM_MB 256â†’64, json.load valid). New best CLI decode ~30.1 (+88% cumulative from 16.02). Ledger e8 rows + verdict.
- Driver gotcha: .ps1 must be invoked via PowerShell `&`, NOT python.exe (first launch died at SyntaxError, GPU untouched, relaunched sh_20346d464001w87wuYDAgc7g2a).

### 2026-11-22 â€” E8 (reopened on user request): VRAM headroom reclamation at frac 0.5
- User reports UI VRAM 7.8/8.0, Task Manager 7.6 â€” suspected headroom; UI short-prompt decode measured 21.4 tok/s vs our 27.7 API run (gap to diagnose: browser compositing contention / first-request warm-in / short-gen average / prompt-specific routing).
- Sweep: IK2_ROOM_MB 256(ctrl-a) / 64 / 0 / 256(ctrl-b) at IK2_CPU_FRAC=0.5 + IK2_POP_OUT=1, 6Ã— --gen 256 each, `bench-roomfrac.ps1` â†’ `e8-*.log`.
- Hypothesis: room 256â†’0 adds ~0.25 GiB tier (+~7% slots) â‰ˆ +1-2% decode; watch cudaMalloc OOM / slot deaths (desktop apps fluctuate 0.3-1 GiB).
- Driver gotcha: .ps1 must be invoked via PowerShell `&`, NOT python.exe (first launch died at SyntaxError, GPU untouched, relaunched sh_20346d464001w87wuYDAgc7g2a).

### 2026-11-22 â€” E0 BASELINE (control)
- Prompt: 22 natural tokens (offloading question, IDs in ledger). --gen 256, max-context 131072, env IK2_UNSUPPORTED=1 IK2_KV=fp8 IK2_WARM=profile, default IK2_ROOM_MB=1024.
- Junk-token prompts (IDs 1-5) DEADLOCK at this tier size (`expert cache: no slot free`, ik2_main.cu:877) â€” rare-expert pools get 2-4 slots; do NOT bench with junk tokens.
- Tier: 250 slots / 4 pools / 1.0 GiB (frâ‰ˆ2.0 GiB minus room 1.0 GiB).
- Decode (tok/s): 15.97, 16.08, 15.69, 15.96, 16.09, 16.10 â†’ **median 16.02**. Noise Â±1.3%.
- Prefill median 41.0 tok/s. Tier 22.4%, staging 2.8%, fetched 74.8% = 1135.1 MiB/token (282.68 GiB/run).
- Implied effective PCIe â‰ˆ 17.4 GiB/s; fixed overhead â‰ˆ 31 ms/token. All-tier ceiling â‰ˆ 12 tok/s is for zero tier; with tier we're past it.

### 2026-11-22 â€” E1 CANDIDATE: IK2_ROOM_MB=256 (tier 1.0 â†’ 1.8 GiB)
- Result: 438 slots, tier coverage 22.4â†’**31.5%**, fetch 1135.1â†’994.7 MiB/token.
- Decode (tok/s): 17.68, 16.96, 17.63, 17.69, 17.61, 16.79 â†’ **median 17.62** (+10.0% vs 16.02 control).
- Prefill median 42.05 (42.4, 42.4, 39.1, 42.5, 41.7, 40.4) â€” no regression.
- No `no slot free`, no OOM. Coverage per slot saturating (top experts already resident).
- Trailing control (control-tail.log): 15.05, 15.97, 15.88, 16.09, 16.09, 15.88 â†’ median 15.92 (âˆ’0.6% vs lead control, within noise; run 1 = cold outlier).
- **VERDICT: ACCEPT.** 17.62 beats both neighbours ~10%. New best: env + IK2_ROOM_MB=256.

### 2026-11-22 â€” E1b: decode is ~100% fetch-bound (analysis, from E1 numbers)
- 1/17.62 s = 56.8 ms/token; fetch 994.7 MiB Ã· 56.8 ms â‰ˆ 17.5 GiB/s. Fixed overhead negligible â†’ every MiB/token cut from fetch is direct tok/s.
- `IK2_STAGE` ruled out: decode misses copy through per-pool staging ring (ik2_main.cu:1940-1974), default 16 slots/pool â‰¥ K misses/layer; copies never span tokens (tag memset :1973). More ring = steals tier bytes, no overlap gain.
- `IK2_PF_P` is a PREFILL lever (prefetch_layer is layer-major chunk prefetch, ik2_main.cu:1746-1778; at decode T=1, threshold 0.999 ~never fires â€” staging 2.6% is prefill residue).

### 2026-11-22 â€” E2 CANDIDATE: IK2_ROOM_MB=128 (tier 1.8 â†’ 1.9 GiB, 438 â†’ 470 slots)
- Result: 470 slots, tier coverage 31.5â†’32.8%, fetch 994.7â†’977.1 MiB/token. No OOM, no `no slot free`.
- Decode (tok/s): 17.31, 17.91, 17.71, 17.72, 17.92, 17.74 â†’ **median 17.73** (+0.6% vs E1's 17.62).
- Prefill median 42.6 â€” no regression.
- **VERDICT: REJECT.** +0.6% is inside the Â±1.3% noise band and coverage-per-slot is saturating (438â†’470 slots bought only +1.3% tier). Room lever exhausted: fr â‰ˆ 2.0 GiB is the hard ceiling at 131K ctx. Keep IK2_ROOM_MB=256.
- Negative result: further tier growth via room is done; remaining gains must come from better *ranking* of what fills the tier (E3: profile regen) or fewer bytes per expert (out of scope, requant).

### 2026-11-22 â€” E3 SCOPED: profile regeneration (workload-matched tier ranking)
- Shipped profile `expert-profile-ik2mini.bin` covers 31.5% at 438 slots; ranking drives pool sizing (off_value = picks-per-byte, ik2_main.cu:5593-5604), warm fill order (:5611-5643) and prefill prefetch seed (:5646-5655).
- `IK2_POP_OUT=FILE` (process exit) + `pop_count` at routing time (:313, cache-state independent) â†’ profile from natural runs.
- Plan: 6 diverse natural prompts (story / TCP-UDP / French Revolution / meal plan / photosynthesis / Python code â€” all â‰  bench prompt), one CLI process each with IK2_POP_OUT=prof-N.bin, --gen 512; merge counts (merge_profiles.py, uint64 element-wise add); E3 candidate = IK2_WARM=<merged>, control/candidate/control vs 17.62.

### 2026-11-22 â€” E3 CANDIDATE: regenerated IK2_WARM profile (natural workload) â€” ACCEPTED
- Built `expert-profile-natural.bin` (hill-climb\): merged IK2_POP_OUT counts from 6 diverse natural prompts (story / TCP-UDP / French Revolution / meal plan / photosynthesis / Python code; bench prompt EXCLUDED), one process each, --gen 512; merged via merge_profiles.py (format n_layer=24, E=128, uint64 counts; 24,584 B file; 1.22M picks).
- Same bench as E0/E1/E2. Result: 440 slots (vs 438 â€” pool sizing is picks-per-byte driven), tier coverage 31.5â†’**39.5%**, staging 2.6â†’1.3%, fetch 994.7â†’**889.1 MiB/token**.
- Decode (tok/s): 19.06, 19.04, 18.52, 18.54, 19.10, 19.14 â†’ **median 19.05**.
- Prefill 42.2-43.8 (no regression). No deadlock/OOM.
- Trailing control (shipped profile, same session): 17.59, 17.37, 17.70, 17.46, 17.45, 17.21 â†’ median 17.46 (one prefill outlier 34.1, decode unaffected). Lead control E1: 17.62.
- **VERDICT: ACCEPT.** 19.05 beats both neighbours (+8.1% / +9.1%), far outside Â±1.3% noise. Gain is honest: bench prompt excluded from profile-gen set; 6-prompt diversity ranks the general-text expert head, which transfers better than the shipped single-workload profile.
- Cross-check: 889.1 MiB Ã· 52.5 ms/token â‰ˆ 16.9 GiB/s effective PCIe â€” consistent with E1b's fetch-bound model.

### 2026-11-22 â€” E3-generality: unseen-prompt check â€” PASSED (profile transfers)
- Second prompt: microservices question (in neither the bench nor the 6-prompt profile set).
- Candidate (natural profile): 16.49, 18.32, 19.13 â†’ median 18.32; tier 40.6%.
- Control (shipped profile): 15.85, 16.14, 16.18 â†’ median 16.14; tier 24.2%.
- **+13.5% on a fully unseen prompt** â†’ not bench-overfit; the natural profile ranks the general-text expert head. Log e3-generality.log.

### 2026-11-22 â€” Live server config updated (best config applied)
- `expert-profile-natural.bin` copied to `C:\LLM models\project-maya\data\expert-profile-natural.bin` (stable location, survives hill-climb dir cleanup).
- `maya-inkling-2-mini.json` env: IK2_UNSUPPORTED=1, IK2_KV=fp8, IK2_WARM=data\expert-profile-natural.bin, **IK2_ROOM_MB=256**. Args unchanged (--model Q3 GGUF, --max-context 131072, --drafting off), port 8095. JSON validated (json.load). Server was stopped during the edit.
- Cumulative: 16.02 â†’ 19.05 decode (+18.9%), prefill ~42 (+~5% vs 41.0 baseline... within/above noise, secondary metric unchanged in practice).

### 2026-11-22 â€” E4 CANDIDATE: 20-prompt profile (expert-profile-natural20.bin) â€” REJECTED
- 14 additional diverse prompts profiled (IK2_POP_OUT, --gen 512 each; all clean 21.8-24.5 tok/s), merged with prof-0..5 â†’ natural20 (24,584 B, 4.04M picks).
- Bench 3Ã—control / 6Ã—candidate / 3Ã—control, same session (e4-natural20.log, bench-e4.ps1):
  - Control (6-prompt natural profile): 19.09, 19.13, 19.11 | 18.25(outlier), 19.13, 19.14 â†’ median 19.12; tier 39.5%, fetch 889.1 MiB/token.
  - Candidate (natural20): 18.71, 18.71, 18.71, 18.71, 18.70, 18.71 â†’ median 18.71; tier 37.8%, fetch 918.5 MiB/token.
- **VERDICT: REJECT (âˆ’2.1%).** Adding breadth diluted the ranking: the 20-prompt mix (haiku, email, chess, â€¦) spreads picks over a flatter head, while the 6-prompt tech/prose set ranks this workload family better. Profile quality is WORKLOAD-SIMILARITY-driven, not size-driven. Keep `expert-profile-natural.bin` (6-prompt).
- Practical corollary: the ideal profile is one generated from the user's own real chats â€” `IK2_POP_OUT` can be set in the server config env block; the engine writes the profile at server exit. Not done now (needs user's real workload accumulated).

## STATUS â€” PLATEAU (declared 2026-11-22)

| metric | baseline | best | ceiling | measurement |
|---|---|---|---|---|
| decode (c1, bench prompt) | 16.02 tok/s | **19.05** (+18.9%) | ~43 tok/s all-tier | median of 6, CLI --gen 256 |
| prefill (22 tok) | 41.0 tok/s | 42-44 | compute-bound, low priority | median of 6 |
| tier coverage | 22.4% | 39.5% | fr-limited 2.0 GiB | engine offload counters |
| fetch/token | 1135 MiB | 889 MiB | 0 if all resident | engine offload counters |

- Winning changes: `IK2_ROOM_MB=256` (E1, +10.0%) + regenerated natural profile as `IK2_WARM` (E3, +8.1%). Both applied to `maya-inkling-2-mini.json`; profile at `data\expert-profile-natural.bin`.
- Why it stops here (evidence): decode is ~100% PCIe-fetch-bound (889 MiB Ã· 52.5 ms â‰ˆ 17 GiB/s effective); tier budget is hard-capped by fr â‰ˆ 2.0 GiB at 131K ctx (E2: +0.1 GiB bought +0.6% tok/s, inside noise); profile ranking converged (E4: breadth dilutes, âˆ’2.1%); staging/prefetch knobs are prefill-side or steal tier bytes (E1b analysis).
- Remaining levers, ranked: (1) 12+ GB VRAM card â†’ experts resident, ~2-3Ã— decode (hardware); (2) requant experts to fewer bytes/pick (lossy, out of scope per constraints); (3) speculative drafting (needs resident VRAM, N/A on 8 GB); (4) profile from user's actual server chats via IK2_POP_OUT in server env (workload-matched, est. +1-3 tok/s, needs accumulated real usage); (5) IK2_STAGE 16â†’8 frees ~0.13 GiB for tier â‰ˆ +0.5-0.7% decode â€” sub-noise, deadlock-risk, not attempted.
- Stability: no `no slot free` deaths on any natural prompt at 440 slots (deaths only with junk-token prompts at tiny tiers); no OOM; no output-quality change claimed or needed (lossless levers only). Not verified: long-context retrieval needles and concurrent soak (single-user box, drafting off, KV fp8 unchanged from before the climb).
- Files: PLAN.md, THEORY.md, ledger.jsonl (E0-E4 + generality + config-apply), best-config.json (e3 config), configs/ unchanged, logs baseline-natural / e1-room256 / control-tail / e2-room128 / e3-* / e3-generality / e4-natural20 .log.

## E5 ( reopened 2026-11-22, post-plateau ): decode-time predicted prefetch (IK2_DF)

User observed the CPU is fully idle during decode and suspected an unblocked resource. Investigation:

- CPU idle is by design (fetches are DMA on the dedicated copy stream; the CPU compute lane is NVFP4-only so Q3 experts cannot run there; an AVX2 CPU computing experts would be slower than the PCIe shuttle).
- BUT a standalone pinned-H2D probe (sm_86, GPU idle, the engine's own chunk sizes) measured the link at **24.3 GiB/s @ 3.8 MB chunks, 23.5 @ 1.3 MB, 24.5 peak**, vs the engine's effective **~17 GiB/s** -> ~30% of the link is unused. Probe source: `C:\Users\Nico\AppData\Local\Temp\opencode\pcie-probe\bw_test.cu`.
- Root cause (code analysis, ik2_main.cu:1868-1974): copies for a layer visit can only be issued after that visit's routing (D2H sync reveals picks), so `cst` idles during the previous visit's expert compute + the next visit's dense/attn/routing (~0.3 ms x 48 visits ~= 15 ms of the 52.5 ms token; transfers alone at real link speed are 37.8 ms -> the gap matches exactly).
- Lever: predict the next visit's misses from `W.use` (IK2_WARM profile + runtime routing counts) and copy them into the per-pool staging ring during the idle window. Ring-based, env-gated `IK2_DF` (default 0 = off, zero risk), reuses the existing rf/rc event handshake; predicted-and-picked experts skip their copy at issue time.
- Expected ceiling: idle window caps useful prediction at ~f=0.3-0.38 of fetch bytes; with hit-rate 0.4-0.8 on predicted experts -> est. decode 19.05 -> 23-25 tok/s. If prediction quality is poor (misses are by definition low-rank experts), reject and revert.
- Status: implementation delegated (fixer, ik2_main.cu only, gates: g_off && T==1 && cst!=g_s && IK2_DF>0). Acceptance: byte-identical 40-token greedy vs pre-change exe with IK2_DF=8 and =4 AND unset; then orchestrator benches control/candidate/control 6x medians.

### E5-B round-2 result (2026-11-22): same-token predictor AT BASELINE â€” REJECTED, lever closed

df_prev[l] (this layer's previous-visit picks) as predictor: precision 44.6% (k=2) / 45.4% (k=4). But the new prevhit counter shows **49.6% of all picks (7429/14976) repeat the layer's previous visit** â€” random-subset expectation for k=2 of an 8-pick set with 49.6% repeats is 49.6%. The predictor sits AT baseline; top[] order carries no ranking signal. Bytes: 902.9 â†’ 1011.3 (+12%) / 1122.8 (+24%) MiB/token; spot 17.4/15.9/14.9. Break-even precision â‰ˆ 59% (saved 0.161 ms/consumed vs exposed 3.91 MiB Ã— (1âˆ’p) at saturated link). Fixer's residual idea â€” rank stored picks by routing weight â€” is speculative at a 9-pt margin; not pursued after two data-driven rejections.

Verdict: REJECT. Code default-off byte-identical (all three gates pass; unset run 902.9 MiB/token = pristine). Backup build\Release\maya-ik2.pre-df.exe. Lever B CLOSED.

### E7 (2026-11-22): host-DMA decode path â€” zero-code candidate

IK2_POP_OUT=1 â†’ g_pop non-empty â†’ :3440 graph short-circuit skipped â†’ decode falls to exec host-MV branch (:3825, Sâ‰¤64), misses via EC.get â†’ cudaMemcpyAsync on copy engine, overlap stream g_cs ACTIVE (g_prof false, unlike IK2_PROF which forces single-stream + per-visit syncs). Spot: 22.6 vs 18.9 tok/s. A/B: bench-e7.ps1, control 3Ã— / candidate 6Ã— / control 3Ã—, + 40-token greedy pair. Side effects: per-pick atomic, profile file "1" written at exit.

### E7 result (2026-11-22): host-DMA decode path â€” ACCEPTED, new best

- Control lead 3Ã—: 19.09 / 19.09 / 19.11 â†’ median 19.09. Candidate (IK2_POP_OUT=1) 6Ã—: 23.13, 23.15, 23.05, 22.44, 23.08, 23.06 â†’ **median 23.06 tok/s (+21%)**. Control tail 3Ã—: 18.59 / 18.87 / 18.76 â†’ median 18.76 (+23% vs candidate). Far beyond Â±1.3% noise.
- Lossless gate: 40-token greedy stream TOKEN-IDENTICAL (fc /b diff is only the shifted prefill stat fields â€” host path populates `cache 768 hits, 1743 misses, 6.6 GiB copied` where the graph path prints zeros).
- Prefill unchanged (43.0 tok/s, experts 0.14 s). Tier unchanged (440 experts / 1.8 GiB, warm fill intact). No OOM, no slot deaths, coherent output.
- Mechanism (matches lever-A samples: link idle ~70% of token in graph mode): host path (:3825, Sâ‰¤64) issues misses as cudaMemcpyAsync on the overlap copy stream g_cs while the GPU computes; the graph path's device copy kernel serializes per visit.
- Cumulative: baseline 16.02 â†’ E1/E3 19.05 â†’ **23.06 (+44.2%)**.
- Cost: zero code; env toggle only. Side effects: per-pick atomic (negligible); a profile file written at process exit (g_pop) â€” a BONUS: pointed at a real filename in the live config it continuously captures the user's real-chat expert profile (the parked E3b lever for free).
- Wart: cumulative `offload:` picks line prints zeros on this path (device counters unused; per-run stats live in the `cache N hits, M misses` fields instead). Cosmetic.

### Post-E7 status (2026-11-22)

New best decode 23.06 tok/s median. Remaining levers: E6 CPU lane (parked, 1.44Ã— ceiling, big lift), profile refresh from accumulated live IK2_POP_OUT captures (free, passive), copy-vectorization of the graph path (superseded by E7's DMA path). Link now the binding constraint again: 889 MiB/token at ~24.5 GiB/s DMA ceiling â‰ˆ 36 ms/token â‰ˆ 27.5 tok/s practical ceiling on this path; headroom ~+19% before PCIe-saturated.

### Lever A (2026-11-22, folded into E7 session): nvidia-smi during live decode


Decode-phase steady state: 7667/8192 MiB VRAM used (~0.5 GiB headroom â€” tier hard-capped, confirms E1/E2 saturation), GPU util 100% (any-kernel metric), **memory controller busy only 27-34% of wall time â†’ link idle ~70% of each token in graph mode**. That idle share is the E7 headroom: a path that keeps the copy engine fed during GEMM/routing windows converts it directly. VRAM accounting vs engine log still leaves ~1.4 GiB unexplained (graphs/logits/ring pools/fragmentation) â€” not actionable at 0.5 GiB free.

#User insight: CPU path is NVFP4-only; porting the 8 Q3 block types to the AVX2 CPU lane would let CPU COMPUTE a share of expert misses locally from pinned RAM (no PCIe), overlapped with GPU fetch of the rest. Math: token time = max((1-f)*900MiB/17GiB/s, f*900MiB/CPU_GBps). At 10 GB/s CPU -> f=0.37 -> ~30 tok/s (+58%); at 5 GB/s -> ~24.5 (+28%). Stacks with link fixes (E5 round-2). Cost: biggest lift yet â€” 8 CPU kernel ports + hybrid miss-scheduler + per-visit CPU-GPU sync. Probe dispatched (temp cpu-probe dir): faithful Q3_K/Q4_K AVX2 dequant-GEMM, single+all-core, RAM bw sanity. Verdict on probe numbers. No GPU use during probe (E5 round-2 diagnosis in flight).

### E6 UN-PARKED (2026-11-22, user decision): hybrid CPU expert lane now viable

E7 changed the calculus: decode now runs the host-MV exec branch (no CUDA graph), misses are host-side EC.get decisions â†’ a per-visit CPU/GPU split needs no graph surgery. Probe numbers already in hand (Q3_K 9.78 GB/s all-core, RAM 42.4 GB/s; q3k_bench.c = tested AVX2 kernels). Equal-split math vs NEW baseline 23.06 (889 MiB/token, ~24.5 GiB/s DMA): fâ‰ˆ0.29 â†’ ~36 tok/s ideal; f=0.2 â†’ ~33 (+43%). Dispatched to fixer (ses_dfd19a739ffe6AVXFUpenUMvi8): `IK2_CPU_FRAC` env gate (default 0, byte-identical), AVX2 dot kernels for ALL expert types in BOTH UD-Q3_K_XL and UD-Q4_K_XL (host scalar decode_value = ground truth), persistent worker pool, per-visit miss split, activations D2H first so workers overlap GPU fetch, H2D result upload event-synced into combine. Gates: default-off byte-identical vs maya-ik2.pre-df.exe; per-type selftest <1e-3 rel err; coherent output at frac 0.25/0.5 both GGUFs; `cpu lane:` stats line. ON-mode NOT byte-identical (accumulation order) â€” correctness = selftest + coherence. A/B: orchestrator, IK2_CPU_FRAC 0.15/0.25/0.5 vs unset control, both models, accept only if median beats both controls beyond Â±1.3% with no deadlock/OOM/degenerate output.

### E5 round-2 diagnosis (2026-11-22): where the link gap lives â€” fixer report accepted

- Copy is a device zero-copy kernel (ik2_off.cu:68-82: uint4 16 B/thread, 4 in flight, grid 2Ã—SMÃ—256 â‰ˆ 25% occupancy), NOT copy-engine DMA â€” the 24.3 GiB/s probe was DMA. Per-expert sequential inside one kernel per visit; whole-visit barrier (experts wait for last byte of last miss, ik2_main.cu:2477).
- Plan kernel (ik2_off.cu:9-65, <<<1,32>>>): ring-wide tag scan; clock hand advances n_fetch/visit; host can't read hand inside a captured graph. Device-side prefetch trick: prefetched slot gets `used[s]=cnt->seq+1` (victim-protected, still tag-matchable).
- W.use is HOST-only (never uploaded, never touched by route_token/plan). Live in-graph signals exist: `g_offs.heat` (VRAM, atomicAdd per pick) + OffCount. Next-visit layer table derivable from static plan (ik2_main.cu:5104-5109).
- ALL decode is on g_s; g_cs 100% idle in fast_token_launches (verified 2200-2498). Per-visit: copy 0.757 ms + non-copy 0.35 ms = 1.104 ms; gap-vs-per-byte split inseparable from wall clock alone; host-MV (DMA, IK2_POP_OUT=1) spot runs 22.6 vs 18.9 tok/s single-run hint copy mechanism matters.
- Lever ranking: **A** tier-budget sanity (~1.4 GiB unexplained VRAM; 1.15-1.30x; diagnose first, may be config) > **B** device-side predicted prefetch k=1-2 (1.10-1.20x; design fully specified) > **C** per-expert copy split on g_cs (1.03-1.10x) > **D** copy hygiene 8Ã—uint4/__ldg (â‰¤1.03x) > **E** DMA predicted copies (medium-high risk) > **F** bigger IK2_STAGE ring (+3-6% but eats 0.6-1 GiB that A wants).
- Actions: B dispatched (revert round-1 inert exec patch; implement graph-path predicted prefetch, env IK2_DF=k, staging-only, cross-stream overlap with visit N+1 dense/attn, byte-identical gates k=0/1/2). A folded into next bench (nvidia-smi breakdown during decode). CPU probe (E6) running in parallel.

### E5-B round-1 result (2026-11-22): mechanism works, W.use predictor REJECTED on counters (no A/B needed)

- Implemented + all three byte-identical gates pass (unset/1/2); overlap layout proven from captured dependency graph: df kernel+copy on g_cs concurrent with visit N+1 dense/attn/plan, joined before experts; victim safety via used=seq+1; tier untouched (38.4% identical all runs).
- BUT predictor precision: k=1 â†’ 194/1872 predictions consumed (10.4%), +162 MiB/token pure waste (902.9 â†’ 1065.0); k=2 â†’ 284/3744 (7.6%), +335 waste (1238.5). Stage hits 210â†’404â†’494 of 14976 picks (1.4%â†’2.7%â†’3.3%). Spot tok/s 17.4/15.9/14.9 â€” net negative both k. W.use top-k is token-independent; ceiling ~10% when 8 picks/128 experts vary per token.
- Structural insight (fixer): looped core layers 6-17 visited 3Ã—/token (36/48 visits); previous pass's picks for the same layer are 1 device store away ([n_layer][K] table written by off_fetch_plan) â†’ same-token predictor with much higher expected precision. Also explains low stage%: previous-pass expert is ~12 visits back, evicted from the 16-slot ring (n=16 holds ~5.5 visits).
- Round 2 dispatched: same-token predictor (IK2_DF=k = top-k of previous-pass picks for l_next, tier/duplicate/staged-excluded), same byte-identical gates (unset/2/4) + stage counts + precision report.
- Code state: ik2_off.cu:84-152 off_df_plan_kernel (W.use top-k, to be replaced), df_use upload 5710-5723, events/stream layout 2240-2471, df fields 1722-1729. Backup build\Release\maya-ik2.pre-df.exe = pristine pre-DF binary.

### E6 CPU-lane probe result (2026-11-22): ceiling 1.44x â€” PARKED unless link levers fail

- Probe: temp cpu-probe\q3k_bench.c (AVX2, MSVC /O2), block layouts copied from engine decode_value (Q3_K 110 B, Q4_K 144 B), selftest vs engine scalar relerr ~5e-8. Machine: Ryzen 5 5600X 6C/12T (3.7 base/4.6 boost), DDR4-3200 dual-channel; RAM read ceiling 42.4 GB/s (83% of 51.2).
- Q3_K expert GEMM: **9.78 GB/s** stream, 6 physical cores (ALU-bound â€” only 23% of DRAM; SMT adds just 35%; all-core clock droop 4.6â†’4.0). Q4_K ~20 GB/s.
- Hybrid math: ideal overlap 18.25+9.78=28 GB/s â†’ 33.8 ms (1.53x, DRAM 66% â€” tight). Realistic fâ‰¤0.3 â†’ GPU critical at 36.3 ms/token â‰ˆ **1.44x (27.5 tok/s)**.
- Cost: 5 AVX2 type ports (IQ2_XS/IQ2_S/Q3_K/IQ3_S/IQ4_NL â€” host scalar references already exist in ik2_kernels.cu to copy) + hybrid miss-scheduler + **breaking the CUDA graph per token** (picks are device-side inside the graph; CPU needs host knowledge per visit). Highest-effort lever; park.

### E6 A/B round-1 (2026-11-22, same session, Q3 @131072, 6Ã— --gen 256)

bench-cpufrac.ps1, env identical both arms incl. IK2_POP_OUT=1; only IK2_CPU_FRAC varies.
- ctrl-a median 22.96 (22.72/23.00/22.92/22.77/23.09/23.05); ctrl-b median 23.15 (23.16/23.16/22.87/23.18/23.13/23.05) â€” controls within Â±0.8%.
- f0.15 â†’ 25.63 (+11.6%); f0.25 â†’ 25.86 (+12.6%); **f0.5 â†’ 27.66 (+20.5%)** (26.95/27.36/27.48/27.83/28.87/29.51).
- CPU lane at f0.5: 20944 experts, 309.6 MiB/token moved off PCIe, 0.39 ms/visit avg; no slot deaths, no OOM, prefill unchanged 42-44.
- Monotonic rise through 0.5 â†’ curve sweep dispatched (f0.5 ctrl / f0.75 / f0.9 / f0.5 ctrl) to find the peak before the live-config verdict.

## E6 RESULT (2026-11-22): hybrid CPU lane implemented â€” A/B in flight

### Implementation (fixer round-1, accepted after code review)
- `IK2_CPU_FRAC` (float 0..1, default 0): first ceil(fracÃ—misses) experts per visit, ascending id, computed on CPU from pinned RAM via **ggml-cpu's own AVX2 vec_dot kernels** (the 9.78 GB/s probe measured exactly these; cover every expert type in both UD Q3_K_XL and Q4_K_XL â€” q3_K 5.9e-8, q8_0 8.3e-8, iq4_nl 1.3e-7, nvfp4 0 rel err; IQ2/IQ3 variants lack ggml quantizers for synthetic rows but run end-to-end). No hand port â€” cpu-probe file not needed.
- Mechanism: frac>0 disables the fast-token graph shortcut (verified :3447-3448 `g_cpu_frac <= 0` on the gate); deterministic split at :3869-3884 (misses insertion-sorted, first n_cpu to CPU, applied at :3901); activations D2H right after routing; results H2D into the combine buffer before moe_combine â€” visit waits for both lanes. Persistent worker pool, lazy init.
- Gates: default-off 40-token greedy **byte-identical to pre-df exe**; frac .25/.5 coherent English, deterministic across builds; `cpu lane: N experts, X MiB a token, Y ms a visit` stats line. Files: native_expert.{hpp,cpp} (shared kernels, additive), ik2_cpu.{hpp,cpp}, ik2_main.cu.
- Spot (single runs, host path): Q3 22.8 â†’ 26.6 (.25) â†’ **28.3 (.5)**; Q4 @8192 24.2 â†’ 27.8 (.5).
- PRE-EXISTING BUG found (not ours): **Q4_K_XL at 131072 ctx dies `expert cache: no slot free` on the host path even with IK2_CPU_FRAC unset** (pristine pre-df exe reproduces: 394 tier slots / 3072 experts too few at that KV size). Q4 needs smaller ctx on this card until tier math changes.

### A/B (sh_2032f2f4e0014jlfrtFXGNE3tc, bench-cpufrac.ps1)
Arms: ctrl-a (frac unset) / 0.15 / 0.25 / 0.5 / ctrl-b, 6Ã— --gen 256 each, Q3_K_XL 131072, env = live (IK2_POP_OUT=1, ROOM_MB=256, natural profile). Accept if median beats both controls beyond Â±1.3%; watch no-slot-free, OOM, degenerate text. Logs: hill-climb\e6-*.log. Then: records + live-config decision (candidate env IK2_CPU_FRAC=<winner>).

### E6 A/B verdict (2026-11-22): ACCEPT â€” IK2_CPU_FRAC=0.5, live config updated

Curve (median of 6x --gen 256, Q3 @131072; env identical incl. IK2_POP_OUT=1, only IK2_CPU_FRAC varies):

| frac | 0 (ctrl) | 0.15 | 0.25 | 0.4 | 0.5 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| tok/s | 22.96 / 23.15 | 25.63 | 25.86 | 28.77 | **27.66 / 28.60 / 29.35 / 29.59 / 29.83** | 28.60 | 26.67 | 22.18 |

Peak at 0.5: beats 0.4 by +2-4% and 0.6 by +2.6-4.3% (beyond +/-1.3% noise), beats controls by ~+24-29%. At 0.75/0.9 CPU saturates (0.45/0.61 ms a visit, 546.8/911.0 MiB a token on lane). At 0.5: 20944 experts, 309.6 MiB/token off PCIe, 0.35-0.39 ms/visit, prefill unchanged 42-44, no slot deaths/OOM. Session drift visible across 0.5 arms (27.66 -> 29.83, same env) â€” take ~29.5 as representative; controls re-run in same arms confirm the delta is real.

Cumulative: 16.02 -> 19.05 (E1+E3) -> 23.06 (E7) -> ~29.6 (E6) = **+85%**. Live config `maya-inkling-2-mini.json` env now includes `"IK2_CPU_FRAC": "0.5"` (validated json.load). ON-mode accumulation order differs (not byte-identical); quality verified by coherent deterministic output on both quants + per-type selftests vs engine scalar (max rel err <=1.3e-7 on quantizable types). E6 opens a NEW two-bus ceiling (~36 tok/s ideal split; ~29.6 measured).

### E7 candidate (2026-11-22, zero-code): host-DMA path bench

- Round-1 spot run: IK2_POP_OUT=1 (forces host MV path, ik2_main.cu:3840; misses use copy-engine cudaMemcpyAsync, no graph) â†’ 22.6 tok/s single-run vs 18.9 graph same session. Hypothesis: DMA (24.3 GB/s) beats the device copy kernel enough to pay for graph loss. A/B 6-sample bench queued after E5-B round-2 gates. Also fold lever A (nvidia-smi VRAM breakdown during decode) into same session.

### E5 round-1 result (2026-11-22): PREMISE WRONG for the default decode path â€” patch inert

The fixer implemented IK2_DF in the `exec` g_off branch, built, and passed all three byte-identical equivalence gates (DF=8, =4, unset; offload counters identical, 14976 picks = 39 tokens x 48 visits x 8). But it proved decode never runs that code:

- `forward()` :3452 short-circuits every T==1 token when `g_off` -> `fast_token` -> `fast_token_launches`, captured as ONE CUDA graph: device-side `k::route_token` -> `k::off_fetch_plan` -> `k::off_fetch_copy` (ik2_main.cu:2461-2477), all on the MAIN stream `g_s`. No host routing, no D2H sync, `exec` runs only for prefill (T=22). Temporary instrumentation (since removed) confirmed exec's g_off branch fires for the prompt only.
- The "host issue serialization" root cause above is therefore wrong for the bench config. Where the 17-vs-24.5 GiB/s gap actually lives (candidates): (1) per-byte efficiency of the SM copy kernel `off_fetch_copy` (device code reading pinned host memory over PCIe, typically below DMA copy-engine bandwidth), and/or (2) no overlap inside the graph â€” plan/copy/GEMM serialized on one stream, link idle during each visit's routing + expert GEMM window.
- Disposition of the inert patch: parked (default-off, byte-identical, zero risk), pending round-2 diagnosis of the REAL copy path. exe backup: build\Release\maya-ik2.pre-df.exe.
- Next: diagnosis-only round on `k::off_fetch_plan`/`k::off_fetch_copy` (src/ik2/ik2_off.cuh) â€” mechanism, access width, grid, tag semantics (hand-slot-only vs ring scan, ik2_off.cuh:97-99), whether the fast path maintains W.use; then ranked levers with gain math before any further edit.

### Lane-off control + VERDICT (2026-11-22, lab-bench-nolane.log)
- TRUE lane-off control (env -u IK2_CPU_FRAC, 6x gen 256): 9.89-9.90 tok/s all runs (graph path; cache stats print zeros).
- VERDICT: ACCEPT IK2_CPU_FRAC=0.5 for the lab. CPU lane = +86% on the lab (9.89 -> 18.40) vs +21% on the Windows box - Pascal emulated-mma GPU is compute-starved, CPU takes half the expert work.
- vs abandoned llama.cpp attempt (12.3 t/s @16K): +49%. Lab server live: http://192.168.1.82:8095 (LAN-only, ufw 192.168.1.0/24), config /home/lab/maya/maya-inkling-2-mini-lab.json, smoke 18.6 tok/s API / 29.7 prefill.
- 131K capacity arm (3x gen 256, live env): 17.49/17.50/17.51 -> 17.50 tok/s = -4.9% vs 16K baseline 18.40 (tier squeezed 1201/4.6 GiB -> 709/2.8 GiB by KV fp8 2.2 GiB; tier hit ~77 pct). Deep-context attention cost is separate and grows with actual prompt depth (llama.cpp data point: 10.5 @16K depth -> 7.9 @108K depth). Lab server restored and verified after bench.
### Lab config: 128K + low reasoning default (2026-11-22)
- maya-inkling-2-mini-lab.json: --max-context 16384->131072 + top-level "reasoning_effort": "low" (server.py:2842/:4014-4016; ik2 template effort_map low=0.2). Server restarted, smoke 17.7 tok/s (matches 131K capacity bench 17.50). Low-effort default config-verified (EFFORT_OK); output-verification inconclusive under max_tokens 200 cap. Requests override per-request via reasoning_effort/enable_thinking.
### Lab vision: CPU-only maya-vision (2026-11-22)
- Built /home/lab/maya/build-vision-cpu/bin/maya-vision (GGML_CUDA=OFF, gcc-14, patched pinned llama.cpp + inkling2v PROJECTOR_TYPE_INKLING2V); mmproj-BF16.gguf sha-verified on lab. Config vision entry added (gpu omitted = CPU encoder per request, zero VRAM). Smoke: 64x64 red PNG -> "A solid red square." correct, 18.2 tok/s text decode unaffected.
### Lab UI quant label fix (2026-11-22)
- Root cause: UI renders quant from the config's INSTALLER key (models.py:942 quant_label -> maya_quants.config_key; default IK2_QUANT=ud-q4_k_xl when absent). Lab config was hand-built without installer quant keys -> UI showed the family default "unsloth UD-Q4_K_XL" while the engine loads UD-Q3_K_XL. Fix: added installer family/quant/ik2_quant keys; server restarted and verified. Lesson: any hand-built config needs the installer quant keys or the UI label lies.
### Lab IQ3_XXS trial (2026-11-22): REJECTED - slower on Pascal
- UD-IQ3_XXS (11.66 GB, sha-verified) on lab @131072 live env: decode median 15.52 vs Q3_K_XL 17.50 (-11.3 pct). Tier hit better (82.5 pct, 912 slots/2.9 GiB) but IQ2_S/XS/XXS+IQ4_NL expert blocks have no MMA fast path -> GPU compute-bound despite fewer bytes. Quality OK (coherent numbered answer; minor sobes.tech boilerplate oddity in decode). Verdict: keep Q3_K_XL (NVFP4-dominated experts = MMA fast). Smaller-quant-is-faster assumption falsified on this engine: block-type kernel speed dominates byte savings.
### Lab Tier-A A/B (2026-11-22): ALL SEVEN LEVERS NEUTRAL on lab - plateau 17.5 confirmed
- Arms (6x --gen 256 @131072, live env): ctrl-a 17.50 / ctrl-b 17.49 (anchors +-0.5 pct). UP_TUNE 15.95 (-8.9 pct REJECT: measured t_up made the controller split less (0.28-0.39) and starved the lane; stock 0.36 default keeping split at 0.5 cap is better). SYNC_KILL 17.50 (0). STALE ~17.41 (-0.5 noise-negative). VWEIGHT ~17.52. CPU_ROWS ~17.52 (hand rows = ggml auto-vec, consistent with E9). CPU_MEAS ~17.56 (+0.3 noise). Lane telemetry: queue 0.3-0.66 vs link 0.35-1.03 ms - two buses balanced; eviction policy and per-visit overheads not binding at this tier/compute mix.
- KV audit finding: 48/48 planes written at 16K - NO dead KV slots, ExactLoop packing moot for this engine. i8r KV moot (our KV already fp8 ~400 B/token/visit < i8r 2112).
- Verdict: lab headroom is Tier B only (KV lending +15-30 pct depth-dependent; host-path fusion 2-5d) - user-gated 'later'. All levers stay default-off env-gated; live config unchanged. Windows deferred list: clock-lock check (3060 Ti util reads 20-40 pct on host path), HAGS A/B, UP_TUNE negative noted.
### Lab Tier-B P1: KV lending ACCEPTED (2026-11-22 overnight)
- IK2_KVLEND=1 (port of 381301c, adapted to resident-KV branch, host-path hit-via-lend at :4287-4290): 6x --gen 256 @131072 arms ctrl_a 17.43 / ctrl_b 17.54 / candidate 18.89 (+8.4 pct, beyond +-1.3 noise). 503 experts lent (1.85 GiB from position 8519 up), misses -32 pct (23.9k->16.2k). No slot deaths. ON-mode byte-identical (gates) - cache residency only.
- Applied to live lab config env (server picks up at next restart). Gain under source's +15-30 pct estimate because lab was already two-bus balanced; misses were only ~24 pct of picks.
### Lab Tier-B P2: IK2_FUSE NEUTRAL (2026-11-22 overnight)
- Arms 6x --gen 256 @131072 (no KVLEND isolate): ctrl_a 17.49 / FUSE 17.53 / ctrl_b 17.54 -> +0.2 pct inside noise. The byte-identical 3-launch->1 moe tail fusion is free but host-path launch overhead is not a lab bottleneck (consistent with Tier A). Stays default-off in tree, no config change.
- Stacked KVLEND+FUSE x3: 18.93 vs KVLEND-alone 18.89 -> stacking confirmed, FUSE adds nothing measurable. KV lending remains the whole Tier-B win so far.
### Lab Tier-B P3/P4 bench (2026-11-23 morning): elastic/decay/affinity all NEUTRAL at bench profile
- ctrl_a 17.49 / ctrl_b 17.54; KVLEND anchor 18.845 (consistent with accepted 18.89).
- IK2_ELASTIC=1: 18.855 (neutral vs anchor; controller worked as designed - hit rate 0.73 vs target 0.60, 4 rounds, 320 experts lent 1.17 GiB vs one-shot 503/1.85 GiB; extra 0.68 GiB one-shot lending bought ~nothing). Elastic value is at deeper/growing-KV workloads; stays default-off, KVLEND remains the live lever.
- KVLEND+IK2_DECAY=1: 18.845 (neutral - decayed ranking picks the same experts as raw use on short runs; value only on long mixed conversations). Default-off.
- KVLEND+IK2_LANE_AFFINITY=1: 18.87 (neutral - 8 workers on single-socket already fine). Default-off.
- Net live lab state: KVLEND=1 only; 18.9 tok/s @131K (+8.4 pct vs pre-TierB 17.5).
### Lab re-tune after KV lending (2026-11-23): frac 0.5 / room 64 STANDS
- Arms (6x --gen 256 @131072, all KVLEND=1): ctrl 18.84/18.88; f04 17.99 (-4.5 pct REJECT - less lane makes GPU compute-saturated despite fewer misses); f06 19.06 (+1.2 pct, inside +-1.3 noise, borderline - 5/6 runs at 19.05-19.11, tight; formally rejected, 12-sample confirm possible); r32 18.94 / r128 18.84 (noise). Config unchanged; lab best ~18.85-18.9.
- f04 mechanism: hits up 84.7k vs 81k, misses down 13.2k vs 16.7k, yet slower - the frac 0.5 point balances the two buses; less CPU lane shifts saturation to GPU compute.
### Lab DROUTE bench (2026-11-23): neutral on decode as designed; O1 baseline uncollected
- Arms (6x --gen 256 @131072, ALL KVLEND=1): ctrl_a 18.87 / IK2_DROUTE=1 18.89 / ctrl_b 18.87. DROUTE = +0.1 pct, neutral (expected - value is instrumentation, not speed).
- Gap: the per-visit three-timer stats line (:7548-7554 ON-only) did NOT print in lab runs - loose grep over the full log shows only kv lending lines. Need exact label from fixer to collect the lab-side routing/orchestration/lane ms baseline for O1 commissioning (Windows: 0.355 ms queue-drain / 0.061-0.075 ms orchestration / 0.112 ms lane wait).
- Cache consistent ~81.3k hits / ~16.4k misses per run; lending live in all arms (503 experts, 1.85 GiB).
### Lab O1/O2 bench (2026-11-23): DPACK REJECT -36 pct on lab; lab O-baseline collected
- Arms (6x --gen 256 @131072, all KVLEND=1): ctrl_a 18.76 / ctrl_b 18.74 clean. IK2_DPACK=1: ~11.94 (-36 pct REGRESSION). Trio DPACK+DCBATCH+DROUTE: ~12.06 same. Isolated cause = DPACK: mapped-host pack reads (cudaHostAllocMapped + plain loads ik2_kernels.cu:3699) are cheap on PCIe 4.0 Windows but ~0.65 ms/visit slower on Pascal PCIe 3.0 - zero-copy assumptions do not transfer across link speeds. Windows -10-13 us orchestration win does not transfer. If ever revisited: keep pack in device memory, overlap upload on copy stream. DPACK stays default-off everywhere; live config unaffected.
- Lab O-baseline (TRIO DROUTE timer line): orchestration 0.068-0.072 ms/visit [copies 0.046-0.050 dominant, launches 0.011 (cheap on Linux - no WDDM batch), lane jobs 0.008, classify 0.001]; lane wait 0.185-0.195; routing D2H 1.26-1.31 ms INFLATED by DPACK slow kernels (ctrl total is 1.10 ms/visit). Lab decomposition differs from Windows: launches cheap, copies expensive. DCBATCH unresolved (masked by DPACK; copies ceiling ~4 pct of visit, LOW priority).
- Portability notes for Windows tree (fold into next fixer report): ship ik2_cpu.hpp with O1b post_many; adopt CUDA_VERSION >= 13000 guard around cudaMemcpyBatchAsync (lab's clean cudaError_t batch form).
### Kernel-tuning round lab A/B (2026-11-23): change 3 REGRESSION, change 1 no-gain, 2+4 neutral
- Arms (6x --gen 256 @131072, KVLEND=1): ctrl_a (new default tiling) 15.75 / tune (IK2_TUNE=1 FMA) 15.73 / kt4 (IK2_KT_WARPS=4, old <4,2> tiling) 18.69 / ctrl_b 15.77. Old-tiling arm matches pre-kerntune anchor (18.87 +-1 pct drift).
- CHANGE 3 REJECT: the <8,1> occupancy chooser is a -16 pct regression on sm_61 (256-thread blocks lose to 128-thread; occupancy pct alone is not a predictor on this card). Falsified the fixer's 25-to-50 pct theory - ncu being blocked meant it shipped unvalidated; the A/B caught it (protocol works).
- CHANGE 1 (FMA contraction) REJECT: zero gain - compiler was already fusing. Keep IK2_TUNE off.
- CHANGES 2+4 neutral on decode (kt4 arm carries them and matches anchor). Keep (harmless; mv_blocks head path untested by decode bench).
- MITIGATION: IK2_KT_WARPS=4 added to lab config env; server restarted (PID 561698) - live server back at ~18.7-18.9 class speed.
- Lesson bank: on sm_61 shared-mem/latency profile favors 128-thread blocks; always A/B tiling theories, occupancy math alone lies; fixer caveat pattern (compiler-already-fusing) confirmed twice now.
### Kernel-round gate fix + END-STATE VERIFIED (2026-11-23)
- First revert attempt failed: arch_class() >= 70 gate wrong (arch_class() maps cc<75 -> 70 by design; Pascal passed and kept the losing tiling). Second revert attempt (MAYA_IK2_PASCAL ifdef) rejected pre-ship: define is PRIVATE to maya-ik2 target, invisible in ik2_kernels library TU.
- FINAL FIX (verified): kt_wide_blocks reads cudaDevAttrComputeCapabilityMajor (raw, pre-upclass), IK2_KT_WARPS pins checked first, unaskable -> 4 warps. IK2_KT_LOG=1 prints on lab: 'kernel tiling: 4 warps a block (device major 6, Pascal)'. No-env default bench: 18.68/18.71/18.70 = winning speed with NO config pin. Lab config cleaned (KT_WARPS removed), server PID 564378.
- LESSON BANK (3 entries this round): (1) occupancy pct is not a predictor on sm_61 - 128-thread blocks beat 256-thread by 16 pct; (2) arch_class() is a capability-class mapper that upclasses Pascal to 70 - never use it as a real-capability test; (3) target-PRIVATE defines are invisible to linked libraries - check CMake scope before ifdef-gating.
### O3 re-scope CLOSED per stop-rule (2026-11-23): split decision = 1 micros/visit
- Measured with DROUTE instrumentation (3 runs, 12288 visits): split 0.001 ms, lookups 0.001, copies 0.008, lane jobs 0.006, pack 0.012, launches 0.029-0.032; orchestration 0.057-0.060; visit 0.56-0.57 ms. Split is 1/57th of the orchestration the 4-5 pct estimate was attached to - a tenth of the 10 micros stop-rule.
- Ceiling re-based 0.2-0.4 pct (was 4-5). Negative banked for BOTH device-split variants (split AND whole-classification: lookups also 1 micros). Device form loses: host wakes for routing D2H anyway; post-split work unchanged; split needs residency publication (the O1 wall) for a 1 micros prize.
- Landed: inert pricing instrument - DROUTE stats line now decomposes [split/lookups/copies/lane jobs/tables/pack/launches] permanently (main.cu:316/:4443-4448/:4489/:7634-7641). Gates green, default-off byte-identical, pre-dsplit.exe backup.
- Remaining structural item: the launch block (29-32 micros x 48 = 2.7 pct on WINDOWS; lab launches 0.011 ms = ~0.5 pct, thin) - needs fewer-launches or captured-visit design, unapproved project.
- Push-to-20 now rides on the Phase-1 env stack (in flight).
### PUSH-TO-20 FINAL (2026-11-23): env space flat, plateau ~18.7 confirmed - goal not reachable by tuning
- Arms (6x each @131072 KVLEND=1; f06 12 samples): ctrl 18.72/18.69 / f06 18.76 (+0.2 pct - the 19.06 borderline DEAD, was session drift) / r16 18.65 / dcb 18.69 (batch-copy no-op on Linux too) / thr8 18.68 / thr6 18.56 (default 7 stays) / combo 18.76. ALL inside +-1.3 pct noise. No config change.
- Campaign accounting: Phase 1 env stack all-neutral; O3 closed by measurement (1 micros split, 0.2-0.4 pct ceiling); kernel round closed (tiling regression reverted, FMA already-fused, 2 neutrals); launch block = ~0.5 pct on lab, not commissionable.
- BINDING CONSTRAINTS (measured): PCIe 3.0 fetch bandwidth + Pascal emulated-mma compute; two-bus balanced (queue 0.33-0.62 vs link 0.49-0.96 ms/visit); GPU 92-98 pct busy with custom kernels instruction-bound.
- 20+ requires: launch-block/captured-visit project (+2-3 pct optimistic, weeks, low confidence) OR hardware (12 GB card: tier doubles, Strata-fork scaling evidence suggests 25+; the 3060 Ti Windows box does 30 for the same reason).
- Lab final standing: ~18.7-18.9 tok/s @131K (from 9.9 lane-off / 12.3 llama.cpp), server live with KVLEND+ELASTIC+DECAY config.
### Windows KV lending A/B (2026-11-23): ACCEPT +9.5 pct - the lab's winner transfers
- 12x ctrl / 12x IK2_KVLEND=1, --gen 256 @131072, standing env (incl. POP_OUT host path + CPU_FRAC 0.5), build\Release\maya-ik2.exe: ctrl 22.16-23.29 (median ~23.1, noisy box OpenCode/Discord) vs KVLEND 25.22-25.48 (median ~25.3) = +9.5 pct beyond noise.
- Mechanism: Windows tier at 131K is desktop-starved (332 slots/1.3 GiB) -> 1.84 GiB lent to ~481 experts triples effective coverage; cache misses 38.1k->27.6k (-27 pct). Same mechanics as lab (+8.4 pct at 709-slot base).
- APPLIED: IK2_KVLEND=1 added to maya-inkling-2-mini.json env (ReadAllLines method, json.load validated; env keys now CPU_FRAC/KV/KVLEND/POP_OUT/ROOM_MB/UNSUPPORTED/WARM). Server picks up at next restart.
- Windows standing decode: ~25.3 tok/s @131K CLI with lending (was ~23-24 in-equivalent-conditions without; pre-lending best across sessions ~29.7-30.1 was QUIET-box at 16K-era conditions - not comparable).
- Prior 263s startup pathology resolved: transient page-cache eviction (8.4s after warm load).
### Windows tiling A/B (2026-11-23): 8-warp default REJECTED on sm_86 too
- 12x default-8 / 11x kt4, --gen 256 @131072, standing env incl KVLEND=1: default-8 median 25.17 (one 21.16 outlier) vs KT_WARPS=4 median 27.10 (tight 26.94-27.45) = +7.67 pct for the OLD 4-warp tiling on sm_86. Occupancy theory falsified on BOTH arches (lab -16 pct, win -7.7 pct). The kernel-round default has been taxing the Windows box since it landed (the KVLEND A/B arms carried it).
- MITIGATION: IK2_KT_WARPS=4 added to Windows live config env. Windows standing with 4-warp + KVLEND ~27.1 tok/s noisy-box.
- HAGS: HwSchMode=2 = ALREADY ON; testing OFF needs admin toggle + reboot (disruptive, ambiguous prior) - handed to user, recommend skip.
### Windows queue closed (2026-11-23): universal 4-warp default; launch block banked
- Task A: kt_wide_blocks now `const bool w = kw == 8` - only the env override selects the 8-warp form; arch_class() out of the path; falsification comment (sm_61 -16 pct, sm_86 -7.7 pct); gates green, sm_86 default changed 8->4 warp with byte-identical output (tilings same-bytes, proven twice).
- Task B: launch block priced per-call (part0 gu_swiglu 14-15 micros incl ~10 first-call submit, part0 down 8-9, part1 pair 7-8; total 29-32 micros/visit): cheap fusions 4-7 micros = below the 10 micros bar; the only >=10 form needs per-type block-form expert kernels (only Q8_0 pair exists) = O3-scale kernel project for a Windows-only 2.1-2.8 pct; CUDA-graph visit infeasible (per-visit params; SetParams ~2-4 micros each on WDDM replaces the launches it saves). BANKED negative with the honest reopen condition.
- Queue final: (2) tiling resolved both arches; (3) HAGS already ON, OFF-test needs reboot - user decision, recommend skip; (4) launch block banked. Windows standing ~27.1 tok/s noisy-box (KVLEND + 4-warp tiling), best single run 26.75.
### Strata-fork borrows A/B (2026-11-23): POOL2 REJECT, CCACHE ACCEPT
- POOL2 (fork pool port, POD ring + host-drain + host-sibling pinning): 12x12 A/B ctrl median 26.815 vs pool2 25.675 = -4.3 pct REGRESSION, tight non-overlapping bands. The fixer's per-expert EWMA gain (-18 pct ms/expert) did not survive wall-clock: host-drain participation taxes the per-visit critical path (host orchestration is the serial spine on Windows; the fork's 1.35x was measured on their Linux/NUMA/native workload where the host is not the bottleneck). Stays default-off, byte-identical, zero risk. LESSON (2nd time): per-component metrics can improve while end-to-end regresses - wall-clock A/B is the arbiter.
- CCACHE rung 1a (token-id prefix match, snaps survive reset): ACCEPTED - byte-exact restore, two-conversation switch 0.000 s vs 0.672 s re-prefill baseline; IK2_CCACHE=1 applied to Windows live config. Decode unaffected by design. Rung 1b (ids cap) later if long conversations show memory pressure.
### Strata-fork borrows round 2 (2026-11-23): WATCH + E4LUT/XGLOBAL + PFSTG
- IK2_WATCH (new src/ik2/ik2_watch.h): named-stream TDR guard, report at IK2_WATCH_MS 1500, fatal exit 3 at 8000 naming the wait; wired routing+lane waits; byte-identical all modes; robustness tool, default-off, no speed claim.
- IK2_E4LUT (constant c_e4m3[256] LUT, bit-for-bit asserted vs ue4m3, 7 call sites) + IK2_XGLOBAL (x through global for NVFP4 pairs, byte-identical by construction): both gated default-off, byte-identical; A/B in flight - ALSO settles the type-mix conflict (docs say Q3_K_XL experts are IQ-only; E9 lane measured nvfp4 55.5 pct; if XGLOBAL moves the needle, NVFP4 runs on this box).
- IK2_PFSTG (contained prefill staging): per-prefill rings sized lazily from free VRAM, plan kernel untouched, tier intact (proven). At live config (room 64) free VRAM = 0 -> fallback always = INERT; demoed 41 slots/pool at room 2048 (trades tier). Two-half PIPELINING (the actual prompt win) not in this variant. Stays default-off; revisit on lab unfreeze (copy-limited 8192-token protocol is the real test).
- Big-chunk path stays dead on 8 GB (fr >= 20 GiB, hardware).
- NOISE ROOT CAUSE FOUND: two hung fixer gate processes held the GPU during earlier timing windows (killed) - explains the 15.8-27.7 bimodal spread; fixer timing anecdotes void; orchestrator 12x12 medians stand.
### NVFP4 micro-tests verdict + type-mix conflict settled (2026-11-23)
- DIRECT GGUF SCAN settles it: expert *exps* tensors = F32 40 + NVFP4 32 + IQ2_XS 1 + IQ2_S 3 + IQ3_XXS 5 + Q3_K 1 + IQ4_NL 4 + IQ3_S 2. NVFP4 IS in the experts (32 tensors); E9's 55.5 pct lane measurement VINDICATED; docs IQ-only claim and fixer no-NVFP4 caveat both WRONG.
- E4LUT/XGLOBAL A/B (12x sequential arms): ctrl 25.16 / e4lut 26.78 / xglobal 27.05 medians - INCONCLUSIVE (session warm-in confound in the sequential design; tail-to-tail inside drift). Both flags byte-identical by construction (LUT bit-for-bit asserted; same products same order) = zero-risk. Lesson: interleave arms for micro-levers.
- Disposition: both flags default-off in tree, zero-risk to enable (unproven speed). E4LUT+XGLOBAL enabled in Windows live config as proven-harmless freebies; removal = one env key each.
### Our own tree: branch ik2-tuned (2026-11-23, per user directive)
- Branch ik2-tuned created from ik2-ud-quants-offload; commit 868cbc9 (8 files +1607/-89) = the full accepted+default-off lever set; pushed to TokenTinkererAI fork. PR #1133 untouched (tracks the old branch). Upstream cherry-picks dropped per user. Windows repo working tree now clean (untracked: stray 1, START-INKLING.bat, data profiles/ids, hill-climb/ - intentional). This branch = the canonical OUR-ENGINE tree from now on.
### KV4 FINAL VERDICT (2026-11-23): quality gate FAILED decisively - BANKED default-off per the settled design
- Pre-registered gate: top-1 >= 98 pct vs fp8 over 5 natural 512-token generations (greedy, lane-off deterministic, no --seed - unknown argument, voided v1/v2). MEASURED: 0.4-1.6 pct agreement (P1 7/512, P2 8/512, P3 4/512, P4 2/512), first divergence at the second token every pair; P5 kv4 arm no output (moot). Both arms fluent - the 4-bit KV is a different distribution, not a small perturbation. Needle test moot (single-gate failure).
- THE SPLIT RECORD (the oracle's banking form): codec/pack/geometry PROVEN REUSABLE (round trip 0.11x fp8, rows rms 0.0476, Hadamard in-tree, selftests live); FOUR real bugs found+fixed along the way (test-harness host-pointer fault, missing kv4_pack_subblock call, signed-q-vs-unsigned-mag quantisation fabsf, device/host scale-encoder divergence, AND the final launch-argument misalignment kv4-into-q_ld at kernels.cu:7425 - prefill-harmless/decode-fatal, the true cause of the degenerate text); capacity PROVEN (56.2 pct of fp8, lending composes); speed benefit real at 131K (kv4 arms 28.5 vs 27.0 tok/s lane-off) but NOT banked; quality FAILED (top-1 ~1 pct vs 98 pct).
- Untried quality-preserving option on record: 8-bit K + 4-bit V split (storage parameterised by kv4_row_bytes) - earlier rejected as a blind hedge; only viable follow-up if ever wanted.
- Disposition: IK2_KV4 stays experimental default-off in tree (OFF path byte-identical, suite green); debug prints env-gated inert (IK2_KVDUMP/IK2_KV4STORE); backups pre-kv4..pre-kv4dec in build\Release.
### K8V4 quality verdict (2026-11-23): FAIL - same as K4V4; the 4-bit KV campaign closes BANKED
- The identical v3 protocol (5 natural prompts, --gen 512 @131072, greedy lane-off, IK2_KV4V=1 vs fp8): top-1 agreement 0.6-2 pct vs the 98 pct bar (P1 5/512, P2 10/512, P3 6/512, P4 3/512; first divergence at token index 1 on every pair; P5 kv4v generated line did not parse - moot at 4/4). Both arms fluent 511-token streams; kv4v at speed parity (27.3-28.7 vs fp8 27.3-28.9) with better cache stats (27-32k misses vs 29-36k); banner honest (K fp8 / V 4-bit, 1.75 GiB = 78.5 pct of fp8).
- CONCLUSION across all three 4-bit forms (K4V4 both, K8V4 V-only): 4-bit KV on this model = a DIFFERENT DISTRIBUTION at generation length - fluent but not the same text; token-exactness with fp8 unreachable at 4-bit. The best case was the short-prompt 40-gen (40/40 identical); 512-token generation diverges at the second token.
- SPLIT RECORD: codec/pack/geometry PROVEN REUSABLE (round trip 0.11x fp8, rows rms 0.0476, Hadamard in-tree, per-side storage, selftests live); SIX real engine bugs found+fixed during the campaign (harness host-pointer, missing pack call, signed-q fabsf, device/host encoder divergence, the q_ld launch misalignment at kernels.cu:7425, the forward_prefill_sup >64-token routing); capacity PROVEN (56.2/78.5 pct, lending composes mixed-size); speed real NOT banked; quality FAILED the pre-registered top-1 bar in all forms.
- OPEN PATH (user's call, not chosen): a QUALITY-metric acceptance (perplexity/eval/needle-recall) instead of token-exactness would reopen the 1.26-1.75 GiB capacity option. K4V4 re-measurement post-routing-fix available but unlikely to change the 512-gen character.
### CORRECTION (2026-11-24, oracle-verified): the KV4/K8V4 quality numbers above were VOID - a pairing artifact in the analysis
- The v3 top-1 computation paired the fp8/kv4 token streams across PROMPTS (off-diagonal); all reported numbers (top-1 0.4-2 pct, firstdiv 1) sit in the cross-prompt range. Log structure verified clean (10 ARM markers, correct order) - the bug was in the analysis script, not the runs.
- HONEST DIAGONAL NUMBERS: K8V4 firstdiv 121/47/30/426/195, agreement 130/65/37/428/212 of 512 (25/13/7/84/41 pct - P4 84 pct); K4V4 firstdiv 44/3/91/173/1, agreement 94/15/97/176/19 (2/5 prompts flip by token 3 - the honest argument against both-sides-4-bit: K-side score errors gate softmax directly).
- BOTH FORMS STILL FAIL the 98 pct top-1 bar at 512-gen - but the divergence is PROGRESSIVE (ordinary accumulated KV drift, K8V4 median ~121 tokens), not token-2 collapse. The format is far better than the void numbers claimed.
- GATE VERDICT (oracle): top-1-exactness at 512-gen is structurally the wrong instrument for ANY lossy KV INCLUDING fp8 - the engine's own docs (ik2_main.cu:3534) state attention is 'a few 1e-5 off the one-token path, so that drafting changes greedy answers' (knife-edge argmax, per-token flip prob 0.2-3 pct - 40-gen survives, 512-gen essentially never). No calibration arm (fp8-vs-fp16) was ever run; it would likely fail too.
- PROPER REGISTERED GATE (oracle, for any future re-judgment): harness self-check (pair by (prompt,arm), hard-fail parse misses, fp8-vs-fp8 stability) + teacher-forced KL (mean <0.02 nats, p99 <0.1) + needle recall at 131K (>=95 pct of fp8 own recall) + PPL delta (<+0.5 pct) + 64-token exact prefix (>=90 pct pairs).
- Standing verdict AMENDED: both forms stay BANKED default-off (the pre-registered bar failed), but the record now carries the honest progressive-divergence numbers + the measurement-error disclosure. K8V4 is the plausible-revisit candidate (median 121-token tracking); codec levers if ever: hot-row fp8 mix (sink rows), per-8 scales (5.5 bits/value).
### K8V4 FINAL DISPOSITION (2026-11-24, user decision)
- User: "keep the K8V4 as an option but KV8 stays the default" - IK2_KV4V=1 remains in-tree as a documented, env-gated option (requires IK2_KV=fp8, refuses IK2_CCACHE by name, banner K fp8 / V 4-bit E2M1 x ue4m3 ~1.75 GiB @131K = 78.5 pct of fp8); the default KV format stays fp8 (live config unchanged, carries no IK2_KV4V).
- The full re-judge table (the oracle-registered gate): 64-token exact prefix FAIL 60 pct (knife-edge sampling - even fp8-vs-fp16 would flip); KL PASS 4/4 (mean 0.002-0.007 nats, 3-9x margin); PPL FAIL 3/4 (+1.1-2.5 pct, self-text bias caveat); needle at 51K depth PASS 100 pct (byte-identical 47-token answers - depth recall untouched by the 4-bit V).
- Honest speed costs (measured at 102K depth): prefill 3.6x slower (215 vs 781 tok/s - the 4-bit V unpack in the chunked prefill), deep decode ~2x slower (5.83 vs 11.39 tok/s); parity at short/16K workloads. The option suits capacity-tight setups that accept long-prompt prefill cost.
- CAMPAIGN LEGACY: six real engine bugs fixed permanently (incl. the q_ld launch misalignment - the true degenerate-text cause - and the forward_prefill_sup >64-token routing); the --score teacher-forced instrument landed (default-off); the @tokens @file reader hardened (named errors, chunked read); two KV formats gated (K4V4/K8V4, both default-off, selftests live, lending composes with mixed row sizes).

### OPTIONS-REMAINING follow-through: A (room sweep) + B (Q4_K_M) Ã¢â‚¬â€ both NEUTRAL/REJECT
- A: Windows room/headroom sweep (IK2_ROOM_MB 64/128/256, 12x, lane OFF): medians 24.29/24.35/24.93, ranges overlap everywhere (+-4-5 pct); tier banners varied run-to-run (392-485 slots, 1.6-1.9 GiB) as desktop VRAM fluctuated at init, swamping the room effect. Verdict: keep ROOM 64; the headroom lever is exhausted (matches the lab sweep).
- B: UD-Q4_K_M vs Q3_K_XL (12x each, live env, lane ON): Q3 median 28.39 (27.66-28.83) vs Q4M median 27.07 (24.62-27.44) = -4.6 pct. Mechanism: +22 pct expert bytes (16.6 vs 13.6 GB) -> more bytes per miss; the native-block decode advantage does not overcome it (2 pools vs 4; load 3.8 vs 2.1 s). Q4M's best run trails Q3's median - robust. Verdict: REJECT swap per the established rule; Q3_K_XL stays default; Q4M stays on disk as the quality-first option (~5 pct decode cost).
- Remaining inventory (OPTIONS-REMAINING.md, unstarted): LM-head precision requant (fixer), int8/fp8 prefill GEMMs (labelled lossy), grouped 64-row M-block (bit-exact, +7 pct prefill prior), launch-fusion re-price, LM-head custom GEMV, hardware. Skill-checklist gaps: direct GEMM TFLOPS, needle at ~100 pct depth.
### Defaults flip + vision-on-CPU-by-default (2026-11-24, user directive: "commit everything to ik2-tuned with my settings at default ... vision on cpu on by default")
- Seven proven settings became CODE defaults (explicit env still wins): IK2_KV=fp8 (main.cu:449), IK2_KVLEND=on (:2993), IK2_CCACHE=on (:5841), IK2_E4LUT=on (:5878), IK2_XGLOBAL=on (:5883), IK2_CPU_FRAC=0.5 (:5819), IK2_ROOM_MB=64 (:6850). All gated experiments stay default-off. IK2_WARM/IK2_POP_OUT/IK2_UNSUPPORTED stay explicit.
- FINDING: IK2_KT_WARPS does not exist in this tree - the live config's key is inert decoration; the universal 4-warp tiling is the kernel chooser's default (kt_wide_blocks), not an env.
- Vision: serve/server.py DEFAULT_VISION_EXE/MMPROJ + default_ik2_vision (CPU, no gpu key); ik2 family gets it by default; absent binary/mmproj -> NOTE 'vision is off - no CPU encoder' and continue (Windows path); maya.py write_config_ik2 writes the same block for fresh configs. ds4/hy4/mm3 untouched.
- Gates: suite green; live config reproduces 27.66 tok/s (standing ~28); seven-unset == seven-explicit (14/14 lines, lane pinned); Windows serve vision NOTE clean + request served; KV4V+new-CCACHE -> NOTE + auto-disable, K8V4 runs.
- Commits: fa49ffb (WIP checkpoint: KV4/K8V4/score/reader/4-warp default) + 47dd834 (defaults + vision), pushed to TokenTinkererAI fork ik2-tuned (868cbc9..47dd834). fa49ffb subject carries a cosmetic BOM.
- Live config UNCHANGED (its explicit env keys now equal the code defaults except IK2_KT_WARPS=4 which is inert; could be dropped from the config - not done, harmless).
### Windows CPU vision live (2026-11-24, user directive "make the vision work on cpu on this box")

- Build: tools/vision/inkling2v_patch.py reported 'inkling2v vision added' but changed nothing Ã¢â‚¬â€ the vendored llama.cpp (pinned 3cf03257f) already carried the code (idempotent script, per-anchor skip confirmed via git status clean + inkling2v present in tools/mtmd/*). cmake -S tools/vision -B build-vision-cpu -DGGML_CUDA=OFF -DSTRATA_VISION_CUDA=OFF -DCMAKE_BUILD_TYPE=Release -> CPU backend only (ggml-cpu, /arch:AVX2 + FMA + F16C). Build exit 0, 4,686,336 B at build-vision-cpu/bin/Release/maya-vision.exe, copied to build-vision-cpu/bin/maya-vision.exe (the default resolver's first candidate).
- mmproj: hardlink models/mmproj-BF16.gguf -> Maya-data/models/inkling-2-mini/mmproj-BF16.gguf; 641,805,760 B; destination sha256 2C165C78...1A666E7 EXACT vs the HF pin (orchestrator-verified too).
- End-to-end proof (server with the LIVE config, no vision block Ã¢â‚¬â€ the default resolves): banner 'images: the CPU encoder is on by default (...build-vision-cpu\bin\maya-vision.exe with mmproj-BF16.gguf); a "vision" block in the config overrides it' + 'images on'. 64x64 solid-red PNG -> 'A solid red square.' twice (3.4 s, 4.1 s), finish stop. VRAM flat (7802 -> 7816 MiB, 14 MiB allocator drift; encoder CUDA-free). Graceful CTRL_BREAK stop, exit 0, zero leftover processes.
- Standalone encode check: 'READY 2304 / OK 4 4 1 57', emb.bin 36,884 B = 20 B header + 16 x 2304 F32 (16 image tokens for the 64x64 test geometry).
- Artefacts are gitignored (models/ .gitignore:30, build-vision*/ :52) Ã¢â‚¬â€ the CODE default is what was committed/pushed (47dd834). No code change was needed for this box beyond 47dd834.
- Deviations: patch idempotency (nothing to change); the first e2e harness searched '^ready: http' without re.M and burned its own timeout before the request (timings above are real); one-sentence answers at reasoning_effort=high.
### P4/P5/P3/P2 outcome (2026-11-24, items 2-5 of the remaining-options inventory)

- **P4 launch-fusion re-price (DONE, priced)**: IK2_DROUTE=1 at the current binary: launches 0.029 ms/visit x 48 = 1.39 ms/token = 3.9 pct of the 35.7 ms token at 28 tok/s (up from the earlier 2.7 pct estimate). Orchestration total 0.061 ms/visit; launches are the largest single component. Ceiling for the captured-visit/fewer-launches project: ~+4 pct. Not started.
- **P5 LM-head GEMV (tiling half shipped, NEUTRAL)**: IK2_HEADGEMV=1 switches the 200k head's mv_blocks kernel to <8,4> (32 rows a block) for N>16384. Bit-exact: 40-token greedy identical, --score 499 positions hash-identical (both mean_nll 2.852284, ppl 17.327320). Speed A/B (12v12, --gen 256 @131072, standing env): off median 29.13, on median 29.14 = +0.03 pct, dead neutral. DIAGNOSIS: the head's ~4.05 ms (of ~35.7 ms/token) is instruction-bound per byte (72-94 GB/s effective on 290-380 MB/token of Q6_K head weights) - block/staging overhead was not the term. The deeper rewrite (vec4/uint4 unpack, two 64-value groups in flight, half2 dots + F32 group-end accumulation, launch_bounds(256,2), row prefetch; 2-3 days) targets the actual bottleneck but CHANGES accumulation order -> requires --score gates. Flag stays default-off (inert but harmless).
- **P3 grouped 64-row M-block (STOPPED at audit, wall)**: the prefill MoE GEMM's M-block is 1 by design (blockIdx.y = one (token,expert) slot; load_xs_f32 stages one token); the grouped kernels cap at kGroupMax=8 (run<1>/<2>/<4>/<8> on ng); the packer windows S=T*K <= 64 slots. Reaching 64 rows needs a K-tiled shared-staging kernel + a wider packer = 3-5 days; byte-identity would be free (M-blocking only regroups rows). Prior from the skill: +7 pct prefill (prefill-only). USER DECISION pending on commissioning.
- **P2 int8/fp8 prefill GEMMs (STOPPED at scope, platform wall)**: no fp8 GEMM exists in-tree (all tensor-core helpers are F16: mma16816, m16n8k8, wgmma, mma884, used only by attention) and compute_86 HAS NO fp8 tensor-core instruction (mma f32.e4m3 starts at Ada sm_89/Hopper). On this box an fp8 GEMM = fp8 storage decoded to f16 for f16 MMA = bandwidth-only, ~1.3-1.6x at best on the MoE GEMMs, for 2-4 weeks of work + a labelled quality trade. NOT WORTH COMMISSIONING on sm_86; would be a real lever only on Ada/Hopper.
- Net: of items 2-5, one measured neutral (P5 tiling), two real walls (P3 effort, P2 platform), one price confirmed (P4 3.9 pct). Decode standing unchanged ~28-29 tok/s @131K.

### Thinking level: low by default (2026-11-24, user directive "make reasonning low the default on both the lab and this machine")

- Code default: tools/maya_quants.py MODEL_DEFAULTS["ik2-mini"] "high" -> "low" (0.2; the model card's own is 0.9 "high"). This is what a setup writes into a new config, and what a config that names no level takes (serve/server.py checked_config_effort -> maya_quants.model_defaults). docs/INKLING2.md notes which default is Maya's.
- This machine: maya-inkling-2-mini.json reasoning_effort "high" -> "low" (gitignored live config).
- Lab (GTX 1070, ssh lab): ~/maya/maya-inkling-2-mini-lab.json "minimal" -> "low" (backup .bak-2026-11-24); the running server (pid 591972) ignored SIGINT because it was started detached (handler not installed when the disposition is SIG_IGN), stopped with SIGTERM in 52 s, clean; relaunched setsid/nohup from /home/lab/maya -> pid 739902, engine 739909, ready in 22 s. Log: "thinking level when a request names none: low"; a request with no reasoning_effort answered 391 for 17*23 (35 thinking tokens, 48 total, 3.8 s).
- Tests: tools/test_setup_ik2.py 29 tests OK (updated the two expectations this changes: the model's default level, and the vision block on a box where the CPU encoder is built). Commit ddd44b1 on ik2-tuned (not pushed).
### Lab Tier 0 attempt 1 (2026-11-24): WHOLESALE ik2-tuned MERGE FAILED GATES - rolled back

- Method: checkpointed the lab's dirty tree (`00d81ae`, 9 files +1668/-756), backed up the binary (`maya-ik2.pre-ik2tuned`, md5 1cdcfd01), fetched ik2-tuned (ddd44b1) as a git bundle, `merge --no-ff` -> `0e790980` on branch `ik2-tuned-merged`, 7 conflicted files / 26 hunks all resolved to incoming after per-file proof of superset + byte-identical Pascal guard lines.
- Baseline control (today, live env, --gen 256 @131072, comma-joined 65-id prompt): 18.50/18.37/18.45/18.46/18.43/18.37 -> median 18.44 (NOTE: below the documented 18.7-18.9; box state drift, use today's control for gates).
- MERGED BINARY: decode median 17.39 = **-5.7 pct**; interleaved 3-pair control 18.50 vs 17.37 = **-6.1 pct, real regression**. Not recovered by any default-on lever (17.34-17.37).
- DETERMINISM FAIL: 40-token greedy under live env = 72cf3116, 72cf3116, d2dfba4d (then again mixed) vs pre-merge 72cf3116 in 4/4. Stable only with IK2_CPU_FRAC=0 and levers off, and then still numerically different (56aacfc9 vs 294f0d33) -> the merged GPU kernel delta (attention/expert launch refactor + mv_blocks/head path) does not transfer to sm_61. Nondeterminism also suggests an uninitialised read in the incoming path on Pascal (compute-sanitizer not yet run).
- VERDICT: the ik2-tuned kernel delta is Ampere-shaped; wholesale sync is wrong. Rolled back (`git reset --hard 00d81ae`, binary restored, server back, pid 754709). Lab was down ~61 min.
- NEXT: surgical port of ONLY CCACHE + E4LUT + XGLOBAL onto `00d81ae` (branch `lab-tier0`), same gates (4/4 greedy determinism + median >= 18.3), then Tier 1 profiling.
- PROTOCOL TRAP (banked): `--tokens` splits on COMMAS only. A space-separated id file silently becomes a 1-token prompt (17.28-17.66 instead of 18.4) - join ids with commas for every lab bench, including the needle files.
- Build note: full `cmake --build build` exits 2 on the pre-existing, unrelated `ds4_gguf_test` (src/ds4/ds4_gguf.cu nvcuda::wmma at sm_61); build `maya-ik2 ik2_kernels_test` as targets instead.
### Lab Tier 0 attempt 2 (2026-11-24): surgical port - CCACHE + XGLOBAL SHIPPED, E4LUT REJECTED

- Branch `lab-tier0` from the lab's own `00d81ae`, 2 commits, 96 insertions / 5 deletions in 3 files (`454503db` port, `515e2d8b` drop E4LUT). Hunks taken from `git diff 00d81ae ik2-tuned-merged` and filtered; final diff greps clean for kv4|KV4|watch::|PFSTG|HEADGEMV|g_dr_split|score -> nothing unrelated rode along. No branch merge.
- Gates (server stopped; kernel suite OOMs while the engine holds VRAM), ~44 min downtime:
  - build + `ik2_kernels_test` exit 0, all passed.
  - 40-token greedy: levers OFF 72cf3116 4/4; CCACHE+XGLOBAL ON 72cf3116 4/4; both match the pre-merge reference -> the determinism gate the merge failed now passes.
  - decode 6x, levers forced off: 18.44/18.43/18.45/18.38/18.37/18.43 -> median 18.43 (gate >= 18.3 PASS; today's control 18.44). No regression.
- CCACHE (the win): cached_tokens 29 / 26 / 69 across three prefix-reuse requests (previously always 0); controlled TTFT cold 79-tok prompt 2.110 s vs prefix-hit (69/69 cached) 0.119 s = **1.99 s of prefill removed** (Windows equivalent was 0.672 s). Enabled IK2_CCACHE=1 in the live config.
- XGLOBAL: interleaved 6v6 ctrl 18.39 vs 18.35 = -0.2 pct, inside noise -> NEUTRAL on sm_61, enabled as specified but not a speed lever (its value is byte-identity by construction).
- E4LUT: REJECTED on measurement. Ported, built, gated: forced-off median 17.68 (17.66-17.77) vs pre-merge 18.41/18.36/18.45 = -4 pct even with the lever off (the per-scale `g_e4lut ? c_e4m3[x] : ue4m3(x)` select + constant-memory loads cost on Pascal); with IK2_E4LUT=1 17.57 = -5 pct. Reverted in 515e2d8b, no trace left. => its "byte-identical, zero risk" claim held on Windows but NOT on sm_61.
- Lab defaults are env-gated OFF in code (getenv && atoi) unlike ik2-tuned's on-by-default; the live config names CCACHE=1, XGLOBAL=1 explicitly.
- State: server pid 762649, engine 762667, /v1/models 200, ready 23 s. Nothing pushed to any remote (lab commits local).
### Lab Tier 1 profiling (2026-11-24) - the lab's real cost structure

Method: one gated instrument (IK2_PROF only) splitting the LM head out of `rest` in `run_head` (lab-tier0 @ 7087569c, 3 hunks, net +2/-1 in ik2_main.cu); zero effect when IK2_PROF is unset (greedy 72cf3116 unchanged). Profiles at 65-token and 102,020-token prompts, --gen 128, live env, levers on. Prof overhead measured at +29 pct (stream syncs), so long-context clean figures are estimates, flagged.

- SHORT context (per token): attention 15.6 ms (22 pct), router 2.1, uploads 18.0 (26 pct), experts 27.6 (39 pct), head 6.8 (10 pct); wall 70.2 ms profiled vs 54.3 clean (18.4 tok/s).
- 102K context (per token): attention 67.4 ms (49 pct, 4.3x the short figure), uploads 32.9 (24 pct), experts 27.8 (20 pct), head 6.8 (5 pct), router 2.1; wall 137.0 profiled, est. ~121 ms clean = ~8.3 tok/s.
- So context costs +66.8 ms/token of which ATTENTION is +51.8 ms (Pascal mma884 scales with keys as expected); experts +0.2, head -0.1 (context-independent). The head is a short-context term (10 pct), NOT the deep-context lever.
- DROUTE at long context: 0.635 ms/visit x 48 = 30.5 ms/token (~22 pct, inside the phase sums, not additive). Dominant host terms: tier tables 0.286 ms/visit (~13.7 ms/token), copies 0.205 (~9.8 ms/token); launches 0.004 ms/visit -> launch fusion is dead on the lab, as predicted.
- PREFILL is the lab's real long-context cliff: 102,020 tokens in 1232.5 s = 82.8 tok/s vs the Windows box's 130.6 s / 781.5 tok/s for the same doc = 9.4x slower. Engine counters: experts 282.9 s, 775.9 GiB copied, 202,299 misses. Prefill phases are NOT instrumented (forward_prefill_sup has only g_pf.start()).
- NEEDLE at 102K: exactly right - first 47 generated ids byte-identical to the Windows fp8 reference (win-kv4v-needle.log); depth 77.8 pct of the 131,072 window (deepest the box allows), needle at 100 pct of that material.
- Downtime ~58 min for the round (two 20.5-min long prefills dominate); server restarted pid 769050, engine 769065, /v1/models 200, cached_tokens 26->64 (CCACHE live).
- RANKED NEXT LEVERS (evidence-based, replaces the old tier list): (1) uploads 32.9 ms/token - staging copies are serialised with compute, the biggest tractable term, up to ~20 pct at long context if overlapped; (2) tier tables 13.7 ms/token host-side index work per visit - cheap to attack; (3) attention 67 ms - largest but Pascal-specific mma884 work, needs SASS (ncu blocked); (4) head 6.8 ms - uint4/fp32-FMA rewrite worth ~3 ms (5 pct long, 12 pct short); (5) instrument prefill phases (cheap) before commissioning any prefill work, since prefill is 9.4x behind Windows.
### Lab prefill attribution (2026-11-24) - the cliff is attention, not copies

Instrument: `PfProf g_pp` + `g_pprof` in ik2_main.cu, CUDA-event phases (no per-phase stream syncs), separate `profile (prefill):` line, gated by IK2_PROF only; commit ea70aa37 on lab-tier0 (1 file, 116+/17-), not pushed. Hooks: forward() prompt chunks (T>8) map embeds->uploads, per visit attention/router/uploads/experts/rest, run_head->head; offload expert H2D on g_cs bracketed per copy and summed separately. On this 8 GB box W.T_sup=0, so the 102K prompt runs the chunked forward() path (forward_prefill_sup instrumented for completeness, never entered).

Zero-effect gate (cross-binary, CPU_FRAC=0 for both): build/maya-ik2.pre-ik2tuned (md5 1cdcfd01) x4 and instrumented x4 -> all 8 `generated:` lines byte-identical; new written reference sha256(line)[:8] = 9cda1c2e (historical 72cf3116 not reproduced by this prompt; its recipe was a lost session one-liner). `profile` lines in unset runs: 0.

Prefill profiles (live env, --gen 1, event timing):
- 8,192 tokens: attention 8.88 s (33.1%, 1.084 ms/tok), experts 17.58 s (65.7%, 2.146), router 0.08, uploads 0.18, head 0.05; wall 26.47 s = 309.4 tok/s.
- 102,020 tokens: attention 947.63 s (80.8%, 9.289 ms/tok), experts 220.61 s (18.8%, 2.163), router 1.02, uploads 2.23, head 0.64; wall 1167.23 s = 87.4 tok/s.
- Attention per token rises 1.08 -> 9.29 ms (8.6x) while experts stay flat 2.15 -> 2.16: the key-axis compute, not bytes. Expert H2D 66.01 s at 11.76 GiB/s (775.9 GiB) is fully hidden behind 220.6 s of expert kernels.
- Instrument cost: none attributable (event records only, ~0.04 pct host; one g_cs sync a chunk; structurally zero when unset). Today's control 1172.35 s / 87.0 tok/s vs the earlier session's 1232.5 s / 82.8 = -4.9 pct wall, i.e. box-state variance; the same binary with the old sync-lap instrumentation ran 8K at 32.2 s vs 26.8 s here, confirming events avoid distortion.
- With decode numbers (attention 67.4 ms = 49 pct of the 102K token), ATTENTION IS THE SINGLE LEVER: 81 pct of prefill, 49 pct of deep decode. sm_61 has no real tensor-core MMA (emulated mma.m8n8k4) and the card sits at 32 pct memory util -> compute-bound.
- Side finding: under the live env (IK2_CPU_FRAC=0.5) the BASELINE binary was not deterministic on the 65-id gate prompt (4 distinct outputs); identity holds only with CPU_FRAC=0. Lab answers are therefore not bit-reproducible with the CPU lane on - relevant to any future quality gate.
- Downtime 44 min 04 s (server SIGTERM 16:54:27 -> ready 17:38:31); restart with the known recipe, /v1/models 200, cached_tokens served (0 then 25).
### Router knobs: cache bias and tail skip (2026-11-24, ported from PolyStrata's Inkling-2 small-card settings)

Two env-gated knobs on `ik2-tuned` (commits 813368c IK2_CACHE_BIAS, 38d7d5f IK2_TAIL_SKIP), both default-off and byte-identical at default (backup-vs-new 40-token greedy 8/8 identical; `--score` 511 positions identical, score-file SHA equal). Residency source: `ExpertCache::loc` (the table the "N of M in VRAM" banner counts), snapshotted per layer into `Layer::resid_h/resid_d` and rebuilt only when a slot moves.

- `IK2_CACHE_BIAS=F` adds F to the router score of experts that are resident, by rewriting the existing per-expert bias table (`exp_probs_b.bias` -> `probs_k`, re-uploaded only on residency change). No kernel signature change; decode and prefill both use it.
- `IK2_TAIL_SKIP=N` drops picks whose rank index >= N that are NOT resident and rescales the kept weights to sum to the original total; the freed slot becomes a duplicate at weight 0, so K shapes, group_route, expert kernels and the graph are untouched and nothing is fetched for it.
- Score scale measured (24576 router calls): mean 0.0729, std 0.1243; 8th-best 0.2267; top-8 cut gap (8th-9th) 0.0177. That is why the sweep moved from {0.05..0.5} to {0.01,0.02,0.05,0.1,0.25}: 0.05 is ~3x the cut gap.

SPEED (this box, 12 interleaved rounds per arm, --gen 256 @131072, standing env):
| arm | median tok/s | vs off | decode misses/run |
|---|---|---|---|
| off | 28.97 | - | 21520 |
| F=0.05 | 30.25 | +4.4 pct | 16196 |
| F=0.10 | 31.08 | +7.3 pct | 13402 |
| F=0.15 | 31.86 | +10.0 pct | 11037 |
| F=0.20 | 32.17 | +11.0 pct | 9903 |
| F=0.10 + tail 6 | 32.43 | +11.9 pct | 9281 |
| tail 6 alone | 30.40 | +4.9 pct | 15079 |

QUALITY (511-position natural text; 2047-position confirmation for F=0.15):
| setting | mean NLL | dNLL | top-1 vs off |
|---|---|---|---|
| off | 2.853005 | - | - |
| F=0.05 | 2.858306 | +0.005 | 511/511 same |
| F=0.10 | 2.860922 | +0.008 | 511/511 same |
| F=0.15 | 2.886183 | +0.033 | 511/511 and 2047/2047 same |
| F=0.20 | 2.953591 | +0.101 | 511/511 same |
| F=0.10 + tail 6 | 2.934433 | +0.081 | 511/511 same |
| tail 6 alone | 2.943-2.964 | +0.09..0.11 | not measured top-1 |
- 2047-position run: off 2.325408 vs F=0.15 2.353696 (+0.028), top-1 2047/2047 identical.
- Coherence at strongest settings (greedy 40 tokens, decoded): F=0.25 and tail-4 both stay on-prompt and fluent; text is the same "Expert offloading ..." answer, differing only in the following clause.
- CAVEAT: both knobs read live residency, so ON-mode outputs are not run-to-run reproducible (N=4 scored 3.126/3.185/3.205 across runs; F=0.1 had one outlier). Off mode stays fully deterministic. This also means an ON-mode config cannot use the byte-identity gate for future changes - the gate must be run with the knobs unset.
- Verdict: `IK2_CACHE_BIAS=0.15` is the value recommended for the live config (+10 pct decode, +0.028 NLL, top-1 unchanged on 2558 measured positions). Tail-skip adds little on top of bias and costs more quality, so it stays a knob, not a default. Residency effects are monotone in tier size; this box holds 485 of 3072 experts.
### Cache bias is a code default (2026-11-24, user chose 0.15 on the curve)

- `IK2_CACHE_BIAS` now defaults to 0.15 (was off): declaration ik2_main.cu:313 (0.15f, comment carries the measurements), parse :5917 (`bias_named` -> env wins, else 0.15), multi-GPU guard now refuses only a NAMED bias and silently drops the default (the tier is one GPU's), banner prints by default with the off switch: "cache bias: 0.15 to the experts in VRAM (IK2_CACHE_BIAS=0 turns it off)".
- Chosen on the measured curve (12 interleaved rounds a setting, --gen 256 @131072): off 28.97 tok/s / 21,520 misses -> 0.15 31.86 (+10.0 pct) / 11,037 misses, for +0.033 mean NLL and top-1 identical at 511/511 and 2,047/2,047 scored positions; 0.20 = 32.17 (+11.0) for +0.101 NLL. IK2_TAIL_SKIP stays off (+1.4 pct on top of the bias for +0.05 NLL more).
- Gates: Release build clean; ik2_kernels_test "all passed"; IK2_CACHE_BIAS=0 vs the pre-knob binary (maya-ik2.pre-routerknobs.exe) - 40-token greedy identical 2/2 and --score identical (mean NLL 2.853005, score-file SHA 05AB1AD2E9B07D2...); default run banner shows 0.15 and scores 2.886183 (the measured F=0.15 value); default greedy on the 22-token prompt is unchanged from off (short prompt, no eviction pressure).
- Docs: docs/INKLING2.md Decode paragraph now states the default, the measured numbers and IK2_TAIL_SKIP's status.
- Commit `eeccc1c` on ik2-tuned (unpushed: a749666, ddd44b1, 813368c, 38d7d5f, eeccc1c). The live Windows config names no IK2_CACHE_BIAS, so the default takes effect on its next start. Lab tree untouched (the knob is not ported there).
### Tail skip: T=1 fast path + default 4 (2026-11-25, user directive "stop A/B , keep the new with fast path and default value to 4 in code")

- A/B at IK2_TAIL_SKIP=6 (pre-t1fast vs fast-path binary, 10 interleaved rounds) was stopped by the user midway; log hill-climb/win-t1fast-direct.log is partial and was not read for a verdict.
- Fast path kept (commit f6f0f66): at T=1 tail_pass skips the need-set seed and the mark kernel and launches tail_apply alone with need=nullptr (resid read directly), because one token's K picks are distinct experts so the batch need-set reduces to the tier table. 3 launches -> 1 per routing call, x48 visits/token. Gates: suite all passed; default identity intact (see below); decisions unchanged (top-1 differences 52-63/511 both within and across binaries = residency jitter).
- Default IK2_TAIL_SKIP=4 (commit 8d483ba): named env still wins, IK2_TAIL_SKIP=0 disables; a NAMED knob on --gpus 2 still dies, the default is silently dropped there (same rule as the cache bias). Banner now always states it: "tail skip: ranks 5..8 left out when not in VRAM (IK2_TAIL_SKIP=0 turns it off)".
- Gates: build clean, ik2_kernels_test all passed; IK2_CACHE_BIAS=0 + IK2_TAIL_SKIP=0 reproduces the pre-knob reference exactly - mean NLL 2.853005, PPL 17.3398, score SHA 05AB1AD2...; NEW DEFAULT at --chunk 1 (decode-true): mean NLL 2.933697, PPL 18.7970, cache 186,828 hits / 9,744 misses, vs tail-off base 2.864606 / 17,732 misses - i.e. the default costs +0.069 NLL against bias-only and removes 45 pct of the misses.
- Docs: docs/INKLING2.md states the default and the trade.
- Speed basis for the default: round-2 three-arm on the fast-path binary, 12 interleaved rounds, --gen 256 @131072: off 31.56 / tail 4 32.51 / tail 6 32.09 tok/s medians; paired vs off +2.0 pct (sd 1.41) and +2.2 pct (sd 0.61); misses 10,871 / 4,787 / 7,837. Quality at T=1 earlier: +0.053 (tail 4), +0.031 (tail 6) mean NLL.
- Unpushed on ik2-tuned now: a749666, ddd44b1, 813368c, 38d7d5f, eeccc1c, 9682d36, f6f0f66, 8d483ba.
### Server-vs-bench gap closed: a stale exe in the live config (2026-11-25, user: "polystrata 30+ tok/s, our fork sub-20 through UI/endpoint")

- ROOT CAUSE, proven by size and hash: the live config's `exe` was `build\maya-ik2.exe` = 10,032,128 B, sha256[:16] 4721E5CA7D9CB111 Ã¢â‚¬â€ byte-identical to `maya-ik2.pre-routerknobs.exe`, i.e. the served engine had neither `IK2_CACHE_BIAS` (0.15) nor `IK2_TAIL_SKIP` (4). Its miss rate was ~2x (21,520 vs 11,037 a run). Repointed to `build\Release\maya-ik2.exe` (10,072,576 B, BDF19AE052946DB2); backup `maya-inkling-2-mini.json.bak-preflight`; every other config field untouched. Acceptance: the startup banner now prints `cache bias: 0.15 Ã¢â‚¬Â¦` and `tail skip: ranks 5..8 Ã¢â‚¬Â¦`.
- Effect: served decode went from 17.9-23.9 tok/s to **26.2-27.3** on the same box, and client wall-clock agrees with the engine's own `DONE Ã¢â‚¬Â¦ decode_ms` within 0.5 tok/s (so no client-side stall, no server withholding).
- Decomposition (all measured, `nvidia-smi -lms 200` shows GPU at 88-93 pct, SM 1935 MHz, i.e. busy, not host-stalled):

| step | tok/s | mechanism |
|---|---|---|
| campaign bench, 11/25 binary, 440-490 tier slots | 31.9 | reference |
| same script today | 29.7-30.1 | expert tier only 320-327 slots (1.3 GiB): budget = free VRAM - ROOM_MB, and the desktop holds ~6.9 GiB free vs the campaign's 8 |
| engine `--serve`, live env, warm | 28.6-29.2 | per-token `T` line + fflush, inherent to streaming (~3 pct) |
| + Python server | 26.2-27.3 | server per-token work (detokenise, loop guard, parser, status/telemetry) ~2 tok/s; GPU util 93 -> 88 |
| temp 0 vs 1.0 vs streamed | +-0.2 | no material effect |
| first request after start | -3 | cold graphs/kernels |

- Code-read facts (for any future work): the server adds ONLY `--serve` to argv (`serve/server.py:1124`); one `GEN` line per request, the engine emits one `T` per token and the server yields from it; sampling is in the engine's C++ host code (`pick`/`pick_top`, ik2_main.cu:7727-7763). With `IK2_CPU_FRAC>0` (live 0.5) `forward()` refuses the fast-token path (4231-4232) and maps `kCand -> kLogits` (4236), so **every sampled token copies all 200,058 logits to the host** Ã¢â‚¬â€ measured cost <=1 tok/s. Python's `thinking: N of max M, X tok/s` is `generated/(now-first_token)` (server.py:4343), prefill excluded.
- Latent bug hit twice (not the user's symptom): CLI under the FULL live env dies `expert cache: no slot free (slots 8, active 8 Ã¢â‚¬Â¦)` (ik2_main.cu:995) when the tier lands at 326 slots and pool 0 is the floor-8 pool. That is the known pool-floor-8 issue; it blocks a clean live-env CLI reference.
- Levers left for interactive speed, in order: (1) free VRAM before start (a bigger tier is worth ~2 tok/s, and it is the only way back toward 30); (2) decouple the Python server's per-token work (batched detokenise / lower priority) for ~2 tok/s; (3) GPU-side sampling to skip the 200K-logit host copy at temp>0 (~1 tok/s, needs a sampling kernel).
### Windows: speed that falls with context, and the cancel-then-resend stall (2026-11-25, user report)

USER REPORT (verbatim): "on this machine even with stable background load , speeds are all over the place and they start high but quickly fall , also sometimes a prompt won't process and cancelling it and sending it again solves it"

#### Symptom 1 - decode falls as the conversation grows: attention reads scale with position, nothing else
Measured (engine as configured, temp 0, max_tokens 256, one request at a time, nvidia-smi -lms 500 running through every arm):

| arm | what | decode tok/s |
|---|---|---|
| (b) fresh conversation each request, same 50-token prompt, 20 requests | flat: 27.7 .. 29.1, mean 28.66, sd 0.37 | slope ~0 |
| (a) one growing conversation, 20 turns, 50 -> 1,138 prompt tokens | 28.6 -> 26.7 | r(pt, decode) = -0.957 |
| (c) same growth with IK2_KVLEND=0 (copied config, port 8096) | 30.4-30.5 plateau -> 28.9 | same slope, shifted +1.6 |
| controlled size sweep, fresh request per size, no history | 89: 30.18 | 205: 30.28 | 379: 30.16 | 727: 29.36 | 1423: 29.30 | 2815: 28.32 | 5599: 28.35 | 11167: 26.37 | 22303: 24.58 |
| same sweep, KVLEND=0 | 89: 30.44 | 1423: 28.68 | 11167: 26.36 | 22303: 24.45 |

r(prompt_tokens, decode) = -0.968 with lending on, -0.965 with it off; the two columns agree within 0.3 tok/s at 11k and 22k. The box's own log: a 29,736-token answer at ~100k context did 17.7 tok/s. So 30.2 at 89 tokens -> 24.6 at 22k -> 17.7 at ~100k = the -41 pct the user describes.

Refuted by data: THERMAL/CLOCK (1935 MHz from the first request to the last, 61-63 C, 138 W of 225); VRAM TAKEN MID-RUN (used varies +-16 MiB across a whole 20-request arm, no trend; the KV pool is allocated whole at load so free VRAM is 192-211 MiB the whole time); CUDA-GRAPH RECAPTURE (arm b is 20 identically shaped requests at 28.66 +- 0.37 with no dip); LRU CHURN (the decay reproduces on the FIRST request a freshly started engine serves at 22k, 24.58, with no history); KV LENDING (decay identical with IK2_KVLEND=0, and 22k still leaves ~77 pct of the buffers never reached).

Mechanism (file:line): `src/ik2/ik2_kernels.cu:4744` `for (int j = j0 + warp; j < j1; j += 4)` reads one K row and one V row for EVERY past position, per layer per head per token; `:4804`/`:4810` set the row count from the position and split it across P blocks without shrinking it. Decode time = fixed expert cost + c * position, c ~ 0.25 tok/s per 1k tokens in the 1k-22k range, steeper over the first 1k - which is why it reads as "quickly falls, then settles".

Verdict: not a defect. The only in-engine lever is the KV read width (IK2_KV4V halves the V bytes) and it was already rejected for token-exactness; otherwise the price of context is real and belongs in a "a new chat is faster" note, not a bug hunt.

Side measurement worth its own A/B: IK2_KVLEND=0 was +1.6 tok/s in the multi-turn pattern at short context (28.66 -> 29.27 mean) and +-0.3 at 11k/22k - the campaign's +8.4 pct for lending does not reproduce on this card today. Not changed; it wants a 12-round interleaved A/B before any default moves.

#### Symptom 2 - "a prompt won't process, cancel and send again fixes it": two layers, both fixed
Scenarios that did NOT reproduce (six tried): cancel mid-decode then next request (TTFT 0.59 s); a second request during a stream then cancel the first (starts the moment the cancel lands, single FIFO, no hang); max_tokens larger than the remaining context (HTTP 400 in 3 ms, never reaches the engine - `serve/server.py:4224-4228`); two requests then a third; a queued request cancelled while queued. Ten cancels produced no stale DONE, no lost request, no engine restart.

Reproduces: a large UNCACHED prompt cancelled 2 s in. Pre-fix, the cancelled request ran to its end anyway (`done: 6 tokens in 27 s ... (disconnect, cancel=True)`) and the next request waited 24.8-26.6 s for its first byte, with `this request waited 24 s for the engine (0 request(s) behind it)` in the log - nothing behind it, the FIFO's holder was simply still working.

Layer 1, the engine: `ik2_main.cu:7648-7668` sized one `big_begin` pass to the WHOLE prompt and looked at `g_cancel` only between passes (`:7652`). A 28.6k prompt went in one pass => 26 s uninterruptible (131k would be ~45 s). FIX (commit 67e36fd): step the pass in `sub_chunk` pieces, capped at the `T_pass` the scratch was actually sized for (`std::max(1, std::min(sub_chunk, T_pass))`), and check `g_cancel` at each. Measured engine-side: STOP at 2 s -> `DONE 0 8192 ... cancel` at 2.22 s, i.e. 0.22 s after STOP (was: the whole prompt).

Layer 2, the server: `generate()` waited `self.lines.get(timeout=10)` and looked at the cancel only when that timed out - so after a client FIN the STOP could be up to 10 s late, and the next request sat behind it. FIX (commit 2480d5a): poll at 1.0 s; a quiet tick yields the same `None` keep-alive. The FIFO must still be held during the STOP+drain (`serve/server.py:1723-1770`, `5243-5246`) - one stdin/stdout pipe and one GEN slot is what makes it necessary; the engine now answers the STOP in 0.22 s, so the drain is short.

End-to-end after both (real socket close, not a pooled connection): next request's first byte 0.24-0.51 s, from 24.8-26.6 s. The resend works because the abandoned pass ends quickly now, not because the server was latched.

#### Gates
- Backup `build\Release\maya-ik2.pre-cancel.exe` (10,072,576 B, sha256[:16] BDF19AE052946DB2) taken before the build.
- Release build clean; `ik2_kernels_test` -> `all passed`.
- Default identity: `IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0` score over 511 positions -> mean NLL 2.853005, PPL 17.3398, file SHA `05AB1AD2E9B07D25CDB914D4814881510BCBFF869A8AC8F025A57C638CB64165` (exact match to the pre-routerknobs reference), after BOTH the first and the guarded edit.
- Prefill cost: 28,624-token prompt, --gen 1, interleaved: old 37.11 / 36.25 s, new 36.11 / 35.04 s (-2 to -3 pct, i.e. none).
- Commits: `67e36fd` (engine), `2480d5a` (server) on `ik2-tuned`, unpushed.

#### Honest notes
- The diag lane's own reproduction used `requests`' `r.close()`, which returns the connection to a pool instead of closing it: the server never saw a FIN, so its 26 s "next request waits" was partly harness artefact. A real socket close showed the same shape but with the 10 s queue wait as the dominant term; the fix closes both.
- Ordering confound: the multi-turn arms ran one after another on a warming box (46-49 C at start), so absolute levels differ between arms; clocks were pinned at 1935 MHz throughout, so the trend does not.
- ik2 prints no expert-cache hit/miss counters to the server (`_parse_stat` at `serve/server.py:1709-1710` only understands GLM `STAT` lines), so the tier was excluded indirectly, not measured.
### Lab moved to ik2-tuned @ a666e9d (2026-11-25, user: "replace the lab maya version with our latest push")

- Lab repo checkout: branch `lab-latest` at `a666e9da` (fetched from a bundle of the fork tip). Previous branch `lab-tier0` @ `ea70aa37` preserved as `lab-before-ik2tuned`; previous binary preserved as `build/maya-ik2.lab-tier0` (md5 4e30318b). Server stopped with SIGTERM (port freed, 0 engine procs).
- Build: `cmake --build build --target maya-ik2 ik2_kernels_test` exit 0 -> build/maya-ik2 25,306,888 B, md5 a6e2d666. `ik2_kernels_test`: all passed (incl. KV4 codec cases).
- Config `maya-inkling-2-mini-lab.json` gained `IK2_E4LUT=0` (backup `.bak-before-ik2tuned`): the new tree defaults E4LUT ON and that lever measured -4 pct on sm_61. Explicit env wins, so the card keeps its setting.
- PAIRED A/B (6 interleaved rounds, live env + E4LUT=0, 65-id prompt, --gen 256, 131072):
  - old (lab-tier0 binary): 18.09 / 18.03 / 18.14 / 18.09 / 18.27 / 18.00 -> median **18.09**
  - new (a666e9d): 17.46 / 17.48 / 17.52 / 17.54 / 17.53 / 17.54 -> median **17.53 = -3.1 pct**
  - Expert tier identical in both arms (709 vs 708 of 3072, 2.8 GiB). Misses collapse on the new binary (4,463 vs 20,305 per run: the cache-bias 0.15 default working), yet decode is SLOWER: the Ampere-shaped kernel delta costs more on sm_61 than the router gains save. Same shape as the tier-0 wholesale-merge attempt (-6.1 pct); the surgical port remains the fastest lab binary.
- Server restarted on the new binary (setsid/nohup, ready in 27 s, /v1/models 200): banner `thinking level when a request names none: low`, ready line `images on`; live request `17*23` -> '391', 60 completion tokens, thinking 26/47 of 256 at 17.9-19.0 tok/s served.
- Decision left to the user: keep the latest tree (-3.1 pct decode, plus cache-bias/tail-skip quality trade unmeasured on the lab) or restore `lab-tier0` (copy `build/maya-ik2.lab-tier0` back over `build/maya-ik2`, or `git checkout lab-before-ik2tuned` and rebuild).
- The read-only ISA audit lane was cancelled on the user's order before producing any SASS data.
### Lab cross-layer prefetch (IK2_XPF): built, gated, DROPPED (2026-11-25, user asked to spend the idle link)

- Attempt: 3 files, +412 lines (`src/ik2/ik2_off.cuh` +18, `ik2_off.cu` +110, `ik2_main.cu` +284) Ã¢â‚¬â€ profile-ranked plan kernel, staging-only copies on `g_cs`, producer/consumer hooks. Default-off byte-identical PASS (8/8 `generated:` lines identical; `--score` both 511 positions mean NLL 2.855532, PPL 17.3837). Reverted; saved on the lab as `/tmp/xpf-attempt.patch`; `lab-pf` has zero commits.
- ON mode crashed: `cudaStreamSynchronize(g_s): illegal memory access` Ã¢â‚¬â€ experts with `nopin[e]` have no bytes in the pinned base (they live only in the file mapping `Ly.fh`), so the copy dereferenced unregistered pages.
- Measured (graph token path only; POP_OUT unset, CPU_FRAC=0, because the live path cannot run XPF), one run each, gen 39:

| arm | tok/s | link traffic | prefetch copies | staging share of picks |
|---|---|---|---|---|
| control | 11.52 | 70.3 MiB/token | Ã¢â‚¬â€ | 4.2 pct |
| IK2_XPF=8 | 4.88 | 1534.6 MiB/token | 354.1/token | 1.7 pct |
| IK2_XPF=16 | 4.42 | 1789.1 MiB/token | 422.9/token | 1.8 pct |

- WHY: 48 visits x 8 experts x ~3.9 MiB = ~1.5 GiB/token, 22x the control's traffic; the static profile's top-non-resident ranking hit the actual picks only ~2 pct of the time. The idle-link budget is ~18 ms/token which at ~0.63 ms/expert is ~28 experts/token = **0.6 per visit** Ã¢â‚¬â€ N=8 is 13x over budget, so even a perfect predictor could not fit.
- STRUCTURAL FINDINGS worth keeping: (1) `IK2_DF` (decode prefetch, staging-only, non-blocking) exists and is DEAD under every live config Ã¢â‚¬â€ `forward()` routes T=1 to `fast_token()` only if `(g_fast||g_off) && T==1 && g_pop.empty() && g_cpu_frac <= 0`, and the live config sets both `IK2_POP_OUT` and `IK2_CPU_FRAC=0.5`, so decode runs the host token path which fetches each miss with `EC.get()` and uses no staging ring. (2) The profile format is usable: `int32 n_layer, int32 E, uint64 counts[n_layer*E]` (24 x 128 here), already read by `IK2_WARM`. (3) Reviving prefetch would need: hook the `g_mv` host token path, never copy `nopin[e]` experts through the pinned base, and cap by a bytes budget (<=1 expert/visit).
- Lab restored: `build/maya-ik2` rebuilt from `a666e9d`, kernels test all passed, server up, `/v1/models` 200.
### Lab CPU_FRAC sweep 0.5 -> 1.0 (2026-11-25, user directive "sweep cpu frac from 0.5 to 1")

Six arms (0.5/0.6/0.7/0.8/0.9/1.0), 6 rotated interleaved rounds, gen 256 at 131072, 208-token prompt, live env + IK2_E4LUT=0, ON the live binary (/home/lab/maya/build/maya-ik2, md5 f0543cbb, build-id 16d34d5b...; byte-twin of a6e2d666 apart from .strtab nvcc temp names).

| arm | median tok/s | paired d vs 0.5 | median misses |
|---|---|---|---|
| 0.5 | 17.480 | - | 3,970 |
| 0.6 | 17.530 | +0.48 pct | 4,124 |
| 0.7 | 17.535 | +0.60 pct | 4,198 |
| 0.8 | 17.520 | +0.50 pct | 4,210 |
| 0.9 | 17.595 | +0.97 pct | 4,754 |
| 1.0 | 18.335 | +5.21 pct | 13,883 |

Confirm (3 extra interleaved with 0.5): 1.0 = 18.34/18.33/18.30, 0.5 = 17.47/17.52/17.49 -> paired +4.98/+4.62/+4.63 pct. Combined n=9: 0.5 17.48, 1.0 18.33, +4.86 pct median (orchestrator-verified from the raw generation lines: 1.0 min 18.29 > 0.5 max 17.52, no overlap). 0 deaths, 0 reruns.

DROUTE (gen 32): at 0.5 the lane is cap-bound (share == cap 0.50) and CPU-queue-bound per visit (0.28 vs 0.03 ms); at 0.7 the link limits (0.30 vs 0.37); at 1.0 the D2H/link term collapses to 0.00 and the lane takes every miss (2.55 experts/visit) with lane wait 0.204 ms/visit (total 1.88 ms over 2.88 s - not wall-saturated, simply no longer waiting on the link). Mechanism: intermediate fractions leave the CPU idle half the time; only ownership of all misses pays.

Costs: cache misses triples (3.9k -> 13.9k) because the lane absorbs them - that is the mechanism, not a regression. Output is NOT bit-identical across fractions (different experts computed on CPU vs GPU, different accumulation order), so any change needs the --score gate, not a hash gate.

Downtime 29 m 07 s (SIGTERM 14:15:47, stopped 14:16:38, ready 14:45:45); config left at 0.5 for the caller to move; server healthy on the unchanged config afterwards.
### CPU-lane gate: the +4.9 pct is lossless, but the cache bias steers by a stale table (2026-11-25, lab)

Ladder on lab HEAD a666e9d, 512-id score file, --chunk 1, 511 positions, live env + IK2_E4LUT=0:

| knobs (bias/tail) | CPU_FRAC | mean NLL | PPL | misses | top-1 div vs same-knobs 0.5 |
|---|---|---|---|---|---|
| 0.15 / 4 | 0.5 | 2.884912 | 17.9020 | 6,089 | - |
| 0.15 / 4 | 1.0 | 3.029286 | 20.6825 | 32,858 | 107/511 (20.9 pct) |
| 0.15 / 4 | 0.5 (repeat) | 2.916454 | 18.4757 | 6,023 | - |
| 0.15 / 4 | 1.0 (repeat) | 3.029286 | 20.6825 | 32,858 | 108/511 (21.1 pct) |
| 0 / 0 | 0.5 | 2.844982 | 17.2013 | 34,738 | - |
| 0 / 0 | 1.0 | 2.847839 | 17.2505 | 80,705 | 63/511 (12.3 pct) |

- Routing-neutral gap: +0.002857 (n pair) and -0.009054 (r pair) => a tie. The CPU lane's arithmetic is NOT lossy at this resolution, and 1.0 is exactly reproducible (3.029286 twice, identical 32,858 misses) whereas 0.5 drifted (2.8849 vs 2.9165).
- Default-knob gap: +0.144374 then +0.112832 => systematic, not drift. Flipped tokens carry mean lp delta -0.193 (degradation of the true token) in the default arms vs symmetric +0.043/-0.042 noise in the neutral arms.
- **DEFECT FOUND**: at CPU_FRAC=1.0 a CPU-lane miss never takes a VRAM slot (ik2_main.cu:4799-4805: `++EC.misses; where[i]=nullptr`; only the urgent/lazy branches call EC.get/copy_in), so `IK2_CACHE_BIAS` reads the resident table as "cheap to compute" while it is really "resident, not necessarily cheap" - the bias then steers the router toward stale residents, and `IK2_TAIL_SKIP` drops non-resident picks that the lane would have computed for free. Same defect shape exists at Windows' 0.5, where the lane serves part of the misses.
- Accounting sanity: hits+misses = 196,608 (48 visits x 512 tokens x 8 experts) in every arm; `score cache: 0.00 GiB copied` at 1.0 is correct, not a broken counter - a lane-served miss never calls copy_in.
- DECISION (user, 2026-11-25): "Lab: 1.0 with the bias off today" - no code change; lab config gets IK2_CPU_FRAC=1.0 + IK2_CACHE_BIAS=0, tail chosen by a 1.0 bias-off tail-4-vs-0 score pair.
- The proper fix (not commissioned): bias/tail predicates should test "cheap to compute" (resident OR lane-served), not "resident".


### Lab: the four corners of CPU_FRAC x cache bias (2026-11-25, lab, binary a666e9d)

The shipped CPU_FRAC=1.0/bias0/tail0 config measured 16.2 tok/s against 18.33 for the arm it was derived from, so the four corners were run: 6 rotated interleaved rounds, `--gen 256`, prompt = first 32 ids of hill-climb/prefill-tokens-512.txt, `--max-context 131072`, live env + IK2_E4LUT=0, IK2_POP_OUT=data/expert-profile-live.bin. All 24 runs rc=0.

| arm | CPU_FRAC | IK2_CACHE_BIAS | IK2_TAIL_SKIP | median tok/s | median misses | vs A |
|---|---|---|---|---|---|---|
| A (old live) | 0.5 | 0.15 | 4 | 18.010 | 4,608 | - |
| B (shipped) | 1.0 | 0 | 0 | 16.275 | 38,478 | -9.6 pct |
| C | 1.0 | 0.15 | 0 | 17.780 | 26,600 | -1.3 pct |
| D | 1.0 | 0.15 | 4 | 18.785 | 16,618 | +4.3 pct |

- Absolute values sit ~+0.5 tok/s above the earlier 18.33/17.48 pair (shorter prompt), so all four are RELATIVE-only; D/A = +4.30 pct reproduces the reference +4.86 pct in direction and size. B and C are bit-identical across rounds (misses constant), A varies 2,190-5,005.
- MECHANISM (DROUTE, --gen 32, 1,536 visits): A lane 1.25 experts/visit, queue 0.32 ms vs link 0.41 ms (link-bound), lane wait 0.048 ms/visit. B lane 5.47 experts/visit, queue 0.93 ms vs link 0.00 ms, lane wait 0.537 ms/visit (11x A). So with the bias OFF the CPU lane becomes the per-visit critical path; the +4.9 pct of CPU_FRAC 1.0 only exists when a steering knob keeps the lane small (D/A), which is the same knob defect that costs quality (+0.14 NLL, 21 pct top-1 flips at 1.0).
- The lossless route (not taken): IK2_LANE_THREADS scaling, so the lane can carry the full miss volume without steering.
- DECISION (user): revert the lab to arm A and stop lab tuning. Config back to IK2_CPU_FRAC=0.5 with no IK2_CACHE_BIAS / IK2_TAIL_SKIP keys (code defaults 0.15 / 4 in force); restarted and verified.
- Downtime for the 4-arm sweep: ~18 m 36 s (SIGTERM 14:12:09Z -> /v1/models 200 14:30:45Z).
### PolyStrata on the lab: closed by inspection of its own decode (2026-11-26, user verdict)

- Fresh clone `/home/lab/poly-v2` (simplexai-labs/PolyStrata, 205 MB) with the Inkling docs read; the plan was setup.sh --family inkling reusing the local UD-Q3_K_XL GGUF (--custom-gguf), the CUDA 12 / sm_61 engine, --kv q8_0 (fp8 needs Ampere+), and a lossless-defaults vs lossy-small-card A/B against Maya arm A (18.01 tok/s CLI, 19.1 served, prefill 87.4 tok/s at 102K).
- The build/install lane was dispatched and then cancelled: PolyStrata's decode on this GTX 1070 with Inkling-2-Mini is much slower than Maya's. No numbers recorded beyond that verdict; nothing was installed into the lab config, and no PolyStrata work is commissioned.
- Lab state confirmed after the stop: no strata/poly processes, VRAM 9 MiB used / 8,096 free, port 8095 free, Maya server intentionally down. Only the pre-existing `/usr/local/bin/strata-oc-watch.sh` (pid 5244, memory-clock watchdog) and the socat bridge on 8081 remain. `/home/lab/maya` untouched (arm A: CPU_FRAC 0.5 + defaults bias 0.15 / tail 4, E4LUT=0, KV fp8, CCACHE/XGLOBAL/KVLEND/ELASTIC/DECAY on).

### Lab ISA audit of the attention loops (2026-11-26, read-only, sm_61 / GTX 1070)

Method: no build, no bench, no server change. `cuobjdump -sass` (CUDA 12.8 at /opt/cuda-12.8; the default /opt/cuda is 13.4 and cannot disassemble sm_61) over the existing `build/maya-ik2` of `lab-tier0` @ ea70aa37, landed with `nsys stats` on the existing 23 Nov capture, plus GGUF metadata and code reads.

Card measured (nsys TARGET_INFO_GPU, not spec sheets): **15 SMs** (not 20), 1.7845 GHz at capture, DRAM 256.256 GB/s, 65,536 regs/SM, 64 warps/SM, **48 KB max dynamic smem/block opt-in**. Peak FP32 6.85 TFLOPS, issue capacity 1.14e11 warp-instr/s.

**Finding 1 - the 947.6 s prefill attention runs no in-tree MMA kernel.** `attn_flash_f16_kernel` is gated off on Pascal (`if (cls < 80) g_flash = false`, main.cu:6060) AND cannot launch there anyway: kFaSmem = 88,064 B (kernels.cu:1227) against the 48 KB opt-in cap; it is compiled with REG:255 and STACK:1200 (spills) and never runs. The real path (main.cu:1850-1935) is: `unpack_kv_fp8_to_f16_vec4` -> cuBLAS `maxwell_sgemm_fp16_128x32_tn` for QK^T (m=nk, n=Tq, k=128, batch=3) -> a bias GEMM (`splitKreduce_kernel`) -> `attn_probs_bias_f16_kernel` softmax (global-memory pass) -> cuBLAS for PV. At 102K the query tile collapses: `Tq = lg_cap/(H*nk_ub) = 28.36e6/(24*102020) = 11` (144 at 8K), because the 256-query refill wants 3.2 GB and `lg_bytes >= avail` refuses it beside the 2.8 GiB expert pools (main.cu:4839-4856). So the dots are **n=11 skinny GEMMs, ~1.2 M launches**: 947.63 s / 102,020 tok = 296 GFLOPS = **4.3 pct of peak** (8K: 417 GFLOPS, 1.08 ms/token). The growth is ~T^2 work, not a cliff.
Dead on sm_61: `wgmma` (SM90-only, else __trap), `mma884` (only reached by attn_decode_v70 / attn_split), the flash kernel. Live: `mma16816`'s <700 branch (32 SHFL + 64 FFMA + 32 half2->float2 per m16n8k16) = the decode hot path, and `attn_probs_bias_f16` (prefill softmax).

**Finding 2 - decode attention IS an ISA problem, and it is issue-bound, not FMA-bound.** `attn_decode_mma_kernel<uint8_t>` (kernels.cu:1608-1798, launched grid (Hkv=8, n_split=7), block 128, smem 0, REG:128, launch_bounds(128,4) => 16 warps/SM). SASS of the per-step loop = 4,026 instructions per 16-key step: FFMA 1,140 (28.3 pct), F2F.F32.F16 800 (19.9 pct), int/addr/PRMT/LOP3 1,674 (41.6 pct), SHFL.IDX 404 (10.0 pct), LDG 77, misc 117 = **251.6 instructions per key per lane for 8 useful FMAs**. Work = 8 full visits x 8 KV heads x 102,020 keys = 6.53e6 key-units => 1.64e9 warp-instr => 14.4 ms at 100 pct issue; measured ~33 ms (44 pct of issue peak) vs a 6.5 ms DRAM floor. Waste source: m16n8k16's n=8 columns against R=3 heads, plus 50 F2F and 25 SHFL per key.

Geometry confirmed: head_count 24, head_count_kv 8 (GQA=3), head_dim 128, sliding_window 1024 every 6th layer => 24 layers, 20 sliding, 4 full, looped 6..17 x3 = 48 visits. KV = FP8 E4M3 with **one fp32 scale per row (per token per KV head)**, folded at store (store_k_warp, kernels.cu:327-378) and consumed via the e4m3x4_h4 bit trick (kernels.cu:1187-1202) with sc = qk_scale*log2e (main.cu:2664-2666) - not per-32, not per-tensor.

Priced (none commissioned; user deferred A2):
- A1 (1-2 d): hoist pointers/bias addressing, fold kv_cap wrap out of the step, keep uint4 fp8 loads -> ~1.1x.
- A2 (1-2 w, lossless): stop emulating m16n8k16 - pack 2 KV heads/warp so all 8 columns carry heads (3+3), or a 4-FFMA dot + 5-SHFL reduce per key-head. Per-key stream ~40 instr => issue floor 2.3 ms, DRAM 6.5 ms binds: attention 33 -> 7-9 ms, token 67.4 -> 42-45 ms (**1.5-1.6x**), same fp8 values with fp32 accumulation.
- A3 (1 d): regs 128 -> 96 for 24 warps/SM; only pays after A2.
- B (2-4 w, LOSSY, needs authorisation): int8 DP4A for QK+PV (~35-40 instr/key) => 3-5x on the stage, token ~30-35 ms; needs per-32 fp32 KV scales (+12.5 pct bytes) since the per-row fp8 scale is too coarse for int8 symmetry; QK error ~0.3-0.6 pct, PV on P in [0,1] is the sensitive part.
- Prefill structural (unpriced): sm_61-native fused kernel at <=48 KB smem, or a query-tiling scheme that fits the logits scratch beside the expert pools.
Not proposed by design: cp.async (absent on Pascal; the plain-copy emulation at kernels.cu:974 buys nothing) and half2/HFMA2 (1/64 rate on sm_61).
Missing measurement: a one-shot `ncu --set full` over a 102K prefill (none exists; attribution came from the code path plus 8K->102K scaling).

### Lab API "returns nothing": a 104k-token prompt against a 300 s client timeout (2026-11-26)

Symptom: API requests produced nothing while short chat worked. The server was healthy throughout (8095, `/v1/models` 200, engine pid 987148) - this was not a port or process fault.

Evidence from `/home/lab/maya/server-relaunch.log`:
- `reading the prompt: 104,358 tokens` started at 19:06:25, 19:11:30, 19:16:35, 19:21:41, 19:26:46, ... - six attempts, each exactly ~305 s apart, each ending `done: 0 tokens in 305 s (0.0 tok/s) (cancel, cancel=True)`. That is a 300 s client timeout plus automatic retry.
- Same window, sizes and prefill line counts (1 line/s): 76,521 tokens -> 281 s; 82,511 -> 320 s; 82,783 -> 773 s; 104,358 -> 1,743 s of logged progress before cancel. One 82,783 attempt was still reading at 186 s when `cancel=True` landed at 198 s.
- Every request that completed in the same window was short: `60 tokens in 4 s`, `16 in 2 s`, `32 in 2 s`, `106 tokens in 6 s (18.0 tok/s) (stop)`.

Arithmetic: measured prefill is 87.4 tok/s at 102K, so 104,358 tokens needs ~20 minutes (1,167 s measured for a 102,020-token document) against a 300 s budget. The call cannot succeed as configured.

Compounding factor: a cancelled prefill saves no prefix snapshot, so each retry repeats the whole read from zero - a livelock that also pins the GPU indefinitely (the six retries burned ~30 minutes of card time producing nothing).

Second trap found on Windows in the same investigation: `max_tokens` covers the thinking block too. An 18,930-token prompt with `max_tokens 48` used all 48 on reasoning and returned empty `content` while the engine logged a perfectly successful `done: 48 tokens in 27 s (18.4 tok/s)`.

Resolution (user's choice): raise the API client's timeout above ~25 minutes for this endpoint; do not cancel mid-read; give `max_tokens` room for thinking plus answer. The engine and config are unchanged.

### Lab VM headroom: IK2_ROOM_MB 64 -> 256 (2026-11-26, user request "let a bit more of vram headroom on the lab , like free 256mb")

- Edit: `maya-inkling-2-mini-lab.json` live env block `IK2_ROOM_MB` "64" -> "256" (backup `maya-inkling-2-mini-lab.json.bak-room256`); `installer.as_set_up.env` deliberately left at 64 because that block is the historical record of what setup.py wrote, not live config.
- Verified from `/proc/<engine>/environ`: `IK2_ROOM_MB=256`, `IK2_CPU_FRAC=0.5`.
- Effect: idle VRAM free 24 MiB -> 214 MiB (nvidia-smi used 7,891 of 8,192; the rest is driver overhead). Tier loses roughly 36 expert slots of ~709.
- No speed cost measured: quick prompt wall 1.234 s before and 1.234 s after; a 160-token answer served at 18.5 tok/s (inside the usual 17.5-19.5 band).
- Restart used the standard setsid/nohup recipe, ready in 24 s, server pid 1004969, engine pid 1004984.

### A2 decode rewrite, attempt 1: lossless, but aimed at a kernel this box never launches (2026-11-26, lab)

Built as specified on branch `lab-a2` (commit `b0c04bf`, off `lab-latest` @ a666e9d), +185/-2 in `src/ik2/ik2_kernels.cu`: `attn_decode_at2_kernel<KVT,R>` - 16 lanes a key, 8 dims a lane, K/V read and converted once and shared by all R heads, 4-step `shfl_xor` tree, bias element riding the same tree, a warp = 2 keys with independent halves merged at the end, fp32 accumulation over the same fp8 values. Gated `IK2_AT2=1`, default off.

Gates all passed: build + `ik2_kernels_test` (AT2 is MORE accurate than the emulation against the test's double reference: worst error 0.00 of tolerance vs 0.03-0.07); default-off identity byte-exact (greedy sha `9cda1c2eaccc3833`, score payload sha `42b67b08d405bd32`, NLL 2.863027); ON-mode identical to 0.000000 (0 of 511 top-1 divergences).

Speed: 17.49 -> 17.50 tok/s (+0.03 pct) on the live env, 11.54 -> 11.54 with CPU_FRAC=0, prefill untouched (314.9 vs 314.5).

WHY IT IS INERT (the finding that matters): nsys at 8192 ctx shows decode attention is `attn_split_kernel<u8>` - 2,256 instances x 382 us = 18.3 ms/token - and `attn_decode_mma`/`v70`/`at2` appear in NO trace. The fast token path (the only caller of `attn_decode_mma_fp8`) requires `g_pop.empty()`, i.e. `IK2_POP_OUT` unset, and without POP_OUT the model OOMs at load (11.4 GiB of experts on 8 GiB). The live config therefore always runs the host token path with the scalar split attention. The audit's 251.6 instr/key/lane was real (SASS reproduced) but described the wrong kernel: `mma<u8>` 251.6 instr/key (14.4 ms floor), `v70<u8>` 134.5 (7.7 ms), new `at2` 171.5 (9.8 ms).

Also found: any CLI prompt above 8192 illegal-accesses at `ik2_main.cu:4416` - pre-existing, reproduces on the pre-change binary at 10k/12k/16k/22k and regardless of ROOM 64/256, KVLEND, ELASTIC. The server's chunked path is unaffected (26,668-token requests have completed).

Next: the same rewrite aimed at `attn_split_kernel` behind `IK2_AT2S` (dispatch 2026-11-26), which is 49 pct of the deep decode token.
### Long-prompt illegal access: a tail-skip fill slot counted as a row (2026-11-26, lab, branch lab-a2)

NOT the cross-stream KV-lending hazard the earlier arms suggested. Fault: a plain out-of-bounds write in the MoE row bookkeeping.

Mechanism (proved): tail_apply_kernel gives a left-out slot, at weight 0, an expert the same token already picked ("lowest resident kept expert" = a popular one). run_prefill_moe counted an expert's rows by SLOT and documented cnt_e <= T, while the expert scratch ex16/h16/y32 is [T] (a row is a token). When the fill expert is picked by every token, cnt_e = T + #fills (measured 4329 picks over 4096 tokens, 225 zero-weight slots), so gather_f16_16_kernel writes cnt_e rows past the end; the sticky error surfaces at the next cudaStreamSynchronize(g_s) in the routing D2H (main.cu:4425), which read as idle-wedge. The duplicate row also raced its own token's row in scatter_add_rows (non-atomic +=).

Repro is PASS length, not prompt length: CLI --tokens 9000 faults at --chunk 4096 and 8192 (every time) but passes at 3072/3584/2048; 22067 @ chunk 2048 passed while 22067 @ 4096 faulted. CUDA_LAUNCH_BLOCKING=1 still faults (constant OOB, not a race); KVLEND/ELASTIC/OVERLAP/FLASH off all still fault. compute-sanitizer memcheck gave no kernel report (only the API illegal-address at the sync) - the signature of an OOB write into another allocation; a temporary per-phase sync trace then localised it (visit 29, MoE phase, T=4096).

Fix (commit f5d3f2b on lab-a2, +18/-3 in src/ik2/ik2_main.cu): a repeated slot shares its pick's row (inv[i]=inv[i-1]) and adds its 0 weight into that row's (wtr[row] += wt[i]), so cnt[e] counts one row per (expert, token) again and the [T] scratch invariant holds. No buffer, launch or VRAM change; nothing changes when nothing is left out. Pre-fix binary kept at build/maya-ik2.prekvfix.

Gates: build clean, ik2_kernels_test all passed. CLI post-fix rc=0 for 9000@4096, 9000@8192, 12000@8192, 22067@4096, 22067@2048, 9000@4096 with IK2_TAIL_SKIP=7; generated ids identical to the pre-fix chunk-2048 runs. Identity pre vs post binary: greedy 40 tok sha de1aa7dbdeb2be5a (3 reps each), --score --chunk 1 over 512 ids payload sha 1c874e32e7023ab4 / mean NLL 2.754963 (2 reps each) - byte-identical. Server (live env, IK2_AT2S=1, config md5 1c89a63d unchanged): 22,093 x3 clean (prefill 81.6/83.1/82.9 s, 64.3/64.4/70.4 ms/tok, 15.56/15.53/14.20 tok/s), 26,426 clean (104.9 s, 66.0 ms/tok, 15.16 tok/s), 20,633 clean (77.5 s, 64.8 ms/tok, 15.42 tok/s), /v1/models 200 after each, engine never restarted.

Deviations: no pre/post A/B of the SERVER failure - the OOB is proven real, deterministic and gone, but "the server's probabilistic 22k failure is this bug" is inference (the server runs --chunk 2048, where one fill on an expert already at cnt=T can just cross the boundary - which also explains why KVLEND/ELASTIC off changed residency and made it vanish). CUDA_LAUNCH_BLOCKING=1 did NOT silence the CLI fault (the earlier report said it did); the launch it names (swiglu_cap_f32) is one step after the culprit.

New observation, untouched: a short completion issued right after the 20.6k requests (cached_tokens = its whole prompt) answered with reasoning that quoted the PREVIOUS 20.6k prompt ("Chapter 5505, opening note 505531") - a possible snapshot-restore state leak; a fresh uncached short prompt answers correctly.\n\nDowntime 64 min 22 s (15:45:36 -> 16:49:58 local), server left UP on 8095 with the live config.\n
### Prefix cache restored state from the wrong conversation (2026-11-26, lab, branch lab-a2, commit 3846c36)

- Symptom (user-visible): a short prompt with `cached_tokens` equal to its whole self was answered with reasoning that quoted the PREVIOUS long prompt. Silent wrong output on the served path; a long prompt repeated after another long prompt could be answered as the other one (20,622-token prompt given back "Chapter 1101, opening" from the 22,082-token prompt).
- Reproduction 3/3, order-dependent: long -> short -> short (probe/B: short long short) and long-A -> long-B -> long-A all fail; long -> single short cannot (no snapshot yet). C2 proved caching itself works (repeated 20,622-token prompt: cached 20622 in 0.2 s). Corruption tracks the most recent prompt, not the requested one.
- Mechanism: `struct Snap` (ik2_main.cu ~7285-7295) holds the 4 convs (h, 48 visits) and the sliding layers' KV windows only - a FULL layer's K/V is never snapshotted ("positions rewrite cleanly", ~7284). A restore SKIPS the snapshot's whole prefix, so full-layer rows keep whatever prompt last wrote them. Rung 1a matched the snapshot by the snapshot's OWN ids and resumed at its `pos`; it never consulted `hist`, the engine's record of which tokens the state actually holds. Result: convs from the request's snapshot, full-layer K/V from another conversation. One 8-slot Snap ring is shared across requests by design (`reset()` keeps snapshots when `g_ccache`) and `pos` is reset per request (~7729-7737) - the ring is not the bug.
- Fix (3846c36, +15/-5, one file): the state match is hoisted into `state_match()` and the true common prefix `L` of `hist` and the request is computed BEFORE the CCACHE block; the rung-1a candidate filter is now `s2.pos > L` (:7632) instead of `s2.pos > ids.size()`, and `state_match()` is re-run after a restore so `L` is the restored prefix. Everything inside `[0, L)` is the request's own on every layer; the existing snapshot path already worked under exactly that invariant.
- Cost, stated plainly: returning to an OLDER conversation no longer resumes from its snapshot - it prefills (D3: 83 s instead of 5.9 s with a wrong answer). The agent-turn flow (same conversation, prompt extended) is untouched (it never needed a restore; `hist` covers it). The sound way back is snapshotting full-layer rows (~80 MB per 20k-token prefix here), a separate VRAM-budgeted change, not a guard.
- Gates: build clean, `ik2_kernels_test` all passed. Non-cache identity unchanged (greedy sha `de1aa7dbdeb2be5a`, score payload sha `1c874e32e7023ab4`, NLL 2.754963). Cache correctness after the fix: B3/B4, C3/C5 all `cached=0` -> `content='OK'`, no mention of the long prompt; D3 `cached=0` -> full 20,622-token prefill and reasons about A's own content. Engine-level (`--serve` GEN lines, CPU_FRAC=0, 200-token prompts): A,A,B,A,A -> restores logged only where sound (`restored the snapshot at 200 ... (state held 200)`), and A1==A2==A3==A4 token-for-token. Caching still works: repeated 20,622-token prompt `cached=20622`, HTTP prefill 0.0 ms, TTFT 0.2 s vs 77.5 s fresh. Served speed: fresh long prefill 76.6 s pre / 77.5 s post, decode 21.4 / 21.5 tok/s (noise).
- Downtime: three restart cycles, 9 m 07 s total (17:05:32->17:06:45, 17:12:07->17:13:21, 17:22:25->17:29:05 with the server down for the gate round). Server left UP on 8095, live config unchanged (md5 `1c89a63d`), `IK2_AT2S=1`, /v1/models 200.
- Caveat banked: with `IK2_CPU_FRAC=0.5` greedy decode is NOT bit-reproducible (same 400-token prompt uncached gave three different continuations - the lane split is timing-driven). "Same prompt, same answer" is only a valid gate with `IK2_CPU_FRAC=0`. Pre-existing, not the cache.
- Not done: full-layer K/V snapshots (the real repair for cross-conversation reuse); README/CHANGELOG entries; nothing pushed.
### A2S at 100K: the deep win is 2.05x, and it grows with depth (2026-11-26, lab, branch lab-a2 @ 3846c36, measurement only)

- Arms: 99,689-token prompt each (a 381,945-char harbour-operations log with a counter per block; needle paragraph at 77.9 pct depth), different opening line and needle code per arm so no prefix was shared, `cached_tokens: 0` on both. temp 0, max_tokens 128, non-stream, client timeout 3600 s, run detached.
| arm | prompt_tokens | prefill | decode | request wall |
|---|---|---|---|---|
| ON `IK2_AT2S=1` | 99,689 | 1,070.3 s, 93.1 tok/s | **83.02 ms/token, 12.0 tok/s** | 1,081.1 s |
| OFF `IK2_AT2S=0` | 99,689 | 1,070.4 s, 93.1 tok/s | **170.48 ms/token, 5.9 tok/s** | 1,092.3 s |
- Delta: **2.054x decode rate, 87.45 ms/token removed = 51.3 pct of the OFF token**. Prefill delta 0.009 pct (noise) - prefill is untouched by design.
- Orchestrator cross-check from the server log itself (`done:` lines): `17:53:23 done: 128 tokens in 1081 s (12.0 tok/s)` and `18:13:08 done: 128 tokens in 1092 s (5.9 tok/s)`; with the 1,070 s prefill on both sides the decode portions are ~10.7 s vs ~21.6 s for 128 tokens = 83 vs 169 ms/token. The fixer's ms/token figures are reproduced from the log alone.
- Depth trend measured so far: shallow **+3.23 pct** -> 20,753 tok 84.63 -> 62.14 ms (1.362x) -> 99,689 tok 170.48 -> 83.02 ms (**2.054x**). The win does not fade: the end-to-end ratio approaches the kernel's 3.26x as attention's share of the token goes to 1. Implied split at 100K, if the kernel ratio holds: attention ~126 ms of the OFF token (74 pct) and ~38.7 ms of the ON token, leaving a ~44 ms non-attention floor (expert streaming/MoE). That 74 pct is higher than the ISA audit's 49 pct - the two cannot be separated without a profiler run at depth (not done; no code change was allowed).
- Needle recall: both arms quoted their OWN code verbatim in the reasoning (`4815-ALPHA-77` ON, `9062-OMEGA-31` OFF); `content` was empty because the 128-token budget went to thinking. Incidental live confirmation that the 3846c36 cache fix holds at 100K (no cross-arm bleed).
- Serving fact of its own: deep prefill is **93.1 tok/s at 99.7K (17 min 50 s per request)** vs 297 tok/s at 20.6K - the prefill cliff is unchanged by AT2S and is now the dominant cost of a deep request.
- Downtime 3 m 44 s (three restart cycles: 74 s / 76 s / 74 s). Config restored byte-identical (md5 `1c89a63d1c22161c70e4b782cceeccf9`), `IK2_AT2S=1` in force, `/v1/models` 200, one short completion `'DONE'` with no long-prompt content, no stray processes.
- Deviations: prompt is 99,689 tokens (not exactly 100,000); needle answers landed in `reasoning_content`; the watchdog defaults to 90 s (not 180) and only fires on an engine that is silent AND idle, so it would not have tripped a working prefill - `MAYA_ENGINE_STALL_S=3600` and `MAYA_REQUEST_QUIET_S=3600` were exported on the arm command lines only and are unset in the final server.
### A0 fp16 scores: the deep prefill win is 1.50x (2026-11-26, lab, branch lab-a2 @ b7ddd79)

Gate `IK2_SCFP16=1` (default off) stores the attention score buffer as fp16 instead of fp32, doubling `lg_cap` slots at the same byte budget. Committed `b7ddd79` (4 files: main.cu lg_score_cap/sc_type/sc_ptr/dispatch, kernels templated probs, parity tests).

Depth trend (same binary, CLI, --gen 1, live knobs):
| prompt | OFF | ON | delta |
|---|---|---|---|
| 20,607 | 273.5 / 273.3 tok/s | 289.4 / 289.1 | +5.4 pct |
| 40,000 | 216.2 | 247.2 | +14.4 pct |
| 99,674 | 1064.98 s / 93.6 tok/s | 710.10 s / 140.4 tok/s | -33.3 pct wall, +50.0 pct |

Provenance (engine lines, back-to-back GPU-exclusive, 19:37-20:07): `prompt: 99674 tokens in 1064.98 s (93.6 tok/s)` vs `prompt: 99674 tokens in 710.10 s (140.4 tok/s)`. OFF reproduces the server-side 93.1.

MECHANISM (why super-linear): `Tq = lg_cap / (H * nk_ub)` so `Tq âˆ 1/nk`; blocks per pass `âˆ nk`; the prefix fp8->f16 unpack runs ONCE PER BLOCK (`main.cu:1992-2008`) and is O(nk) per block => O(nk^2) unpack traffic per pass. Halving Tq halves that quadratic term as well as the score bytes and doubles tile fill. At 20.6k the GEMMs dominate; at 100k the unpack dominates. The gate therefore does part of A2's job (the per-block re-unpack) for free.

Tq proof (IK2_SCFP16_LOG): 8192 pass 341 -> 512 (25 -> 16 blocks); 40k deepest chunk 69 -> 139 (16 -> 8); 100k Tq 28 -> 56, blocks 49 -> 25.

AUDIT CORRECTIONS (authoritative over the earlier scoping report):
- `lg_cap` is floored by `64 << 20` => 67,108,864 score slots = 256 MiB, NOT 28,360,704 / 113.4 MB. So Tq at 102,020 keys is 27 -> 54, not 11 -> 22, and cuBLAS' 32-wide n-tile was already 84 pct full at 27 - the 'tile starvation' argument was void.
- `kRelbRows = 512` pins Tq in BOTH modes for nk <= ~10.9k, so 8k/20.6k arms are structurally blind to this gate.
- The 256-query refill path is DEAD on this model (W.T_sup = 0 because c.n_pass == 3, main.cu:6790; big_begin early-returns :5109).

QUALITY PRICE (labelled loss, prefill path only; `--score --chunk 512`, 511 positions): NLL 2.757829 -> 2.771214 (+0.0134, +0.49 pct), PPL 15.766 -> 15.978, 37/511 argmax flips (7.2 pct), mean |dlp| 0.101 (max 1.99), top-32 overlap 0.94 (min 0.72). Greedy 40 @65 changes de1aa7db -> ba9cde27. Note `--score --chunk 1` cannot see the gate (T=1 runs the decode path).

Gates: build clean; ik2_kernels_test 835 checks all passed (gate on and off) incl. new fp16-vs-fp32 parity cases; default-off identity exact (greedy de1aa7dbdeb2be5a, score payload 1c874e32e7023ab4, NLL 2.754963); decode flat (62.8 ms/token both arms at 20.6k).

Deviations: 100k arm ran as CLI ids (99,674) vs the earlier server prompt (99,689, +15 template tokens); IK2_SCFP16_LOG on for both arms (identical overhead); second arm had warm page cache (load outside prompt_s). A first cut using __half2float(uint16_t) converted the integer rather than the bits (NLL 12.65) - fixed to h2f(), parity test added.

Downtime 31 min 52 s. Server restored UP on 8095 from the untouched live config (md5 1c89a63d1c22161c70e4b782cceeccf9), IK2_AT2S=1, ROOM_MB 256, no IK2_SCFP16.
### Score budget sizing: 512 MiB buys +29.5 pct deep prefill at zero deep-decode cost (2026-11-26, lab, branch lab-a2 @ 0b2ee38)

- Mechanism recap: `Tq = lg_cap / (H * nk_ub)`. At 100k keys, every MiB of score budget is ~0.22 queries of Tq, and Tq sets how many query blocks re-run per prefill pass. cuBLAS runs the same QK/PV products about twice as fast per FLOP at n=56 as at n=28, so raising Tq is the deep-prefill lever (A0 proved it at 28 -> 56).
- Gate generalized in `0b2ee38` (src/ik2/ik2_main.cu +22/-13): `IK2_SC_MB=<MiB>` sizes `lg_cap = MiB*1048576/sizeof(score)`; `IK2_SC512=1` kept as an alias for 512; unset = the 64 Mi score floor (256 MiB). Banner names both buffers.
- VRAM accounting (measured, not assumed): `lg16` aliases `gu32`; `gu32_bytes = 4*max(..., (lg_cap+1)/2)` so the lg16 term is `2*lg_cap` bytes. **The MiB asked for is allocated twice** (lg + lg16), so 512 MiB costs ~1 GiB, and the tier pays for it.

| budget | prefill 99,674 | tok/s | Tq | blocks/pass | tier | expert bytes | gain | tier cost |
|---|---|---|---|---|---|---|---|---|
| unset (256 MiB) | 710.51 s | 140.3 | 56 | 25 | 631 slots / 2.5 GiB | 319.7 GiB | - | - |
| 384 MiB | 599.00 s | 166.4 | 84 | 17 | 564 / 2.2 GiB | 341.2 GiB | -15.7 pct / +18.6 pct | -10.6 pct |
| 512 MiB | 548.49 s | 181.7 | 112 | 13 | 501 / 2.0 GiB | 364.6 GiB | -22.8 pct / +29.5 pct | -20.6 pct |

- 384 MiB buys 69 pct of the gain for 51 pct of the tier. Not saturated at n=112: the deeper the prompt, the bigger the share of the win (40k was only +8.0 pct at 512).
- 40k prompt: off 161.67 s (247.4) / 512 MiB 149.69 s (267.2), Tq 139 -> 279.
- Caps verified (main.cu:2012-2013): `Tq = max(1, min(T-ts, lg_cap/(H*nk_ub)))`, then `min(Tq, kRelbRows=512)` only when `W.relb` is set, so it does not bind at depth; at 8,192 keys `kRelbRows` pins Tq=512 in both modes, which is why an 8k arm cannot see the change.

DECODE, the deciding measurement (fresh process, same 99,674-token prompt, --gen 128, IK2_AT2S=1):
| arm | prefill | generation | ms/token | decode misses |
|---|---|---|---|---|
| unset | 710.73 s | 127 tokens in 10.64 s (11.93 tok/s) | 83.78 | 2,649 |
| 512 MiB | 548.66 s | 127 tokens in 10.65 s (11.92 tok/s) | 83.86 | 3,397 |
- +0.10 pct = flat; the 128-token outputs are token-identical. The tier loss (+28 pct decode misses, 631 -> 501 slots) does not reach the deep decode critical path. Earlier shallow check: 62.83 -> 63.23 ms/token (+0.6 pct).
- Quality: the budget is numerically neutral. `--score --chunk 512` payload sha `9556e260ddaf880b`, NLL 2.771214, PPL 15.978023 identical at 256/384/512; first greedy token at depth `3256` in all three arms. It adds nothing to the fp16-score price (2.757829 -> 2.771214, 37/511 flips, top-32 0.94).

GATES: build clean; `ik2_kernels_test` all passed unset / IK2_SC512=1 / IK2_SC_MB=384; unset identity greedy `de1aa7dbdeb2be5a`, `--score --chunk 1` `1c874e32e7023ab4`, NLL 2.754963.

CAVEATS
- `--chunk 8192` with >=512 MiB OOMs at load (`cudaMalloc` in ik2_main.cu:452, before tier planning). The served config runs the default `--chunk 2048`, which loads comfortably.
- Back-to-back process loads briefly hit `expert cache: no slot free (slots 16, ...)` while the previous process's VRAM was not yet reclaimed: the tier is planned from free VRAM with little slack. Script artifact, but it is the same latent pool-floor-8 death we know.
- A0 record correction: the fp16-score ON-mode greedy sha is `5c2fb58926bb5035` (3 stable runs), not `ba9cde27`, which predated the fp16-load fix in that session.
- nvcc is not byte-reproducible on this lab: identical source rebuilt to md5 `d6bcac25` vs the serving `50179d9d`. Binary hashes are not an identity gate here; behavioural gates (greedy sha, score payload sha) are.

DECISION: enabled 512 MiB on the lab (user). Config env gains `IK2_SC_MB=512`, backup `maya-inkling-2-mini-lab.json.bak-pre-scmb512`, config md5 `1c89a63d...`/`1af46daf...` -> `9f7c57ef86bf236009331fff6ac52230`; server restarted (SIGTERM 51 s drain, ready 22 s), engine env verified `IK2_SC_MB=512, IK2_SCFP16=1, IK2_AT2S=1, IK2_ROOM_MB=256, IK2_CPU_FRAC=0.5`. Lab deep prefill is now ~9 m 09 s per 100K prompt (was 17 m 45 s before A0, 11 m 50 s after).
### Chunk sweep and the deep-token profile: 4096 is +3.7 pct prefill, and the expert floor is launch-bound (2026-11-26, lab, branch lab-a2 @ 0b2ee38)

Enablement proof for `IK2_SC_MB=512` (the `--serve` mode prints no budget banner): a live 99,700-token request prefilled in ~562.5 s (~177.3 tok/s, vs 181.7 CLI) and decoded 128 tokens in ~10.5 s (~82.0 ms/token). Both match the 512 MiB expectation, so the budget is in force. That request's answer was empty (`finish=length`, content '') because the 128-token cap went to the reasoning trace; the timing, not the content, is the proof.

CHUNK SWEEP, 99,674 tokens, shipped env (`IK2_SCFP16=1`, `IK2_SC_MB=512`), GPU-exclusive CLI:
| `--chunk` | prefill | tok/s | Tq | blocks/pass | tier | expert bytes | misses |
|---|---|---|---|---|---|---|---|
| 1024 | 605.45 s | 164.6 | 112 | 4 (last T=346) | 617 / 2.4 GiB | 600.5 GiB | 160,468 |
| 2048 (shipped) | 548.64 s | 181.7 | 112 | 13 | 501 / 2.0 GiB | 364.6 GiB | 96,686 |
| 3072 | 539.93 s | 184.6 | 112 | 13 | 419 / 1.7 GiB | 279.8 GiB | 74,009 |
| **4096** | **528.23 s** | **188.7** | 112 | 13 | 307 / 1.2 GiB | 246.2 GiB | 64,731 |
- 4096 is **+3.7 pct** over the shipped 2048; 1024 is Ã¢Ë†â€™10.4 pct. Control reproduced 548.49 s Ã¢â€ â€™ 548.64 s (0.03 pct).
- Tq is identical (112) in every arm, so this isolates per-pass overhead, and the mechanism is expert traffic: larger chunks mean fewer passes and far fewer expert copies (364.6 Ã¢â€ â€™ 246.2 GiB), which outweighs the tier shrink 501 Ã¢â€ â€™ 307 (a chunk sets `Tm`, so the pass scratch eats the tier).
- 4096 loads fine at chunk 4096; the OOM boundary is 8192 with the 1 GiB of score buffers.

DEEP-TOKEN PROFILE (nsys `--trace=cuda --delay 600 --duration 60` over `--gen 1200`; the window was verified 100 pct decode via 706 LM-head instances; a first capture that mixed prefill tail was discarded):
| where | ms/token | pct | launches/token |
|---|---|---|---|
| attention (A2S split + combine + attn_res + prep_qkv) | 32.23 | 37.9 | 288 |
| expert kernels (gate/up/swiglu + down + weight decode) | 27.84 | 32.8 | 117 |
| LM head (`mv_blocks<8,2>`) | 6.82 | 8.0 | 1 |
| dense projections (qkv/wo/router/out) | 10.38 | 12.2 | 345 |
| routing/loop gates/tail/conv/rms/combine | 4.06 | 4.8 | 579 |
| kernels total | 81.33 | 95.7 | 1332 |
| gap (wall Ã¢Ë†â€™ kernels) | 3.65 | 4.3 | Ã¢â‚¬â€ |
- Host launch API is 5.9 ms/token (940,439 `cudaLaunchKernel` in 60 s) but fully hidden behind 50.8 s of `cudaStreamSynchronize`: the host waits on the GPU.
- **Verdict: launch/occupancy-bound.** Expert picks run at 72.5 Ã‚Âµs a pick for 11.3 MFLOP and ~2.9 MB of weights = 156 GFLOPS (2.3 pct of peak) and 40 GB/s (20 pct of HBM), across 117 launches of ~6.5 picks each, ~250 Ã‚Âµs apiece. Attention A2S is ~20 GB/s and ~60 GFLOPS. Only the LM head approaches a roofline (36 GB/s, 18 pct of HBM). GPU busy 95.7 pct, so the 4.3 pct idle is launch ramp (1332 Ãƒâ€” ~2.7 Ã‚Âµs).
- Therefore slot-batching (32 slots a launch) should roughly halve the expert floor Ã¢â€°Ë† Ã¢Ë†â€™14 ms/token (Ã¢Ë†â€™16 pct of the deep token) Ã¢â‚¬â€ the largest remaining item outside attention. Kernel-driven row tables alone are worth ~3-4 ms (the size of the gap) unless they also remove the per-visit routing D2H.

Deviations: the verification answer was empty (reasoning ate the 128-token budget); the first nsys window mixed 13.7 s of prefill tail and was re-run; no build this round (so the kernels-test gate is vacuous); tree clean at `0b2ee38`, server restored on the live config (md5 `9f7c57ef`), no `--chunk` in the config, downtime 63 m 43 s.
### Slot batching: not applicable, and chunk 4096 is free on decode (2026-11-27, lab, branch lab-a2 @ 0b2ee38)

SLOT BATCHING (`IK2_SLOTB`) WAS NOT BUILT Ã¢â‚¬â€ the premise was falsified before any code:
- The 117 expert launches are already per-visit batches: 48 visits/token, ~58 gate_up + ~59 down, ~1.2 launches a visit, 6.5 picks each. Grid is `(F/(WARPS*ROWS)) x picks` (kernels.cu:7867) = ~103 x 6.5 = **670 blocks per launch = 45 waves across the 15 SMs**. The launch is not starved; more rows cannot buy occupancy.
- The total prize for cutting launches is the measured inter-kernel gap: **3.65 ms/token = 4.3 pct**. GPU busy 95.7 pct.
- A 32-slot batch cannot be constructed at T=1: only a visit's K=8 picks share an input vector, and visits are strictly sequential (layer L+1's hidden is layer L's MoE output).
- Per-row cost is weight decode + dot, not input traffic: `IK2_XGLOBAL=0` (stages `x` in shared once per block) is 0.5 pct SLOWER (15.79/15.77/15.78 vs 15.86/15.87/15.85 tok/s, 3 rounds, bit-identical).
- The floor is a 1-token GEMV chain: 384 picks x ~2.9 MB = ~1.13 GB of expert weights per token in 27.84 ms = 41 GB/s (20 pct of HBM) at 2.3 pct of FLOP peak. PolyStrata's 32-slot trick pays where many rows are in flight; T=1 has no more rows to give.
- Next decode targets, in order: attention (32.2 ms) then the dense projections (10.4 ms across 345 launches of ~34 us GEMVs).

CHUNK 4096 IS FREE ON DEEP DECODE (99,674 tokens, shipped env, `IK2_AT2S=1`, `--gen 128`):
| `--chunk` | prefill | tok/s | decode | ms/token | tier | decode misses |
|---|---|---|---|---|---|---|
| 2048 | 548.42 s | 181.7 | 10.63 s | 83.70 | 501 / 2.0 GiB | 3,396 |
| **4096** | **527.90 s** | **188.8** | 10.65 s | 83.86 | 307 / 1.2 GiB | 5,634 |
- Prefill Ã¢Ë†â€™20.5 s (Ã¢Ë†â€™3.7 pct), decode +0.16 ms/token (+0.2 pct, noise), generated tokens identical. The tier falls 501 -> 307 and decode misses rise 66 pct, yet decode does not care Ã¢â‚¬â€ the extra misses overlap compute. Reproduced twice (528.23 s in the sweep, 527.90 s here).
- ENABLED: config `args` now `--model ... --max-context 131072 --drafting off --chunk 4096`, backup `maya-inkling-2-mini-lab.json.bak-pre-chunk4096`, config md5 `9f7c57ef...` -> **`43b9530064da3ed6384024acd328053d`**. Server stopped 51 s, ready 22 s, engine cmdline verified, `/v1/models` 200, live completion `'OK'`, GPU 7889/216 MiB.

Gates (third attempt, after two invalidated by stale exported env): greedy `de1aa7dbdeb2be5a`, `--score --chunk 1` payload `1c874e32e7023ab4`, NLL 2.754963. Tree clean at `0b2ee38`, no build this round, downtime 36 min 18 s.

Lab state now: 100K request = ~528 s prefill (188.8 tok/s) + 83.9 ms/token decode (11.9 tok/s), i.e. ~9 m 30 s to first useful token at 100K.
### Dense-projection batching: null result, the big matrices are already at 85 pct of HBM (2026-11-27, lab, branch lab-a2 @ 0b2ee38)

No code shipped. The row-pairing kernel (`mv_q8p2_kernel`, two rows a warp sharing one float4 `x` load, bit-exact) measured **0.2 pct SLOWER**, so it was reverted per the stop rule; the descriptor fusion was not built because its ceiling was measured at ~0.6 pct before any code.

Launch inventory (706-token pure-decode nsys window, per token):
| kernel | launches | ms | us each |
|---|---|---|---|
| `mv_q8p_kernel<4>` - q, k, v, r, gate, wo | 185.3 | 6.36 | 34.3 |
| `gemv2T` (cuBLAS; router, loop gates) | 112.2 | 1.28 | 11.4 |
| `mv_blocks_kernel<4,2>` | 24.0 | 2.15 | 89.4 |
| `mv_blocks_kernel<2,1>` | 14.0 | 0.29 | 20.9 |
| `mv_blocks_kernel<4,1>` | 9.0 | 0.20 | 23.0 |
| `mv_blocks_kernel<8,2>` (LM head, untouched) | 1.0 | 6.82 | 6817 |
| dense total excl. head | 344.5 | 10.28 | |

Per visit (48/token): ~3.9 `mv_q8p` + ~2.3 `gemv2T` + ~1 `mv_blocks` = ~7 launches / 214 us.

WHY IT CLOSED:
- Largest matrix (wq/wgate 2304x2304 Q8 = 5.6 MB) takes 34.3 us => **163 GB/s = 85 pct of HBM peak**. At the roofline; nothing to win.
- The same launch also re-reads `x` (21 MB vs 5.6 MB of weights) but `x` is 9.2 KB and L2-resident: the pairing kernel halved those reads and changed **nothing** (even 0.2 pct slower) Ã¢â‚¬â€ L2 was never the limiter.
- Only slack: small matrices (wk/wv 1.9 MB => 55 GB/s, 2 of 7 launches) and the launch ramp, whose entire budget is the measured 3.65 ms/token inter-kernel gap. A 5->1 descriptor fusion of the per-visit projections (192 of 345 launches) can reach only a fraction of that = **<= 0.6 pct**.
- `mv_blocks` (47 launches, 2.6 ms) already shares `x` across ROWS inside a warp (`row_dot_2`) Ã¢â‚¬â€ it is the already-done version of this idea, and runs at 25-40 GB/s only because its matrices are small.

GATES (on the corrected build; a first build had a template-placement error and ran a stale binary Ã¢â‚¬â€ nothing from it used):
- `ik2_kernels_test` all passed, gate unset and `IK2_DPB=1`.
- Identity OFF: greedy `de1aa7dbdeb2be5a`, score payload `1c874e32e7023ab4`, NLL 2.754963. Identity ON: identical, 511 positions, 0 top-1 divergences, max |dlp| exactly 0.
- Speed, prompt65 `--gen 256`, 6 rotated interleaved rounds: OFF median 14.105 s (18.08 tok/s) vs ON 14.135 s (18.05); five of six paired deltas negative. Secondary 20.6k arm `--gen 128`: 7.98 vs 8.01 s, prefill 75.27 vs 75.32 s Ã¢â‚¬â€ same -0.4 pct direction.

State: no commit, tree clean at `0b2ee38`, identity re-verified on the rebuilt binary; server UP on 8095 (ready 21 s, `/v1/models` 200, `content='OK'`), config md5 `43b9530064da3ed6384024acd328053d` unchanged, no `IK2_DPB`, `--chunk 4096` in force, GPU 7891 MiB / 0 pct. Downtime 35 min 16 s.

CONCLUSION FOR THE DECODE BUDGET: of the 83.9 ms deep token, attention 32.2 ms is the only item with real headroom; experts (27.8) are launch-saturated, dense (10.3) is at 85 pct of HBM on the matrices that matter, head (6.8) is one GEMV at 36 GB/s but only 8 pct of the token, and the gap floor is 3.65 ms.
### Decode attention round 2: parallelism shut, the 8 full-layer visits are a per-key serial chain (2026-11-27, lab, branch lab-a2 @ 0b2ee38)

DECOMPOSITION (40,000-token context, 872-token pure-decode window, 68.81 ms/token, live knobs, IK2_AT2S=1):
| family | launches/token | ms/token | us each |
|---|---|---|---|
| `attn_split_at2` total | 48.0 | 14.51 | 302 mixed |
| - 40 sliding visits (1024 keys) | 40.0 | 3.11 | 77.8 |
| - **8 full-attention visits** | **8.0** | **11.40** | **1425** |
| `attn_res_vec4<0,512>` + `<1,512>` | 143.9 | 1.32 | 9.2 |
| `attn_combine` | 48.0 | 0.38 | 7.9 |
| `prep_qkv_r_fp8` | 48.0 | 0.22 | 4.6 |
| family | 288 | 16.43 | |
Scaled to 99.7k (full visits x 2.5 keys): 28.5 + 3.11 + 1.32 + 0.38 + 0.22 = ~33.5 ms, which reproduces the 32.23 ms measured => **the 8 full-layer split instances are 87 pct of the family at depth**, and nothing else in it is worth 1 ms.

ROOFLINE VERDICT: a full instance at 40k moves 61.4 MB of fp8 K+V in 1425 us = 43 GB/s (17 pct of 256), 737 MFLOP = 517 GFLOPS (7.5 pct of 6.85 TF), ~11.5 M warp-instructions at 8.1e9/s (7 pct of 1.14e11). Neither roofline is close. It is a **per-key serial chain**: a 4-MAC lane dot, a 5-step warp reduction and two expf per key per head, R=3 heads a block = ~1.6 MAC per warp-instruction against 32 possible.

THE ONE PLAUSIBLE LEVER, TESTED AND SHUT: `P = min(128, nk/64)` is at its cap for any context above ~8,192 keys, so a deep launch is 8 kv-heads x 128 = 1024 blocks and, at `__launch_bounds__(128,4)`, only 16 of an SM's 64 warps. `IK2_AT3=1` raised the cap to 512 (4096 blocks), decode path only. Measured at 40k, `--gen 128`, 3 OFF / 3 ON interleaved: OFF median 8.66 s = **68.2 ms/token**, ON 8.73 s = **68.7 ms/token** => **-0.8 pct (ON slower)**. 4x the blocks moved nothing: it is bound INSIDE the warp, not by launch parallelism. Reverted, no commit, tree clean at `0b2ee38`.

A2S REFERENCE AT DEPTH: `IK2_AT2S=0` = 13.59 s = **107.0 ms/token** at 40k, so A2S is worth **-38.8 ms/token (-36 pct)** there Ã¢â‚¬â€ the family it replaced was far larger than what is left in it.

GATES: build clean; `ik2_kernels_test` all passed unset and with `IK2_AT3=1`; identity OFF and ON both greedy `de1aa7dbdeb2be5a`, score payload `1c874e32e7023ab4`, NLL 2.754963. NOTE the `--score --chunk 1` gate is blind to this knob by construction (nk <= 512 => P <= 8 in both modes), which is why both matched; the depth arms' greedy streams were identical (`e3830cb138` in 5 of 6 runs, one OFF run differed `1c15a89ca9` from the known CPU-lane nondeterminism, and all three ON runs matched OFF).

STATE: server UP on 8095, live config md5 `43b9530064da3ed6384024acd328053d` unchanged, no `IK2_AT3`, `--chunk 4096`, `/v1/models` 200, live completion `'OK'`, GPU 7891 MiB / 0 pct. Downtime 72 min 30 s.

WHAT REMAINS, PRICED: not parallelism, not retiling Ã¢â‚¬â€ the 32-lane per-key dot with a warp reduction IS the algorithm at ~1.6 MAC/instr. Reaching it needs a **prefill-style key x head tile kernel for the 8 full layers only** (fp8 K/V decoded into shared, matmul-shaped inner loop, changed online-softmax grouping) Ã¢â‚¬â€ a rewrite gated numerically like A2S, not a session's edit. Best case ~28.5 ms -> ~10 ms of an 83.9 ms deep token (~20 pct).
### Full-layer tiled decode attention, attempt 1 (AT4): 11 pct, not 25 Ã¢â‚¬â€ reverted, cause named (2026-11-27, lab, branch lab-a2 @ 0b2ee38)

Design (as validated by arithmetic in the prior session): kill the per-key cross-lane reduction Ã¢â‚¬â€ Phase A lane-owns-a-key for the score dot (no shuffles in the loop), Phase B one xor-max + one sum per 32 keys per head, Phase C lane-owns-dims PV with the 3 heads sharing V reads. Predicted 129 -> ~38 warp-instructions per (key, head) and ~96x fewer serialized reductions => 1425 -> 600-700 us per full visit.

Built: `attn_split_at4_kernel<KVT,R>` (+170 lines src/ik2/ik2_kernels.cu), gate `IK2_AT4=1` default OFF, dispatch `!kv4 && !kv4k && H%Hkv==0 && R<=4 && d_rel<=32 && window==(1<<30) && nk>=1024`; partials layout and `attn_combine_kernel` untouched; sliding visits and prefill excluded by construction. Tests +79 lines (`test_attn_decode_at4`, H=24/KV=8, nk 2500/5000, ring, f16+fp8).

MEASURED (40k, --gen 128, live knobs, 3 OFF / 3 ON interleaved):
| arm | median | ms/token |
|---|---|---|
| OFF | 8.64 s (14.69 tok/s) | 68.03 |
| ON | 8.48 s (14.97 tok/s) | 66.77 |
=> **-1.26 ms/token (-1.85 pct of the token) = -11.1 pct off the 11.40 ms full-visit total.** Prefill identical. Shallow control flat (14.16 vs 14.17 s; nk=65 < 1024 so the kernel never runs). In the 10-25 pct band => reverted, no commit, not enabled. Patch kept at `/tmp/at4-kernel.diff`.

CORRECTNESS: the double-precision arbiter gives worst 0.01 of tolerance for BOTH at2 and at4, at 2500/5000 keys, ring path, f16 and fp8 Ã¢â‚¬â€ the new kernel is numerically as good. Depth greedy streams identical (`e3830cb138`). NOTE the `--score --chunk 4096` arm is BLIND here: it runs the prefill attention path, so it proves nothing about a decode-only kernel.

WHY THE ARITHMETIC MISSED (named):
1. Phase A's scattered reads: a warp-instruction now has 32 lanes reading 16 B each from 32 different 128-B key rows (768-B stride) => 32 sectors per instruction, ~2x sector traffic for the same useful bytes, 32 outstanding requests. at2 read one key's row contiguously (perfect coalescing).
2. Phase C's serial tail: 32 sequential iterations per group, each with 3 shfl broadcasts per head and one 128-B V row Ã¢â‚¬â€ a dependency chain, where at2 processed 4 keys per warp iteration with K and V at the same offset and four warps interleaving.
Conclusion: the kernel was NOT instruction-issue-bound; it is request/latency-bound, which an instruction count cannot see.

NEXT ATTEMPT IF FUNDED (fixer's, agreed): same Phase A/B/C but stage the 32 keys through shared memory (32 x 128 B = 4 KB per warp, written scattered / read coalesced) and have Phase C take 2-4 keys per iteration with their V rows pre-staged Ã¢â‚¬â€ removes both new stalls while keeping the reduction win. Do NOT re-run the same kernel.

Gate-OFF identity intact: greedy `de1aa7dbdeb2be5a`, `--score --chunk 1` `1c874e32e7023ab4`, NLL 2.754963. Tree clean at `0b2ee38`; server UP on 8095, config md5 `43b9530064da3ed6384024acd328053d`, no `IK2_AT4`, downtime 42 min 00 s.
### Full-layer tiled decode attention, attempt 2: shared-memory staging is 9.7 pct SLOWER Ã¢â‚¬â€ the approach is closed (2026-11-27, lab, branch lab-a2 @ 0b2ee38)

The fp8 fault was a one-liner: `v_load4<uint8_t>`'s fast path is `__ldg` (global pointers only) and the staged branch handed it a SHARED pointer. Fixed with a shared-safe reader used in the staged path only (`k_load4_sh`, plain dereference + the same `e4m3fnx2_to_f2` decode); `v_load4` untouched. Tile, 144-B stride, 16-B cooperative store and the 4-key Phase C all kept.

Tests (both gate states): `ok at4: 2500 keys (f16/fp8) 0.01 | 5000 keys 0.01 | ring path 0.01` -> all passed. The fp8 fault is gone; the kernel is numerically correct in every case.

| 40k, --gen 128, live knobs | OFF (at2) | ON (staged at4) |
|---|---|---|
| rounds | 8.65 / 8.63 / 8.63 s | 9.47 / 9.50 / 9.45 s |
| median | **8.63 s = 67.95 ms/token** | **9.47 s = 74.57 ms/token** |
- ON is +6.6 ms/token = **-9.7 pct against at2**; the 8 full visits go 11.40 -> ~17.9 ms/token (+57 pct).
- Token streams identical `e3830cb138` in all six runs. Shallow control flat (nk=65 never reaches the kernel). Gate-OFF identity exact: greedy `de1aa7dbdeb2be5a`, score `1c874e32e7023ab4`, NLL 2.754963.

| variant | full-visit attention | vs at2 |
|---|---|---|
| at2 (live) | 11.40 ms | Ã¢â‚¬â€ |
| unstaged at4 | **10.14 ms** | **-11.1 pct** (best measured, never shipped) |
| staged at4 | ~17.9 ms | +57 pct |

WHY STAGING LOSES, and why this closes the approach rather than the implementation: the tile buys coalescing but costs **26,592 B of static shared per block = 3 blocks/SM = 12 warps of 64, against at2's 4 blocks/16 warps** Ã¢â‚¬â€ 25 pct of the resident warps Ã¢â‚¬â€ plus ~70 extra instructions per 32-key group (8 cooperative loads, 8 16-B shared stores, a `__syncwarp()`, 32 shared reads at a 4-way bank conflict). In a stall-bound kernel the warps ARE the resource: spending a quarter of them to fix a request pattern that the stall was not caused by cannot pay. Any future attempt at these 8 visits must not use shared staging.

State: no commit, tree clean at `0b2ee38`, kernel and test reverted and rebuilt, identity re-gated exact. Patch kept outside git at `/tmp/at4-smem.diff` (17,477 B) alongside `/tmp/at4-kernel.diff`. Server UP on 8095, `/v1/models` 200, `content='OK'`, env `IK2_AT2S=1 IK2_SCFP16=1 IK2_SC_MB=512`, no `IK2_AT4`, `--chunk 4096`, config md5 `43b9530064da3ed6384024acd328053d`, GPU 7891 MiB. Downtime 34 min 8 s.

DECODE ATTENTION IS CLOSED: 28.5 ms of the 83.9 ms deep token, warp/latency-bound, best available change = the unstaged at4 at -11.1 pct (-3.2 ms, ~3.8 pct of the token), not in the tree. Four attempts, three measured outcomes, one approach eliminated with a number.
### Knob predicate: corrected, gated `IK2_KNOB_CHEAP`, default OFF (2026-11-27, lab, branch lab-a2 @ d77e58b)

THE DEFECT (found in the CPU-lane quality gate, 2026-11-25): `IK2_CACHE_BIAS` and `IK2_TAIL_SKIP` test RESIDENCY as a proxy for "cheap to compute". With a CPU lane present a lane-served miss is never resident yet costs no fetch, so the bias steered toward stale residents and tail-skip dropped picks the lane would have computed free. At `IK2_CPU_FRAC=1.0` that was +0.144 NLL and 21 pct top-1 flips with `score cache: 0.00 GiB copied`.

THE FIX (commit `8a53ba7`, then gated by `d77e58b`): `Layer` gains `cheap_d/cheap_h`; `route_tables()` builds `cheap = resident OR lane-served`, mirroring the splitter exactly (misses sorted by expert id, first `ceil(share x n_miss)` go to the lane, using the splitter's own moving `g_cpu_share`). The bias rewrites `probs_k` from it; `tail_seed`, `tail_apply`'s keep test and `route_token_kernel`'s inline tail use `resid | cheap` (the weight-0 placeholder still prefers a genuinely resident expert). `IK2_CPU_FRAC=0` or no pool => `cheap == residency` => old behaviour exactly.

GATE `IK2_KNOB_CHEAP` (default OFF, commit `d77e58b`): `cheap_d/cheap_h` are ALLOCATED ONLY UNDER THE GATE, so when off the call sites get `nullptr` and the kernels fall back to `resid_d` alone Ã¢â‚¬â€ no residency-shaped stand-in, no leftover cost. Banner only when on. Live config does not name it (md5 `43b9530064da3ed6384024acd328053d` unchanged).

MEASURED (prompt65 `--gen 256`, live env, 6 rotated rounds; quality `--score prefill-tokens-512.txt --chunk 1`, 511 positions, lane-off reference 2.853193):

| gate | tok/s median | mean NLL | top-1 flips vs lane-off |
|---|---|---|---|
| OFF (pre-fix predicate) | **18.15** (18.08-18.18) | 2.954453 | 96/511 = 18.8 pct |
| ON (corrected) | 16.56 (16.44-16.58) | **2.900099** | 76/511 = 14.9 pct |

ON is **8.76 pct SLOWER** and buys **-0.054 NLL** (previous round: -0.037, flips 19.8 -> 15.7 pct; the split feedback is timing-driven so the digit does not reproduce, and the doc records both rounds).

WHY IT CANNOT PAY: at `CPU_FRAC=1.0` the lane serves nearly every miss, so under the corrected predicate the bias correctly goes to ~0 and tail-skip stops dropping Ã¢â‚¬â€ that is the arm that measured 16.3-16.6 tok/s because the lane saturates. And the lane cannot be widened: **`IK2_LANE_THREADS` is NOT the CPU_FRAC lane's knob** (it sizes the `IK2_LANE` parity server, which is off here Ã¢â‚¬â€ a probe at `IK2_LANE_THREADS=8` still shows `CPU lane: 7 threads`); the real pool is `--threads - 1` = 7 workers on an 8-thread/4-core box, already the ceiling.

VERDICT: the fix is correct and shipped behind a default-off gate; the live arm (CPU_FRAC 0.5 + code defaults bias 0.15 / tail 4) stays because it is 8.8 pct faster with 0.05 worse NLL. The gate is for anyone who wants quality-first with a heavy CPU lane.

Gates: build clean; `ik2_kernels_test` all passed both gate states; identity with gate OFF exact (greedy `de1aa7dbdeb2be5a`, score `1c874e32e7023ab4`, NLL 2.754963). Downtime 14 min 37 s; server UP on 8095, `/v1/models` 200, completion `content='OK'`, GPU 7891 MiB.
### Prefill profile: the PV GEMM is the anomaly, and the budget lever has not flattened (2026-11-27, lab, branch lab-a2 @ d77e58b)

PROFILE (nsys `/opt/cuda-12.8/bin/nsys`, 99,673 tokens, `--gen 1`, chunk 4096, `IK2_SCFP16=1`, `IK2_SC_MB=512`; profiled run 530.52 s = +0.6 pct over 527.47 s so it is usable; 1,075,362 launches):

| phase | total s | share |
|---|---|---|
| attention | **308.0** | **58.3 pct** |
| experts | 149.8 | 28.3 pct |
| dense (QKV/wo/router/loop gates) | 70.9 | 13.4 pct |

Attention breakdown: PV GEMM 181.3 s (kernel `maxwell_sgemm_fp16_128x128_nn`, 171.74 s of it), QK GEMM 70.2 s (`maxwell_fp16_sgemm_fp16_128x128_tn`), `attn_probs_bias_f16_kernel` 38.36 s, `unpack_kv_fp8_to_f16_vec4` 13.86 s, bias GEMM 2.1, prep 1.1.

THE ANOMALY: QK and PV do the SAME 269.1 TFLOP. QK runs at **3,833 GFLOPS (56 pct of peak)** with grid (4,8,3) = 96 blocks = 51 warps/SM; PV runs at **1,484 GFLOPS (21.7 pct)** with grid (1,4,3)-(1,8,3) = 12-24 blocks = 6-13 warps/SM. PV has N pinned at D = 128 (one N-tile), M = Tq = 112 tiled to 1-4 blocks, and K = nk serial and huge Ã¢â‚¬â€ a long-K/few-tile GEMM, which is the split-K case. Not bandwidth (score traffic 12 GB/s of 256). **Giving PV QK's geometry saves ~108 s = 20 pct of the run.** Experts already run at 4,735 GFLOPS (69 pct) and softmax at 110 GB/s (43 pct), so they have little headroom.

ARITHMETIC CORRECTION: the model's work is ~1,334.9 TFLOP (attention QK+PV 2 x 269.1, bias 3.8, experts 609.5, dense 183.4) = **2.52 TFLOPS achieved = 36.9 pct of the 6.85 TFLOPS peak**. The earlier "563.6 TFLOP / 165 s at 50 pct" floor was wrong (it forgot the 48 layer VISITS vs 24 layers, i.e. the loop runs each token through 48 visits). True floor at 50 pct is **~390 s**; the 528 s run is at 74 pct of that, and the upside is ~1.35x overall, concentrated in PV.

SCORE BUDGET SWEEP (same prompt, back-to-back):

| `IK2_SC_MB` | prefill s | tok/s | Tq at 99.7k | tier | copied |
|---|---|---|---|---|---|
| 512 (control) | 527.47 | 189.0 | 112 | 307 | 246.2 GiB |
| 640 | 496.07 | 200.9 | 140 | 245 | 265.0 GiB |
| **768** | **466.50** | **213.7** | 168 | 182 | 283.3 GiB |

Each 128 MiB buys 5.95 pct (0.0465 pct a MiB), identical at both steps Ã¢â‚¬â€ the lever has NOT flattened in this range. Decode check at 20,607 tokens, `--gen 128`: 63.07 -> 63.07 -> 63.23 ms/token, so 768 costs **+0.25 pct decode** at that depth (tier 307 -> 182 slots). Caveat: the decode check is at 20.6k; at >=40k the lost tier could bite and must be re-checked before 768 becomes permanent.

VERDICT: `IK2_SC_MB=768` recommended (exact change: the env block, `"IK2_SC_MB": "768"`), and PV split-K is the remaining structural target (~108 s). Not enabled at capture time; config md5 unchanged. Downtime 48 min 41 s. Evidence at /tmp/ik2p-512.nsys-rep, /tmp/pref-{512,640,768}.log, /tmp/pref-dec-{512,640,768}.log.
### Split-K PV GEMM: -112 s off every 100K prefill (2026-11-27, lab, branch lab-a2 @ c10bcb7)

- The profile named PV as the anomaly: QK and PV move the same 269.1 TFLOP, but `maxwell_fp16_sgemm_fp16_128x128_tn` ran at 3,833 GFLOPS (56 pct) while `maxwell_sgemm_fp16_128x128_nn` ran at 1,484 GFLOPS (21.7 pct) for 171.74 s, because at Tq=112 the PV GEMM is M=128 (D), N=112 (Tq), K=nk (<=32,768 a chunk), batch 3 = **3 blocks** with a 100k-long K.
- Attempt 1 (hand-written split-K GEMM, 256 threads, 64x128 tile, S in blockIdx.z) was numerically exact (6.2e-7 of full scale vs a host double reference) but **1.08 TFLOPS = 2.7x slower than cuBLAS**; reverted, not left as dead code.
- Shipped design `IK2_PVSK=S` (commit c10bcb7, 5 files +202/-9, patch /tmp/pv-sk.patch, gate default off): keep cuBLAS, split K over S slices each on its own stream (one stream a (slice, KV group)), FP32 partials `S x kRelbRows(512) x HD(3072) x 4 B` = 6.29 MiB a slice (S=4 => 25.2 MiB, tier unchanged at 307 slots), then one reducer sums them into `W.o`. S=1 writes straight to the output (no partials).
- Speed, 99,673 tokens, chunk 4096, SCFP16, SC_MB 512: off **527.96 s / 188.8 tok/s**; S=2 419.03 (237.9); **S=4 415.71 / 239.8 (-112.25 s, -21.3 pct)**; S=8 415.93 (no better than 4). PV implied 171.74 -> **59.49 s = 4,524 GFLOPS = 66 pct of peak** (65.4 pct of the GEMM removed).
- Quality: `--score` over 4,096 tokens through the real prefill path, off 2.232597 / PPL 9.3241 vs S=4 2.235130 / 9.3477 = **+0.002533 NLL (+0.11 pct), 0/4095 next-token flips**, max |dlp| 3.839 (median 0.05, p99 0.83) from router near-ties across the 48 visits. 40k greedy stream identical `e3830cb138` both ways. Not covered: end-to-end quality at nk~100k (no score at that size).
- Gates: build clean; `ik2_kernels_test` all passed with the gate unset and at IK2_PVSK=4, including a new geometry case (H=24, KV=8, D=128, Tq=112, nk=2,500) within 2e-3 of the double reference (worst 6.2e-7) and S=1 vs S=4 agreement (5.5e-4); identity exact (greedy `de1aa7dbdeb2be5a`, `--score --chunk 1` payload `1c874e32e7023ab4`, NLL 2.754963).
- Second job, the 768 MiB decode re-check at 40k: SC_MB 512 prefill 134.44 s / decode 67.95 ms a token / tier 307; 768 prefill 130.22 s / **68.19 ms a token (+0.35 pct)** / tier 182, tokens identical. So 768 is safe on decode at both 20.6k (+0.25 pct) and 40k; NOT enabled (user chose PVSK only).
- Enabled on the lab: `IK2_PVSK=4` added to the config env (backup .bak-pre-pvsk), config md5 `43b9530064da3ed6384024acd328053d` -> **`44ed858625eccbbca48ca61d3c38d053`** (15 env keys), server restarted, engine env verified.
- Served verification through the API: 33,637-token prompt 97 s prefill (347 tok/s); **100,837-token prompt, 427.1 s wall, 102 tokens, answered `HARBOUR-CHECK-41` verbatim** => prefill ~418.6 s = **241 tok/s** (was 528 s / 189 before PVSK, 1,065 s / 93.6 at the sprint's start). Decode ~83 ms a token, unchanged.
- Deviations: `ncu` cannot profile this Pascal card, so the split was sized from nsys grid/occupancy plus wall clock; `IK2_PVSK` covers the fp8-KV prefill path only; downtime 74 min 26 s for the build/test window plus ~1 min for the enable restart.
### Expert GEMV Step A: decode experts specialised for NVFP4 (2026-11-28, lab, branch lab-a2 @ dbd8da2)

Audit verdict that motivated it: the decode expert GEMVs move 1.04 GB/token in 27.8 ms = 37 GB/s (14 pct of HBM) and 2.3 pct of FLOP peak, against an issue floor of 3.7 ms and a DRAM floor of 5.2 ms Ã¢â‚¬â€ i.e. latency/occupancy-bound, not bandwidth-bound. Cause: REG 188 (168 on this build), 176 B (16 B here) of stack, no `__launch_bounds__`, 2 blocks/SM = 8 warps of 64, one instruction every 7.5 cycles per lane, each lane walking a ~1000-cycle serial 16-FMA chain per 16-weight sub-block.

**Correction to the audit's target list.** The `_g` pair the audit named (`experts_gate_up_swiglu_g_kernel` / `experts_down_g_kernel`) does not run at T = 1: `pk_groups = g_group && g_group_exp && T > 1` (ik2_main.cu:4959) is false for a decode. nsys on the live decode shows `experts_gate_up_swiglu_kernel<4,2>` 3,996 launches / 948.3 ms and `experts_down_kernel<4,4>` 2,896 / 663.7 ms (+ `<4,2>` 1,100 / 77.7), and **zero** `_g` launches Ã¢â‚¬â€ 1,690 ms of expert kernels in a 63-token decode. Step A therefore specialised the `_mem` templates' T = 1 dispatch (`experts_gate_up_swiglu_t1`, `experts_down_t1`), leaving the templates and the prefill dispatch untouched.

**Shipped** Ã¢â‚¬â€ commit `dbd8da2` (3 files, +158/-4; patch `/tmp/expa.patch`), gate `IK2_EXPA` default off:
- `experts_gate_up_swiglu_nvfp4_kernel<2>` and `experts_down_nvfp4_kernel<4>`: `__launch_bounds__(128, 4)`, no shared staging of x/h, the next 16-value sub-block's scale + code words fetched while the current sub-block's two dots run (gate and up in flight together = four independent chains where the generic kernel had one serial chain).
- Bit-exact by construction: the same `nvfp4_sub_dot(q0, q1, x0..x3)` calls in the same order, the same `wsum`, the same `acc += d * ...` per sub-block; only loads are rescheduled. A real bug in the first build (`expa_nv_words` reading `b+4`/`b+8` instead of `b+4+sub*8`/`b+8+sub*8`) was caught by the identity gate (NLL 5.954906, greedy bb5e72e3c8bdc499) and fixed.
- NVFP4-only coverage, by GGUF tensor type: **12 of 24 gate/up tensors, 20 of 24 down tensors** = 50 pct of gate/up blocks, 83 pct of down blocks, **39 pct of the expert-kernel time removed**. The other 12 gate/up (IQ2_S x3, IQ3_XXS x5, IQ3_S x2, IQ2_XS x1, Q3_K x1) and the 4 IQ4_NL down tensors keep the generic path.

**SASS (cuobjdump, sm_61)** Ã¢â‚¬â€ `experts_down_nvfp4_kernel<4>` REG **56**, STACK **0**, 8 blocks/SM = **32 warps of 64**; `experts_gate_up_swiglu_nvfp4_kernel<2>` REG **70**, STACK **0**, 7 blocks/SM = **28 warps**; generic `experts_down_kernel<4,4>` 168 REG / 16 B / 3 blocks / 12 warps; generic gate_up 127 REG / 16 B / 4 blocks / 16 warps. The down kernel's main loop is 180 instructions per iteration covering two sub-blocks (~90 a sub-block, 16 of them FP, 2 LDG).

**Measured** (lab, GPU-exclusive, live env + PVSK 4 / AT2S / SCFP16 / SC_MB 512 / E4LUT=0 / ROOM 256 / POP_OUT live / CPU_FRAC 0.5):
| arm | shallow `--gen 256` (6 rotated rounds) | 40k `--gen 128` (2 runs) |
|---|---|---|
| IK2_EXPA unset | 14.13 s = **18.05 tok/s** | 8.64 s = **68.03 ms/token** |
| IK2_EXPA=1 | 11.96 s = **21.33 tok/s** | 7.60 s = **59.80 ms/token** |
| delta | **-15.4 pct wall / +18.2 pct** | **-12.0 pct (-8.2 ms/token)** |
Per-kernel: gate/up NVFP4 127 us vs generic 237 us (**1.87x**), down NVFP4 78.6 us vs 229 us (**2.9x**), expert kernels 1,690 -> ~1,030 ms (**-39 pct**). Cache identical in both shallow arms (810 hits / 2,802 misses), so no misses changed hands. 40k greedy stream identical both ways: `e3830cb138`.

**Scaling note** Ã¢â‚¬â€ the decode GEMV work per token is context-independent (weights and FMA count do not grow with nk), so the 8.2 ms/token cut should carry to 100k: experts 27.8 -> ~19.6 ms and the 100k token ~68 -> ~60 ms. That is an extrapolation from the 40k arm, not a 100k run.

**Gates** Ã¢â‚¬â€ `ik2_kernels_test` all passed with the gate unset and set; identity trio identical in BOTH gate states: greedy 40 @65 `de1aa7dbdeb2be5a`, `--score --chunk 1` @512 payload `1c874e32e7023ab4`, NLL `2.754963`. IMPORTANT: the canonical identity recipe requires `IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0` **and `IK2_PVSK` / `IK2_XGLOBAL` / `IK2_SCFP16` / `IK2_SC_MB` unset** Ã¢â‚¬â€ PVSK reshuffles prefill ulps and changes the stream (greedy 50e95e6de442ed5d otherwise). `IK2_POP_OUT` must be set, since that is what keeps the `_mem` token path live.

**Deviations**: the audit named the wrong kernels (above); no new test case for the specialized kernels (the test binary has no NVFP4 expert-block builder Ã¢â‚¬â€ coverage is the bit-exact identity in both states plus the 40k greedy stream); generic down is 168 REG / 16 B on this build, not the audit's 188 / 176; the restart heredoc broke once and the port was down ~3 min extra (downtime 66 min 14 s total).

**State**: tree clean at `dbd8da2` on `lab-a2`, no push; lab config untouched (md5 `44ed858625eccbbca48ca61d3c38d053`), server UP on 8095 with `IK2_EXPA` absent, GPU 7,897 / 208 MiB. Eleven commits now unpushed on the lab.
### K-quant expert formats: NULL, closed (2026-11-28, lab, tree stayed at dbd8da2)

Follow-on to Step A's NVFP4 specialisation: extend the `IK2_EXPA` T = 1 dispatch to the 12 remaining gate/up tensors (IQ3_XXS x5, IQ2_S x3, IQ3_S x2, IQ2_XS x1, Q3_K x1) and the 4 IQ4_NL down tensors, using the tree's own decoders (`sub32_dot`, `iq3xxs_sub_dot`) in two type-templated kernels with `__launch_bounds__(128,4)`, no staging, `#pragma unroll 2`, plus an `IK2_EXPA_FMT` bit mask to isolate one format at a time.

**Measured marginal value** (shallow, prompt65 `--gen 256`, 4 rotated rounds): OFF 14.10 s = 18.08 tok/s; NVFP4 only 12.02 s = 21.22; +IQ4_NL down 11.955 = 21.33 (-0.54 pct); +IQ2_S/IQ3_XXS gate-up 11.865 = 21.49 (-0.75 pct); +IQ3_S/IQ2_XS/Q3_K 11.955 = 21.33 (**+0.76 pct, worse**).
**Deep 40k `--gen 128`**: OFF 68.03 ms/token; NVFP4+IQ+XXS 59.49; all seven formats 59.80 => the IQ formats buy **0.31 ms/token (0.5 pct)** and the last three give 0.3 pct back.

**Per-kernel (nsys, 63-token decode)**: gate/up IQ3_XXS 240 us (+2 pct vs generic), down IQ4_NL 269 us (**+18 pct slower**), gate/up IQ2_S 191 (-19), IQ3_S 269 (+15), Q3_K 341 (**+45 pct slower**), IQ2_XS 204 (-13). All six together: 1,944 launches / 477 ms where the generic rate would be 453 ms => **5 pct slower in total**.

**Why**: the NVFP4 kernel's problem was a serial 16-FMA chain at 12 warps; these families' dots are already instruction-dense (grid/LUT index decoding per 32 values), so extra occupancy buys little Ã¢â‚¬â€ and the specialised shape LOSES the generic `_mem` trick of copying x into shared once per (expert, block) for 8 rows, re-reading x from global for every row instead. That is exactly the +18 pct (IQ4_NL down) and +45 pct (Q3_K).

**Bit-exactness**: only NVFP4 (mask 1) and Q3_K (mask 65) reproduce the canonical identity (NLL 2.754963, payload `1c874e32e7023ab4`). IQ4_NL 2.754966, IQ3_XXS 2.756906, IQ3_S 2.754959, IQ2_XS 2.758136, IQ2_S 2.762057 Ã¢â‚¬â€ ulp drift because a compile-time-constant format lets the inlined decoder contract FMA differently than the generic runtime switch; at 48 visits a last-bit change reaches the score payload and one arm even moved the greedy stream (`ac00868e2e020ef7`). Per the rules that disqualifies those formats.

**Verdict**: the extension is CLOSED. Five formats cannot be kept bit-exact at all, and the shape is at parity or worse for the rest; ceiling ~0.5 pct of token time. Reverted in full (mask, kernels, dispatch) Ã¢â‚¬â€ tree clean at `dbd8da2`, no commit, `IK2_EXPA` remains NVFP4-only and live. If ever revisited the only visible lever is amortising x across 2-4 rows (`row_dot_2` style) and/or keeping the per-block shared copy Ã¢â‚¬â€ both contradict this job's premise and are bounded at ~0.5 pct.

**State**: server UP on 8095, `/v1/models` 200, engine pid 1374236, env `IK2_EXPA=1 IK2_AT2S=1 IK2_SCFP16=1 IK2_SC_MB=512 IK2_PVSK=4`, config md5 `576739a36931de41fad29437040cabf8` unchanged, GPU 7,897 MiB. Downtime 53 min 17 s.
### LM head Q5_K GEMV: rows in flight (2026-11-28, lab, branch lab-a2 @ e763133, ENABLED)

Follow-on to the expert-GEMV audit's second-ranked item. **Two audit premises were wrong**, both caught by measurement:
1. The head (`output.weight`, `[2304, 201024]`) is **Q5_K**, not Q6_K Ã¢â‚¬â€ so the 6.82 ms call is `row_dot`'s Q5_K branch. A Q6_K kernel was built and gated first and never launched (nsys stayed at `mv_blocks<8,2>`); retargeted, then it ran.
2. **All 32 lanes are already live** in that branch (lane l takes values l + 32*half + 64*j64 of each 256-value block, 8 values a lane). There was no 28 pct lane efficiency to recover. The defect was **latency**: 3 blocks/SM (24 warps of 64), REG 78 / STACK 16, 72 dependent load-decodes per row back to back.

**Shipped** Ã¢â‚¬â€ commit `e763133` (3 files, +98; patch `/tmp/headq.patch`), gate `IK2_HEADQ` default off, enabled in the live lab config:
- `mv_blocks_q5k_head_kernel<8, ROWS>`, `__launch_bounds__(256, 3)`, dispatched only for `N > 16384 && type == kQ5_K` (the head; the `<4,2>` projection calls untouched). It keeps `row_dot`'s lane mapping, expressions and per-block grouping verbatim Ã¢â‚¬â€ hence bit-exact Ã¢â‚¬â€ and puts **ROWS rows in flight per warp over one shared-memory x load**.
- Variants: ROWS=4 REG 64 / STACK 0 / 4 blocks / **5.13 ms**; ROWS=8 REG 64 but **STACK 960 B (spills), 79.5 ms**; ROWS=2 REG **62** / STACK **0** / 4 blocks (32 warps) / **4.44 ms** Ã¢â‚¬â€ ROWS=2 wins.
- A `__constant__ g_headq` read from host code was always 0 (first two "ON" measurements were OFF); it is a plain host flag now.

**Measured**:
| arm | head kernel (nsys, 64 launches) | shallow `--gen 256` (6 rounds) | 40k `--gen 128` |
|---|---|---|---|
| `IK2_HEADQ` unset | 6.8239 ms x 64 = 436.7 ms | 11.98 s = **21.28 tok/s** | **59.72 ms/token** (7.58 s) |
| `=1` | 4.4383 ms x 64 = 284.0 ms | 11.37 s = **22.43 tok/s** | **57.32 ms/token** (7.28 s) |
| delta | **-2.42 ms/token (-35 pct of the kernel)** | -5.1 pct wall | **-2.40 ms/token (-4.0 pct)** |
Served confirmation: 42 tokens in 2.50 s wall, engine line `done: 42 tokens in 2 s (23.0 tok/s)` vs ~21.3 before the gate. 40k greedy stream identical both ways (`e3830cb138`).

**Numeric gate Ã¢â‚¬â€ exact, not merely within tolerance**: `--score --chunk 1` @512 payload `1c874e32e7023ab4`, mean NLL `2.754963`, PPL `15.720465` in BOTH states (mean |dlp| = max |dlp| = 0, top-32 overlap 100 pct on all 511 positions), greedy 40 @65 `de1aa7dbdeb2be5a` both states. Each row's fp32 adds stay the same sequence in the same order Ã¢â‚¬â€ only the interleaving of rows changed. `ik2_kernels_test` all passed both states. The OFF state ran **three times**: all exact; the earlier one-off `2.756518` outlier did not reproduce (no cause found, flagged not hidden).

**Scope note**: the head's remaining gap to the 1.2 ms DRAM floor needs the instruction-level unpack (PRMT/magic-float decode of the 6-bit scales and 5-bit values), which this shape deliberately does not attempt.

**State**: tree clean at `e763133` on `lab-a2`, no push, twelve commits unpushed. Config md5 `c09852b2ee61ebc68b2ca4aaba5d74a5` (17 env keys, `IK2_HEADQ=1`), backup `.bak-pre-headq`; server UP on 8095, engine pid 1388174, env `IK2_EXPA=1 IK2_HEADQ=1 IK2_AT2S=1 IK2_SCFP16=1 IK2_SC_MB=512 IK2_PVSK=4`, GPU 7,897 / 208 MiB. Downtime 14 min 36 s. SASS verified by orchestrator: REG:62 STACK:0 SHARED:0.
### Step B (IK2_EXPB): kernel-level -22 pct, wall -1.50 ms/token â€” band floor, NOT committed (2026-11-28, lab, tree stayed at e763133)

Second half of the expert GEMV plan, on the post-Step-A baseline. Built, measured, gated, reverted (patch `/tmp/expb.patch`, 169 lines).

**What was built** (`IK2_EXPB=1`, default off, composes with `IK2_EXPA` and is inert without it): `experts_gate_up_swiglu_nvfp4b_kernel<2>` / `experts_down_nvfp4b_kernel<4>` turn the warp's rows **inside out** â€” one 16-value input load and one scale decode serve every row in flight (2 rows gate/up, 4 down) instead of each row re-loading and re-converting them; prefetch registers dropped, the rows' chains are the pipeline; the dot is `nvfp4_sub_dot_fma` directly (16 FFMA + 3 adds instead of 16 mul + 15 add: same products, each sum fused into its term). `__launch_bounds__(128,4)` kept; REG 72/STACK 0 (down) and 80/0 (gate/up) vs Step A's 56/70 â€” 7 and 6 blocks/SM, i.e. LOWER occupancy than Step A, so the win is instructions and ILP, not warps.

**ISA**: 180 -> 130/134 instructions per 16-value dot (**1.38x fewer**), short of the audit's 2.1x target because the PRMT/LOP3 scale-decode rewrite was **not attempted**: the 36 B block is 4-byte aligned only (no per-lane 128-bit window), and for F = 1152 the 18 blocks per row are fewer than 32 lanes, so a lane remap would break the balanced split.

**Measured** (live env, both gates on):
| | OFF | ON |
|---|---|---|
| gate/up NVFP4 (nsys) | 123.2 us x 1,298 | **100.6 us x 1,306** |
| down NVFP4 (nsys) | 77.3 us x 1,799 | **54.3 us x 1,814** |
| expert total | **9.64 ms/token** | **7.41 ms/token (-2.23)** |
| shallow `--gen 256`, 6 rounds | 22.45 tok/s | **23.30 tok/s (-3.6 pct wall)** |
| 40k `--gen 128`, 2 runs | 7.28 s = 57.32 ms/token | **7.09 s = 55.83 ms/token (-1.50 ms, -2.6 pct)** |
So ~0.7 ms of the kernel saving is absorbed under copy/lane work â€” the wall sees 1.50 of 2.23 ms.

**Numeric gate**: NLL 2.754963 -> **2.762384 (+0.0074**, limit +0.02), **0/511 next-token flips**, mean |dlp| 0.0866 / max 1.2847 (median 0.039), top-32 overlap 0.947 (min 0.75). 40k greedy stream **identical** (`e3830cb138`); the 40@65 greedy stream **changes** (`de1aa7dbdeb2be5a` -> `bf325bc098dc9cc5`) â€” a tiny logit shift crossing a short-prompt tie, reported not hidden. `ik2_kernels_test` all passed both states.

**Decision**: at the floor of the 1.5-3 ms band, so reported for the owner's call rather than shipped. Cost/benefit: +3.6 pct shallow / -2.6 pct deep for +0.0074 NLL and one changed short-prompt greedy stream.

### CORRECTION: the head record's ms/token column (2026-11-28)

The full 40k arithmetic chain (`--gen 128`, 127 measured tokens), which is what any future comparison must use:
| arm | generation | ms/token |
|---|---|---|
| Step A absent (EXPA off) | 8.64 s | **68.03** |
| Step A (EXPA on) | 7.60 s | **59.80** |
| + HEADQ off (i.e. same as above) | 7.58 s | **59.72** |
| + HEADQ on | 7.28 s | **57.32** |
| + EXPB on | 7.09 s | **55.83** |
The head round's table originally printed 68.03 / 65.35 for its 7.58 / 7.28 s arms: a division slip that reused the EXPA-off reference. **The delta was right (-2.40 ms/token, -4.0 pct); only the labels were wrong** â€” corrected in place above, and the ledger/vault rows keep the original text with this correction appended. Lesson for the record: derive ms/token only from `seconds / tokens` of the same line, never from a cached baseline.

**Also flagged**: the identity `2.756518` outlier (vs canonical `2.754963`) has now reproduced twice, both times on the FIRST canonical score run after a fresh `cmake --build` in the same shell; every subsequent run on the identical binary is exact. Cause unknown (suspect a first-run state: warm profile, cache or an uninitialised read that later runs overwrite). Any future gate should run the canonical score twice and take the second â€” or investigate before trusting a first-run failure.
### Step B shipped and enabled: commit 91a1d41, IK2_EXPB=1 live (2026-11-28, lab, branch lab-a2)

Owner decision: ship from the band floor. Applied `/tmp/expb.patch` on the clean `e763133` tree â€” 2 files, +127/âˆ’4, exactly the two b-kernels, `expb_on()`, the dispatch beside Step A's and the banner line. Build clean; `cuobjdump -res-usage`: `experts_down_nvfp4b_kernel<4>` REG 72 / STACK 0 / SHARED 0, `experts_gate_up_swiglu_nvfp4b_kernel<2>` REG 80 / STACK 0 / SHARED 0 (matches the pre-commit measurement).

**Gates, with the canonical score run twice per state** (the fresh-build-outlier lesson):
```
score512 EXPB=0  sha=1c874e32e7023ab4  nll=2.754963  ppl=15.720465
score512 EXPB=0  sha=1c874e32e7023ab4  nll=2.754963  ppl=15.720465
score512 EXPB=1  sha=d8f328d1c4c04e9c  nll=2.762384  ppl=15.837554
score512 EXPB=1  sha=d8f328d1c4c04e9c  nll=2.762384  ppl=15.837554
tests unset/set  rc=0 all passed both
greedy40 EXPB=0 -> de1aa7dbdeb2be5a ; EXPB=1 -> bf325bc098dc9cc5
40k gen128  EXPB=0 7.28 s | EXPB=1 7.10 s | both e3830cb138
```
Both arms reproduced twice, identically. **No `2.756518` this round** â€” and a data point worth keeping: both earlier occurrences had the `cmake --build` and the first identity run inside the *same shell invocation*, whereas this round's build was a separate command and its first score run was exact. Consistent with a first-run-after-build state (warm profile / allocator / cache) rather than anything in the identity itself; not pinned, 20-minute cap respected.

Commit `91a1d41` "ik2: the NVFP4 decode experts' rows turned inside out over one x decode (IK2_EXPB)" on `lab-a2`, tree clean, no push.

**Enabled**: backup `maya-inkling-2-mini-lab.json.bak-pre-expb`; diff is the single key (`IK2_HEADQ` line gains a comma, `IK2_EXPB": "1"` added at line 37). Config md5 `c09852b2ee61ebc68b2ca4aaba5d74a5` -> **`f98551e47868d54661599b4345d088bf`**, 18 env keys. SIGTERM, ready in 26 s, downtime **12 min 23 s**. Verified by the orchestrator from the box: HEAD `91a1d41`, `git status` empty, md5 `f98551e4â€¦`, `IK2_EXPB=1` at line 37, `/v1/models` 200, engine pid 1398557 with `IK2_AT2S=1 IK2_CPU_FRAC=0.5 IK2_EXPA=1 IK2_EXPB=1 IK2_HEADQ=1 IK2_PVSK=4 IK2_ROOM_MB=256 IK2_SCFP16=1 IK2_SC_MB=512`, GPU 7,897 / 8,192 MiB at 0 pct, three expected processes (server.py 1398535, maya-vision 1398547, maya-ik2 1398557 with `--chunk 4096`).

**Confirmation on the enabled config**: a served 33-token request reports `done: 33 tokens in 2 s (24.0 tok/s)` (same request class was 22.45 before the gate), and the 40k CLI arm with all three decode gates reads **7.10 s / 127 tokens = 55.91 ms/token**, stream `e3830cb138` â€” the 55.8-55.9 figure holds on the shipped binary.

**Where the decode budget now stands at 40k** (`--gen 128`, 127 tokens, live env): 68.03 (no EXPA) -> 59.80 (EXPA) -> 57.32 (HEADQ) -> **55.91** (EXPB). Against the sprint-start 107.0 ms/token, decode is **-48 pct**; the audit's ranked list is now fully spent except the bit-exact hit/miss launch fusion (0.3-0.5 ms, half a day).
### CORRECTION: Windows did not carry the two lab bugs (2026-11-28)

The standing record said the Windows tree "carries both bugs fixed on the lab" (tail-skip fill-slot OOB, wrong-conversation prefix-cache restore). That is wrong. I verified on the Windows tree that `ad50e833` (fatal_exit), `072a07fb` (fill slot shares its pick's row) and `acaa1c1f` (prefix restored only inside held state) are all **ancestors of `10e772d9`** â€” the content had already been ported; the hashes differ only because of the 2026-11-27 identity rewrite, and `10e772d9`'s own subject ends with "both bug fixes". No action was needed and none was taken.

Also found this round, on the Windows box: the live config `maya-inkling-2-mini.json` pointed at `Inkling-2-Mini-UD-Q4_K_XL.gguf`, **which is no longer on disk** (the directory holds only `Inkling-2-Mini-UD-Q3_K_XL.gguf` 13,631,778,016 B, `dspark-...Q3_K.gguf`, `mmproj-BF16.gguf`). The box therefore had no server that could start from its own config. Repointed to UD-Q3_K_XL with a one-line change (backup `.bak-model-q3`).

Gate arithmetic for this box, recorded because it constrains every future Windows quality gate: `--score` at `--chunk 1` costs **9.2 s a position under the live env and ~19 s a position with CPU_FRAC=0** (each position re-fetches its expert working set, ~300 misses x 4.3 MB over PCIe), so the 512-token decode-true gate is 1.3-2.7 h a run here. Use a 32-position chunk-1 slice instead: ~10 min a run, still decode-true.
### Windows port of the decode campaign (2026-11-28, branch ik2-tuned, fixer ses_de7b0f4b0ffe02ZoM7PxXYBY5R)

- **Phase 1 correction (mine)**: the lab's three fixes were ALREADY on Windows as ancestors of `10e772d9` â€” fatal-exit `ad50e833`, fill-slot-shares-row `072a07fb`, prefix-restore-in-held-state `acaa1c1f` (`git merge-base --is-ancestor` verified). Hashes differ only from the 2026-11-27 identity rewrite. My earlier "Windows carries both bugs" was wrong; PLAN/ledger/vault corrected (`correction-windows-bugs`).
- **Real find**: the live config pointed at `Inkling-2-Mini-UD-Q4_K_XL.gguf`, no longer on disk (dir holds UD-Q3_K_XL 13,631,778,016 B, dspark-Q3_K, mmproj-BF16, mtp.safetensors, maya-ik2/ tokenizer). No server could start from its own config. User decision: stay on **UD-Q3_K_XL permanently**. Config repointed, one line, md5 `6e571ddaâ€¦` -> `dddcd37915d70c1681d936e2aa5a293d`, backup `.bak-model-q3`. Same GGUF as the lab, so Windows numbers are now directly comparable.
- **Gate harness established on Windows** (none existed): `labport/gate65.txt` -> greedy 40 = `b128a66c1cf963cdce79b91ffa591899b554217307b584542b65345b4a67e8e8`; `labport/gate32.txt` -> `--score --chunk 1` payload `29a6608ec3e4dd47745ab4cda50dbf6e27c9255005184c64a83e4e18512f5b05`, NLL 4.761659, 31 positions, 6 s, reproducible. Correction: the full 512-token chunk-1 score IS affordable here (30 s, NLL 2.874105 / PPL 17.709560); the earlier 1.3-2.7 h claim was leftover-process state.
- **Phase 2 ports** (one commit each, none enabled by the fixer):

| kernel | commit | gate | shallow `--gen 256` (6 rotated) | deep 54.3k |
|---|---|---|---|---|
| A2S | none â€” already `f57fd48b`, identical to lab `8619373` (209 lines, 0 differing) | n/a | OFF 28.77 vs ON 28.64 tok/s (-0.5 pct) | flat (40.82 vs 40.98 ms/token) |
| EXPA | `7bce88db` | EXACT both states | **29.04 -> 30.78 (+6.0 pct)** | **41.49 -> 40.65 ms/token (-2.0 pct)** |
| HEADQ | `3ec66c9a` | EXACT both states | flat 8.79 s | 40.98 -> 40.82 (-0.4 pct) |
| EXPB | `c90ead2a` | numeric: NLL 4.761659 -> 4.750290, 0/31 flips, greedy `b128a66câ€¦` -> `dc88ccb4â€¦` | 30.5 -> 30.75 (+0.8 pct) | 40.32 -> 40.32 (flat) |
- Dispatch confirmed by nsys for all three (specialised kernels fire: the expert mix is identical to the lab â€” 12 NVFP4 gate/up, 20 NVFP4 down â€” and the head is also Q5_K [2304, 201024]), but Ampere has far less to give than Pascal: only EXPA pays.
- **Phase 3 (prefill)**: `g_flash` is ON for sm_86 (`cls < 80` only disables below Ampere); nsys over a 20.6k-id prefill shows `attn_flash_f16_kernel<4,false,unsigned char>` 1,968 launches / 9.9 pct of the run plus `attn_flash_combine_kernel`, and NO `attn_probs_bias_f16` or `maxwell_*` QK/PV GEMMs. So **A0 (`IK2_SCFP16`) and PV split-K (`IK2_PVSK`) are moot on Windows; phase 2 ends the port.**
- **Enabled: EXPA only** (bit-exact, the one clear win). Config md5 `dddcd379â€¦` -> `c4a61e65c6e4170ef62ae32b5d388725` (13 env keys), backup `.bak-pre-expa`, restart detached (server pid 1952, engine pid 12332), `/v1/models` 200, ready `context 131072 tokens, images on`, GPU 7,530/8,192 MiB, served 16 tokens in 1 s (33.0 tok/s; the pre-EXPA sample in the same slot was 27.7). `--serve` prints no kernel banner, so enablement is evidenced by the config plus the served rate.
- **HEADQ and EXPB deliberately left OFF here**: HEADQ is flat, EXPB buys +0.8 pct shallow / nothing deep for a numeric change â€” not worth relabelling this box's answers.
- Windows tree `ik2-tuned` @ `c90ead2a` (+ this record), commits unpushed; labport/ scratch dir untracked (`deep20600.txt` is an id list that the SERVER tokenizes as text => 54,274-token prompts, not 20.6k).

### Deep decode after the whole decode campaign, and the two recon sweeps (2026-11-29, lab + records)

- **Post-Step-B 100K served measurement** (live lab config, EXPA+EXPB+HEADQ+AT2S+SCFP16+SC_MB 512+PVSK 4, 98,656-token prompt, max_tokens 160, temp 0): `done: 160 tokens in 428 s (14.2 tok/s)`, prefill to ~417 s (~237 tok/s), so decode ~69 ms/token. finish `length`, content None (all 160 tokens reasoning). Deep-decode chain: 170.5 ms/token (no A2S) -> 83.9 (A2S) -> ~69 (A2S+EXPA+HEADQ+EXPB) = -59 pct since the sprint start, -18 pct vs the pre-campaign figure.
- Estimated 69 ms split (from measured kernel shares): attention ~31, experts ~17, head ~4.4, dense ~10, gaps 3.7. Attention is again the largest term; prefill (419 s / 241 tok/s at 100K) is the largest single cost on the box.
- **Upstream recon** (fork base is `f9a053dc` = v1.1.73, so 288 upstream commits / 10 releases untaken; the "47dd8342 upstream base" I had assumed was wrong â€” that is our own commit): `IK2_TIER_ORDER=layers` (`863e9b56`, 8 GB 24.1->37.0 tok/s @32K, host-side, same answers, prompts 6-10 pct slower); PR #1208 Quest sparse attention (8 GB 3070: 128K 4.5->34.67 tok/s, bit-exact dense, auto-bypass <4K); `b7b0675b` #1262 one-line offload fix (`ik2_main.cu:5324`, <=8-token turns); `dbcd9a9b` #1240 hy4::Lane CPU lane rewrite; `e2e006ff` warns a first start on a small card can borrow VRAM from the experts for the whole session. Porting caveat: upstream refuses `major < 7` (:6437) and `arch_class()` floors CC at 70 (:7386), so ported code lands in the "Volta" branch on sm_61.
- **Wider-field recon** (llama.cpp/ik_llama/Strata/PolyStrata rows): our prefill dense products use `cublasGemmEx(fp16 in, fp32 compute)` = the config Strata measured at 4.3 TFLOPS on a P40, where `cublasSgemm` on fp32 copies gives 8.4-9.8 TFLOPS (7k-token qkv 85->45 ms); 1-column warp count (#25479 Q4_K_M +10.4 pct, P40 Q3_K_M +7.9 pct); `LDG.E.CI.U8` SASS count as a diagnostic (ik_llama #2509 1,530->90 byte loads was the whole win); attention NC cells + butterfly reduce (prompt +12 pct, decode -1.3 pct on their card); dp4a int8 prefill (1080 Ti +16-19 pct pp; key point: 6.85 TFLOPS is the FFMA ceiling, not the int8 one). Rejected with reasons: STRATA_KV_INT8 dp4a attention (we are at 7.5 pct of ALU), expert tiles (+1.8 pct on 2080 Ti, 0 on 2070 8 GB), kernel row tables (need a PCIe copy line we do not have), llama.cpp graph gate (we already run graphs), ExLlama/vLLM/SGLang/MLC (need CC >= 7.5/8.0). Note `C:\LLM models\PolyStrata-main` is gone; `C:\LLM models\strata-fork` is the reference tree on disk.
- Commissioned after these (user choice): items 1-3 as a bundle â€” the #1262 one-liner, the fp32-SGEMM measurement-first job (microbench GemmEx vs Sgemm at M 56/112/512/2048, implement behind `IK2_GEMM32` only if >= 1.5x), and the 1-column warp-count sweep behind `IK2_GEMVW=2`. Tier ordering (item 4) held back deliberately.
### Items 1-3 from the recon shortlist (2026-11-29, lab, branch lab-a2)

- **Item 1 â€” #1262 backport SHIPPED (`de595c3f`)**: `if (g_mv && S <= 64)` -> `if (g_mv && S <= 64 && !g_off)` at `src/ik2/ik2_main.cu:4814` (line numbers differ from upstream). Upstream text: with experts partly in RAM, a turn adding <=8 tokens took the resident 8-token path and crashed on Windows / produced wrong tokens on Linux.
  - Not a no-op on this box: `g_off` is set at load whenever the tier holds weights (13.6 GB model, 8 GB card => always), so CLI identity moved from `1c874e32e7023ab4` / NLL 2.754963 / PPL 15.720465 to **`9135df9e3bcec9bc` / NLL 2.767455 / PPL 15.918076** (stable, twice per binary). Greedy 40 @65 unchanged `de1aa7dbdeb2be5a`. The 512-token PROMPT arm is unchanged (2.757829 / 15.765575 both).
  - No CLI repro of the crash/wrong-token at <=8 tokens: offload-active 512-token prompt + `--gen 8` gives identical tokens `586a6fc705` on both binaries. The fix is hazard removal on a path every decode step takes here, not a measurable rescue.
  - `ik2_kernels_test` all passed; build clean.
- **Item 2 â€” fp16 GemmEx vs fp32 SGEMM: NO SHIP** (standalone `gemmbench`, sm_61, CUBLAS_COMPUTE_32F, engine shapes). At the live `--chunk 4096` the dominant call site is M=4096: qkv 5120x2304 GemmEx 25.405 ms (3.80 TF) vs SGEMM 17.375 (5.56 TF) = **1.42x including the fp16->fp32 conversion (1.48x without)**; wo 1.11x; gate 0.92x; router 0.67x; at M=56/112 the fp32 path is 0.69x (conversion dominates) and the router at M=56 is 2x FASTER in fp16 (16 us, irrelevant). Under the 1.5x bar plus a +118 MiB fp32 weight copy and a 48 MiB fp32 X copy => stopped, no `IK2_GEMM32`.
- **Item 3 â€” 2-warp GEMV (`IK2_GEMVW=2`): NO SHIP, reverted.** Implemented (`mv_q8p_kernel<2>` and `mv_blocks_q5k_head_kernel<2,2>` at 64 threads, default off = old launch verbatim), bit-identical (payload and greedy both unchanged), but 6 rotated shallow rounds OFF 36.27-36.32 s vs ON 36.27-36.32 s and 40k `--gen 128` 20.45 vs 20.44-20.45 s => pure noise, sign flips both ways. Reverted, rebuilt, tests all passed, `grep -c IK2_GEMVW` = 0.
- **GATE RECIPE CORRECTION (bank)**: the canonical identity payload `1c874e32e7023ab4` / NLL 2.754963 comes from **`/tmp/ids-512.txt` (md5 `117984b698518172f3c0edcc50d8a8e8`)**, NOT from `hill-climb/prefill-tokens-512.txt` (md5 `e7cf1b7c...`), which on the pre-fix binary yields `1ede3cf5...` / NLL 2.853193. Both files were run on both binaries. Future gates must use ids-512 and state the md5.
- **New lab identity reference (HEAD `de595c3f`)**: payload `9135df9e3bcec9bc`, NLL 2.767455, PPL 15.918076; greedy 40 @65 `de1aa7dbdeb2be5a`.
- Lab server downtime 10:30:34 -> 11:27:22 (56.8 min) across the three jobs; server restored on the live config (md5 `f98551e47868d54661599b4345d088bf` unchanged, no new gate keys), `/v1/models` 200, GPU 7,895 / 8,192 MiB.
- State: `lab-a2` @ `de595c3f` (one commit ahead of `origin/ik2-tuned` = `4e362e79`), tree clean, nothing pushed.
### #1262 on this box: the guard cost 2.28x, fixed by keeping the CPU lane (`83975c66`), and tier order is a 27 pct regression (`43609d59`) (2026-11-29, lab, branch lab-a2)

**My error, recorded:** I ordered the `b7b0675b` backport (`de595c3f`) without its premise â€” upstream pairs the offload token path with lane parity, which this model refuses ("an expert format the exact lane does not have"). On a mode-A box (lane parity off, `IK2_CPU_FRAC` split on) the guard silently removed the CPU split from every <=64-token turn.
- Before/after on the same env (live config, GPU exclusive, `--chunk 4096`): shallow `/tmp/prompt65.txt --gen 256` **23.29/23.33 -> 10.20-10.25 tok/s** (median 10.23); 40k `--gen 128` **55.91 -> 110.94/111.10 ms/token**; lane lines went from `0.50 of the misses`, 5,394 experts on CPU to `0.00 of the misses`, 0 experts on CPU. Canonical identity moved `1c874e32`/2.754963 -> `9135df9e`/2.767455.

**Fix (c) â€” commit `83975c66` "the token path keeps its CPU lane beside the offload tier (#1262, #1263)":** the token path runs again under `g_off` but takes **no ExpertCache slot** â€” tier hits are read where they stand (`P.data + s*slot_bytes`, no `EC.get`), link misses are staged in the offload path's own ring with its own events/sizes, CPU misses are the untouched `IK2_CPU_FRAC` machinery; a visit with more misses than ring slots gives the overflow to the lane. The #1262 eviction hazard is avoided by construction (nothing is evicted), so the guard stays.
| gate | result |
|---|---|
| build / kernels test | clean / all passed |
| shallow, 6 rotated rounds | **21.40 tok/s median** (46.75 ms) |
| 40k `--gen 128`, 2 runs | **60.08 / 60.08 ms/token** |
| lane proof | `CPU lane: 7 threads, 12816-13484 experts computed on the CPU`, `cpu lane split: 0.50 of the misses`, 1.9-2.3 experts a visit, queue 0.49 ms |
| identity x2 / greedy x2 | **1c874e32e7023ab4 / 2.754963 / 15.720465**, `de1aa7dbdeb2be5a` |
- **Remaining 8 pct vs pre-#1262** (21.40 vs 23.29): the old path called `EC.get` on every link miss, so a fetched expert took a tier slot (86,897 hits / 10,475 misses a shallow run); the safe path may not evict, so a fetched expert survives only in the KV-lend area and is fetched again (2.1 experts a visit on the lane, ~13,000 a run). Closing it needs a promoted-expert path that only evicts slots with no copy in flight â€” not attempted.

**Tier order â€” commit `43609d59` "IK2_TIER_ORDER=layers", default OFF, ships OFF:** faithful port of upstream `863e9b56` minus its auto-selection, arch/CC floors and lane estimate â€” new `src/ik2/ik2_tier.hpp` (92 lines: `layer_order`/`ranks`/`size_pools`), `ExpertCache::init(..., const std::vector<int>* order)`, keyed `(rank, pool)` sizing, warm fill and KV lending by rank, composition line.
| arm | shallow median | 40k x2 | 100K prefill + 32 |
|---|---|---|---|
| OFF | 21.44 tok/s | 60.24 / 60.16 ms | 415.3 s prompt, 76.1 ms decode |
| ON | **15.59 (-27 pct)** | 81.10 / 81.10 ms | 420.0 s (+1.1 pct), 101.6 ms |
- Why: the live tier is 301 slots = 1.2 GiB against 11.4 GiB of experts (10 pct), so whole layers buys "2 of 24 layers whole, **17.7 pct** of the profile's picks" where picks-a-byte keeps the hottest experts; the lane then takes 3.84 experts a visit and its queue doubles (0.49 -> 1.06 ms). This box is mode A, and upstream keeps picks-a-byte on mode A for exactly this reason. **Upstream's 8 GB 24.1->37.0 does not transfer.**
- ON quality: with CPU_FRAC=0 it is bit-identical to OFF (no lane, so residency cannot move a value); with the lane live NLL 2.996846 -> 2.975526, **132/511 top-1 flips (25.8 pct)**, mean |dlp| 0.490.
- Unset/`picks` proven byte-identical: identity `1c874e32` x2, greedy `de1aa7db`, kernels all passed.

**SIDE FINDING worth its own decision:** on the canonical 512-token score, the live `IK2_CPU_FRAC=0.5` costs **NLL 2.754963 -> 2.996846 (+0.242)** independent of this port. The lane is a real quality trade that has never been priced on a decode-true score at this size; the older four-corners speed test had 0.5 and 0.0 within 0.3 pct of each other, so the lane's speed value at the current binary needs re-measuring before the fraction is kept.

- **Deviation:** the first tier measurement pass silently ran the (c) binary â€” `cp -p` kept an old mtime so cmake skipped `ik2_main.cu`; caught with `strings` (0 hits for the new line), rebuilt, all tier numbers re-measured (2 hits).
- State: `lab-a2` @ `43609d59`, tree clean, config md5 `f98551e47868d54661599b4345d088bf` unchanged (no `IK2_TIER_ORDER` key), server UP on 8095, `/v1/models` 200, GPU 7,897 MiB. Downtime 110 min. Nothing pushed.
### CPU_FRAC re-priced on the lab: the lane is cheap (+0.044), the router knobs are not (+0.192) (2026-11-29, lab, branch lab-a2 @ 43609d59)

**This corrects my own side finding from the #1262 round** ("live CPU_FRAC=0.5 costs +0.242 NLL"). That number was a cross-env comparison: 2.754963 is the canonical recipe (bias 0, tail 0, gates unset), 2.996846 was the live env (bias 0.15, tail 4). Same binary, same payload, only the env changing:

| env (all f=0, no lane) | NLL |
|---|---|
| canonical recipe (bias 0, tail 0, gates unset) | 2.754963 |
| live gates, `CACHE_BIAS=0 TAIL_SKIP=0` | 2.762384 (+0.0074) |
| live gates, live `CACHE_BIAS=0.15 TAIL_SKIP=4` | **2.954146 (+0.1918)** |

So the **router knobs cost +0.192 by themselves**; the lane on top of them costs +0.044, and with the knobs at 0 the lane is **-0.008** (free).

**The re-price (live config env verbatim, `IK2_CPU_FRAC` the only variable, `--chunk 4096`):**
| f | shallow median (6 rotated rounds) | 40k ms/token (2 runs) | NLL | top-1 flips vs f=0 |
|---|---|---|---|---|
| 0 | 17.30 tok/s (57.80 ms) | 72.68 / 72.68 | 2.954146 (x2 identical) | â€” |
| 0.25 | 19.80 (50.51) | not run | 2.984165 / 2.984371 | 56/511 = 11.0% |
| 0.5 | 21.445 (46.63) | 60.24 / 60.08 | 2.998 +/- 0.017 (6 runs) | 10.4-14.5% |
| 1.0 | 21.555 (46.39) | not run | 3.017128 (x2 identical) | 65/511 = 12.7% |
- Lane speed value: **+14.4% (0.25), +24.0% (0.5), +24.6% (1.0)** over f=0; 40k latency -17.2%. **1.0 vs 0.5 is +0.5% = inside noise** (1.3% bar) while costing the most NLL.
- Lane lines: 0.25 -> 7,838 experts on CPU, 1.06 a visit, queue 0.33 ms; 0.5 -> 13,001, 2.49 a visit, queue 0.59 ms; 1.0 -> 23,637, 5.25 a visit, queue 1.11 ms. Cache hits/misses barely move (f=0 74,933/20,843 vs f=0.5 74,068-75,047/20,904-21,536). Prompts identical across arms (130.1-130.4 s).
- **Stability**: f=0, 0.25 and 1.0 repeat identically; **f=0.5 does not** (6 runs: 2.988402, 3.015211, 3.013541, 2.974181, 3.010434, 2.987844; mean 2.998, sd 0.017, range 0.041; flips 10.4-14.5%). Cause: the split's adaptive share (`g_cpu_share`) tracks measured queue times, so which experts land on the lane differs per run. Known caveat, now quantified.
- **Decision (recommendation, config untouched): keep `IK2_CPU_FRAC=0.5`** â€” +24% shallow and -17% 40k for +0.044 NLL (+1.5% relative). 0.25 is the cheaper stop (+14.4% for +0.030) if quality matters more; 1.0 adds nothing.
- **The open question this creates**: `IK2_CACHE_BIAS=0.15` + `IK2_TAIL_SKIP=4` cost +0.192 NLL on the lab's canonical score â€” far more than the +0.028/+0.053 that justified them on Windows â€” and their speed value at the current binary (post-(c), where residency is a worse proxy because fetched experts cannot be promoted) has never been measured. Own re-price required before either stays default.
- State: no code, no commit, tree clean at `43609d59`; config md5 `f98551e47868d54661599b4345d088bf` untouched; server UP, `/v1/models` 200, engine pid 1537635. Downtime ~43 min.
### Expert promotion: +4.3 pct shallow / -4.7 pct at 40k, measured and reverted on a bar of mine (2026-11-29, lab, branch lab-a2 @ 43609d59)

- Attempt: `IK2_PROMOTE` lets a link miss take a tier slot when that slot's copy has completed and nothing is in flight (`promote_slot()` picks LRU with `used < tick`, `sseq <= g_seq_done`, `owner >= 0`; hits mark `used = tick`; `g_offs.tick = 0` invalidates `tab_blob` on a landing). 51 insertions / 2 deletions, one file. Patch kept off-tree at `/tmp/promote-patch.diff` and `/tmp/ik2_main.promote.cu`. Reverted (no commit) because it measured 22.38 tok/s against a 22.5 bar *I* set â€” the bar, not the result, is what failed.
- Speed (live config env, `--chunk 4096`): UNSET **21.46** median shallow (46.61 ms; per-run 21.35-21.50) and 60.08/60.16 ms at 40k; SET **22.38** (44.69 ms; 22.35-22.66) and **57.32/57.24 ms**. => **+4.3 pct shallow, -4.7 pct at 40k**, repeatable, baseline reproduced (21.46 vs 21.40 recorded, 60.08 vs 60.08).
- Mechanism proven: misses nearly halved (20,849 -> 11,055) and the lane's load halved (12,799 -> 7,529 experts a run, 2.76 -> 1.29 a visit, queue 0.77 -> 0.39 ms) â€” the same work #1262's old `EC.get` path was doing.
- Remaining 4 pct vs pre-#1262 (23.29 tok/s, 86.9k hits / 10.5k misses) is **victim policy**, not promotion: `EC.get` chose between the two-tier prob/main lists by frequency, plain LRU evicts a newly promoted expert sooner. Next attempt = reuse `alloc_slot`'s prob/main choice under the same "nothing in flight" test.
- Identity: `1c874e32e7023ab4` / 2.754963 / 15.720465 in all four runs (two per gate state), greedy `de1aa7db` both â€” but see the caveat below, which is about coverage rather than doubt.
- **Coverage caveat (stated by the fixer, kept):** under the canonical recipe (`IK2_CPU_FRAC=0`) a T=1 decode goes to `fast_token()`, which never enters the token path, so promotion cannot be exercised by the identity gate; the identical payload is "not reached", not "proven neutral". Promotion's own correctness evidence is the liveness + numerics of the live arms.
- Liveness: 100K prefill gate SET `prompt: 99674 tokens in 415.54 s`, generation 13.39 tok/s, `no slot free` count 0, no CUDA error; six shallow rounds + 2x40k + 100K all clean.
- Deviations: first build failed `expression must be a modifiable lvalue` at `:4978` (const ref while writing `used`), fixed pre-measurement; first kernels test hit `cudaMalloc out of memory` with the server still holding 7.8 GiB â€” gate-1 results are from GPU-free runs.
- State: tree clean at `43609d59`, binary rebuilt with zero `IK2_PROMOTE` strings, kernels all passed, server UP on the live config (md5 `f98551e47868d54661599b4345d088bf`, no promote/tier keys), `/v1/models` 200, engine 1543086. Downtime ~38.5 min.
### Expert promotion shipped and enabled: the victim policy was the last 4 pct (2026-11-29, lab, commit `af372706`)

- **The rule replaced:** the previous attempt chose its victim by plain LRU and measured 22.38 tok/s / 57.3 ms. This one takes `alloc_slot`'s own decision â€” free list first, else the two-tier lists in `alloc_slot`'s order (prob while over cap or main empty, then main, then the other), from each list's front, first slot passing the safety test (`used < t` = nothing asked for it this tick; `sseq <= g_seq_done` = its copy landed; not lent out) â€” with ghost/freq bookkeeping mirroring `EC.get`. Diffstat 65 insertions / 2 deletions, one file.
- **Speed (live config env, GPU exclusive, `--chunk 4096`, same window):**
| arm | shallow, 6 rotated interleaved rounds | 40k x2 |
|---|---|---|
| unset baseline | 21.33-21.50, **median 21.395** (46.75 ms) | 60.24 / 60.08 ms |
| plain-LRU victim (previous) | 22.38 | 57.32 / 57.24 ms |
| **cache-policy victim (shipped)** | 22.91-23.12, **median 23.000** (43.47 ms) | **56.38 / 56.54 ms** |
=> **+7.5 pct over unset, +2.8 pct over the LRU victim**; pre-#1262 was 23.29 / 55.91, so **1.2 pct of that gap remains**.
- Cache/lane: unset 74,434 hits / 21,242 misses, lane 13,119 experts a run, 1.89 a visit, queue 0.46 ms; **set 85,886 / 11,231, lane 6,039 experts, 1.02 a visit, queue 0.29 ms** â€” hits/misses now match pre-#1262 (86,897 / 10,475) within 1 pct. Tier unchanged (301 of 3,072).
- Identity: canonical recipe gives `1c874e32e7023ab4` / 2.754963 / 15.720465 and greedy `de1aa7dbdeb2be5a` in BOTH gate states, twice each â€” **but this is not proof of the promotion**: with `IK2_CPU_FRAC=0` a T=1 turn goes to `fast_token` and never reaches `promote_slot`. The evidence is the live arm's cache/lane movement plus liveness.
- Liveness: 100K CLI prefill + 32 tokens gate SET â€” `prompt: 99674 tokens in 415.22 s`, 13.59 tok/s decode, `no slot free` 0, CUDA errors 0; `ik2_kernels_test` all passed both states (GPU free).
- Commit `af372706` "ik2: a fetched expert takes an idle tier slot, victim chosen like the cache (IK2_PROMOTE)"; gate default OFF.
- **Enabled:** backup `maya-inkling-2-mini-lab.json.bak-pre-promote`, one inserted line (`24a25`) after `IK2_CPU_FRAC`, 19 env keys, config md5 `f98551e47868d54661599b4345d088bf` -> **`31991d6ecbc87bfabdf613ac1363122b`**. Server pid 1547201 / engine 1547208, `/proc/<engine>/environ` shows `IK2_CPU_FRAC=0.5 IK2_PROMOTE=1`, `/v1/models` 200, served 24,027-token request `done: 8 tokens in 64 s (18.0 tok/s)`, no `no slot free`. Downtime ~34.5 min.
- Deviation: the promotion banner does not appear in `server-relaunch.log` (server.py consumes engine stdout and logs its own lines) â€” enablement is proven by the process env and the measured cache/lane behaviour, not the banner.
### Router knobs re-priced: +25.5 pct for +0.059 NLL â€” the +0.192 is obsolete (2026-11-29, lab, branch lab-a2 @ af372706)

**This supersedes the price quoted in the CPU_FRAC round.** That +0.192 was measured at `43609d59`, before expert promotion existed. With `IK2_PROMOTE=1` live, misses fall from ~37k to ~11k a run, the tier churns, and the bias's resident-reward stops being sticky â€” so both the baseline and the knob arm move.

Fixed for every arm: `IK2_CPU_FRAC=0.5`, `IK2_PROMOTE=1`, `--chunk 4096`. Only bias/tail vary.
| arm | bias, tail | shallow median (6 rotated rounds) | 40k ms/token | NLL (runs) | mean +/- spread | flips vs A |
|---|---|---|---|---|---|---|
| A | 0, 0 | **18.340** (54.51 ms) | 75.91 / 75.91 | 2.807806, 2.788021 | 2.7979 +/- 0.0198 | 0 / 63 |
| **B (live)** | 0.15, 4 | **23.015** (43.45 ms) | **56.54 / 56.30** | 2.856044, 2.848611, 2.866443 | 2.8570 +/- 0.0178 | 108, 117, 122 |
| C | 0.15, 0 | 20.695 (48.31 ms) | â€” | 2.826656, 2.802974, 2.799079 | 2.8096 +/- 0.0276 | 94, 107, 108 |
| D | 0, 4 | 21.505 (46.49 ms) | â€” | 2.854522, 2.817339, 2.861414 | 2.8444 +/- 0.0441 | 111, 120, 114 |
| E | 0.10, 0 | 19.915 (50.20 ms) | â€” | 2.770900 (1 run) | 2.7709 | 89 |
- **Speed:** B over A = **+25.5 pct shallow, -25.7 pct at 40k**. Decomposed: bias alone (C) +12.8 pct, tail alone (D) +17.3 pct â€” near-multiplicative, both needed for the full gain.
- **Cost:** B - A = **+0.0591 NLL**. Bias alone **+0.0117** (inside the arm's own +/-0.028 spread = free); tail alone **+0.0465** (above noise, ~4/5 of the pair's cost).
- **Ratio vs the CPU lane** (+24 pct for +0.044 = ~5.5 pts per 0.01 NLL): the pair is ~4.3 pts per 0.01, tail alone ~3.8. Same league, not 4-6x worse. **Keep both knobs; config unchanged.**
- Cache/lane: A 60,843 hits / 37,077 misses, lane 21,409 experts, 3.07 a visit, queue 0.65 ms; B 85,949 / 11,219, lane 5,919 experts, 1.01 a visit, queue 0.30 ms. (B runs below its 0.50 cap at 0.37 because promotion leaves it less to do.)
- **Reproducibility floor (important):** even A is not reproducible now â€” its two runs differ by **63/511 top-1 positions (12.3 pct)** and 0.0198 NLL, because promotion plus the adaptive CPU split make residency vary. So flip counts must be read against a 12 pct floor: B's 22-24 pct is ~2x, C/D's 19-21 pct ~1.6x. The NLL means carry the verdict.
- State: no code, no config, tree clean at `af372706`, config md5 `31991d6ecbc87bfabdf613ac1363122b` unchanged, server UP on 8095 pid 1552587 / engine 1552596 with `IK2_PROMOTE=1`, `/v1/models` 200. Downtime ~39.4 min.
- **100K served verification after promotion (2026-11-29)**: `/tmp/p100_on.txt` (381,945 chars) -> `prompt_tokens 99,722`, `cached_tokens 0`, HTTP 200 wall **438.1 s**; log `reading the prompt: 99,722 tokens, 419 s so far` then `done: 256 tokens in 438 s (14.0 tok/s) (length, cancel=False)`. Prefill **~419 s = 238 tok/s** (unchanged by promotion, as designed), decode **~19 s / 256 = ~74 ms/token** (13.5 tok/s), `no slot free` 0, no CUDA error, no restart. `finish: length` and `CONTENT >>><<<`: all 256 tokens went to the reasoning trace (1,086 chars), so the `HARBOUR-CHECK` identifier was NOT surfaced - the deep trace does not conclude inside 256 tokens. Timing is the enablement proof; surfacing the identifier needs max_tokens ~512-1024 or a per-request low reasoning effort.
### Generic expert paths + Q5_K head: a byte-load audit that found no byte storm (2026-11-29, lab, read-only)

Read-only audit (`cuobjdump -sass/-res-usage` on `build/maya-ik2`, source counting, GGUF header, `/tmp/expa-probe.txt`). No build, no commit, no restart; server stayed up (config md5 `31991d6e...`).

**Verdict: the ik_llama #2509 load-widening lever does NOT apply here.** In the K/i-quant group the weight bytes already arrive as `LDG.U32`/`.U16`; `U8` loads are 1.6-2.3 pct of the stream. Those kernels are **int->float conversion bound**: one `I2F` plus one `FFMA` per weight, **3.5-4.0 instructions per weight**, because sm_61 has no DP4A and no int8 tensor cores.

Per-format (one 32-value sub-block per lane): IQ3_XXS 3.5 instr/weight (111/block), IQ2_S 3.6, IQ2_XS 3.6, IQ3_S 3.7, Q3_K 4.0, IQ4_NL 4.0, NVFP4 reference ~1.9. Load instructions per 256-value block: IQ3_XXS 88, IQ3_S 112, IQ2_S 76, IQ2_XS 88, Q3_K 152 (all U32), IQ4_NL 48, Q5_K head 37 — versus 1,530 in the ik_llama case.

Occupancy: `experts_gate_up_swiglu_kernel<4,2>` REG 127 / 16 B stack / 4 blocks (16 warps); **`experts_down_kernel<4,4>` REG 168 / 3 blocks (12 warps) — register-limited**; `experts_down_nvfp4b_kernel<4>` 72 / 0 / 4-7; head 62 / 0 / 4; `mv_q8p_kernel<4>` 27 / 16 blocks. The generic kernels are one inlined function with every format and 57 `ISETP` type compares; no line info, so per-format counts come from emitted source (±1-2 instructions).

**The decisive comparison:** IQ4_NL down and NVFP4 down have identical bytes/weight (0.5625) and identical shape, yet **227.9 us vs 54.3 us per call = 4.2x slower per byte**; generic gate/up 237.4 us vs 100.6 us at FEWER bytes/weight (2.4x). Generic formats = 40 pct of gate/up bytes and 16.7 pct of down bytes (~40 pct of expert traffic), and are estimated at **~5.5-6 of the 7.4-8 ms expert time (~70 pct)** — an estimate from per-call averages, the layer split was not reconstructed.

**Priced fixes:**
| fix | now -> after | ms/token | days | bit-exact |
|---|---|---|---|---|
| Head Q5_K hoist+widen (qh/lo/scales read once, ql 4xU8 -> 1xU32) | 1.30 -> ~1.22 instr/weight, 52 -> ~20 memory instr (26 of 36 byte loads are re-loads of the same 16 B) | **0.3-1.0** (76 GB/s of ~224 peak; MLP-bound) | 2-3 | **yes** |
| IQ4_NL down fp16-pair arithmetic (kill 1 I2F/weight) | 4.0 -> ~1.8 | **1.0-1.3** (227.9 -> ~70 us x ~8 visits) | 5-8 | no |
| `experts_down_kernel` REG 168 -> <=160 for a 4th block/SM | 4.0 -> 4.0, +33 pct warps | 0.2-0.5 | 0.5-1 | yes |
| IQ3_XXS grid/sign rewrite | 3.5 -> ~2.8 | ~0.4-0.6 | 7-10 | no |
| Load widening IQ2_S/IQ2_XS/IQ3_S/Q3_K | 3.6-4.0 -> 3.3-3.7 | 0.2-0.4 combined | 3-4 | yes |

**Leave alone:** NVFP4 (fixed), IQ3_S / IQ2_S / IQ2_XS / Q3_K (small shares, every instruction is an I2F no load change removes).

Records: this section; ledger row `lab-generic-paths-sass`.
### Windows "slow decode / prompt stuck" (2026-11-29): four mechanisms tested, none reproduces it single-engine

User report: prompt processing hangs, cancelled and retried 3x, then decode at 0.3-2.6 tok/s.
| test | result |
|---|---|
| two engines (second on 8096 while the first held the card) | first engine RSS 14,036 -> 9,839 MB, decode **36.4 -> 4.58 tok/s**; second 19.05. Reproduces the symptom but the owner states only one engine was running |
| working set trimmed to 1 MB (`SetProcessWorkingSetSize(-1,-1)`) | **36.3 tok/s** — weights live in the OS standby cache, not the process; RSS regrew only to 555 MB |
| 12 GB ballast to evict standby cache | only 0.8 GB of free RAM actually moved (Windows compressed the zero pages); decode 31.6-32.0 tok/s; **IO read 0 MB/s** |
| fast restart (kill + relaunch in <1 s, VRAM still draining) | tier sized normally (7,792-7,836 MiB used, 189-233 free), 20.8 / 24.4 tok/s first call |

Baseline single engine on this box: 23-38 tok/s on a small prompt, 3,142-token prompt 3.5 s (~800 tok/s prefill), 31,222-token prompt 39 s prefill + 29.6 tok/s decode, 0 MB/s disk reads while healthy.
**Conclusion: with one healthy engine this box cannot be made to decode at 1-2 tok/s; the failing session's state is needed.** `serve/server.py:3407 _save_port` still silently bumps a second launch to 8096+ (the 8097-8100 launches in older logs), which is the known way to end up with two.
Tool left on the box: `C:\LLM models\project-maya\why-slow.ps1` — prints engine count, 8095-8105 listeners, GPU memory/util/clocks, per-process GPU memory, free RAM, the engine's `IO Read Bytes/sec`, top RAM holders and the log tail, with a how-to-read block.
### Windows served 24 tok/s vs 32-34: the `tools` block and a cold prefix cache (2026-11-29)

- Everything server-side was eliminated first: no injected system prompt (bare "test" = **16 prompt tokens**, and the template only adds the model's own `Thinking effort level: 0.2` line); idle gaps (2/4/10 min) do not matter; temperature/top_p/max_tokens do not matter (matrix 29.8-32.6, steady 31.2-34.2); plain streaming/no-streaming identical; TTFT over 30 back-to-back requests 0.13-0.30 s median 0.132.
- **What does reproduce it: a `tools` declaration.** Same prompt, one tool schema: TTFT **0.51-0.54 s** vs 0.06-0.09 s, wall 2.3-2.6 s, so the reported rate reads **24.1-26.8** while the steady generation rate stays **31.0-33.4**. That is the user's 24-25 exactly.
- Mechanism, measured by alternating shapes and reading `usage`:
  | call | tools | prompt_tokens | cached_tokens | TTFT |
  |---|---|---|---|---|
  | 1 | yes | 94 | 0 | 0.118 s |
  | 2-3 | yes | 94 | **94** | 0.063-0.067 s |
  | 4 | no | 16 | 0 | 0.269 s |
  | 5 | yes | 94 | 0 | 0.509 s |
  | 6-7 | yes | 94 | 94 | 0.066 s |
  So the cost is **prefix re-prefill on a cache miss**, not the tool schema itself: a warm prefix gives 0.06 s, a changed shape gives 0.27-0.51 s. The tools block moves the prompt from 16 to 94 tokens and, whenever the prefix differs from the last one served, pays a full re-prefill plus per-request setup inside the first-token window.
- Consequence for a harness: every turn that changes the system prompt or the tool set (cwd, clocks, file lists, session ids) is a cache miss, and its first token pays that cost; a turn that reuses the identical prefix pays 0.06 s. Reported rate = generated / wall, so the miss lands on the rate even though generation is unchanged.
- Fixes offered (not implemented): (1) fire one tiny warm-up generation when the engine reports ready, so the first real request is never the cold one; (2) keep the harness prefix byte-stable across turns so CCACHE hits (log `cached_tokens` per request to confirm); (3) report decode rate over generated tokens, excluding TTFT, in the client's counter.
- Artifacts: `%TEMP%\opencode\{shape-matrix.py, ep-matrix.py, tools-cache.py, ttft-tools.py, stall-trace.csv}`; `stall-watch.ps1` still running for the separate intermittent prompt stall.

### Warm-up at ready, and the cache-miss line (2026-11-29, Windows `ik2-tuned` @ `4e362e79` + `3a9e6990`, live config md5 `c4a61e65` unchanged)

Two approved changes, no engine change, no push:

- **`warm_up()` in `serve/server.py`** (commit `3a9e6990`): one greedy generation of 8 tokens from `warm up`, rendered in the model's own template (thinking off), through the ordinary `StrataEngine.generate` GEN path on a daemon thread, its answer discarded. It takes the FIFO place **before the listen socket can be asked for anything** (acquired in `main()` right after `serve()`), gives it back in a `finally`, and is capped at 60 s (`cancel` set, the engine's STOP follows). Any exception is printed as `warm-up: skipped (...)` and nothing else happens. `MAYA_WARMUP=0` / `"warm_up": false` turns it off. The prefix cache is deliberately NOT warmed.
- **Per-completion line** in `Service.run()` (so streaming and non-streaming both get it), additive to `thinking:` / `answering:` / `done:`: `[maya] prompt 87 tokens, 87 from cache; first token 0.005 s; 72 tokens in 2.1 s (33.8 tok/s)`.

Measured on this box (PID/port verified, one engine, listener only 8095, `/v1/models` 200, config md5 unchanged):

| start | warm-up line | first tool-bearing request (get_time schema, 85-token prompt, max 72) |
|---|---|---|
| `MAYA_WARMUP=0` (baseline) | - | TTFT **0.738 s**, 32.1 tok/s |
| warm-up ON, run 1 | `warm-up: 0.6 s (cold kernels captured), 8 tokens, first after 0.39 s` | TTFT **0.554 s**, 28.9 tok/s |
| warm-up ON, run 2 | `warm-up: 0.7 s (cold kernels captured), 8 tokens, first after 0.44 s` | TTFT **0.528 s**, 30.0 tok/s |

- The warm-up's own first token costs 0.39-0.44 s: that IS the cold path (graph capture + kernel load), and it is now paid before READY rather than by the owner's first request. Net: first-request TTFT 0.738 -> 0.53 s (~0.21 s removed), reproducible twice.
- **Deviation from the brief's acceptance number: TTFT is not under 0.2 s, and cannot be for a cache-missing prompt of this size.** A fresh 85-96-token prompt costs ~0.4 s of prefill by itself on this box: three different 96-token prompts on a warm server gave 0.437 / 0.426 / 0.406 s, and a 19-token prompt 0.252 s. Only a prefix-cache **hit** is that fast (0.004-0.005 s measured). Reaching <0.2 s on the first request would need either the client's own prefix warmed (explicitly refused) or a prefill much faster than the config's 0.5 CPU lane allows.
- Three consecutive tool-bearing requests (same body, one schema), all with the new line, one hit: `87 tokens, 15 from cache; first token 0.390 s; 72 tokens in 2.3 s (31.8)` / `87 tokens, 87 from cache; first token 0.005 s; 72 tokens in 2.2 s (32.7)` / `87 tokens, 87 from cache; first token 0.004 s; 72 tokens in 2.1 s (33.8)`. A `stream: true` request logged the same line.
- **Snapshot ring:** the engine's CCACHE ring is `std::vector<Snap> snaps(8)` with round-robin `snap_next` (`src/ik2/ik2_main.cu:7434`, `:7875`) and a snapshot is taken by every finished request whose prompt was not fully cached. So the warm-up **does occupy exactly one of the 8 snapshots**, and at a fresh start it evicts nothing (the ring is empty); it is replaced within the next 7 snapshots. Its ids are the 5-token `warm up` prompt, so it can never satisfy a client prefix - stated plainly rather than glossed.
- One unreproduced oddity: the 3rd of an earlier probe batch ran 8.2 s (6.8 tok/s) once, while `stall-watch.ps1` was taking a capture; not seen again in 10 further requests.
- Artifacts: `%TEMP%\opencode\{restart-warmup.ps1, ab-first.ps1, probe-warmup.ps1, probe-miss.ps1, probe-final.ps1}`.### AT4 ships at last: the full layers' decode attention, a lane a key (`33299b2c`, enabled) (2026-11-29, lab, branch lab-a2)

The unstaged AT4 kernel measured -11.1 pct off the eight full-attention visits back on `0b2ee38` but was never shipped (the shared-memory retry that followed was 9.7 pct WORSE, and attention was closed on that). Re-applied by hand onto `af372706` and gated on its own merits this time.

- Commit `33299b2c` "ik2: the full layers' decode attention, a lane a key (IK2_AT4)": `src/ik2/ik2_kernels.cu` +170 (`attn_split_at4_kernel<KVT,R>` â€” phase A lane-per-key with one cross-lane max/sum per 32-key block, phase B lane-owns-dims with 3 heads per V read), `src/ik2/ik2_main.cu` +2 (banner), `tests/ik2_kernels_test.cu` +83 (5 cases: 2500 f16/fp8, 5000 f16/fp8, ring). Dispatch verbatim `IK2_AT4=1 && !kv4 && !kv4k && H%Hkv==0 && R<=4 && d_rel<=32 && window==(1<<30) && nk>=1024`; kernel body byte-identical to the `0b2ee38` version (patch context only). Gate default OFF, ships ON in the lab config.
- Tests both states: `ik2_kernels_test` all passed; every at4 case `worst 0.01 of the tolerance` (f16 and fp8, ring included).
- Identity with the gate unset: `1c874e32e7023ab4` / 2.754963 / 15.720465 twice, greedy `de1aa7dbdeb2be5a`. **Stated plainly: this gate cannot see AT4** (512 tokens means nk <= 511, under the kernel's `nk >= 1024`) â€” it is a wiring check on the rest of the binary.
- Numeric where the kernel runs, `--score @/tmp/ids-4200.txt --chunk 1` (positions 1024-4198), 2 runs an arm: OFF 2.288701 / 2.288322 (mean 2.28851), ON 2.280395 / 2.293822 (mean 2.28711) => **-0.0014 NLL** (bar <= +0.02). Flips are the floor, not a signal: OFF against its own rerun flips 14.3 pct with mean|dlp| 0.289, ON the same band. Supplement `--chunk 4096` is **bit-identical both arms** (1.147334) â€” a prefill run never enters a decode kernel, reported as the null it is.
- Speed: shallow `prompt65 --gen 256`, 6 rotated rounds OFF median **23.000** vs ON 22.970 tok/s (-0.13 pct, kernel not reached at nk=65 â€” no-regression check); 40k `--gen 128`, 3 an arm interleaved OFF **56.46 / 56.38 / 56.54** (mean 56.46 ms/token) vs ON **55.12 / 55.04 / 55.43** (mean **55.20 ms/token**) = **-1.26 ms/token**, reproducing the old figure to the hundredth.
- Enabled: backup `.bak-pre-at4`, one line `25a26 > "IK2_AT4": "1",` after `IK2_PROMOTE`; env 19 -> **20 keys**; config md5 `31991d6ecbc87bfabdf613ac1363122b` -> **`0873c013f52352246db2be68c1f67781`**. Server pid 1564951 / engine 1564965, `/proc` env `IK2_CPU_FRAC=0.5 IK2_PROMOTE=1 IK2_AT4=1 IK2_SC_MB=512`, `/v1/models` 200, chat 200, `no slot free` 0. Downtime 61.4 min.
- Deviations: the numeric gate ran at `--chunk 1` rather than `--chunk 4096` (4096 provably never enters the kernel); one of six 40k ON streams differed (`1c15a89ca9` vs `e3830cb138`) â€” the promotion/adaptive-split non-determinism, five of six identical; the optional 100K pair was skipped because the 40k result settled the decision.
- **Status change**: decode attention is no longer "closed at 11.1 pct unshipped" â€” the 11.1 pct is now IN, and the only attention work still closed is shared-memory staging (+9.7 pct worse) and the P-split increase (slower).

### Score-budget re-price at the current binary (2026-11-29, lab, branch lab-a2 @ 33299b2c): 768 buys -3.9 pct prefill, not -12, and costs 1.6-1.9 pct decode

The old curve (-5.95 pct per 128 MiB, 512 -> 768 = -12 pct) predated PV split-K, expert promotion and AT4, so it was re-taken at 99,674 tokens (`--gen 1`, live knobs + `IK2_SCFP16=1`, one run an arm, all on a monotone curve within 6 pct of neighbours).

| `IK2_SC_MB` | prefill s | tok/s | Tq | tier slots | hits/misses | copied GiB |
|---|---|---|---|---|---|---|
| unset (256 MiB) | 447.43 | 222.8 | 42 | 419 | 27,792 / 57,813 | 218.9 |
| 384 | 420.38 | 237.1 | 64 | 364 | 24,387 / 61,108 | 231.9 |
| **512 (live)** | **416.30** | **239.4** | 85 | 301 | 20,414 / 65,356 | 248.7 |
| 640 | 412.31 | 241.7 | 106 | 239 | 16,180 / 69,808 | 266.7 |
| 768 | **399.95** | **249.2** | 128 | 177 | 11,783 / 74,464 | 285.4 |

- Shape: steep at the bottom (256->384 -6.1 pct), flat in the middle (384->512 -1.0, 512->640 -0.96), steep again at 768 (-3.0 from 640). **512->768 = -16.35 s / -3.93 pct** where the old curve implied -11.9 pct.
- Why it shrank: the budget now buys query-tile height (Tq 85 -> 128) but is paid in tier slots (301 -> 177) and host traffic (248.7 -> 285.4 GiB copied), and PV split-K already took most of the attention-pass cost the old curve harvested. `640` is not a useful middle.
- Decode cost, 40k `--gen 128`, 2 runs an arm interleaved: 512 **55.20** ms/token vs 768 **56.10** (both pairs consistent) = **+0.90 ms/token, +1.63 pct**.
- 100K prompt + 32 decode: prefill 415.50 vs 400.15 s; decode 67.7 vs **69.0 ms/token (+1.9 pct)**.
- Net per 100K request with a normal output length: **-15.4 s prefill against ~0.3-0.4 s of extra decode** — it pays for itself at any realistic output length; the +1.6-1.9 pct decode is paid on every token, so the trade is prompt-heavy workloads only. Not enabled (owner's call); config untouched, md5 `0873c013…`.
- No code change, so no build/tests/identity run; server restored UP (pid 1571395 / engine 1571402, env `IK2_PROMOTE=1 IK2_AT4=1 IK2_SC_MB=512`), `/v1/models` 200, chat 200. Downtime 63.6 min. Logs `/tmp/sc-*.log`; the fixer's first summary pass died on a tuple/match bug and every number was re-derived from the per-arm logs.
- **Decision (owner, 2026-11-29): stay on `IK2_SC_MB=512`.** The -16.4 s per 100K prompt does not justify +1.6-1.9 pct decode on every token on an interactive box. Config unchanged, md5 `0873c013f52352246db2be68c1f67781`; no further score-budget work queued.
### Lossless decode cluster (2026-11-29, lab, branch lab-a2 @ d4bfe709): one item shipped, the D2H was never the stall

Three items commissioned as the lossless decode cluster, each behind its own gate, acceptance >= 1.5 ms/token at 40k for the headline item.

**Step 1 - routing D2H overlap: NULL, stopped by its own rule.**
`IK2_DROUTE=1`, decode only (prompt65, `--gen 256`, 12,288 decode visits = 256 x 48):
```
device routing: 12288 visits, the routing D2H waited 0.640 ms, the host's orchestration after it 0.045 ms
[split 0.000, lookups 0.000, copies 0.024, lane's jobs 0.005, tables 0.000, pack H2D 0.004,
 launches 0.011 (wait 0.001 + kernels 0.004/0.003/0.001/0.001)], the lane's wait 0.104 ms a visit
```
The D2H wait is **0.640 ms over 12,288 visits = 0.05 us/visit**, i.e. nothing. The host is already *behind* the GPU, so by the time it reaches the sync the result has landed. There is nothing to hide, and the 3.65 ms of inter-kernel gaps is not this.

What the gaps ARE: the host's own orchestration, **45 us/visit = 2.16 ms/token** (copies 24 us, launches 11 us, lane jobs 5 us, pack H2D 4 us) - enqueue cost, not a stall. Of the three shapes in the brief, only (b) device-side table build could touch it, and it does not fit the lane contract: the picks are needed host-side for the CPU split, and the tables depend on that split. No code written, nothing shipped.

**Step 2 - `experts_down_kernel` occupancy: SHIPPED (`d4bfe709`).**
The brief's target (REG 168 -> 160) is arithmetically impossible: 4 blocks x 128 threads needs **REG <= 128** (65536/512). The real cut is a quarter, and ptxas makes it:
```
experts_down_kernel<4,4>       REG 168  STACK 16  -> 3 blocks/SM (12 warps)
experts_down_kernel_lb4<4,4>   REG 115  STACK 16  -> 4 blocks/SM (16 warps)
```
Same rows, same dot order - the body moved into one `__device__` function both kernels call; only `__launch_bounds__(WARPS*32, 4)` differs. Gate `IK2_DOWNREG=1`, default OFF.
| arm | 40k `--gen 128`, 3 runs | mean | shallow, 6 rotated rounds |
|---|---|---|---|
| OFF | 54.96 / 55.12 / 55.28 ms | **55.12** | 22.920 tok/s median |
| ON | 54.49 / 54.33 / 54.33 ms | **54.38** | 23.335 tok/s median |
**-0.74 ms/token at 40k (-1.34 pct), +1.8 pct shallow**; 40k streams `e3830cb138` in all six runs. Numeric (`--score @ids-4200 --chunk 1`): NLL 2.306053 -> 2.278119 (ON better), every position differs in the last digits - the adaptive CPU-lane split moving which experts the lane computes, not the rows' arithmetic (same code). Identity with gates unset, twice: `1c874e32e7023ab4` / 2.754963 / 15.720465, greedy `de1aa7dbdeb2be5a`. `ik2_kernels_test` all passed in both states.
Enabled: config md5 `0873c013f52352246db2be68c1f67781` -> `0adbd0f6408838be50244522ea6c822d`, 21 env keys, engine env confirms `IK2_DOWNREG=1`.

**Step 3 - hit/miss expert launch fusion: NOT SHIPPED, ceiling measured.**
All of a visit's launches cost **11 us** total (DROUTE `launches 0.011`); fusing the HIT/MISS pair (4 launches -> 2) saves at most ~5 us/visit = **0.24 ms/token**, well under the bar, and it would give up the current overlap where the HIT part runs while the WAIT part's copies are still landing. Related probe while the DROUTE pointed at the 24 us of copy enqueues: `IK2_DCBATCH=1` = 55.12 vs 55.24 ms/token (noise), alone and combined with DOWNREG. Not enabled.

**Prediction vs result, stated:** I estimated the cluster at -4 to -5 ms/token. Measured: **-0.74 ms, one item shipped**. The estimate rested on the audit's "3.65 ms of gaps unless the routing D2H is removed"; the D2H turned out to be already covered, and the gaps are enqueue cost that no gate here can remove. The remaining 2.16 ms of host orchestration is only addressable by moving table construction onto the device, which the CPU-lane contract blocks.

**Push (deferred from the lab, done from the Windows clone):** the lab has no git credentials for the fork, so the transfer was bundled (`4e362e79..lab-a2`, 6 commits) and applied on Windows. The five commits before `d4bfe709` were authored/committed **`lab <lab@lab>`** in violation of the account rule; they were rebased with `--reset-author` (identity-only, `git diff` to the lab tip empty) and merged with the two Windows-only commits (`3a9e6990` warm-up, `1c8f8d72` records) into **`917a7c9f`**, pushed as `4e362e79..917a7c9f`, remote ref verified equal. History: `893219d4` #1262 guard, `75d22725` token path keeps its lane, `6d791c69` tier order (off), `467aa0f0` promotion, `c4c2fa19` AT4, `05c1f20e` DOWNREG.
Caveat to keep: the fork tip now carries lab-only code (tier-order, promotion, AT4, DOWNREG) that has **not been compiled on Windows** - all of it is env-gated off by default, but a Windows rebuild now pulls it in.
### dp4a int8 prefill experts: GATE FAILED, not integrated (2026-11-29/30, lab, branch lab-a2 @ 9cf9c3cc)

Owner authorised the lossy trade; the Phase 0 kill gate stopped the project before any code landed. Nothing integrated, config untouched (md5 0adbd0f6408838be50244522ea6c822d), no commit, no push, no quality price paid.

**The fact that shaped the work (new):** `run_prefill_moe` does NOT run block-dot kernels for the prefill expert product. It dequantises the expert weights to fp16 in a VRAM scratch and calls cuBLAS:
- `k::decode_f16(Ly.ty[0], sl, 2*F*C, X.w16, g_s)` then `gemm16(X.w16, 2*F, C, X.ex16, cnt_e, X.gu32, 2*F)` at `src/ik2/ik2_main.cu:2572/2577` (offload path) and `:2776/2781` (resident); down at `:2580` / `:2802`; `gemm16` = `cublasGemmEx` fp16 operands + `CUBLAS_COMPUTE_32F` (`ik2_main.cu:475`).
- 20,607-token prefill on this binary: 68.49 s (300.9 tok/s), 98.5 GiB copied, tier 301 slots. `IK2_PROF` phase counters print 0.00 s in prefill (pre-existing instrumentation gap), so the 100K split stands at attention 196 / experts 149.8 / dense 70.9 s.

**Microbench (standalone, sm_61, /tmp/pf8a8.cu, /tmp/pf8a8b.cu), int8 dp4a with per-32 fp16 scales vs cublasGemmEx fp16, identical data:**

| shape | M | int8 dp4a | fp16 cuBLAS | ratio |
|---|---|---|---|---|
| gate+up 6144x2304 | 4096 | 32.89 ms / 3.53 TOPS | 24.60 ms / 4.71 TF | **0.75x** |
| gate+up, double-buffered | 4096 | 28.16 ms / 4.12 TOPS | 24.49 ms | **0.87x** |
| down 2304x3072, dbl-buf | 4096 | 13.75 ms / 4.22 TOPS | 11.29 ms | 0.82x |
| gate+up, dbl-buf | 512 / 64 | - | - | 0.86x / 0.49x |
| brief shapes 2304x2304 / 1152x2304 | 4096 | 12.50 / 6.16 ms | 8.81 / 3.67 ms | 0.70x / 0.60x |

x->int8 quantisation once a chunk: 0.77 ms at M=4096 (negligible). Accuracy vs CPU double reference: worst relative error 3.0e-7. Overflow check: max |32-value group sum| **1.05e5** against 2.1e9 int32 => 2x10^4 headroom, so dp4a saturation is NOT a failure mode here.

**Peak check (why the null is not just a lazy kernel):** a pure dp4a register loop measures **26.94 TOPS / 13.47 TMAC/s** = 4x the 6.85 TFLOPS FFMA peak, exactly NVIDIA's quoted 4x. The silicon has the headroom; our first-cut kernel reaches **15 pct of the dp4a peak** (8x8 outputs a thread => 128 fp32 accumulators, spills), while cuBLAS fp16 already runs at **69 pct of the FFMA peak**. Clearing 1.4x needs >= 6.6 TOPS = **24 pct of the dp4a peak** — plausible for an MMQ-grade kernel (ggml's inner loop is 8 `__dp4a` + 1 FMA per 32 weights = 0.28 instr/weight, Pascal config 256 threads, I tile 64, Q8_1 activations, `d` packed beside the quants), not for a first cut.

**Verdict:** gate = 0.87x at M=4096, bar 1.4x. STOPPED per the gate. Re-entry requires a kernel that measures >= 1.4x on this bench first; ceiling allows ~1.4-2x at MMQ-class efficiency, i.e. the project is real but the payoff is at the optimistic end of the earlier -60..-80 s estimate.

### Quest page-bounded sparse decode attention: GATE FAILED, not built (2026-11-30, lab, branch lab-a2 @ 9cf9c3cc)

Mechanism (upstream PR #1208): exact per-page kmin/kmax over groups of G keys, skip a page whose upper bound cannot beat the running max. Kill gate set at 40 pct of pages skipped at 100K before any kernel work.

Measured on OUR live KV (scratch probe over the stored fp8 rows, 32 decode tokens an arm, the 4 full-attention layers, nk >= 4096):

- G=16: 40k 1,018/542,822 = 0.2 pct; 100K 503/1,352,148 = 0.04 pct
- G=32: 40k 10/310,248 = 0.003 pct; **100K 7/772,720 = 0.0009 pct**
- G=64: 40k 9/155,248 = 0.006 pct; 100K 0/386,384 = 0 pct

Why: q.k on this model is flat per dimension, so a 32-key page's per-dim min/max already spans nearly the full range and the bound lands **10-20x above the real page max** (smax medians 23.15 at 40k, 18.21 at 100K). Metadata would have cost 51 MB at G=32 (100 MB at G=16) of resident VRAM on a card with 0 free at 131K - which would have had to be justified even if the fraction had cleared.

Verdict: STOP. No IK2_QUEST, no kernel, no config change, no quality price paid (nothing fires, so nothing was traded). Upstream's 128K 4.5 -> 34.67 tok/s describes a KV whose scores are far more concentrated than this model's.

Consequence for the campaign: the 4 full-attention layers genuinely must scan ~100K keys each token, and A2S+AT4 already run them at a per-key serial chain that four attempts failed to beat. Deep decode attention is closed by measurement from both directions.

Probe deviations (fixer, verbatim): the first two probe builds were wrong (a shared scalar qd every thread overwrote; a reduction summing 128 different keys) and are not used; one kv/query head per layer visit was sampled rather than all 16; 32 tokens an arm, single run.

### CORRECTION: the unpack is NOT ~35 ms at 100K, and the audit table is not 400x wrong

The re-attribution round reported the unpack as `215.0 GB/s`, "~35 ms at 100K", and the audit's 13.86 s as "~400x too high". The rate is right; the extrapolation is wrong.

- The call count was taken on a 5,000-token prompt (480 calls = 48 visits x 10 blocks). At 5k, `kRelbRows` pins `Tq = 512`, so a visit unpacks its prefix in ~10 blocks over 2 passes. At 99,674 tokens `Tq = 112`, so a pass needs ~890 blocks and there are 25 passes. The unpack cost per visit is O(nk^2/Tq) - the block multiplier alone is three orders of magnitude larger at depth. A 5k prompt is structurally blind to it, which is why the earlier A2 probe measured at depth instead.
- The depth number already exists: the A2 probe (2026-11-26) forced the unpack to once-per-pass at 99,674 tokens and saved **27.9 s of 710.10 s = 3.9 pct** (710.10 -> 682.20 s). That is the unpack's real cost at depth.
- Consistency check: 5.5 pct (the measured vec16 gain in isolation, 1.424 -> 1.346 ms a pass) of ~25-28 s = **1.4-1.5 s**, against the **1.25 s** observed in-engine. The null and the microbench agree; nothing is hidden and nothing is 400x off.
- Correct reading of UNPKV: the geometry rewrite worked as predicted and simply had ~1.5 s to win. Geometry is exhausted (215 -> 227 GB/s is 84 pct of the 256 GB/s floor); the only remaining play is not unpacking the prefix per block at all, which is the A2 project already closed at a 1.039x ceiling.

What DOES stand from the round, measured on shape:
- The softmax runs at **126.4 GB/s**, not 164, and the prescribed widening (`uint4`, 8 values a thread) is **106.4 GB/s = 16 pct SLOWER** - the kernel is dependency-bound (one `expf` per value in a serial online max/sum), not load-width bound. The audit's (a') prescription is refuted. If that kernel is worth anything it is by cutting WORK (join the two passes, `exp2`, keep a row's probabilities in registers), which remains unattributed.
- `KD = 1024` (`Hkv*128`, Hkv=8) confirmed from the engine's own printf.

Consequence: prefill micro-optimisation still closes, but for the correct reason (geometry exhausted at 84 pct of the floor; the softmax's cheap fix is backwards), NOT because the audit's per-kernel seconds were fiction. The one open number is the softmax's real cost at depth, which needs the `IK2_ATTPROF` event instrument run at 99,674 tokens.

### FINAL prefill micro attribution (in-engine, supersedes both earlier estimates)

`IK2_ATTPROF` (cudaEvent ring, no in-loop syncs, 0/9,280 untimed calls of 26,312), live prefill knobs, `--gen 1`:
| prompt | unpack | probs |
|---|---|---|
| 20,607 tok (wall 61.86 s) | 0.178 s, 1,968 launches | 2.731 s, 1,968 launches |
| 99,674 tok (wall 415.73 s) | **6.826 s**, 26,312 launches, 1.553 TB -> **227.5 GB/s** | **38.394 s**, 11,760 launches, 6.615 TB -> **172.3 GB/s** |
Blocks a visit: 548 at 99.7k vs 41 at 20.6k (13.4x for 4.8x the tokens) - the O(nk^2/Tq) reading confirmed.

Reading, with the two corrections owned:
- The audit's softmax **38.36 s is right** (measured 38.394). Its **13.86 s unpack is ~2x high**, not 400x - my "blocks multiply" objection was directionally right and my "27.9 s at depth" figure was wrong in the other direction; the instrument supersedes both.
- The A2 probe's 27.9 s differential (unpack once per pass) exceeds this kernel's entire 6.83 s. That cannot be pure unpack saving: the probe also stopped re-materialising the f16 prefix buffer per block, so the differential includes downstream read savings and/or run-to-run noise on a 710 s arm. Unresolved, and it does not change the verdict, but the 27.9 s number must not be quoted as "the unpack costs 28 s" again.
- UNPKV's 5.5 pct of 6.83 s = **0.37 s**, so the observed -1.25 s was noise. Geometry is at 89 pct of the floor; ~0.4 s remains.

Work-reduction routes at depth, priced and all closed: joining the two softmax passes needs a 199 KB score row (nk*2 B) resident, 4x the 48 KB shared cap and 1 GiB against a 512 MiB buffer; `expf`->`exp2` is already emitted (MUFU.EX2, qk scale pre-folded at main.cu:2664-2666); probabilities in registers only fit nk <~ 16K, and cross-slice normalisation forces the second pass back.
**PRE-FILL MICRO-OPTIMISATION CLOSED at ~416 s / 100K, 47 pct of the FFMA peak.** The only structural route left is extending `attn_flash_f16_kernel` coverage to the layers the chunked path still owns - a redesign (the kernel itself needs 88,064 B of shared, 1.83x the sm_61 per-block cap), not a tuning pass.

## CAMPAIGN CLOSE (2026-11-30) - final state, both boxes

### Numbers
| metric | campaign start | now | ratio |
|---|---|---|---|
| shallow decode (CLI, 71-token prompt) | 18.0 tok/s (55.6 ms) | **23.3 tok/s (43.5 ms)** | 1.29x |
| 40k decode | 107.0 ms/token | **54.4 ms/token** | 1.97x |
| 100K decode | 170.5 ms/token | **~68 ms/token** | 2.51x |
| 100K prefill | 1,065 s (93.6 tok/s) | **~416 s (240 tok/s)** | 2.56x |
| 100K request (128-token answer) | ~1,087 s | **~425 s** | 2.56x |

### Shipped and live on the lab (config md5 0adbd0f6408838be50244522ea6c822d, 21 env keys)
Decode: A2S split attention (3.26x kernel), AT4 full-layer tiled attention (-2.2 pct at 40k), EXPA NVFP4 expert kernels (+12 pct at 40k), EXPB row-inversion (-2.6 pct), HEADQ Q5_K head rows-in-flight (-35 pct on the head), DOWNREG 4-blocks/SM (-1.34 pct), PROMOTE tier-slot promotion (+7.5 pct shallow), (c) token path keeps its CPU lane, #1262 offload guard.
Prefill: A0 fp16 score buffer (+50 pct at 100K), SC_MB 512 (score budget, -22.8 pct wall), PV split-K (-112 s per 100K), chunk 4096 (-3.7 pct).
Correctness: tail-skip fill-slot OOB fix, wrong-conversation prefix-cache restore fix, fatal-exit deadlock fix.
Defaults/policy: thinking level low, cache bias 0.15, tail skip 4, KV fp8/CCACHE/E4LUT/XGLOBAL/CPU_FRAC 0.5 as code defaults, CPU vision on CPU.

### Closed by measurement (do not reopen without new evidence)
- Prefill micro-optimisation: unpack 6.83 s at 227.5 GB/s (89 pct of floor, ~0.4 s left); softmax 38.39 s at 172.3 GB/s and structurally stuck (199 KB row vs 48 KB shared); join-passes / exp2 / register-resident all unreachable. Only route = flash-kernel coverage, a redesign.
- dp4a int8 prefill: gate failed at 0.87x (bar 1.4x); the prefill expert product is dequant-to-fp16 + cuBLAS, and cuBLAS already runs at 69 pct of the FFMA peak. dp4a peak is 4x FFMA but a first-cut kernel reached 15 pct of it.
- Quest page-bounds: 0.0009 pct of pages skippable at 100K (bound 10-20x above the real page max). Deep attention is skippable from neither side.
- Fused sm_61 prefill attention: forbidden arithmetically (needs 51.3 pct of FFMA peak for a 10 pct win; the m16n8k16 shim caps issue at 50.0 pct before a load).
- Routing-D2H overlap: D2H wait 0.05 us/visit; the 3.65 ms of gaps is 45 us/visit of host enqueue, unreachable without breaking the CPU-lane contract.
- Hit/miss launch fusion: ceiling 0.24 ms/token. Tier-order `layers`: -27 pct here (tier is 10 pct of experts). SC_MB 768: -16.4 s prefill for +1.6-1.9 pct decode, declined by the owner. CPU_FRAC 1.0: inside noise of 0.5 and saturates the lane.
- Also closed earlier: KV 4-bit V, smem staging (+9.7 pct worse), P-split increase, fp16 packed math (1/64 rate), 2-warp GEMV (noise), fp32 SGEMM blanket (1.42x), K-quant format specialisation (0.5 pct ceiling), PolyStrata on this box (decode much slower than Maya).

### State at close
- Lab `/home/lab/maya`: `lab-a2` @ `9cf9c3cc` = `origin/ik2-tuned` = fork; src tree clean; 34 untracked bench files archived to `~/bench-archive/2026-11-30` (repo untracked count now 0); server UP 8095 `/v1/models` 200, engine `--chunk 4096`, GPU 7,897/208 MiB.
- Windows `C:\LLM models\project-maya`: `ik2-tuned` @ `9cf9c3cc` = `fork/ik2-tuned`; no server, no engine, nothing on 8095-8105, GPU 6,585 MiB free. Untracked: `labport/` (gate harness, kept) and `stall-watch.ps1` (kept). Live config md5 `c4a61e65c6e4170ef62ae32b5d388725` (13 keys, EXPA only) - NOT rebuilt since the fork gained the lab-only code.
- Behavioural gates (nvcc is not byte-reproducible here): canonical `IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0`, POP_OUT set, PVSK/XGLOBAL/SCFP16/SC_MB unset, `/tmp/ids-512.txt` `--chunk 1` -> payload `1c874e32e7023ab4`, NLL 2.754963, PPL 15.720465, greedy 40 @65 `de1aa7dbdeb2be5a`. 40k depth stream with the live gates `e3830cb138`.
- Known open, uncommissioned: the intermittent Windows start-of-request stall (one sighting since `stall-watch.ps1` armed; the watcher will capture GPU/RAM/disk/threads if it recurs); `save_port` silently bumping a second launch to 8096+; the Windows box has not been rebuilt against the current fork tip.

## SERVE-vs-CLI ATTRIBUTION (2026-11-30, Windows box, `ik2-tuned` @ 524d04af)

Question: served ~24-25 tok/s vs CLI 30-34 on the same box/env. Three cells, one variable at a time.
Prompt `labport/gate65.txt` (65 ids; decodes to the Inkling-2-Small spec paragraph and re-encodes to the same 65
ids), 200 new tokens, live env from `maya-inkling-2-mini.json` (13 keys, `IK2_CPU_FRAC=0.5`, `IK2_EXPA=1`).

| cell | path | tok/s (median, range) | TTFT | median / p90 gap |
|---|---|---|---|---|
| 1 CLI | `maya-ik2 --tokens @gate65 --gen 200`, 6 runs | **30.4** (29.3-32.1; one 24.04 with a 243 ms stall) | 0.64-0.72 s prefill, 90-102 tok/s | 30.4-33.3 / 33.2-46.9 ms |
| 2 raw `--serve` | one `GEN 200 <ids>`, 6 reps, no Python | **29.4** client (25.1 with a 330 ms stall); engine DONE 25.25/29.32/29.89/29.10/30.07/29.78 = median **29.55** | 0 first (state cached), 705 ms after the first rep | 32.9-33.4 / 37.1-38.7 ms |
| 2b raw `--serve` 200x `GEN 1` | one token a GEN | **22.0** | - | 45.1 / 50.4 ms |
| 3 Python server 8095 | 200 tokens, streamed, `include_usage`, guard ON | **31.0** wall (27.0/31.4/30.6/31.7); engine's own `[maya] done` 30.1/31.8/31.0/32.1 | 0.08 s cached, 0.74 s cold | 31.1 / **63.2** ms (p99 135-284) |

Same-window comparison is the honest one: CLI 31.05 / 32.05 / 32.12 and raw serve 29.6 sit inside the server's
30.6-31.7, and the engine's own DONE rate through the server (31.6-32.1) equals the CLI's `generation:` rate. A
later window (23:45, after the restore) had the *engine* at 27.3 with the server at 25.6-27.0 wall - i.e. the swing
moves with the engine, not with the front end.

### Verdict: no per-token serve-mode deficit; whole-run variance
- Cell 2 = cell 1 = cell 3 within ~1 tok/s in one window. Decision rule's first branch (cost inside engine serve-mode)
  is refuted: the raw protocol, with no Python at all, is not faster than the CLI, and the server matches it.
  The third branch (all inside noise) is the right one, with one correction: the box's engine rate itself swings
  27.3-32.1 tok/s across windows (expert tier 308-339 of 3072, the CPU lane's adaptive split 0.16-0.50 of the
  misses per start), so a served/CLI gap of 15 pct can be produced by comparing two windows, minutes apart.
- The 24-25 figure reproduces only as an **SSE-event rate on short answers**, not as a token rate:
  `gap.py` as-is now reads bare 28.75 wall / 29.98 steady, tools 27.48 / 29.37; one 200-token run that catches a
  stall reads 15.6-22.0. On a 64-token answer the client sees 59-50 events for 64 model tokens
  (the engine's `[maya] done` says 64 tokens in 1.9 s = 33.1 tok/s while the client computes 24.7-29.4 from
  `events/wall`), because the loop guard and the stop-string hold-back release more than one token per SSE event.
  Measuring "tok/s" as chunk count on a 50-64 token answer costs 8-20 pct by construction.
- Sampling path is not it either: temperature omitted (config default 1.0 -> `OutMode::kCand`, downgraded to
  `kLogits` on the CPU-lane host path at `src/ik2/ik2_main.cu:4411`) 27.8-30.0 vs greedy 28.9-31.2 - inside noise.
- `GEN 1` per token costs 45 ms, not 30: each one-token request re-enters the prompt path
  (`ik2_main.cu:7988` `forward_prefill_sup`, DONE `prompt_ms` 35-49 ms for one token). Not a serve-mode property;
  nothing in the Python server does that (it sends one `GEN 200`).

### The p90 63-92 ms gaps are the loop guard's hold-and-release, not GPU work
- Cell 1 and cell 2: **0** gaps under 3 ms and 0-1 over 60 ms in 198-199 gaps; p90 35-43 ms. The engine's pipe
  cadence is flat.
- Cell 3 (guard ON): 57-70 gaps < 3 ms **and** 33-37 gaps > 60 ms, 44-52 pct of the wall inside the >60 ms gaps,
  and 25-29 of the 35 slow gaps are immediately followed by a <5 ms gap - a withheld token released with the next.
- One variable, `MAYA_LOOP_GUARD=0` on the same server: median gap 31.2 ms, p90 **33.8**, p99 37.2, 0/198 gaps
  over 60 ms, 0/198 under 3 ms; rate unchanged (31.7 wall, 31.9 steady). Raw-socket recv: one event per segment,
  only 3 of 201 blocks under 3 ms (so it is not Nagle; no `setsockopt` anywhere in serve/server.py).
- Mechanism: `serve/loop_guard.py:148-155` sets `hold` to the longest run of a candidate period (>= 1 after the
  first repeat), and `serve/server.py:4697-4699` emits `produced[sent]` in a while loop, so when `hold` drops the
  held tail leaves in one pass - several SSE events back-to-back, then a stall of their combined GPU time.
  Throughput is unchanged; only delivery is bunched. GPU util reads 85-90 during those gaps because the engine
  keeps decoding into the pipe (cell 3's engine clock 31.6-32.1 over a 6.2-6.6 s client span).
- Expert churn does not explain them: `IK2_TRACE` on one CLI run (48 layers x K=8 = 384 picks/token, 102 distinct
  experts/token, median churn 12 new experts vs the previous token) gives corr(churn, gap) = **-0.03**; the top
  decile of gaps has churn 14 vs 12 overall. Not fetch bursts. (The engine prints hit/miss only per run, not per
  token: `generation: ... cache 68.6-69.6k hits, 6.5-7.5k misses` = 33-38 misses/token, 8.5-11 pct.)
- `IK2_DROUTE=1`: 9,600 layer-visits (48.2/token), routing D2H 0.272 ms/visit, host orchestration 0.046 ms,
  lane wait 0.076 ms - but those sum to 3.79 s of a 6.48 s run and the run still made 30.7 tok/s, so the probe's
  per-visit waits overlap across pipelined layers and must not be read as serialised cost. Closed already as
  "D2H wait 0.05 us/visit" in the campaign close; nothing new.

### Fix proposal (not applied, not enabled)
1. Streaming smoothness (cosmetic, throughput-neutral): cap the release at one token per engine token when the
   held tail is not a detected loop (`server.py:4697`, `min(hold,1)` when `guard.hold` came from `runs[p]==1`), or
   flush the held tail on a 10 ms timer. 0.5-1 h, plus `serve/test_loop_guard.py` and `serve/test_stop.py`.
   No engine change, no rebuild, no quality effect.
2. If a number must be honest at short answers: report `usage.completion_tokens / wall` in `gap.py`/`stall.py`
   rather than `events/wall`. 10 min, harness only.
3. Nothing to fix in the engine's serve path: cell 2 with no Python equals cell 1.

### Deviations / environment notes
- The live server had to be stopped for cells 1 and 2: the 3060 Ti had 305 MiB free with it up (7,720/8,192 MiB),
  a second engine cannot load. Stopped cleanly (server process, engine exits on stdin EOF), restarted with the
  original command line afterwards.
- The first server instance (owner's, started 23:22) ran cell 3 at 23.7/27.1/28.2/15.6; its stdout was not
  captured, so its engine-side rate is unknown. The restarted instances (23:32, 23:45) report their own DONE rate
  and read 30.1-32.1 and 27.3 respectively. Same config md5 `c4a61e65c6e4170ef62ae32b5d388725` throughout.
- Token streams are not reproducible run to run (different token-id hashes each start): the CPU lane's adaptive
  split (0.16-0.50 of the misses) changes which experts run on the CPU, and CPU vs GPU dots agree on argmax only
  up to rounding. Rate comparisons are per-run, not token-aligned.
- `IK2_TRACE` and `IK2_DROUTE` runs are separate arms (trace disables the graph path at `ik2_main.cu:4406`).
- No source edits, no config edits, no rebuild. `cfg md5` and `git status` unchanged except the new
  `hill-climb/c*` records.

## LOOP-GUARD RELEASE PACING - shipped (2026-12-01, `ik2-tuned`, commit `c0f554e8`)

`serve/server.py:4701-4712` (the guard branch of `Service._sliced`): the release loop `while sent < len(produced) -
guard.hold` became `if`, so a withheld run leaves **one token an engine token** and the rest at the answer's end
(`server.py:4806-4809`, unchanged). The invariant is the same and stronger: it never sends a token the current
`hold` would not allow, it just stops catching up in a burst when the tail shortens. Detection is untouched -
`serve/loop_guard.py` was not edited; the same `push()`, thresholds, `Action`s and `drop` all run, and with more of
the repeat still unsent the truncation (`produced[max(sent, len - act.drop):]`) drops strictly more, never less.
Escape hatch: `MAYA_LOOP_GUARD_PACE=0` restores the old bursty release exactly (`LOOP_PACE`, `server.py:2577`).
Backup: `serve/server.py.bak-pre-pace` (md5 `bff045b0472159076f9a7c2586d96a5d`).

### Gates
`serve/test_loop_guard.py`: **66 tests OK before, 68 OK after** (2 added: `Pace.test_a_loop_is_cut_at_the_same_token_
either_way` - same text, same finish, same continuation prompt under both pacings - and `Pace.test_the_paced_release
_holds_at_most_one_token_an_engine_token` - counts streamed ids per engine token: max 1 paced, up to 38 bursty, same
total). `serve/test_stop.py`: 16 OK (6 skipped), before and after.

### Distribution, 200 tokens on `gate65`, guard ON, 4 reps, port-8097 copy, same window (23:49 vs 23:51)
| | med | p90 | p99 | gaps>60ms | gaps<3ms | wall tok/s | steady | engine DONE |
|---|---|---|---|---|---|---|---|---|
| before (bursty) | 30.7 | **63.7** | 164.8 | 40/34/37/34 | 56/62/60/63 | 28.7/31.6/31.7/31.8 | 31.3-32.0 | 31.4-32.1 |
| after (paced) | 31.3 | **33.9** | 95.3 | 3/4/4/3 | 6/8/21/6 | 28.7/31.5/31.6/31.6 | 31.3-31.8 | 31.5-32.0 |
| after, `MAYA_LOOP_GUARD_PACE=0` | 30.4 | 64.5 | 177.5 | 31/34/34 | 79/60/73 | 28.8/31.6/31.6 | 31.5-31.8 | 31.6-32.0 |

Target was p90 <= 40 with the guard ON: met (33.9). "No gaps > 60 ms on a non-looping answer": **not literally met** -
3-4 per 200 tokens remain, and they are not release bursts. They sit at the same token indices in the before arm
(index 20 and 84-85 of this answer, 63-128 ms): the point where `hold` *grows* (a 6-token stretch repeats an earlier
6-token stretch - "What an Inkling 2 engine" said twice), and while a hold is growing nothing may be released. Killing
those too means weakening the hold itself, i.e. changing detection - out of scope. `under3` 56-63 -> 6-21 is the
other half of the same story: the remaining sub-3ms gaps are the end-of-answer drain.

### Cost of the pacing (stated plainly)
The lag no longer returns to `hold` after a spike: it is the largest `hold` the answer ever produced, bounded by
`HOLD_MAX` (64), drained at the answer's end. Measured on the live 200-token answer: 6-21 tokens arrive in the final
burst (0.2-0.65 s of text at once). Wall time and the engine's clock are unchanged; what moves is *when* the tail
appears. That is the trade the brief asked for ("at most one token per engine token"); a 10 ms timer would bound the
lag instead but would weaken truncation by exactly the tokens released inside the window, so it was not taken.

## THE SMALL-PROMPT FIRST-TOKEN FLOOR - measured, no fix (2026-12-01)

Port-8097 copy of the live config (13 keys), temp 0, `max_tokens` 8, streamed, fresh prompt per size (salts differ
so the prefix cache cannot help), server's own `first token` line beside the client's TTFT.

| prompt tokens | cold TTFT (client) | engine first token | warm (cached) |
|---|---|---|---|
| 17 | 0.359 | 0.294 | 0.062 |
| 25 | 0.467 | 0.412 | 0.062 |
| 32 | 0.369 | 0.314 | - |
| 50 | 0.413 | 0.351 | - |
| 66 | 0.432 | 0.372 | 0.063 |
| 82 | 0.455 | 0.394 | - |
| 97 | 0.467 | 0.406 | - |
| 128 | 0.491 | 0.431 | - |
| 258 | 0.611 | 0.550 | - |
| 513 | 0.799 | 0.739 | 0.068 |
| 1024 | 1.104 | 1.045 | - |
| 3143 | 2.816 | 2.753 | 0.075 |

Fit from 128 up: **0.33 s + 0.77 ms/token** (~1,300 tok/s marginal, 3.4 ms/token at 128 falling to 0.78 at 3.1k).
From 17 to 40 tokens the floor is **flat: 0.29-0.33 s** (24/28/30/31/32/33/34/40 tokens measured across three salts:
0.288-0.341), so it is a per-request constant, not a per-token cost. Client minus engine = 0.055-0.065 s, the same as
the warm-cache TTFT: that is HTTP + first event.

### Where the constant goes (engine's own split, CLI on the same ids)
| prompt | total | `experts` | uploads | misses | copied |
|---|---|---|---|---|---|
| 17 | 0.39 s | 0.14 s | 0.01 s | 747 | 2.8 GiB |
| 178 | 0.63 s | 0.17 s | 0.01 s | 1,557 | 5.9 GiB |
| 178 + tool schema | 0.84 s | 0.25 s | 0.01 s | 2,771 | 10.7 GiB |
| 513 | 0.95 s | 0.27 s | 0.01 s | 1,794 | 6.9 GiB |

- **Expert link traffic: ~0.14 s of the 0.39 s at 17 tokens (36 pct).** 48 visits a token x K=8 = 384 picks, deduped
  to 747 distinct (layer, expert) misses at this size; 747 x ~3.8 MiB = 2.8 GiB read by the GPU out of pinned host
  memory over PCIe at ~20 GB/s. It does not amortise because at 17 tokens the picks are spread thin: 513 tokens touch
  only 2.4x the experts for 30x the tokens. `src/ik2/ik2_main.cu:5002-5099` (the visit's miss: CPU lane or link,
  `late[i]`/`g_offs`), tier decision at `4880-4885`.
- **The rest of the constant: ~0.25 s = 48 layer-visits x ~5 ms of per-visit latency.** The same 48 visits cost
  19.8 ms each at T=513 (they carry 30x the work), so per visit ~8 ms is fixed and ~0.023 ms/token is real work.
  That is enqueue/latency, not arithmetic: at T=17 the GPU work per kernel (~10 us) is smaller than the launch that
  feeds it. Not the loop-gate threshold: `kLoopGemmMin = 32` (`ik2_main.cu:1754-1759`, `k::loop_gates` token-at-a-time
  below it) shows no step at 31/32/33/34 tokens (0.381/0.373/0.380/0.374 at one salt, flat across three).
- **Per start, not per request:** the CUDA graph capture (`ik2_main.cu:3702-3706`, first token of each `OutMode`)
  costs +0.19 s - raw `--serve`'s first request 0.282 s vs 0.063 s for the next one at the same size. The server
  already pays it in its start-up warm-up (`warm-up: 0.6-0.7 s (cold kernels captured), 8 tokens`), so the first
  served request does not: 0.294 s at 17 tokens is the floor, not 0.48 s.
- **Tools:** the template is the price of its tokens plus routing, not a separate floor: at an equal 178 tokens a tool
  schema request is 0.84 s against 0.63 s plain, because it touches 2,771 experts instead of 1,557 (+4.8 GiB of link).
- **Warmth:** the same prompt again is 0.003-0.011 s engine-side (no prefill at all: the conversation state matches),
  0.061-0.077 s client-side - i.e. the whole floor disappears when the prefix cache hits.

### Variants that do NOT move it (port-8097 copies, engine first token, 17 / 513 tokens)
`IK2_CPU_FRAC=0`: 0.272 / 0.780. `IK2_POP_OUT` removed: 0.268 / 0.767. `IK2_AT2S=0`: 0.276 / 0.782.
`IK2_CCACHE=0`: 0.246-0.268 / 0.733-0.770 (-8 pct, and it removes the warm hit entirely). Base: 0.294 / 0.739.
So none of the three named suspects owns the floor; the snapshot machinery is worth ~20-30 ms at most.

### Fix proposal (not implemented, and not recommended as a small change)
1. The 64 pct latency term would want the small-chunk prefill to replay a captured CUDA graph instead of ~1,500
   launches. Not capturable as-is: the expert launches depend on the routing, which is a D2H read mid-layer, so a
   graph would have to be the routing-free part only (dense/attention/gates) - 1-3 days, unproven, and it touches the
   decode graphs' shared code. Not "small and proven".
2. The 36 pct expert term is the 3060 Ti's 330-slot tier (330 of 3,072 experts, 1.3 GiB of 8 GiB): structural on this
   box. A larger tier is the only lever and VRAM is taken.
3. The cheapest real win is the one already there: a warm prefix cache costs 0.06 s instead of 0.29-0.43 s, so short
   turns in one conversation are already off the floor; the floor is the *first* turn of a conversation.

### Honest deviations for this round
- 8095 was down for the whole session (cells could not run beside it: 305 MiB free of 8,192 with it up). It is back
  up now on the live config, one engine, nothing on 8096-8105. Restored with stdout captured to
  `hill-climb/live-server-out-3.log` (the original had no capture; same command line).
- The engine **dies** on a 1-3 token GEN: `maya-ik2: expert cache: no slot free (slots 8, active 8, prob 8, main 0,
  pinned at t 8, ...)` then stdin closes (reproduced twice, raw `--serve`, 3-token prompts; 16 tokens is fine). Not
  part of this task, not touched, but a 1-2 word prompt through a raw protocol would kill the engine - worth a ticket.
- The UI's "~0.7 s front cost" is not reproducible server-side: engine 0.29 s + HTTP 0.06 s = 0.35 s for a 16-token
  prompt. The remaining ~0.35 s is client-side (browser/markdown) or a stall; not measured here.
- Throughput of the shipped change, live 8095 after the restore: engine 30.9 tok/s, wall 28.1-30.6; the same box read
  31.4-32.1 an hour earlier. Within the whole-run swing measured last round (27.3-32.1), not a regression from pacing.
- No source edit for Task B, no rebuild: `build/Release/maya-ik2.exe` is the same 11/28 17:24 binary (10,313,728 B),
  so the canonical identity and `ik2_kernels_test` are untouched.

## THE POOL-FLOOR DEATH ON A SHORT PROMPT - mechanism pinned, rollout BLOCKED (2026-12-01)

A 1-3 token `GEN` killed the engine with `expert cache: no slot free (slots 8, active 8, prob 8, main 0, pinned at
t 8, lazy 0, freq 2, tick 5)`. Reproduced, attributed, and the fix found - but the shipped binary cannot be replaced
under the gates (one kernel check is red in the tree), so **nothing was rolled out**; 8095 is back on the 11/28
binary and the live config is unchanged (md5 `c4a61e65c6e4170ef62ae32b5d388725`).

### STEP 1 - reproduction (the shipped binary, `build\Release\maya-ik2.pre-shortpf.exe`, 11/28 17:24)
Raw `--serve`, one request in a fresh process, live 13-key env, `GEN 1 <ids>`:
| ids | result |
|---|---|
| 1,2,3 | **DEAD** `no slot free (slots 8, active 8, prob 8, main 0, pinned at t 8, lazy 0, freq 2, tick 5)` |
| 7,8,9 | **DEAD** (freq 2, tick 5) |
| 1000,2000,3000 | **DEAD** (freq 3, tick 5) |
| 50000,60000,70000 | **DEAD** (freq 0, tick 46) |
| 4,5,6 / 100,200,300 / 123456,7,89012 / 5 / 3,3,3 | DONE (tokens returned) |

CLI, same box: `maya-ik2 --tokens 1,2,3 --gen 4` -> rc 1 with the same line; `--tokens 4,5,6 --gen 4` -> rc 0. So it
is not a serve-mode artefact and not size alone - it is which experts the three tokens route to.

### STEP 1 - the mechanism, with the deciding lines
- `src/ik2/ik2_main.cu:1032` - the `die()` in `ExpertCache::alloc_slot` (987-1035): no free slot, and every slot is
  `P.used[s] >= t`, so neither the probation/main eviction nor `evict_scan` may take one ("pinned at t 8").
- The pool is at its floor: `const int kPoolFloor = std::max(8, floor_slots);` (1090), i.e. 8 slots for the pools whose
  slot size has few layers. This is a small pool, not the 330-slot total.
- A *visit* needs up to `S = T * K` slots **at one tick**, and a slot taken at tick t cannot be given to another
  expert in that tick (1026). With T=3 and K=8 that is 24 > 8.
- The allocations come from the **token path**, `if (g_mv && S <= 64)` (the shipped build's line 4808; the tree's
  4891), which in the 11/28 build calls `EC.get(...)` for every miss. Proof: `IK2_MV=0` on the shipped binary - which
  skips that path entirely - returns tokens for [1,2,3].
- Not specific to the newer gates: it reproduces with `IK2_CPU_FRAC=0` and with the live env; the pool is 8 slots in
  both. POP_OUT/PROMOTE/DOWNREG are not involved (POP_OUT's absence changes nothing; PROMOTE does not exist in the
  11/28 build).

### STEP 2 - the fix is already in the tree (`75d22725`, with `893219d4`)
`75d22725` ("the token path keeps its CPU lane beside the offload tier", #1262/#1263) rewrote the token path so it
takes **no ExpertCache slot**: a tier slot is read where it stands, a link miss is staged in the offload ring, and the
CPU lane takes any overflow (`n_cpu = n_miss - off_ring`). `alloc_slot` is then never in the token path, so the death
cannot happen. Verified on a rebuild of the current tree (`build\Release\maya-ik2.tree.exe`, commit 93c85199):
- 9/9 id sets above return tokens through `--serve`; both CLI cases rc 0.
- Control: the tree with only the guard reverted (`if (g_mv && S <= 64)`, the pre-#1262 condition) *still* survives -
  it is the staging internals that fix it, not the condition.

So a 1-3 token prompt already streams through the ring/lane in the tree; no new env gate was written (there is nothing
to gate - the old behaviour is what dies).

### The price, and why it still cannot ship
| arm (live env, CLI) | 65 tok `--gen 200`, 3 reps | 20.6k tok `--gen 128` | misses in 200 tok |
|---|---|---|---|
| shipped 11/28 | 31.58 / 31.94 / 31.58 (med **31.58**) | 4.59 s = **36.2 ms/tok** | 6.9-7.6k |
| tree | 26.14 / 25.92 / 26.71 (med **26.14**) | 5.22 s = **41.1 ms/tok** | 17.6-19.5k |
| tree + `IK2_PROMOTE=1` | 31.57 / 30.92 / 31.20 (med **31.20**) | 4.61 s = **36.3 ms/tok** | 7.4-8.3k |

The safe path may not promote a fetched expert into the tier, so decode misses ~2.5x and shallow decode loses 17 pct;
`IK2_PROMOTE=1` (already in the tree) puts the promotion back and lands on the shipped binary's numbers. Identity with
PROMOTE is **byte-identical** (below).

**Blocker (gate failed, so NOT enabled):** `ik2_kernels_test` built from the tree fails one check:
`FAIL attn_decode_fp8 P=128 raw (nk=16640) 1 of 6144 off (first at 303: got 0.0004839 want 0.000489314)` - |d| 5.4e-6
against the 5e-6 absolute tolerance at `tests/ik2_kernels_test.cu:2809-2810`, deterministic in 3/3 runs, same with
`IK2_PROMOTE=1`. It comes from the AT4 decode attention (`c4c2fa19`, 11/29); the 11/28 test binary passes ("all
passed"). The same case at unit scale passes at 0.23 of its tolerance. Unrelated to this crash, but it is one of the
required gates, so the binary stays.

Serve gates with the tree + PROMOTE (measured, all green): 1-, 2- and 3-token GENs return tokens, 3 reps each -
`[151191]` = " head", `[35253, 220]` = "jury ", `[68014, 40, 23064]` = "\n\nI<bytes>"; 200-token gate65 stream
p90 **35.5 ms**, gaps > 60 ms 3 (the loop guard's hold growth, as before), engine 30.7 tok/s (the 65-token and 40k
rates are in the table above). The 54.4 ms/token 40k reference did not reproduce on either binary at the 20.6k prompt
this box has (36.2 shipped / 36.3 tree) - a 40k prompt is not on the box; the pair is what shows no regression.

### Identity (canonical env, both binaries, tree twice)
`IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0`, POP_OUT set, PVSK/XGLOBAL/SCFP16/SC_MB unset:
- greedy 40 @ `labport\gate65.txt`: ids sha256(space) `7c90ec2168efe339cd79fde6bb012cf5602f91a6b667098d0af4bacad5c121f8`,
  (comma) `b81b586f6920a58991a7db31171c92f765e5af56b7f4f7e4934af77738eece03`, (comma+nl)
  `bba34d8b13d385adaa4181d73b06859ee95d1aee8cf103caadeaba4129983b20` - identical on shipped, tree, tree+PROMOTE,
  and on the tree twice.
- `--score` gate65[:32] `--chunk 1`: **NLL 4.761659**, PPL 116.9398, payload sha256
  `c5451eb300eeb33ea729d6758c7058b451a2085f150d1315fb9cef1f12656ecf` - identical everywhere. (The brief's
  `b128a66c...` / `29a6608e...` did not reproduce under any string or raw-int serialisation I tried; the NLL matches
  exactly, so the ids and the payload are the canonical ones - my artifacts are above for the next round.)

### What to do next (sized)
1. **~1 h**: make that one AT4 check green (it is a 0.016 pct relative miss at a cancellation point of a 16,640-key
   fp32 sum; either the tolerance is one fp32 ulp too tight for the raw case or the kernel's last warp needs the
   reference's compensation - decide with the AT4 owner). Rebuild, rerun `ik2_kernels_test`.
2. Then the rollout is mechanical: `build\Release\maya-ik2.exe` <- the tree build (kept at
   `build\Release\maya-ik2.tree.exe`), and `"IK2_PROMOTE": "1"` added to the live config's env (backup
   `.bak-pre-shortpf`). Identity and rate are proven equal above; that is a one-key config diff.
3. If the tree must stay unshipped, the alternative is backporting the `off_tok` staging into the 11/28 token path
   (the 75d22725 diff, ~1-2 days) - more work than fixing the AT4 check.

### Reachability note
The live HTTP path is not exposed to this: the chat template makes a `"hi"` message a 16-token prompt (measured, 6
events, 0.47 s). The death needs a raw `GEN 1..3` client (a health check that sends ids, or the CLI) - the CLI does
reproduce it.

## THE AT4 KERNEL CHECK - verdict: the test is too strict for the raw long-nk case (2026-12-01)

The red check is `attn_decode_fp8 P=128 raw (nk=16640)`, 1 of 6144 values. **Verdict (ii): no defect - the
arithmetic is right and the absolute bound does not belong to this case.** The case never touched AT4 in the first
place (see below), so last round's "attributed to c4c2fa19 (AT4)" was wrong and is retracted here.

### The failing value, all four numbers
`i = 303` -> **head 2, dim 47** (D = 128), H = 48, KV = 8, nk = 16640, kv_cap = 0 (full), qpos = nk-1:
| | value |
|---|---|
| pre-AT4 kernel (`attn_split_kernel`, the only one that can run this shape) | **0.000483899901** |
| AT2S / AT4 result | **identical, 0.000483899901** - not dispatched: R = H/Hkv = **6** > `kSpHeadMax = 4` (ik2_kernels.cu:5139, guard at 8483/8505), so `IK2_AT2S=1` and `IK2_AT4=1` change nothing (verified: the three arms print the same digits) |
| double-precision reference | **0.000489313929** |
| absolute error | **5.41e-06** (tolerance 5e-6 + 2e-4|want| = 5.1e-06) |

The same head's other dims: d=44 4.6268568 / 4.62686831 (err 1.2e-5), d=45 0.466264665 / 0.466262626 (2.0e-6),
d=46 0.0198154077 / 0.0198153788 (2.9e-8), d=48 0.706691742 / 0.706690393 (1.3e-6), d=50 -4.53961515 / -4.53962823
(1.3e-5). So the error is **1e-6..1.3e-5 absolute across the head while the values span 0.02..4.6** - uniform in
absolute terms, which is what an fp32 accumulation floor looks like. Dim 47 is a *cancelled* result: its 4.9e-4 is
four orders below the head's |o|max 4.63 (the weighted sum of ~1,300 non-negligible keys, top three weights
0.635 / 0.288 / 0.064, of terms up to ~14 after v_inv).

### Why it is noise, in arithmetic
- A plausible all-fp32 evaluation of the same head (float score dot, float exps, float PV in key order) gives
  **4.27186e-04** at dim 47 - 1.2e-5 from the reference, and up to **4.8e-3** over the head. A different fp32 order
  (32-key blocks) gives 4.27214e-04. So *float ordering alone* moves this head by 1e-5..5e-3, i.e. 2-900x the 5.4e-6
  the test flags; the kernel is inside that envelope with room (it is in fact closer to the double reference than a
  naive float ordering is).
- Draw dependence: reseeding the case (the test's RNG is one global stream, so any test added before it changes the
  draw) gives, over 10 seeds: 9 pass at 0.24-0.69 of the 5e-6 bound, 1 fails at 1.06. The failing index moves
  (303, then 4093 on another draw - also a cancelled dim, 9.1e-5). No fixed index, no warp/block-boundary/dim
  pattern, no sign bias: not a defect signature.
- The shipped 11/28 test binary "all passed" this same case **because its draw differed**, not because the kernel
  changed - the case sits downstream of other tests' RNG consumption.

### What the siblings assert (tests/ik2_kernels_test.cu)
| case | R | nk | rtol / atol | result |
|---|---|---|---|---|
| attn_decode_fp8 linear 2500 / ring 1056 | 3 | 2500 / 1056 | 2e-4 / **max(1e-6, 3e-6 * mag)** | passes |
| attn_multi_fp8 ring 1056 | 3 | 1056 | 1e-4 / 1e-6 | passes |
| AT4 cases (f16 and fp8, 2500/5000/ring) | 1..4 | 2500/5000 | 2e-4 / 1e-6 | worst 0.01 |
| **P=128 raw, nk=16640** | 6 | 16640 | 2e-4 / **5e-6 flat** | **1.06** |
| P=128 unit, nk=16640 | 6 | 16640 | 2e-4 / 1e-6 | 0.12 |

The tolerance is `|got - want| <= atol + rtol*|want|` (test line 85), so 5e-6 is a flat **absolute** bound (at
|want| = 4.9e-4 the rtol term adds 1e-7, nothing). The sibling at line 2689 is the documented precedent for exactly
this hazard: it computes `mag`, "the largest sum of |terms| of an output", and its comment states the reason -
"V spans E4M3's whole range, so an output is terms up to ~448 that cancel - F32 rounds each at ~6e-8, over up to
2500 of them ~sqrt(2500) x 6e-8: the absolute part follows the terms' size, 3e-6 of it" - then asserts
`max(1e-6, 3e-6 * mag)`. The 16640 case was added later with a flat 5e-6 and no such rationale (the only comment
there explains the unit-scaled *inputs*, not the bound). So it is the one case that is stricter than its sibling
and it is stricter without a documented reason.

### The justified value
For this case `mag` = **13** (largest sum of |terms| over its 6144 outputs), so the sibling's own rule gives
`3e-6 * mag = 3.9e-5`; with the sqrt(nk) factor the comment describes for a longer nk, `3e-6 * mag *
sqrt(16640/2500) = 1.0e-4`. With the sqrt-scaled value applied (magnitude computed, not guessed) the case passes at
**0.04-0.11 of the tolerance on 10 of 10 draws** and at 0.11 on the default draw (`all passed` for the whole
suite). A real defect still fails by 4-5 orders: a wrong key/index moves an output by O(|o|) = 0.1..4.6, i.e.
~1,000-45,000x the 1e-4 bound.

### Recommended next action (not applied - this round's deliverable is the verdict)
1. ~30 min, test-only: in the nk=16640 case, add the sibling's `mag` accumulation (the two lines `oa += |t|` /
   `mag = max(mag, oa*v_inv)`) and pass
   `unit_kv ? 1e-6 : std::max(1e-6, 3e-6 * mag * std::sqrt(nk / 2500.0))`.
   Rebuild, `ik2_kernels_test` -> all passed (measured above).
2. Then the rollout that was blocked: `build\Release\maya-ik2.exe` <- `maya-ik2.tree.exe`, and
   `"IK2_PROMOTE": "1"` in the live config (backup `.bak-pre-shortpf`). Identity and rate were proven equal last
   round (ids sha `7c90ec21…`, NLL 4.761659, payload `c5451eb3…`; 31.2 vs 31.6 tok/s, 36.3 vs 36.2 ms at 20.6k).
3. Do not "fix" the kernel for this: there is nothing to fix. If someone insists on keeping 5e-6, the only honest
   alternative is to make the case's V values unit-scaled (as its `unit_kv` twin does) instead of raw fp8's full
   range - which would delete the case's purpose (it exists to exercise the raw path).

### Method / cleanup
Instrumentation (an env-gated reseed `IK2_DBG_SEED`, an `IK2_DBG_IDX` dump, and the `mag` experiment) was added to
`tests/ik2_kernels_test.cu` and reverted with `git checkout`; the test binary was rebuilt from the clean tree and the
case is red again, as it should be until the tolerance change is deliberate. `build\Release\maya-ik2.tree.exe` and
the `.pre-shortpf` backups untouched; 8095 stayed up on the shipped binary throughout (`/v1/models` 200).

## THE SHORT-PROMPT FIX ROLLED OUT (2026-12-01) - and the head geometry that makes the split kernels live

The 16640-key tolerance was fixed as the verdict said, the tree's binary was swapped in, `IK2_PROMOTE=1` was added,
and the live server now returns tokens for every short prompt that used to kill the 11/28 binary.

### STEP 1 - the test (commit `75d60f0c`, test-only)
`tests/ik2_kernels_test.cu`, the P=128/raw/nk=16640 case: `mag` is now accumulated the way its 2500-key sibling
does (`oa += |t|`, `mag = max(mag, oa*v_inv)`) and the bound is
`unit_kv ? 1e-6 : max(1e-6, 3e-6 * mag * sqrt(nk / 2500))`. Measured for this case: **mag = 13**, sqrt factor 2.58,
**atol = 1.01e-4**; the case now reports **worst 0.11 of the tolerance** (it was 1.06 of a flat 5e-6) and the whole
suite prints `all passed`. No kernel, no other case, no `src/` file touched.

### STEP 2 - the rollout
- `build\Release\maya-ik2.exe` (10,313,728 B, md5 78FE1161…) verified identical to `maya-ik2.pre-shortpf.exe`
  before the swap, then replaced by `maya-ik2.tree.exe` (10,881,024 B, md5 21398A95…). Both kept.
- Live config: one key added, `"IK2_PROMOTE": "1"` (2-space indent, after `IK2_AT2S`); backup
  `maya-inkling-2-mini.json.bak-pre-promote`; 14 env keys now; md5
  `c4a61e65c6e4170ef62ae32b5d388725` -> **`fd9d809f8f66d4a820237f60a994a11f`**. Nothing else differs (checked with a
  unified diff: one added line).
- 8095 restarted detached (`Invoke-CimMethod Win32_Process Create`, `cmd.exe /c ... > live-server-out-7.log`).

### STEP 3 - verification
1. **The crash is gone.** Raw `--serve` on the swapped binary, live env (PROMOTE=1), the four id sets that killed the
   old binary each in a *fresh* engine: `[1,2,3]`, `[7,8,9]`, `[1000,2000,3000]`, `[50000,60000,70000]` all `DONE 1 3`;
   then all nine sets plus `[4,5,6]` etc. through one engine: 13/13 OK, 0 failures. (The 11/28 binary: 4 DEAD.)
   Through the live server, 6 short user turns - `hi`, `ok`, `yes`, `no`, `42`, `a` - 3 reps each: **18/18 HTTP 200**,
   16 completion tokens each, non-empty text, 0.52-0.88 s.
2. **Rate parity, measured same-window (the box is in a slow window right now):** 200-token CLI, live env -
   shipped 27.59 / 27.67 tok/s, swapped 26.56 / 27.38 / 27.04 (medians 27.63 vs 27.04, **2 pct apart**). Through the
   live server: engine's own `done:` 26.2 / 26.4 / 26.7 tok/s, streamed med 37.7 ms, **p90 40.7-42.2 ms**.
   Note on the "~30-32" target: the 11/28 binary itself reads 27.6 tok/s in this window (it read 31.6 an hour ago),
   so the absolute number is the box's swing, not the rollout; p90 is 1.1 token-times (~41 ms at 27 tok/s, i.e. the
   loop guard's hold-growth spacing) and not the old 63-100 ms.
3. **Identity exact, twice:** greedy-40 ids sha `7c90ec2168efe339cd79fde6bb012cf5602f91a6b667098d0af4bacad5c121f8`,
   `--score` NLL **4.761659** / PPL 116.9398, payload sha `c5451eb300eeb33ea729d6758c7058b451a2085f150d1315fb9cef1f12656ecf`
   (canonical env `IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0`, POP_OUT set, PVSK/XGLOBAL/SCFP16/SC_MB unset).
4. `ik2_kernels_test` (rebuilt from the fixed test): **all passed**, the case at 0.11 of its bound; `/v1/models` 200,
   exactly one engine, only 8095 listening, config md5 as above.
5. **Head geometry (the record the owner asked for): H = 24, Hkv = 8, R = H/Hkv = 3** - from the GGUF
   (`inkling2.attention.head_count = 24`, `head_count_kv = 8`, for all 48 layers; `sliding_window_pattern` is five
   sliding then one full, so 8 of the 48 layers are full). **R = 3 <= kSpHeadMax = 4, so the split kernels DO dispatch
   on this box** - the earlier "R = 6 here" was the *test's* synthetic H=48, not the model, and is corrected here.
   Proof beyond the guard: with `IK2_AT4=1` the engine prints "attention: the full layers' decode split, a lane a key
   (IK2_AT4), nk >= 1024" at load, and at nk=20,600 a `--gen 40` run differs from the `IK2_AT4=0` run (the kernels
   are not bit-exact by design) - so AT4 (and AT2S, which the config has had set all along) are live on Windows for
   the 8 full layers; the sliding layers pass their window and stay on the baseline kernels by design.
   Deep decode therefore does have the split-attention win on this box - no dead lever.

## THE 13:25 STALL - not reproduced, and the mailbox is not in this build's path (2026-12-01)

The owner's capture (13:25:01) shows a 19-token prompt spending 7.58 s before the first token and an answer that
decayed 34 -> 20 -> 18 -> 12 -> 8.6 -> 5 -> 2.2 tok/s, with the GPU at 100 pct util, 10 pct memory util, 1920 MHz,
82.6 W and the engine at ~0.1 core, then a self-clear (35.7 / 37.5 / 37.3 tok/s minutes later, same pid). Every arm
of the requested repro ran clean here. The one thing the capture's prime suspect needs is missing: **lane parity is
off on this box**, so `ik2_off.cu`'s mailbox kernel is never launched.

### The window, from `maya-inkling-2-mini.log` (that instance's lines carry no timestamps: order is exact, clock is not)
| # | what | prompt tokens | cached | first token | tokens | wall | rate |
|---|---|---|---|---|---|---|---|
| A (running) | 18 x 16-token turns | 16 | 0 / 16 | 0.266-0.279 (cold) / 0.003 (warm) | 16 | 0.5 | 28.9-31.1 |
| A | 200-token x4 | 80 | 0 / 16 / 80 / 80 | 0.595 / 0.481 / 0.003 / 0.004 | 200 | 7.5-7.6 | 26.2-26.7 |
| **start 1** | warm-up 0.7 s | 16 | 0 | 0.281 | 8 | 0.2 | **33.6** |
| **start 2** | warm-up 0.8 s | 16 | 0 | 0.355 | 70 | 3.5 | **19.8** |
| **start 3** | warm-up 0.6 s | 19 | 0 | **7.583** | 82 | 37.7 | **2.2** (done: 45 s) |
| (same pid, after) | recovery | 20 / 20 / 20 | 0 / 20 / 20 | 0.255 / 0.003 / 0.003 | 47 / 33 / 47 | 1.3 / 0.9 / 1.3 | 35.7 / 37.5 / 37.3 |

So: the instance before the restarts was already in the box's *slow* window (26-27 tok/s; the same window read 27.6
for both binaries when I measured at 02:16), start 1 was faster (33.6), start 2 lost a third (19.8) with a *normal*
TTFT - the decay was decode-side - and start 3 collapsed (2.2) with the 7.58 s TTFT. The later recovery (37+) is the
box's fast window; the swing between windows on this box is 26 -> 41 tok/s (45 pct), documented before.

### The mailbox, end to end (`src/ik2/ik2_off.cu`, `src/ik2/ik2_lane.cpp`)
- Producer, device: `off_lane_plan_kernel` (ik2_off.cu:172-250) allocates `seq = ++cnt->seq` per **visit** (179), writes
  the job's slots/experts/scales (229-231), `job->n` (232), `ls->seq` (235), then the input rows beside the job
  (244-245), `__threadfence_system()` (246) and only then the flag `job->seq = seq` (248) - and only when `n_cpu > 0`
  (243).
- Consumer, host: `ik2::lane::Server::loop` (ik2_lane.cpp:311-332) polls `job_->seq` against `last`, and `run(seq)`
  (287-309) computes the experts and writes `done_->seq = seq` after an `atomic_thread_fence(release)` (307-308).
- Waiter, device: `off_lane_wait_kernel` (ik2_off.cu:360-389): thread 0 spins `while (done->seq != seq)` with
  `__nanosleep(256)` (355) - on sm_86 a **PCIe read of host memory every ~256 ns**, which is exactly "100 pct util,
  10 pct memory util, low power" - **bounded at 20 s** (`globaltimer()`, 369), after which it sets `ls->err = 1` and
  returns. `ls->err` is **written and never read** (no reader in the tree), so a timeout silently leaves the lane's
  rows unwritten: wrong numbers, not an error.
- Where the host can advance without the GPU seeing it: the mailbox is a **single slot** (one `job->seq`, one
  `done->seq`), so a *skipped* seq is possible only if the GPU publishes two jobs before the host polls. That cannot
  happen for a visit with `n_cpu > 0` - its wait blocks the stream - so the skip case (a following visit with
  `n_cpu == 0`) always has a waiter that returns immediately. There is no queue and no per-sequence acknowledgement,
  so the protocol is a strict ping-pong; the only latency term is the host finishing `run()` (bounded by 20 s).
- **But it is dead code on this box**: `lane_init` refuses ("an expert format the exact lane does not have",
  ik2_main.cu:7478) and every start prints `lane parity: off`. `IK2_LANE` is unset in the live config, and the auto
  path (`decode mode: lane parity | A`) is never reached because `lane_init` already returned false. So the capture's
  spin cannot be `off_lane_wait_kernel` - unless the owner's build differs, and it does not: the same line prints for
  the swapped binary here.

### Reproduction: all arms clean, nothing to compare
Same env as the live config (PROMOTE=1, CPU_FRAC=0.5), 19-token prompt, `GEN 80` (raw) or a short chat turn (server):
| arm | reps | result |
|---|---|---|
| (a) 3 raw `--serve` starts back to back, then one 19-token GEN 80 | 3 | TTFT **0.44 / 0.45 / 0.44 s**, 32-39 tok/s flat, no decay (tier 485 slots) |
| (a') 3 server starts (0.5 s apart, vision encoder included) then one short turn | 3 | TTFT **0.27 s**, 35-41 tok/s flat, no decay |
| (b) `IK2_PROMOTE=0` | - | **not run**: nothing to compare against, per the brief |
| (c) `IK2_CPU_FRAC=0` | - | **not run**: same reason |
| (d) cold start + burst of 6 short turns | 1 x 6 | TTFT 0.36 / 0.05 x5, 31-43 tokens in ~1.1 s each |
| extra: forced `--cache-gb 1.3` (the capture's 326-slot tier) | 1 | TTFT 0.43 s, 32-37 tok/s flat |

The box is now in its fast window (37-41 tok/s through the server), which is itself a confound: the capture happened
in the 26-27 window. Even so, the *shape* (a 7.6 s first token, then freezes of up to 11 s between 15-token bursts)
did not appear at all.

### What the capture's numbers do and do not support
- They do support a device-side wait: 100 pct util with 82 W and 10 pct memory util is a spin, not arithmetic.
- They do **not** support the lane mailbox: that path is not launched here, and its spin would be a *uniform* 20 s
  ceiling, not the observed bursts of 15-18 tokens/s between freezes.
- The bursts are the clue for the next attempt: a spin that clears would not deliver 15 tokens inside one second
  immediately after an 11 s freeze; that looks like the *host* being descheduled (the server's SSE/progress thread
  and the engine's stdin reader share the box with Discord/Opera/Steam, all of which the capture lists) or the GPU
  being preempted mid-kernel under WDDM. Neither is visible in the counters taken.

### What would catch it next time (no code change made)
1. `IK2_WATCH=1` on the live config (an existing env key, default off): it times the two host blocking waits - the
   routing D2H wait (ik2_main.cu:4578) and the CPU lane's wait (5222) - and past `IK2_WATCH_MS` (1500) prints the
   stall report at ik2_watch.h:69: the visit, layer, position, the last stage launched, and whether each named stream
   had finished or was still running. That single line would separate "the GPU finished and the host was late" from
   "a kernel was still running".
2. The stall-watch capture should also record `nvidia-smi --query-compute-apps=pid,used_memory` (to rule a second GPU
   client in or out) and the engine's own `IK2_PROF` totals if the CLI path is used.
3. If it recurs, the fastest discriminator is whether the *engine's* CPU time rises during a freeze: 0.1 core says
   the host is not computing, so the wait is on the device or on the scheduler.

### Honest notes
- No fix: there is no reproduced mechanism, and the suspected one is unreachable. Nothing changed in `src/`.
- The live server was stopped for the repro (the engine needs the VRAM) and is back on the swapped binary with the
  config unchanged (md5 `fd9d809f8f66d4a820237f60a994a11f`), one engine, `/v1/models` 200; the port-8097 copy is deleted.
- The reconstruction's clock is inferred from the capture: the log lines of that instance carry no timestamps.

## THE DASHBOARD'S OWN RENDER LOOP WAS THE 24 TOK/S (2026-12-01) - the hypothesis, and its falsification

**Result: the render-loop hypothesis is FALSE, and the coalescing fix is a measured NULL (not shipped, reverted).**
The page's own send reads 7 tok/s under a raw fetch from the same page because the answer view keeps **continuous CSS
animations** running (the `Thinking...` shimmer and the sidebar's streaming dot), and the renderer's per-frame main-thread
work costs the engine ~20 pct of its decode throughput on this box. With `animation: none` the page's own send lands
within ~1 tok/s of the raw fetch. Nothing was committed: no web change reached the gate under the "no visual changes"
constraint.

### 1. The three paths, same body, same engine (engine pid 11612, 14:2x, before it died)
Body, verbatim, for every arm: `{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a 120 word paragraph about the sea at night."}],"stream":true,"reasoning_effort":"low","temperature":1,"top_p":1,"top_k":0,"min_p":0,"max_tokens":200}`.
Rate is the engine's own number from `maya-inkling-2-mini.log` (`done: 200 tokens in N s (R tok/s)`, computed from
`predicted_per_second` = engine decode clock, `serve/server.py:5331-5335`), **not** a client wall clock.

| arm | rep 1 | rep 2 | rep 3 | client view |
|---|---|---|---|---|
| urllib (python, direct) | 32.2 | 32.4 | 32.5 | 198 content+reasoning deltas, p90 gap 32.7-33.0 ms |
| in-page `fetch` + manual stream read, no render | 32.3 | 32.3 | 32.0 | same, p90 gap 33.2-33.5 ms |
| the page's own send (composer, Enter) | 26.0 | 26.7 | 25.9 | `200 tokens / 26.x tok/s` in the answer's own info popover |

The 35-36 tok/s figure in the brief is a stale-window number: in that window the box read 32.0-32.5 on *every*
non-page path. It swung back later the same afternoon (urllib 34.9-35.2 at 15:5x). The box's fast/slow windows are
documented in this file; only same-window comparisons mean anything.

### 2. Coalescing the render (the asked-for fix): a NULL
Backed up `serve/web/chats.js` -> `chats.js.bak-pre-coalesce`; changed `chats.js:450-461` so the streaming paint is at
most one per 70 ms instead of one per chunk (`const PAINT_MS = 70; ... Math.max(0, PAINT_MS - (performance.now() - lastPaint))`).
Measured, interleaved, 3 reps, engine pid 11612: page send **26.4 / 26.6 / 26.5** vs 26.0 / 26.7 / 25.9 before - no
change. Reverted; `git diff` is empty (`chats.js` md5 9F395BF093FB706B427E39C005CA57B0), backups left beside it.

Why it could not have worked, measured: disabling the answer's painter **entirely** (`painters.set` made a no-op, so no
DOM work per token at all) still read **28.4 / 28.3** where painting read 27.9 / 28.2. The per-token render was never
the cost. `Performance.getMetrics` on the renderer during the same answers: `TaskDuration` 1.11-1.13 s while painting,
0.36-0.38 s with animations off, 0.06 s for the in-page raw fetch. Zero `longtask` entries in any arm.

The socket-backpressure story is also dead on arrival: with `strata_resume: true` (`serve/server.py:7243-7250`) the
answer runs on its own thread into `StreamJob.items` and the SSE writer is a **different** thread
(`server.py:7271-7286`), so a slow client cannot stall the generator. And the run's rate is computed by the server from
the engine's own `decode_ms`, so the engine really was slower - not a client-measurement artefact.

### 3. What is actually different: continuous CSS animation while the answer streams
Same body, same engine, same session (pid 5932, 15:5x, 3 reps, interleaved), one stylesheet injected before submit:

| arm | rep 1 | rep 2 | rep 3 | renderer TaskDuration |
|---|---|---|---|---|
| urllib | 35.2 | 34.9 | 35.2 | 0.03 s |
| in-page raw fetch | 35.3 | 35.1 | 35.1 | 0.06 s |
| the page's own send | 27.8 | 28.2 | 28.3 | 1.11-1.13 s |
| the page's own send, `*,*::before,*::after{animation:none!important}` | 33.6 | 34.6 | 34.4 | 0.36-0.38 s |

Same engine, same minute: the only change is that the streaming animations stop. 6.8 of the 7 tok/s are recovered.

Which animation (2-3 reps each, `animation:none` everywhere then one re-enabled):
| only this animating | tok/s |
|---|---|
| nothing (control) | 34.5 / 33.9 / 32.8 |
| `.think.is-live .think__title` (shimmer, `background-position`) | 29.4 / 29.6 / 29.1 |
| `.row__live` (sidebar's streaming dot, `pulse` on opacity) | 29.8 / 29.1 / 16.3 |
| `.dot-pulse` (the answer's waiting dot) | 34.4 / 33.9 |
| all animations (the shipped page) | 28.1 / 28.8 / 28.4 |

`--disable-gpu` (software compositing) changes nothing: page send 28.2 / 28.1 / 28.2, animations off 34.0 / 33.9 / 33.8.
So it is not the GPU compositor: it is the renderer's main-thread frame pipeline (style recalc measured 0.33-0.38 s per
answer vs 0.02 s with animations off) competing with the engine's host thread. Layer promotion
(`will-change`/`translateZ(0)` on both animated elements) did **not** help (28.5 / 28.2 / 28.5).

Not fully localised, honestly: adding a full-viewport animated gradient to an *idle* dashboard page did not move a
urllib request at all (34.5-34.9). The cost appears only while an answer is streaming through the app. So "an animation"
alone is not sufficient; "the app's answer + its animations" is.

### 4. The engine's exit code 3 (this bit is a real defect, and it bit twice during this work)
`std::exit(3)` exists in exactly one place: `src/ik2/ik2_watch.h:110` - the IK2_WATCH guard. A host wait longer than
`IK2_WATCH_FATAL_MS` (8000 ms default) prints the stall report, then
`ik2: giving up after X s in <wait> - a wait this long is past the driver's own patience ... so the engine stops here,
by name`. It is a deliberate self-stop, not a CUDA error: there is no `cudaGetErrorString` text on that path.
- Today's death (pid 11612, 14:49): the requests had already decayed 30 -> 7.0 -> 6.x -> 5.6 tok/s, then one 200-token
  answer **stalled at 47/200 for 40 s (1.1 tok/s) and died**. The degradation preceded the exit by minutes. Nothing was
  captured from stderr (`maya-inkling-2-mini.err.log` is 0 bytes; the engine's stderr is not redirected today), so the
  watch report for today's death is **not available**.
- The last captured one in the same log (earlier instance, lines 1386-1443) is the same signature:
  `ik2: stall 14.15 s in the routing D2H's wait (visit 43, layer 19, position 77, 1 token)`, `VRAM: 0 MiB free of 8192
  MiB`, then the giving-up line. That instance self-stopped with exit 3.
- State at 15:0x: NVML through `/v1/status` says **7922 MiB used of 8192 MiB** - the engine is pinned at the VRAM edge.
  It died and auto-restarted three more times during this work (pids 16180 -> 18616 -> 5932), twice while the animated page was streaming; each time the server auto-started a
  new one ("the engine had stopped (exit code 3); starting it again"), which is why new pids appear in this record.

### 5. Verdict
- Coalescing: **null**, reverted, nothing shipped. `serve/web/chats.js` and `serve/web/md.js` are byte-identical to
  `cae03726` (md5 9F395BF3... and 03D92254...).
- The gate "page within ~1 tok/s of the in-page raw fetch" is met only when the streaming animations are off
  (34.4 vs 35.1). It is **not met** by any change that keeps the current visuals.
- The lever is a design decision, not a code fix: slow or stop `.think__title`'s shimmer and `.row__live`'s pulse while
  an answer streams, or accept ~7 tok/s below the raw path. That belongs to design (@designer), together with the
  engine-side issue that the box runs at 7.9/8.0 GiB VRAM and self-stops when a host wait passes 8 s.

### 6. Deviations, plainly
- The brief's urllib control (35-36) did not hold in the first window (32.0-32.5); 34.9-35.2 came back later. Both are
  in the tables above.
- The engine died mid-baseline and twice more during the A/B work; those runs are excluded or marked where they show
  (`0 tokens`, `error`, `-1`). Rates from a window in which the engine was thrashing (7-8 tok/s page send, 16-26 raw)
  are not used for the conclusions except where labelled.
- The animation mechanism is established black-box (on vs off, interleaved, same engine) but not instrumented inside
  Blink: no trace of style/layout attribution per element was taken. The `TaskDuration` delta and `--disable-gpu`
  equality are the evidence.
- Config md5 `70E0B35550D4F1D332BC84236FE9ECBB` unchanged throughout; no engine binary, no C++ source touched.


### Postscript (same day, 16:0x) - the engine is unstable on its own, not only under the dashboard
- At 16:0x a plain 57-token prompt stalled while **reading the prompt** (`reading the prompt: 57 tokens, 5..11 s so far`)
  and the engine self-stopped with exit 3 again - no streaming answer, no animated page on the wire at that moment.
  So the exit-3 deaths are not caused by the dashboard; the dashboard's animation just makes them likelier by slowing
  every token (and every prompt read) while it runs. VRAM at the edge (7922 of 8192 MiB when busy) is the standing
  condition.
- The engine was cold-started again (one normal 16-token request, `done: 16 tokens in 1 s (30.6 tok/s)`); final state
  below.
- Render spot-check through the page after the restart (the shipped page, nothing changed): a python fence rendered as
  one `.code` block with `print('hi')` in its `<pre>`, its Copy button clicked to "Copied", the bullet list rendered 3
  `<li>`, one `code.inline`, and the answer's tail is `...DONE` with no duplicated token. 24.3 tok/s on the same body
  (`27 tokens`, 57 prompt tokens read in 1.0 s).

## The stall was zero VRAM headroom: ROOM_MB 64 -> 512 (2026-12-01)

The stall is not compute, not the lane, not the D2H: it is the card at **0 MiB free**, so the driver pages and a
`synchronize`/D2H that has nothing left to wait for still takes seconds. The watch named it on every report. Raising
the engine's reserved headroom from 64 MiB to 512 MiB removed the stalls in a full measure window and left 268 MiB free
at the busiest moment (0 before, on every report).

### The evidence, verbatim from `maya-inkling-2-mini.log`
```
ik2: stall 3.67 s in the routing D2H's wait (visit 30, layer 6, position 122, 1 token); the last stage launched was "the routing D2H"
  the visit's compute stream had finished, but the host was still waiting for it
  the experts' copy stream had finished, but the host was still waiting for it
  VRAM: 0 MiB free of 8192 MiB
```
Counts over the whole log before this change (487 watch lines, as read):

| | before (546 requests, 4887 log lines) |
|---|---|
| watch lines (`ik2:` + stream/VRAM/lane) | 487 |
| stall reports | 120 (22 pct of requests) |
| worst wait | **69.89 s** (27 tokens - a prefill); median 2.45 s; 7 over 8 s |
| `VRAM: ... free` on every stall | **0 MiB** (all 120 lines; min = max = 0) |
| `giving up after` (the exit-3 kill) | 7 |
| "exit code 3" in the server's own lines | 14 |

The death path is `src/ik2/ik2_watch.h:106-110`: `Wait::done` prints the report, and past `fatal_s()`
(`IK2_WATCH_FATAL_MS`, 8000 ms default) prints "giving up after X s in <wait>" then `std::exit(3)`.

### The change
`maya-inkling-2-mini.json`, the live env at `:31` - `"IK2_ROOM_MB": "64"` -> `"512"`, nothing else.
(The file has a second `IK2_ROOM_MB` at `:62` inside `installer.as_set_up` - that is the setup record, left at 64.)
- backup: `maya-inkling-2-mini.json.bak-pre-room512`
- md5 before `70E0B35550D4F1D332BC84236FE9ECBB` -> after **`B745DBD467556E262B009AE45C0A1BE8`**
- restart (detached, exit 0):
```
taskkill /PID 22492 /T /F
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"C:\LLM models\project-maya\.venv\Scripts\python.exe" -u serve\server.py --engine maya --config maya-inkling-2-mini.json"'; CurrentDirectory='C:\LLM models\project-maya'}
```
`/v1/models` 200, one server (pid 12552 owns 8095; the 4124 it was started from re-execs once), one engine
(pid 21068), only 8095 listening.

### VRAM before/after (`nvidia-smi --query-gpu=memory.used,memory.free --format=csv`)
| | used | free |
|---|---|---|
| before, idle (ROOM 64) | 7798 MiB | **227 MiB** |
| before, every stall report | - | **0 MiB** |
| after, idle (ROOM 512) | 7388 MiB | **637 MiB** |
| after, 232 samples across the workload | max 7757 MiB | **min 268 MiB** (median 457) |

512 was enough - 268 MiB still free at the busiest sample - so 768/1024 were not needed.

### The workload after the change (same body, `measure.py 3`, engine pid 21068)
| rep | urllib | in-page raw fetch | page's own send |
|---|---|---|---|
| 1 | 29.4 (engine's first request, TTFT 4.2 s after the reload) | 33.6 | 27.7 |
| 2 | 34.3 | 33.8 | 27.4 |
| 3 | 33.3 | 33.0 | 27.2 |

**Stalls in that window: 0 in 13 requests, 0 `giving up`.** p90 inter-chunk gap 31.5-33.4 ms on the two fetch paths
(urllib rep 1 37.0 ms - the cold first token).

The page's own send is still ~6 tok/s under the raw fetch. That is **not** the stall and not this config value: it is
the streaming animations (`serve/web/app.css` shimmer + the sidebar's streaming dot), measured last round. The page
files were being edited by a designer during this run and were not touched here.

### Identity, once (engine binary unchanged)
Env: the live knobs (`IK2_AT2S=1 IK2_EXPA=1 IK2_PROMOTE=1 IK2_KVLEND=1 IK2_CCACHE=1 IK2_E4LUT=1 IK2_KV=fp8`) with the
identity overrides (`IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0`), `IK2_WARM`/`IK2_POP_OUT` set, lab gates and
`IK2_XGLOBAL`/`IK2_WATCH` unset:
- greedy 40 @ `labport\gate65.txt`: ids sha256 space **`7c90ec2168efe339cd79fde6bb012cf5602f91a6b667098d0af4bacad5c121f8`**,
  comma `b81b586f6920a58991a7db31171c92f765e5af56b7f4f7e4934af77738eece03` - both exact, and deterministic (2 runs).
- `--score @labport\gate32.txt --chunk 1`: **NLL 4.761659**, PPL 116.9398, payload sha256
  **`c5451eb300eeb33ea729d6758c7058b451a2085f150d1315fb9cef1f12656ecf`** (16,409 bytes) - exact.
- Gotcha for the next reader: with `IK2_XGLOBAL=1` (which `labport\idgate.bat` sets) the greedy ids are
  `9b3d2b14...` and the NLL is 4.765270. XGLOBAL must be **unset** for the identity anchors; the bat is not the
  canonical identity env on that one variable.

### On `fatal_s()`
Do not raise it as a matter of course, but the 8 s kill is the wrong response to *this* failure mode: the wait does
complete (69.89 s once), the streams are finished, and the only thing that ends badly is that the engine is killed and
the answer is lost. With the headroom fixed it no longer fires in normal use (0 in the window above). If it fires
again, a longer fatal (30-60 s) plus the report is strictly more informative than exit(3). **Not changed** - left at
the default, as instructed.

### Deviations
- `IK2_WATCH=1` was cleared for the identity runs (the gates are one-shot CLI processes, not the server); it is on in
  the live config and was on for the whole workload window.
- The server was stopped twice: once to free the GPU for the identity gates (two engines on an 8 GB card would have
  reproduced the very failure under study), once for the final restart. The page was down for the identity runs only.
- The page send could not be measured in the same style as the fetch arms (no chunk observer in that harness); its
  rate is the engine's own line, as everywhere in this file.


## THE STREAMING INDICATORS ARE STATIC NOW - the 7 tok/s was the animation timeline, not the paint (2026-12-01, design)

**Result: SHIPPED.** `serve/web/app.css` only, commit `087eb0fa` (md5 `4520C17A...` -> `4BFAEF14...`), backup
`app.css.bak-pre-anim`. The page's own send now reads **33.0-33.3 tok/s** where it read 26-28, and sits within ~1 tok/s
of a raw fetch from the same page taken in the same session. Renderer `TaskDuration` **1.11-1.15 s -> 0.34-0.36 s**.
Zero `longtask` entries. No markup, no class toggle, nothing in `chats.js`.

### 1. What the previous A/B had not shown: ANY running animation costs ~5 tok/s, whatever it is
The section above left "`.dot-pulse` is free (34.4 / 33.9)" standing. That reading is an artefact of the 200-token body
used for every arm: the model spends **all 200 tokens reasoning**, so `.answer__wait` (the only `.dot-pulse` on the
page) is replaced at the first token, ~0.3 s in, and that arm measured almost nothing. What actually matters is not
the property, the size, or whether Blink can composite it - it is that an animation is *running*:

| everything static except ... | tok/s | renderer TaskDuration |
|---|---|---|
| nothing (shipped page) | 26.5 / 28.5 | 1.15 / 1.01 s |
| `animation: none` everywhere (the ceiling) | 32.9 / 33.4 | 0.32 / 0.34 s |
| a **5 px** halo dot pulsing on the `Thinking…` row (`opacity`) | 28.2 / 28.5 | 0.38 / 0.37 s |
| the sidebar dot breathing by `transform: scale` (composited, repaints nothing) | 29.3 / 28.4 | 0.41 / 0.42 s |
| title static, sidebar dot still pulsing | 28.9 | 0.38 s |
| sidebar dot static, title still shimmering | 30.0 | 0.83 s |
| a **`steps(1)`** caret blink, 1 Hz, on a *content* stream | 29.4 / 30.3 | 0.45 / 0.38 s |
| the same content stream, everything static | 34.7 / 34.9 | 0.29 / 0.33 s |
| the same content stream, `animation: none` | 34.9 / 34.7 | 0.28 / 0.22 s |

Two things follow, and they are the whole design brief:
- **"Stepped" buys nothing.** A `steps()` blink still runs the timeline, so the frame loop still runs.
- It is **not paint volume**: those arms keep `TaskDuration` at 0.38-0.45 s (near the static 0.32-0.35 s) while
  losing 4-5 tok/s. The renderer's frame *production* competes with the engine's host thread; the painting is
  incidental. That closes the one open question in the section above ("not fully localised"), and it means the only
  lever that works is: no animation while an answer is in flight.

### 2. The design - what moves, and what is a halo
Four rules, all in `app.css`; the affected surface is three indicators:

- **`.row__live`** (the sidebar's writing chat): was a 7 px dot with `animation: pulse 1.2s`. Now the same accent dot
  with the 2 px `--st-accent-tint` halo that `.status--accent` already uses. A halo reads as "live" where a bare dot
  reads as "unread"; it is the app's own device for an active thing, so nothing new entered the visual language.
- **`.think.is-live .think__title`** (`Thinking…`): the shimmer's own gradient, frozen - `muted -> ink -> muted` at
  `background-size: 100%`, i.e. the frame the sweep would be showing anyway, held still - with a 5 px halo dot set
  before the label: **`● Thinking…  ⌄`**, the status-card's own dot-then-label order.
- **`.answer__body.is-streaming > …::after`** (the caret): solid accent bar instead of a 1 s blink. The text arriving
  behind it is what shows the pace, and it now moves every token instead of every frame.
- **kept: `.dot-pulse`** in `.answer__wait`. This is the one animation left on the page, and it exists only **before the
  first token** - the only moment when nothing else is moving and the question "is it alive?" is genuinely open. It is
  gone by ~0.3 s, so it costs the answer nothing (its arm in §1 confirms it).

So the model's liveness is carried by: the halo dot before `Thinking…`, the reasoning text pouring into the open
panel, the halo dot beside the writing chat in the sidebar, the composer's `Thinking · Low` chip and stop button, and
- for a plain answer - the solid caret at the end of the text. Nothing on the page looks dead; nothing on the page is
producing frames.

### 3. The gate: three paths, one session, 3 reps
Same body as every other measurement in this file (200 max tokens, `reasoning_effort: low`), rates read from the
engine's own `done:` line, `/web` cache disabled, one Chrome, one minute:

| arm | rep 1 | rep 2 | rep 3 | renderer TaskDuration |
|---|---|---|---|---|
| urllib (python, direct) | 34.2 | 33.1 | 33.5 | 0.02-0.06 s |
| in-page `fetch` + manual read, no render | 33.6 | 33.7 | 33.6 | 0.07 s |
| **the page's own send (shipped)** | **32.6** | **33.0** | **33.0** | **0.34-0.36 s** |

Zero `longtask` entries in all three arms, all three reps. The page is 0.6-1.0 tok/s off the raw fetch; the residue is
the app's own DOM work for 200 tokens (`TaskDuration` 0.34 vs 0.07 s), which the coalescing experiment already showed
cannot be moved (reverting the paint to one per 70 ms changed nothing) and which is far less than the 7 tok/s asked for.

A second session, taken as the box decayed mid-run (so it is a slow window, not a repeat): urllib 33.4 / 29.1 / 32.6,
raw fetch 30.9 / 31.3 / 32.9, page send 29.9 / **31.3** / 31.9 - the page tracks the raw fetch within 0-1.4 tok/s in
every rep, which is the property that matters; the absolute number is the box's.

### 4. Spot-check through the page, after a cold start
- **Mid-stream, reasoning** (`Thinking…` live): halo dot, then a light `Thinking…`, its chevron, and the reasoning text
  arriving in the indented panel; the sidebar row for this chat carries the halo dot; the composer reads
  `Thinking · Low` with the stop button. Screenshot `shots\1-mid-thinking.png`; a 4x crop of the row is
  `shots\7-zoom-live-title.png` - the frozen sweep reads bright across `Thinking` and dims through the ellipsis, which
  is exactly where the sweep would have been.
- **Mid-stream, plain prose** (no reasoning): the solid accent caret sits at the end of the last line, in line with
  the text baseline. `shots\3-mid-prose.png`.
- **After completion**: title becomes `Thought for 5.9 s`, halos and caret gone, `200 tokens / 33.9 tok/s` behind the
  info button. `shots\2-after-thinking.png`.
- **Render**: one `.code` block, `print('hi')` in its `<pre>`, its Copy clicked to **"Copied"**, three `<li>`, one
  `code.inline`, tail `…DONE`, no duplicated trailing token. `shots\6-after-rich.png`.
- **Light theme** (`data-theme="light"`, violet scheme): halo and frozen sweep both read; nothing washed out.
  `shots\8-light-mid-thinking.png`, `shots\9-light-zoom.png`.

### 5. Notes and deviations
- The 8095 server process **died mid-measurement** (16:1x: `/v1/status` unreachable, its engine with it, nothing in its
  log). One arm of the first pass was lost to it; the box was restarted detached from `run-maya-inkling-2-mini.bat`
  (log `hill-climb\live-server-out-9.log` was not written by the redirect - the server's own stdout went to the bat's
  console instead, so that file does not exist) and every number reported above is from after the restart.
- The harness is `%TEMP%\opencode\anims2\` (`variants.py` for the isolation matrix, `content.py` for the content-stream
  arms, `final.py` for the three-path gate with longtask counting, `shots.py` for the screenshots). It carries its own
  `cdp.py` on port **9311**: 9247 is held by the NordVPN service on this box, and attaching to it is what made the first
  attempt fail with "Inspected target navigated or closed" / `chrome-error://chromewebdata`.
- The earlier section's "`.dot-pulse` is free" line is superseded by §1, not contradicted: the element is free only
  because it is short-lived.
- Config untouched by this work. It currently reads md5 `B745DBD467556E262B009AE45C0A1BE8` (another session's
  `IK2_ROOM_MB 64 -> 512`, commit `d1319e30`), and no engine binary, C++ source or Python file was changed here.
  `chats.js` md5 is still `9F395BF093FB706B427E39C005CA57B0` and `md.js` still `03D922544A8EBDA1FC9A2A21C942F131`;
  `chats.js.bak-pre-coalesce` was left exactly as it was.
- Not done, deliberately: a blink restored by a JS `setInterval` that toggles a class 2x/s would cost ~0.1 tok/s
  (no running animation between toggles) and give the caret its heartbeat back - but it needs a timer in
  `chat-view.js`, which is outside the CSS-only remit this was given. Worth it only if the owner misses the blink.

---

## lm_head vocab subset: what it would buy here (2026-12-02)

Scoping only: no feature work, no engine change kept. Question was whether pruning the LM head to a vocab subset
buys >= ~3 ms/token (the level that would justify 3-5 days).

### 1. The head's share of a decode step

**nsys did not work on this box** and the fallback (method 2) was used. Both installed Nsight Systems builds
(`2025.1.3`, `2026.1.3`, `C:\Program Files\NVIDIA Corporation\Nsight Systems *\target-windows-x64\nsys.exe`, not on
PATH) inject successfully (`Common injection library initialized successfully`) but collect **no CUDA events**:
`nsys profile --trace=cuda --cuda-graph-trace=node ... -- maya-ik2.exe` then
`nsys stats --report cuda_gpu_kern_sum` prints `SKIPPED: ... does not contain CUDA kernel data` and the report's
diagnostics table reads `No CUDA events collected. Does any process use CUDA?`. Both `--cuda-graph-trace=graph` and
`node` were tried; the exported `.sqlite` contains zero CUPTI tables. Exit codes: `nsys profile` 1, `nsys stats`
"SKIPPED". So the per-kernel table below is **head + total only**; expert, attention and dense kernels are not broken
out (that is the gap nsys would have filled).

Temporary instrument: one `cudaEvent` pair around the head's GEMV inside `mv1()` when `N > 16384` (the only matrix that
size is the output head), gated by `IK2_HEADPROF=1`; events recorded per token, read once in an `atexit` handler, so
there is no stream sync in the hot loop. It needs `IK2_GRAPH=0` (an event inside a captured graph is a graph node, not a
per-replay measure). Reverted afterwards; `build\Release\maya-ik2.exe` rebuilt to its 10,881,024-byte size and
`git status -- src` is empty.

Kernel actually launched at the shipped settings: `IK2_HEADQ` and `IK2_HEADGEMV` are both unset, so `mv_blocks()`
takes its last branch for `N = 201024 > 16384` -> **`launch_mv_blocks<8, 2>` (`mv_blocks_kernel<8, 2>`)**,
`(201024+15)/16 = 12564` blocks of 256 threads. Not `mv_blocks_q5k_head_kernel` (that one is `IK2_HEADQ=1` only).

| depth | per-token total | head ms | head pct | residue ms |
|---|---|---|---|---|
| shallow, 65-id prompt (`labport\gate65.txt`), `--gen 256`, run A | 32.2 (31.05 tok/s) | **3.292** (max 12.851) | 10.2% | 28.9 |
| shallow, same, run B | 29.7 (33.64 tok/s) | **2.291** (max 4.151) | 7.7% | 27.4 |
| deep, 54,000 ids, `--gen 64` | 37.2 (26.86 tok/s) | **2.155** (max 3.471) | 5.8% | 35.1 |

- The deep prompt is `C:\Users\Nico\AppData\Local\Temp\opencode\deep54k.txt`, built as comma-joined ids from the first
  54,000 of `hill-climb\needle-100k-ids.txt` (102,020 ids); `labport\deep20600.txt` is only 20,600 ids and is already
  comma-joined (it is *not* text to be tokenised - its first fields are ids). Prefill: 54,000 tokens in 78.39 s
  (688.9 tok/s), 424.1 GiB copied.
- Head ms varies 2.16-3.29 across runs at identical work (memory-bound; clocks/thermals after a long prefill). The
  historical comment at the call site claims 6.82 ms for `mv_blocks_kernel<8,2>` and 4.44 ms for the HEADQ kernel; this
  box measures it lower today. Use 2.3-3.3 ms as the range, not a point.
- With the shipped `IK2_GRAPH=1` the same shallow arm reads 34.55 / 35.13 tok/s (28.6 ms/token), so the worst-case head
  share is 3.29/28.6 = **11.5%**.

**The sampler/transfer term does not exist as specified.** `IK2_CPU_FRAC` is the share of *expert misses* computed on
the CPU lane (`g_cpu_frac`, `ik2_main.cu:6155`), not a logits copy. Interleaved `--gen 256`, other settings at the live
config: `IK2_CPU_FRAC=0.5` 34.55 / 35.13 tok/s (mean 34.84, 28.7 ms), `IK2_CPU_FRAC=0` 30.57 / 33.46 (mean 32.02,
31.2 ms) - a **+2.8 tok/s (~2.5 ms/token) CPU-lane effect, ~8.8%**, and it is the expert lane, not vocabulary. In the
greedy CLI path the post-head tail is `cand`-less: `argmax_sum` over 200,058 + a 4-byte copy; the full
`n_vocab * 4` (800 KB) host copy exists only in `OutMode::kLogits` (`ik2_main.cu:3180`). So the only decode term that
scales with vocabulary here **is the head GEMV itself** - which is why the answer below is decided by the head alone.

### 2. How much of the vocabulary could be dropped

Vocabulary from `...\inkling-2-mini\maya-ik2\tokenizer\vocab.json` (200,058 entries, bijective onto 0..200057) and
`token_type.json` (199,998 normal, 60 special). Token strings are GPT-2 byte-level, decoded back to raw bytes before
classification. Head row = 2304 values of Q5_K = 9 blocks x 176 B = **1,584 B**; `n_rows` = 201,024 (966 pad rows), so
the dense head is 318.4 MB.

| class | rows | % of vocab | head MB | % of head |
|---|---|---|---|---|
| pure ASCII printable (len >= 2) | 103,192 | 51.58 | 163.5 | 51.3 |
| other script (Cyrillic/Greek/Arabic/Hebrew/Indic/...) | 44,701 | 22.34 | 70.8 | 22.2 |
| CJK (Han/hiragana/katakana/hangul/thai/...) | 31,777 | 15.88 | 50.3 | 15.8 |
| other Latin / Latin-1 & non-CJK unicode (accented, NBSP, em space, punctuation) | 18,193 | 9.09 | 28.8 | 9.0 |
| BPE fragment, not valid standalone UTF-8 (e.g. `f0a4`) | 1,879 | 0.94 | 3.0 | 0.9 |
| byte fallback (ids 0-255, single raw byte) | 256 | 0.13 | 0.4 | 0.1 |
| special (`token_type=3`, 60 of them, ids 199998-200057) | 60 | 0.03 | 0.1 | 0.0 |

| policy | kept rows | % vocab | head MB | % head | projected head ms (shallow / deep) | saved (shallow / deep) |
|---|---|---|---|---|---|---|
| P1 = specials + byte-fallback + ASCII printable | 103,508 | 51.74 | **164.0** | 51.5 | 1.70 / 1.11 | **1.59 / 1.04** |
| P2 = P1 + other-Latin | 121,701 | 60.83 | **192.8** | 60.5 | 1.99 / 1.30 | 1.30 / 0.85 |
| P3 = all but CJK/other script | 168,281 | 84.12 | **266.6** | 83.7 | 2.76 / 1.80 | 0.54 / 0.35 |

Projection is linear in head bytes off the measured 3.292 ms (shallow run A) and 2.155 ms (deep) - the head is a
bandwidth-bound GEMV over the same 2304-wide rows, so bytes are the right scaling variable. Against the middle
shallow reading (2.291 ms) P1 saves 1.11 ms. Note the 2.29-3.29 spread is worth more than the whole P3 saving.

### 3. Quality risk: does English text stay inside the subset?

`--score` over 599 positions of English natural text (first 600 ids of `hill-climb\prefill-tokens-2048.txt`, decoded:
"Running Inkling-2-Small - phase 1, the specification..."), `--chunk 1`, canonical identity recipe
(`IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0`): mean NLL 2.710893, PPL 15.0427, 599 positions.

| policy | top-1 inside | top-3 inside | top-5 inside | `next=` inside |
|---|---|---|---|---|
| P1 | **100.00%** (599/599) | 99.17% | 96.99% | 100.00% |
| P2 | **100.00%** | 100.00% | 100.00% | 100.00% |
| P3 | **100.00%** | 100.00% | 100.00% | 100.00% |

P1 never misses top-1 on this text; its 18 top-5 misses are non-ASCII ids (em space, NBSP-class), i.e. sampling at
temperature 1.0 would hit a remap/fallback about 3% of positions, and top-3 0.8%. So even P1 does not break greedy or
near-greedy English decoding - the quality risk is *not* what kills this idea. (Caveat: one English/technical sample,
ASCII-dominated; code, non-English or prompt-echo workloads are unmeasured.)

### 4. Verdict

**Not worth 3-5 days.** The head is 2.2-3.3 ms of a 29-37 ms token (5.8-11.5%), and the most aggressive defensible
subset (P1, 51.7% of rows) removes only 48.5% of its bytes: **~1.0-1.6 ms/token, typically ~1.1 ms** - a third of the
~3 ms bar, and less than the run-to-run spread already in the measurements. P3 (84% of rows kept, the only one that
could be shipped without a remap story for non-ASCII) buys ~0.4-0.5 ms, i.e. noise. The measurement was also kind to
the idea: the decode path has no second vocab-scaled op (the `IK2_CPU_FRAC` delta is the expert CPU lane, not a logits
copy), so nothing else shrinks alongside the head. The blocker is that a 200k-row Q5_K GEMV is already only ~10% of a
token on this 8 GB box, where expert streaming and attention dominate. If a 3 ms target is real, it lives in the expert
path or the K/V/attention term at deep context, not in `lm_head`.

*Environment note:* the live 8095 server was **not on this box** at any point in this work - `127.0.0.1:8095` refused
connections, no `maya-ik2.exe` process existed, GPU used 1,905 MiB (desktop), free 6,120 MiB of 8,192 MiB, and the
`/v1/models` clients on this machine were talking to `192.168.1.82:8095`. The "stop the server / >= 7,500 MiB free"
gate therefore could not be met as written (the card's ceiling here is ~6.1 GiB with the desktop loaded); no server was
stopped, none was started, and the remote one was left untouched. Config `maya-inkling-2-mini.json` untouched, md5
still `B745DBD467556E262B009AE45C0A1BE8`.

### Expert GEMV re-audit after EXPA/EXPB (2026-12-02, Windows)

Read-only audit of `C:\LLM models\project-maya` @ `ik2-tuned` (`97415ace`, tree `24d94097`), binary `build\Release\maya-ik2.exe` (10,881,024 B, 2026-12-02 16:12), live config `maya-inkling-2-mini.json` (`IK2_EXPA=1`, `IK2_EXPB` **unset**, `IK2_XGLOBAL=1`, `IK2_E4LUT=1`, `IK2_KT_WARPS=4`, `IK2_CPU_FRAC=0.5`). No build, no engine start, no config touch, no push; the lab box was not contacted. Tools: `cuobjdump -res-usage` / `-sass -fun` from CUDA 13.3. `nsys` is unusable here (known, not retried).

The November audit priced a decode expert path whose NVFP4 kernels (`IK2_EXPA`) were still unshipped. They are shipped and live now, so this re-derives what each format actually launches, reads the SASS of *that* kernel, and re-prices the three follow-ups against bytes and issue rate rather than against instruction counts alone.

**Geometry (GGUF header, parsed): 48 layers; `block_count` 48 but only 24 carry MoE tensors (`blk.0..23.ffn_*_exps`); `embedding_length` C = 2304, `expert_feed_forward_length` F = 1152, `expert_count` 128, `expert_used_count` 8; `num_loops` 3 with `loop.core_start` 6 / `loop.core_end` 18.** That last field is the thing the November audit did not have: the 12 core layers (6..17) are executed **three times per token**, so the per-token visit count is 36 + 12 = **48 layer-visits**, and the format mix weighted by visits is not the format mix weighted by tensors.

| kind | layers | type | visits/token |
|---|---|---|---|
| gate_up | 5,6,7,8,9,10,11,13,14,15,16,17 | NVFP4 (11 core ×3, +1) | **34** |
| gate_up | 4,12,18,22,23 | IQ3_XXS (12 is core ×3) | 7 |
| gate_up | 1,2,3 | IQ2_S | 3 |
| gate_up | 0 | IQ2_XS | 1 |
| gate_up | 20,21 | IQ3_S | 2 |
| gate_up | 19 | Q3_K | 1 |
| down | 0..19 | NVFP4 (12 core ×3, +8) | **44** |
| down | 20..23 | IQ4_NL | 4 |

So by visits NVFP4 carries **70.8 pct of gate_up** (not 50 pct) and **91.7 pct of down**; the generic formats are 29.2 pct / 8.3 pct of visits.

#### 1. What launches at T = 1

`S` at T = 1 is `T x K = 8` slots, so every dispatch below is on `S = 8`.

| # | call site | condition | instantiation that runs | why this one |
|---|---|---|---|---|
| 1 | `ik2_main.cu:5202-5204` | `T == 1` | `experts_gate_up_swiglu_t1` | decode takes the `_t1` entry, not `_g` / `_mem` |
| 2 | `ik2_main.cu:5210-5212` | `T == 1` | `experts_down_t1` | same |
| 3 | `ik2_kernels.cu:8369-8376` | `expa_on() && ty_gate == kNVFP4 && ty_up == kNVFP4` | `experts_gate_up_swiglu_nvfp4_kernel<kExpaRowsGu = 2>` (line 8375) | `IK2_EXPA=1`; `expb_on()` false because `IK2_EXPB` is unset, so the `..._nvfp4b_kernel<2>` at 8372 is dead code here |
| 4 | `ik2_kernels.cu:8385-8391` | `expa_on() && ty_down == kNVFP4` | `experts_down_nvfp4_kernel<kExpaRowsDown = 4>` (line 8391) | same; `..._nvfp4b_kernel<4>` (8388) not selected |
| 5 | `ik2_kernels.cu:8380` → `8419-8427` | generic gate_up, `S <= 8 && !kt_wide_blocks()` | `experts_gate_up_swiglu_kernel<4,2>` | `IK2_KT_WARPS=4` ⇒ `kt_wide_blocks()` false (8203-8219), so the `<8,1>` branch at 8423 is not taken |
| 6 | `ik2_kernels.cu:8396` → `8221-8226` | generic down, `S = 8 > 4` | `experts_down_kernel<4,4>` | the `<8,1>` / `<4,2>` arms need `S <= 4` |

The `_g` pair on `group_route` (`ik2_main.cu:5192-5196`) is **not** reached: `pk_groups = g_group && g_group_exp && T > 1` (`ik2_main.cu:5079`), so at T = 1 it is false and the code falls through to the `S`-slot path at 5200+. Likewise `experts_*_mem` is the `group_route` variant (`ik2_main.cu:4042-4044`). Inside the token path the `g_mv && S <= 64` gate (`ik2_main.cu:4885`) is true (8 ≤ 64), which is the branch that contains 5200-5216 — the same branch that was audited in November; what changed is only which kernels items 3-4 select.

Inside `experts_gate_up_swiglu_kernel`, the per-row pair takes `row_dot_pair` → `row_dot_2` (`ik2_kernels.cu:4252-4253`) because `ty_gate == ty_up` for all 24 layers (one fused tensor), and `xg` is false (`tune_xglobal() && ty_gate == kNVFP4 && ty_up == kNVFP4`, 4237), so the generic path still stages `x` into shared and barriers. `row_dot_2` (`3793`) already reads `x` **once for both rows of the pair** — the "row amortisation" the lab's `_fmt` attempt was missing is present at pair granularity.

Formats inside the generic kernels: `row_dot_2`'s chain is NVFP4 / Q8_0 / Q6_K / Q5_K / IQ3_XXS|IQ4_XS (`3796-3815`, `3948-3960`) then `sub32_dot` (`3438`); IQ3_XXS has its own helper (`3358`), IQ4_NL / Q3_K / IQ2_S / IQ2_XS / IQ3_S go through `sub32_dot` (3457, 3468, 3513, 3538). Note `g_tune_fma = 0` (`3019`, no `IK2_FMA` in the live env), so every `sdot4_u8`/`dot_u32_f4` in the generic path takes the **non-FMA** form (9 arithmetic ops per 4 values instead of 8).

#### 2. SASS of the kernels this binary launches

`cuobjdump -res-usage` (exact), and the hot loop of each kernel measured between its own back-edge. `instr/weight` is warp-instructions per weight value, i.e. per-lane instructions.

| kernel | REG | STACK | SHARED | blocks/SM | warps/SM | instr / sub-block | instr/weight |
|---|---|---|---|---|---|---|---|
| `experts_gate_up_swiglu_nvfp4_kernel<2>` | 63 | 0 | 0 | 8 (reg), 67 pct | 32 | **342 / 32 val** | **10.7** |
| `experts_down_nvfp4_kernel<4>` | 52 | 0 | 0 | 9 (reg), 75 pct | 36 | **181 / 16 val** | **11.3** |
| `experts_gate_up_swiglu_kernel<4,2>` | 102 | 16 B | 10,352 B dyn | 4 (reg), 33 pct | 16 | all formats inlined | 4.6-6.4 (below) |
| `experts_down_kernel<4,4>` | 142 | 16 B | 5,168 B dyn | **3 (reg), 25 pct** | 12 | all formats inlined | — |
| `experts_down_kernel_lb4<4,4>` | 118 | 16 B | 5,168 B dyn | 4 (reg), 33 pct | 16 | (unused here) | — |
| `experts_gate_up_swiglu_nvfp4b_kernel<2>` | 84 | 0 | 0 | 5 (reg), 42 pct | 20 | (EXPB, unused) | — |
| `experts_down_nvfp4b_kernel<4>` | 80 | 0 | 0 | 6 (reg), 50 pct | 24 | (EXPB, unused) | — |

Blocks/SM are from the register file at sm_86 (65,536 regs, 1,536 threads, 48 warps, 100 KB smem) with 8-register warp allocation granularity; `__launch_bounds__(128, 4)` is satisfied by all four EXPA kernels, so the bound is not what decides occupancy — the register count is. The generic `experts_down_kernel<4,4>` is the one kernel here that is genuinely register-limited at **3 blocks / 12 warps / 25 pct**.

Instruction mix, hot loops, exact from `-sass`:

| | gate_up NVFP4 `<2>` (342) | down NVFP4 `<4>` (181) |
|---|---|---|
| FFMA | 50 | 25 |
| FMUL/FADD | 30 | 15 |
| F2F/HADD2 | 32 | 32 |
| I2F | 2 | 1 |
| PRMT | 16 | 8 |
| LOP3 | 79 | 40 |
| SHF | 28 | 13 |
| IALU (IADD3/IMAD/LEA) | 76 | 30 |
| LDG.32 | 6 | 3 |
| LDG.128 | 4 | 2 |
| LDC | 2 | 1 |
| ISETP / CTRL / MOV | 17 | 11 |
| *of which predicated `@!P` (never executes, still issues)* | 4 | **20** |

Two findings here are worth more than the rest of the table:

- **The down kernel spends 32 of its 181 instructions (18 pct) decoding `x`.** It reads `h` as 16 FP16 halves (`LDG.128` ×2 = 32 B per lane per sub-block) and converts them with `HADD2.F32 Rx, -RZ, Ry.H0_H0` / `.H1_H1` — 16 instructions per 16 values, twice over because `u32_to_f2` is two `HADD2`. The generic down kernel does not pay this: it stages `xs` as float in shared once per block. With `ROWS = 4` the same 16 halves are re-converted for every row the warp takes. This is the mechanism behind EXPA's measured +6.0 pct shallow / −2.0 pct deep: the specialised kernel wins the shared staging and the occupancy (75 vs 25 pct) and loses it again to two instructions per weight of FP16 decode.
- **`IK2_E4LUT=1` is compiled as predication, not a branch.** `ISETP.NE P2, PT, RZ, c[0x3][0x408]` then ~20 `@!P2` instructions computing the ue4m3 scale from bits, plus the one `LDC` that the LUT actually takes. Both paths issue; 11 pct of the down loop is dead work.

Load profile (per 32-value sub-block of weights, from the SASS):

| format | weight loads | B fetched / B needed | notes |
|---|---|---|---|
| NVFP4 down | 3 × `LDG.E.CONSTANT` (U32) per 16 val | 9 B / 9 B | scale word shared by 4 lanes; 4 lanes cover one 36-B block, ~75 pct sector use |
| NVFP4 gate_up | 6 × `LDG.E.CONSTANT` (U32) per 32 val | 18 B / 18 B | gate + up, same pattern |
| IQ4_NL | 4 × `LDG.E.U32` + 1 × `LDG.E.U16` | 18 B / 18 B | 18-B stride forces 4 separate 4-B loads |
| IQ3_XXS | 2 × U32 (qs) + 1 × U32 (signs/scale) + 4 × `LDC` (grid) | 98 B / 98 B | grid in constant memory |
| Q3_K | 8 × U32 (qs) + 4 × U32 (hmask) + 2 × U8 | 110 B / 110 B | worst load count of the set |
| IQ2_S / IQ2_XS / IQ3_S | 4-8 × U32 + 4 × `LDC` (grid) | 82 / 74 / 110 B | signs from grid + sign byte |

There is no byte storm in any of them: `LDG.U8` appears 556 times in `experts_down_kernel<4,4>` and 744 times in the gate_up kernel, but those are the *unaligned* `ld4u` fallback (4 × U8 replacing 1 × U32), dead for these tensors because every row is 4-aligned at these dimensions. The November conclusion on this point stands.

Per-format instruction counts (per 32-value sub-block, source-counted with the SASS-calibrated primitives — `dot_u32_f4` / `sdot4_u8` = 12 instructions per 4 values in the non-FMA default, `iq4nl_lut4` = 12 per 4 values):

| format | instr / 32 values | instr/weight | sub-block bytes/weight | instr/byte |
|---|---|---|---|---|
| IQ4_NL | ~206 | 6.4 | 0.5625 | 11.4 |
| IQ3_S | ~160 | 5.0 | 0.4297 | 11.6 |
| IQ3_XXS | ~155 | 4.8 | 0.3828 | 12.5 |
| Q3_K | ~148 | 4.6 | 0.4297 | 10.7 |
| IQ2_XS | ~125 | 3.9 | 0.2891 | 13.5 |
| IQ2_S | ~118 | 3.7 | 0.3203 | 11.6 |
| **NVFP4 (measured)** | **181 / 16 = 362 / 32** | **11.3** | 0.5625 | **20.1** |

**The generic formats are not the instruction-heavy ones.** IQ4_NL needs 6.4 instr/weight to NVFP4's 11.3, and 11.4 instr/byte to NVFP4's 20.1. This is the opposite of the November framing ("generic = 4.0 instr/weight vs NVFP4 1.9"): that pair counted only the dot kernels, and the 1.9 figure is not what this binary's EXPA loop actually issues. The SASS says the specialised NVFP4 kernel is the *most* instruction-hungry per byte of any format in the build, and it is still the fastest, because nothing here is issue-bound.

Bound classification (38 SMs, 4 warp-issue/cycle, 1.70 GHz ⇒ **258 G warp-instr/s**; DRAM 448 GB/s ⇒ 336 GB/s at the ~75 pct sector efficiency these reads achieve):

| kernel | issue floor | byte floor (VRAM) | verdict |
|---|---|---|---|
| gate_up NVFP4 `<2>` | 510 M warp-instr = **1.98 ms** | 812 MB = 2.4 ms | neither; stream-bound |
| down NVFP4 `<4>` | 330 M = **1.28 ms** | 526 MB = 1.6 ms | neither; stream-bound |
| generic gate_up `<4,2>` (14 visits) | 84 M = **0.33 ms** | 221 MB = 0.66 ms | neither |
| generic down `<4,4>` (4 visits) | 17 M = **0.07 ms** | 48 MB = 0.14 ms | neither |

Whole expert path: **940.7 M warp-instructions ⇒ 3.64 ms issue floor; 1,607 MB ⇒ 4.78 ms at VRAM peak.** Measured deep token is 40.3-41.5 ms. The path runs at ~9 pct of issue capacity and ~9 pct of DRAM, so neither the instruction mix nor the register/occupancy numbers can be the binding constraint. The only thing that reproduces 40.3 ms is **bytes ÷ 40 GB/s**.

#### 3. Weighted ms/token

Per-token expert bytes, from the header's block sizes and the visit counts above (8 experts per visit):

| class | visits | MB/token | pct bytes | instr/weight | ms if issue-bound | ms at 40 GB/s (derived) |
|---|---|---|---|---|---|---|
| gate_up NVFP4 | 34 | 812.2 | 50.5 | 11.3 | 1.98 | 20.3 |
| down NVFP4 | 44 | 525.5 | 32.7 | 11.3 | 1.28 | 13.1 |
| gate_up IQ3_XXS | 7 | 113.8 | 7.1 | 4.8 | 0.17 | 2.85 |
| down IQ4_NL | 4 | 47.8 | 3.0 | 6.4 | 0.07 | 1.20 |
| gate_up IQ2_S | 3 | 40.8 | 2.5 | 3.7 | 0.057 | 1.02 |
| gate_up IQ3_S | 2 | 36.5 | 2.3 | 5.0 | 0.052 | 0.91 |
| gate_up Q3_K | 1 | 18.2 | 1.1 | 4.6 | 0.024 | 0.46 |
| gate_up IQ2_XS | 1 | 12.3 | 0.8 | 3.9 | 0.020 | 0.31 |
| **total** | 48 | **1,607.1** | 100 | — | **3.64** | **40.2** |

"ms at 40 GB/s" is the byte share of a 40.3 ms token; it assumes uniform transport cost per byte, which the aggregate figure forces (see the reconciliation below). Generic formats are 16.8 pct of the bytes ⇒ ~5.9 ms of the token, not the ~70 pct share the November lab estimate gave.

**Reconciliation with 40.3-41.5 ms.** 1,607 MB / 40.3 ms = **39.9 GB/s** aggregate, i.e. exactly the ~41 GB/s "effective stream rate" measured earlier (1.13-1.04 GB in 27.8 ms on the older, 384-pick accounting). The arithmetic closes only if the bytes do not all come from one place: `IK2_CCACHE=1` copies misses in, so a fraction of the picks is VRAM-resident and the rest crosses PCIe 4.0 ×16 (31.5 GB/s theoretical, ~25 GB/s practical). One equation, two rates:

| PCIe share of expert bytes | predicted token |
|---|---|
| 40 pct | 28.6 ms |
| 50 pct | 34.5 ms |
| **55 pct** | **37.5 ms** |
| **60 pct** | **40.5 ms** |
| 70 pct | 46.4 ms |

So **~55-60 pct of the 1.6 GB/token is being copied over the link**, and that is 34-38 ms of the 40.3. Two readings are possible and this audit cannot separate them without a counter the engine does not print (`serve/server.py:1709-1710` parses no expert hit/miss stat): either the tier's hit rate is low (~40 pct) on this 512 MB budget, or the 41 GB/s is a VRAM random-access limit and almost nothing is PCIe. The first is far more likely — 8 GB total, 512 MB of expert room, and a 24-layer × 128-expert working set of ~1.7 GB per token — but it is an inference, not a measurement, and the two readings imply very different follow-ups. **The one line that would settle it is bytes-copied per token, and it is not in the build.**

If instead the generic classes were paying the lab's 4.2× per-byte penalty, their 269 MB would cost ~24 ms and the total could not be 40.3 ms. So **the 4.2× generic penalty does not appear on the served Windows path** — at 40 GB/s the generic kernels have 6-16× instruction headroom over what the stream asks of them, and the aggregate rate leaves no room for a per-format penalty of that size. That number is a VRAM-resident microbenchmark property, not a served-path property.

#### 4. The three follow-ups, priced

**(a) Enable `IK2_EXPB` here — NO.** Committed (`c90ead2a`), inert without EXPA, and measured on this box at +0.8 pct shallow / flat deep. The SASS says why it cannot do better than flat: `experts_down_nvfp4b_kernel<4>` is REG **80** (6 blocks, 24 warps) against the plain kernel's REG **52** (9 blocks, 36 warps), and `..._nvfp4b_kernel<2>` is REG **84** (20 warps) against **63** (32 warps). On a latency/transport-bound box, a third fewer warps in flight is the wrong direction, and Step B's dots are `nvfp4_sub_dot_fma` — a different summation order, so it *also* spends the bit-exact identity that EXPA keeps. Expected: **0.0 ms, −0.2 ms risk.** Not worth a numeric change.

**(b) Step B's rows-inside-out on the generic formats (4 IQ4_NL down, 5 IQ3_XXS gate_up) — NO.** The lab's `_fmt` lost because it re-read `x` per row with no amortisation; the b-style inversion would fix that, and `row_dot_2` already amortises `x` across the gate/up pair anyway. But the inversion only removes instructions and LDS traffic, and the generic classes' entire issue floor is **0.39 ms** (84 M + 17 M warp-instructions) against **5.9 ms** of bytes. Even a perfect instruction count saves ≤0.2 ms, and an inversion would not touch the 269 MB. **Expected: 0.0-0.3 ms.** The lab verdict survives, for a stronger reason than it had then.

**(c) Load widening / ue4m3 scale LUT — NO, ≤0.4 ms total.** Three parts, all priced:
- *Hoist the ue4m3 mode out of the loop* (`IK2_E4LUT` is a `__constant__` read compiled as predication): 20 of 181 instructions in the down loop, 4 of 342 in gate_up ⇒ ~41 M warp-instructions ⇒ **0.16 ms**.
- *Widen the weight loads*: NVFP4 already fetches 9 B per 16 values with ~75 pct sector use; a per-lane 128-bit block read and shuffle would take that to ~100 pct, but it changes *sectors*, not bytes — nothing is saved over a copy engine that moves whole lines. **0.0-0.2 ms**, and only if the path is VRAM-sector-bound.
- *Kill the FP16 `x` re-decode in the down kernel* (32 `HADD2` per 16 values, re-done for each of 4 rows): ~18 pct of the down loop ⇒ 59 M warp-instructions ⇒ **0.23 ms**.
- Load widening for IQ2_S/IQ2_XS/IQ3_S/Q3_K (the November item, "0.2-0.4 combined"): unchanged and still not worth 3-4 days — those formats are 4.8 pct of the bytes.

#### 5. Verdict

**Instruction-level headroom in the expert path on this box is closed.** The whole path issues 940.7 M warp-instructions per token — 3.64 ms at 258 G/s — and moves 1,607 MB, which at the measured 40 GB/s is 40.2 ms. Any change that only removes instructions, registers or predicated-off work is buying against a 3.6 ms budget that is already 11× slack. Summing the best case of everything in (a), (b) and (c): **≤0.6 ms/token, i.e. below the 1 ms bar and below this box's run-to-run spread.** Nothing in that set touches the 1.6 GB.

What *is* worth ≥1 ms is bytes and where they come from: at the 55-60 pct PCIe share that the arithmetic requires, **each 100 MB/token moved from the link into VRAM is worth 100/25 − 100/336 = 3.7 ms**, so ~11 ms sits in 300 MB of extra residency. I would not build that as a kernel change. I would build, first, the one-line counter that makes the diagnosis measurable — bytes copied and experts hit/miss per token, printed beside the existing per-request line — because the entire ≥1 ms case rests on an inferred 55-60 pct PCIe share that no number in the build currently reports. Second, and only if the counter confirms it, a residency change (the tier is 512 MB because 64 MB was the exit-3 stall and the card is at zero headroom); the arithmetic says a 768 MB-1 GB tier is worth 8-15 ms/token, which is 20-35 pct, and it is the only item on this list of that size. Third, the occupancy fix for `experts_down_kernel<4,4>` (142 → 118 regs, 3 → 4 blocks, 12 → 16 warps) is already in the tree as `experts_down_kernel_lb4`, behind `IK2_DOWNREG=1` (`ik2_kernels.cu:7834-7846`), which is off in the live env; turning it on costs one env key and is worth **0.1-0.15 ms** if the IQ4_NL path is latency-limited at 12 warps — noise, but free.

Explicitly: the 3.64 ms issue floor, the 1,607 MB, the 40.2 ms byte figure and the per-class ms column are **arithmetic on measured inputs** (SASS instruction counts, header block sizes, visit counts). The 55-60 pct PCIe share is an **inference from the two-rate reconciliation** and is the one number a single instrumented run would overturn or confirm. If it turns out the bytes are all VRAM-resident and 40 GB/s is a random-access ceiling, then the byte floor is not 448 GB/s but ~40, the expert path is worth ~35 ms of layout work (coalescing the 4-lane-per-block NVFP4 reads into full 128-B lines), and the verdict inverts — which is exactly why the counter comes before the kernel.

*State:* `src/`, `tests/`, `cmake/` untouched; `git status --short -- src tests cmake` empty. No build, no engine, no config edit, no push. Records: this section; ledger row `win-expert-audit-2`.

### Expert GEMV: the instruction count is the limit, not the link (2026-12-02)

Follow-up to the re-audit above. **That audit's transport conclusion was wrong**, and the correction is in this section's first paragraph, because the two mechanisms it then priced are the ones built here. Read-only on the lab (not contacted), live config untouched (`maya-inkling-2-mini.json`, md5 `B745DBD467556E262B009AE45C0A1BE8`), `src/` left exactly as it was found.

**The correction (measured, the engine's own counters).** The previous section's "~55-60 pct of expert bytes cross PCIe" was an inference from a 40 GB/s aggregate that came from the lab, where it had conflated instruction-bound behaviour with bandwidth. On this box the engine prints the split, and it says the opposite:

```
offload: 375 of 3072 experts in VRAM (1.5 GiB), the rest fetched ...
generation: 255 tokens in 7.60 s (33.53 tok/s); cache 89986 hits, 7364 misses in it
```

**28.9 misses/token = 7.5 pct of the 384 picks**; at ~3.8 MiB an expert that is **~110 MB/token over the link ≈ 4 GB/s** — PCIe 4.0 x16 has ~25 GB/s and is 16-20 pct used. The 1,607 MB/token is real but it is the *resident* picks' read volume (355 picks × ~4.5 MB) from VRAM/pinned memory: at 29.8 ms/token that is **54 GB/s, 12 pct of the 448 GB/s peak**. So the expert GEMVs are neither bandwidth- nor link-bound, and the instruction count is what was left to attack.

This audit's own runs repeat the measurement (same env as the speed arms below, `IK2_CPU_FRAC=0.5`): **33.8-39.7 misses/token, 151-178 MB/token, 5.0-5.7 GB/s of PCIe** at 27.3 ms (shallow) and 34.3 ms (54k). The link stays over 75 pct idle in every arm.

#### 1. What was built (`IK2_EXPC`, default OFF)

Two mechanisms in `experts_down_nvfp4_kernel<4>`, both from the SASS of this binary:

1. **The activation decoded once for the warp's rows.** `u32_to_f2` of the same 16 halves ran `ROWS` (4) times — 32 `HADD2.F32` a 16-value sub-block, 18 pct of the loop. The loop is turned inside out over the warp's four rows so a lane converts its 16 values once and every row reuses them; `keep_reg()` (an empty `asm volatile("" : "+f")`) pins them, because a first cut without it had ptxas rematerialising the conversion inside each row body (20 a row, 575 instructions — i.e. the compiler was already hoisting and the barrier changed nothing, so the simple form is what stands).
2. **The ue4m3 scale chosen at compile time.** `ue4m3x()` was `g_e4lut ? c_e4m3[x] : ue4m3(x)` on a `__constant__`, which ptxas compiles as **predication**: both sides issue, so ~20 instructions a sub-block were dead work at `IK2_E4LUT=1`. The choice is now a template parameter (`LUT`), so exactly one path is in the instruction stream; the LUT side reads the table `set_e4lut()` fills from `ue4m3()` itself, which the kernel test already asserts is bit-equal over all 256 entries.

A third variant was tried and discarded: staging the decoded activation in shared (16 floats + 4 pad a sub-block, so lane *l*'s float4s land on bank groups eight apart and `LDS.128` is conflict-free). It is *worse* on both axes — 149 instructions a row against 143.75, and REG 60 for 8 blocks/SM against 56 for 9 — so the register form is the one measured.

Dispatch: `ik2_kernels.cu:8391` area — `expb_on()` still wins, then `expc_on()` picks `experts_down_nvfp4_exc_kernel<kExpaRowsDown, true|false>` by `g_e4lut_host`, else the kernel above, unchanged. Gate `IK2_EXPC` read once (a `static` lambda, as `IK2_EXPA`/`IK2_EXPB`). Banner in `ik2_main.cu` next to Step B's. Diff kept at `hill-climb/expc-null.patch`.

#### 2. SASS re-count (`-res-usage` and `-sass`, sm_86)

| kernel | REG | STACK | blocks/SM (warps) | instr / 16 values | instr/weight |
|---|---|---|---|---|---|
| `experts_down_nvfp4_kernel<4>` (OFF) | 52 | 0 | 9 (36, 75 pct) | **181** | **11.31** |
| `experts_down_nvfp4_exc_kernel<4,true>` (ON) | 56 | 0 | 9 (36, 75 pct) | **143.75** (575 / 4 rows) | **8.98** |
| `experts_down_nvfp4_exc_kernel<4,false>` (ON, no LUT) | 56 | 0 | 9 (36, 75 pct) | 143.75 | 8.98 |
| shared-staging variant (discarded) | 60 | 0 | 8 (32, 67 pct) | 149.0 | 9.31 |

**−20.6 pct instructions, −8 registers of headroom used, same 9 blocks and same 36 warps.** The mix, hot loop, `HADD2.F32` separated out:

| | OFF (181) | ON (143.75) |
|---|---|---|
| FFMA | 25 | 25.0 |
| FMUL/FADD | 15 | 13.0 |
| `HADD2.F32` — activation | **16** | **4.0** (16 per 4 rows) |
| `HADD2.F32` — weight e2m1 decode | 16 | 16.0 |
| LOP3 | 40 | 33.5 |
| SHF | 13 | 12.0 |
| PRMT | 8 | 8.0 |
| IALU (IADD3/IMAD/LEA) | 30 | 22.0 |
| LDG.32 | 3 | 3.0 |
| LDG.128 | 2 | 0.5 (2 per 4 rows) |
| LDC (the ue4m3 scale) | 1 | 1.0 |
| ISETP / CTRL / MOV | 11 | 8.0 |
| *predicated `@!P`, dead work* | **20** | **2.0** |

Both mechanisms landed where the audit said they were: the activation's 16 `HADD2` a sub-block fell to 4 (amortised over the four rows), and the 20 predicated instructions fell to 2.

#### 3. Numeric: bit-exact, 0 positions moved

`--score @<gate65[:32]> --chunk 1` (`IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0`, `IK2_POP_OUT` set, `IK2_XGLOBAL` unset, `IK2_E4LUT=1`, `IK2_EXPA=1`), both arms on the same binary:

| arm | NLL | PPL | mean ǀΔlpǀ | max ǀΔlpǀ | top-1 flips |
|---|---|---|---|---|---|
| `IK2_EXPC` unset | 4.761659 | 116.9398 | — | — | — |
| `IK2_EXPC=1` | 4.761659 | 116.9398 | **0.000000000** | **0.000000000** | **0 of 31** |

The 31 `score pos=` lines are byte-identical between arms, which is the proof the loop inversion and the template LUT are order-preserving rather than an assertion that they are.

Default-off identity, exact: greedy 40 @ `labport\gate65.txt` ids sha256 (space) **`7c90ec2168efe339cd79fde6bb012cf5602f91a6b667098d0af4bacad5c121f8`**, `--score` **NLL 4.761659 / PPL 116.9398**. Both re-checked after the revert below, on the rebuilt binary, so the shipped tree still reproduces them. (The historical payload digest `c5451eb3...` came from a harness not in the tree; under any serialisation I can reconstruct from the CLI the digest is `0529f73714209e51` (records joined without separators) and it is identical in both arms. The NLL, the PPL and the greedy id sha are exact, which is what pins the payload.)

#### 4. Speed

Live env (`IK2_EXPA=1 IK2_PROMOTE=1 IK2_ROOM_MB=512 IK2_CPU_FRAC=0.5 IK2_XGLOBAL=1 IK2_E4LUT=1 IK2_KVLEND=1 IK2_AT2S=1`), CLI, one warm-up run an arm before the rounds, arms alternating order every round.

**Shallow, 65-id prompt, `--gen 256`** — two independent batches because the first was inside the noise:

| batch | arm | tok/s (all rounds) | median tok/s | median ms/token | median paired Δ |
|---|---|---|---|---|---|
| A, 8 rounds | OFF | 36.50 36.84 36.45 35.91 36.31 36.49 36.73 36.50 | 36.495 | 27.40 | — |
| | ON | 37.05 37.22 36.26 36.85 36.53 36.82 36.46 37.66 | 36.835 | 27.15 | **+0.97 pct** |
| B, 10 rounds | OFF | 36.12 36.33 36.69 36.36 35.90 36.46 36.65 36.58 36.62 35.89 | 36.410 | 27.47 | — |
| | ON | 36.33 36.43 36.61 36.77 36.46 36.91 36.98 36.88 36.43 36.72 | 36.665 | 27.27 | **+0.86 pct** |

Balanced read across both batches: **+0.70 pct and +0.93 pct (unpaired medians), +0.86 pct and +0.97 pct (median of pairs)**; 14 of the 18 pairs positive. **The shallow effect is 0.7-0.97 pct, not >= 1.0.** The spread is +0.28 to +2.31 pct with four negative pairs (-0.22, -0.52, -0.52, -0.74), so this is a real but small effect sitting on the box's noise floor.

**Deep, 54,000-id prompt, `--gen 128`, 3 v 3:**

| arm | tok/s | median | ms/token |
|---|---|---|---|
| OFF | 28.87 / 28.97 / 29.01 | 28.97 | 34.52 |
| ON | 29.16 / 29.18 / 29.20 | 29.18 | 34.27 |

**+0.72 pct, −0.25 ms/token**, and here the effect is tight: every pair is +0.66 to +0.79 pct, because the deep run has far less variance than the shallow one.

#### 5. Byte accounting, from the same runs

| | misses/token | MB/token over PCIe | GB/s of link (of ~25) |
|---|---|---|---|
| shallow OFF | 35.1 39.7 35.3 38.4 36.4 33.8 34.1 35.4 37.0 35.7 | 151-178 | 5.5-6.5 |
| shallow ON | 38.8 38.6 37.3 38.2 37.6 33.8 32.4 36.8 35.8 36.9 | 145-174 | 5.4-6.3 |
| deep OFF | 38.3 38.8 39.4 | 172-177 | 5.0-5.1 |
| deep ON | 38.6 39.3 38.8 | 173-176 | 5.0-5.1 |

At 4.48 MB a fetched expert (2.99 MB gate_up + 1.49 MB down). The link is at **20-26 pct of a Gen4 x16** in every arm, and the ON arm does not change it (it cannot — the kernels' bytes are identical). The transport question is settled on the record: **the link is idle; the expert read volume from VRAM/pinned memory is the 54 GB/s side of the ledger.**

#### 6. Verdict: the mechanisms are right, the effect is 0.72-0.97 pct, so the code is reverted

Both mechanisms are exactly what the SASS said they were — −20.6 pct instructions, −8 registers, −18 of 20 predicated instructions, bit-exact to 0 of 31 positions — and together they buy **0.25-0.26 ms/token at both prompt depths, i.e. +0.7 to +0.97 pct**, under the 1.0 pct bar. Per the brief's rule the code is **reverted**: `src/ik2/ik2_kernels.cu` and `src/ik2/ik2_main.cu` are back to `97415ace`'s content, `build\Release\maya-ik2.exe` is rebuilt from them (10,881,024 B, the pre-change size; the pre-change binary is kept at `build\Release\maya-ik2.pre-expc.exe`), `ik2_kernels_test` all passed with `IK2_EXPC` unset and set, on both the EXPC binary and the rebuilt one, and the reverted binary re-passes greedy `7c90ec21...` / NLL 4.761659. The full diff is preserved at `hill-climb/expc-null.patch` so re-enabling it is one `git apply`.

What that measurement buys is calibration, and it is worth more than the 0.9 pct:

- **The down kernel's issue floor is 1.28 ms of a 27-34 ms token.** Even a *perfect* down kernel — zero instructions — could not reach 1 pct at 34 ms. The 20.6 pct cut converted at 0.25 ms, which is precisely what `1.28 ms × 20.6 pct` predicts, so instruction count still converts one-for-one. But there is nothing there to win: the whole expert path's issue floor is 3.64 ms and both NVFP4 kernels are already at 8.98-10.7 instr/weight, with 16 of those instructions per sub-block being the e2m1 weight decode and 16 the FFMAs that are the arithmetic.
- **The gate_up kernel is the bigger half and was not touched.** 510 M of the 941 M warp-instructions (54 pct against down's 35 pct), 342 instructions per 32 values. Its activation is already F32 (no `u32_to_f2`, so mechanism 1 has nothing to hoist there) and it has only 4 predicated instructions (mechanism 2 is worth 1.2 pct of that loop). A next step there would have to be structural — the swiglu and the 79 LOP3 of e2m1 unpacking — not the two cheap wins, and it would still be priced against a 1.9 ms floor.
- **Neither the link nor the instruction count explains the token.** 1,607 MB of expert reads at 54 GB/s is ~30 ms, the issue floor is 3.6 ms, and the measured token is 27-34 ms. Whatever sets the rate is the GEMV's *achieved* 54 GB/s — 12 pct of peak, from 9-36 warps of dependent 36-byte-block reads — i.e. memory-level parallelism and access shape, not instructions and not the link. That is the only remaining >= 1 ms item in the expert path, and it is a different piece of work from either of these two.

#### Expert GEMV STEP 0: the 54 GB/s was an accounting artefact, and the pattern is flat (2026-12-02, Windows)

STEP 0 only - hypothesis test, nothing built, nothing shipped, `src/` untouched. The lever this was supposed to be (more loads in flight, a wider access shape) is not there, and the reason is that the premise's headline number was wrong.

**The 54 GB/s was expert bytes divided by the whole token.** 1,607 MB / 29.7 ms assumes the expert reads are the only thing running. They are not. Measured directly by ablation - the two expert launches removed from the T = 1 path, everything else in the layer left alone, live env, 65-id prompt, `--gen 256 --eos 1000000`, 4 interleaved rounds:

| arm | tok/s | ms/token |
|---|---|---|
| control | 35.20 / 36.39 / 36.72 | 28.41 / 27.48 / 27.23 |
| **both expert launches removed** | 49.95 / 52.84 / 51.24 | 20.02 / 18.93 / 19.52 |

**The two expert kernels cost 7.96 ms/token (median; 8.22 ms mean of the three pairs) - 29 pct of a 27.5 ms token, not 100 pct of a 29.7 ms one.** 1,607 MB / 7.96 ms = **202 GB/s, 45 pct of the 448 GB/s peak**, against the 54 GB/s (12 pct) the audit carried. The remaining 19.5 ms of the token is everything else - attention, the head, the combine, the launches - and that is where the other 71 pct of the time is.

**Is it an MLP limit? No: bandwidth is flat as independent loads in flight rise.** A probe that reproduces the exact shape (a lane owns a 16-value sub-block, four sub-blocks share one 36-byte block, so a warp's 32 lanes walk 8 consecutive blocks at a 36-byte stride), 512 MB in VRAM, 36 warps/SM (the kernel's own occupancy), total bytes held constant so the ILP levels are comparable:

| shape | ILP | ms | GB/s (36 B/blk) | pct of 448 |
|---|---|---|---|---|
| narrow, the shipped 3 x u32 | 1 | 1.273 | **421.6** | 94.1 |
| | 2 | 1.271 | 422.4 | 94.3 |
| | 4 | 1.305 | 411.3 | 91.8 |
| | 8 | 1.388 | 386.7 | 86.3 |
| wide, V1's 48-B aligned window | 1 | 1.268 | 423.3 | 94.5 |
| | 2 | 1.268 | 423.3 | 94.5 |
| | 4 | 1.286 | 417.5 | 93.2 |
| narrow at 8 warps/SM | 1 / 2 / 4 / 8 | 1.29-1.27 | 415.1 / 421.5 / 423.2 / 422.1 | 93-94 |
| dense coalesced float4 stream, same occupancy | - | 1.27-1.35 | 398-421 | 89-94 |

**Flat within ±3 pct from ILP 1 to 8, and flat from 8 warps/SM to 36.** The 36-byte stride pattern saturates DRAM at **94 pct of peak with a single dependent load chain**, and it does so at a quarter of the occupancy. There is no outstanding-load shortage to fix, so V2 (a second address stream per warp) and V3 (prefetch depth 2 across sub-blocks) have nothing to buy - the ILP sweep *is* that experiment. V1 is neutral by construction: the 48-byte window adds 12 bytes per block that land in the same 32-byte sectors the narrow pattern already requests (the wall time is identical, 1.268 against 1.273 ms, while "traffic" reads 564 GB/s against 421), so a wider load changes neither transactions nor bytes - it only moves bytes that were already being fetched.

**Why the kernels are at 202 GB/s when the pattern alone does 421.** They are between two ceilings, and the instruction one is the binding one: the down kernel issues 143.75 warp-instructions per 288 B (2.0 B per warp-instruction ⇒ 517 GB/s at 258 G instr/s), gate_up 342 per 576 B (1.68 B/instr ⇒ 434 GB/s). 202 GB/s is 40-47 pct of that - the normal mixed load-and-arithmetic regime - and the EXPC round already showed the instruction term converts one-for-one (20.6 pct fewer instructions in the down kernel = 0.26 ms, exactly its 1.28 ms issue floor times 20.6 pct). So the expert path is neither memory-limited nor MLP-limited; it is at its arithmetic, and the arithmetic is at 8.98-10.7 instr/weight with 16 of those per sub-block being the e2m1 decode and 16 the FFMAs.

**Verdict: STOP, per STEP 0's own rule.** The ladder (V1 aligned 48-B window, V2 two address streams, V3 prefetch depth 2) prices at zero, because the hypothesis it was written against - 54 GB/s, 12 pct of peak, latency-bound - is not true of this box. Nothing was built, no `IK2_EXPD` gate exists, the tree is at `eda57f17`, and `build\Release\maya-ik2.exe` is rebuilt to 10,881,024 B with the pre-change copy at `maya-ik2.pre-expd.exe`; identity re-checked on it (greedy `7c90ec21…`, NLL 4.761659 / PPL 116.9398) and `ik2_kernels_test` all passed with `IK2_EXPD` unset and set. Probe source kept at `hill-climb/expd-probe.cu`.

What this changes for the next piece of work: **the expert GEMVs are 8.0 ms and 29 pct of the token, already at 202 GB/s.** The 19.5 ms that is not expert weights is now the only place a >= 1 ms win can come from on this box, and the audit trail says what is in it - the head (2.2-3.3 ms), the combine and conv, the 96 launches a token, and the attention at depth. Two caveats on the 7.96 ms, stated rather than buried: the ablated arm runs on stale activations, so its downstream kernels may be marginally faster or slower than a real token's (the sign of that error is unknown, but the ablated arm is the faster one, so 7.96 ms is if anything an upper bound on the expert cost, which pushes 202 GB/s up, not down); and the probe reads a synthetic 512 MB VRAM buffer, so it is the pattern's ceiling, not the kernel's achieved rate against the staging pools.

#### The non-expert 19.5 ms: ablation table

Measured on this box the same way the expert cost was: one temporary bitmask (`IK2_ABL`), one bit a group, the group's launches removed and everything else in the visit left running, 3 interleaved rounds an arm, arm order rotated each round. Temporary patch reverted in full (grep for `IK2_ABL`/`kAbl` over `src/` returns 0), `src` clean, exe rebuilt to 10,881,024 B, identity and tests re-verified on it.

**The box was ~11 pct slower in this session than when the 19.5 ms baseline was taken** (control median 32.33 tok/s = **30.93 ms/token** here, against 27.4 then; the same slowdown shows in the deep control, 39.41 against 34.3). Every figure below is from this session's runs, so the column closes against *this* control; the ratios are what transfer.

| group (ablation) | tok/s median | ms/token | Δ ms | pct of control |
|---|---|---|---|---|
| **control** (`IK2_ABL` unset) | 32.33 | **30.93** | — | 100 |
| expert kernels (both launches) | 45.07 | 22.19 | **8.74** | 28.3 |
| LM head GEMV (`mv1(M.out_w)`, 200k rows) | 39.17 | 25.53 | **5.40** | 17.5 |
| dense projections (q, k, v, r, gate, wo; `matmul`→`mv1`→`mv_q8p`, 48 visits) | 36.50 | 27.40 | **3.53** | 11.4 |
| combine + short conv + residual (`moe_combine_conv`) | 35.54 | 28.14 | **2.79** | 9.0 |
| attention decode (`attn_decode_fp8`, nk = 65) | 34.28 | 29.17 | **1.76** | 5.7 |
| **remainder** (routing round trip + router GEMM, the norms/`attn_res`, embed, sampler, ~96 launches, the host's placement work) | — | 8.71 | **8.71** | 28.2 |

**Deep, 54,000 ids, `--gen 128`, 1 v 1:** control 39.37 / 39.45 ms, attention decode removed 30.00 / 29.68 ms → **9.57 ms/token at depth (24.3 pct)**, against 1.76 ms at nk = 65. That is the whole of the shallow-to-deep growth: the deep control is 8.48 ms above the shallow one and attention alone is 7.81 of it.

Per byte, at each arm's own traffic:

| term | bytes/token | ms | GB/s | note |
|---|---|---|---|---|
| experts | 1,607 MB | 8.74 | **184** | arithmetic-bound (SASS: 8.98-10.7 instr/weight, 1.28 ms issue floor for down) |
| LM head | ~318 MB (Q5_K, 200,058 rows) | 5.40 | **59** | same `mv1` code path as the projections, which do 260 |
| dense projections | ~918 MB (q8 blocks, 48 visits) | 3.53 | **260** | 58 pct of peak — at the practical roofline |
| attention, nk=65 | ~6 MB | 1.76 | 3.6 | latency-bound at short nk, not bandwidth |
| attention, nk=54k | ~0.97 GB of fp8 K/V | 9.57 | **~100** | grows linearly with context |

**Two arms could not be measured and are not in the table.** `route` + its D2H (arm 8) crashes: the route kernel writes `W.inv` / `W.tok` / `W.wt`, which `moe_combine_f32` indexes `W.y32` with, and the per-visit `cudaStreamSynchronize` is also what stops the host outrunning the pinned pack ring (4 slots) — removing it produced an illegal access, not a measurement. Removing the whole round trip once gave 10.7 ms, but only by letting 48 visits of the pipeline run ahead of the host, i.e. by breaking the dependency rather than measuring it; that number is the ceiling on what a device-side route could hide, not the routing's cost. Its cost is inside the 8.71 ms remainder, and the engine's own DROUTE instrumentation from an earlier round put the host's orchestration at 45 us/visit ≈ 2.2 ms/token. `attention prep` was folded into the attention arm (it must stay: it writes the K/V cache).

#### What the ranking says to build next

**The head, then attention at depth.** The head is the one clear defect in the table: 5.40 ms for ~318 MB is **59 GB/s**, while the dense projections — literally the same `matmul` → `mv1` path, the same 48 visits, a different weight format — do **260 GB/s** on 918 MB. That is 4.4x below its own code path's roofline, so it is a format/kernel mismatch (Q5_K rows through `mv_blocks`), not a physics limit; it is also the term the earlier vocab-subset study only half-priced, because removing half the rows halves the bytes but leaves the per-byte rate at 59. The experts (8.74 ms, 184 GB/s) are closed — SASS at 8.98-10.7 instr/weight on a 1.28 ms issue floor for the down kernel, and the EXPC round showed every instruction removed converts at exactly its issue share, so there is nothing there but arithmetic. The dense projections are **already at a roofline** (260 GB/s, 58 pct of peak on a strided q8 GEMV) — leave them alone, and treat any future claim about them as suspect. Two things to keep on the watch list rather than build now: the **remainder** is 8.71 ms (28 pct) and is the largest un-attributed block, so a device-side routing round trip is worth scoping with the DROUTE counters before it is worth building; and **attention at depth** is 9.57 ms at 54k (24 pct) and grows ~0.18 ms per 1,000 tokens — at 128k it would be ~23 ms and the biggest term in the token by far, which makes it the structural project after the head, not before it.

#### The LM head: 2.2 ms or 5.4 ms?

Three numbers disagreed: 2.16-3.29 ms from the earlier `IK2_HEADPROF` round, **5.40 ms** from last session's ablation, and `IK2_HEADQ` flat against a head that the lab measured 35 pct faster. Measured properly, in one window, against controls: **the head is 2.44 ms, and the ablation was inflated by a confound this box keeps producing.**

**Direct instrument.** cudaEvent ring round the head's GEMV and round the whole head block (norm, GEMV, argmax, D2H, sync), flushed in a static destructor, `IK2_HEADPROF2`, default off, reverted (0 hits for the marker in `src/`). 256 tokens a run, so 256 calls:

| arm | calls | GEMV ms/call | head block ms/call |
|---|---|---|---|
| `IK2_HEADQ` unset | 6 runs | 2.430 / 2.436 / 2.438 / 2.451 / 2.456 / 2.458 → **median 2.444** | 2.500-2.548 → 2.525 |
| `IK2_HEADQ=1` | 6 runs | 2.353 / 2.363 / 2.380 / 2.380 / 2.385 / 2.389 → **median 2.380** | 2.434-2.500 → 2.458 |

Every ON run sits below every OFF run: the two kernels separate cleanly, and the block is 2.525 against 2.444 — the argmax + 4-byte D2H + stream sync cost **0.08 ms**, not the 4-5 ms a serialisation story would need. **The head is 2.44 ms of a 31.3 ms shallow token, 7.8 pct.** At the 54k prompt, in the same campaign (the box's clocks stepped up after run 3; both arms are reported inside one regime): GEMV 2.067 / 2.068 (OFF) against 2.046 / 2.047 (ON), i.e. ~2.07 ms of a 35.1 ms token, 5.9 pct.

**Bytes and rate, from the tensor metadata rather than memory.** `output.weight` is `[2304, 201024] Q5_K`; Q5_K is 176 B a 256-value block, so a row is 9 x 176 = 1,584 B and a call reads 201,024 x 1,584 = **318.42 MB**. At 2.444 ms that is **130.3 GB/s** (133.8 with HEADQ); at the deep window's faster clock, 154 GB/s. So the head is **2.0x below** the 260 GB/s the dense projections reach on the same `matmul` -> `mv1` path — not the 4.4x the last section claimed, and 2.44 ms is not 5.40 ms.

**Why the ablation read 5.40.** Ablating the head does not just remove 2.44 ms of GPU work: it changes the token that is sampled, hence the expert routing, hence the cache locality. The ablated arm of that campaign ran **2,605 misses against the control's 8,867** over the same 255 tokens — a third of the misses, because it was picking different experts. A delta measured that way is an upper bound contaminated by residency, not just by stale activations as I wrote at the time. The same caveat applies to the rest of that table (`experts` 8.74 was re-measured at 8.73 in a run with 2,937 misses, so it too rode a different route); **the ablation column is a ranking, not a set of costs** — this instrument is the cost.

**`IK2_HEADQ` reproduces as flat, and for the right reason.** 2.444 -> 2.380 ms is **0.064 ms/token** (2.6 pct of the head, 0.2 pct of the token) shallow, and 0.021 ms at depth. The wall agrees: 31.30 -> 31.12 ms shallow (paired median +0.90 pct, 4 of 6 pairs positive, which is this box's noise floor), and deep 35.29 / 35.05 ms — inside the clock step that happened mid-campaign. The "35 pct on the lab" does not transfer: on this box the second kernel changes the head by 2.6 pct, so the wall cannot see it. Both kernels' resource usage, from `cuobjdump -res-usage`: `mv_blocks_kernel<8,2>` REG 64 / 16 B stack, `mv_blocks_q5k_head_kernel<8,2>` REG 71 / 0 stack, both 12,564 blocks of 256 threads — and the launch print confirms `mv_blocks: N 201024 K 2304 type 13 -> mv_blocks_kernel<8,2>` and `type Q5_K -> mv_blocks_q5k_head_kernel<8,2>` respectively, so the arm really is the kernel it claims.

**Verdict: the head is 2.44 ms, the ablation's 5.40 ms is superseded, and a new Q5_K kernel is not worth 1-3 days.** The head is 7.8 pct of a shallow token at 130 GB/s; the ceiling for a perfect head kernel — the same 260 GB/s the projections get — is 1.22 ms, i.e. **at most 1.2 ms/token**, and the one already-written attempt at that shape captures 0.064 of it. That gap is not a load-shape defect (HEADQ *is* the coalesced 4-rows-a-warp shape and it moves 2.6 pct), it is the Q5_K decode's arithmetic: the same ~4 instructions per weight that make the generic expert formats 2x the specialising kernel's per byte. Against the other terms re-measured this session — experts 8.74, attention 9.57 at depth — 1.2 ms of theoretical head room with 0.06 demonstrated does not earn a build; if the owner wants it anyway, the honest first step is the vocab subset already priced at ~1.1 ms, which removes rows rather than fighting the format.

#### The decode token, attributed by instrument (not ablation)

No ablation this round. Eight cudaEvent rings, one a launch group, recorded on `g_s`, drained by `cudaEventQuery` when a slot comes round again and by one device sync at exit — no in-loop synchronisation, so the run is the normal one. `IK2_TOKPROF`, default off, reverted (0 marker hits in `src/`). One visit in eight is bracketed, its offset rotating with the token, so the event load is an eighth of the launches and 235 measured tokens cover every visit index; the totals are scaled back up by 8. The first 20 tokens are discarded.

**The instrument's own cost, measured by bracketing controls either side:** shallow control 35.23 / 35.58 then 35.19 tok/s (28.39 ms), instrumented 34.58 (28.92 ms) — **+0.53 ms, 1.9 pct**; deep control 27.55 / 27.96 (36.03 ms), instrumented 26.95 (37.11 ms) — +1.08 ms, 3.0 pct. Closure is against the instrumented run's own wall, so the instrument is inside the residual, not the groups.

**Calibration check, and it passes.** The head reads **2.08 ms shallow / 2.20 ms deep** here against 2.44 ms measured directly in the previous (slower) window; the ratio of the two boxes' tokens is 28.4/31.3 = 0.91, and 2.44 x 0.91 = 2.22. The instrument reproduces the known number, so the rest of the column can be trusted.

| group (bracketed launches) | shallow ms | shallow pct | deep ms | deep pct |
|---|---|---|---|---|
| experts — gate_up + down, both parts of the visit | **7.78** | 26.9 | **7.97** | 21.5 |
| attention — `prep_qkv_r_fp8` + `attn_decode_fp8` + `gate_mul` | 2.12 | 7.3 | **9.43** | **25.4** |
| dense projections — q/k/v/r/gate + wo + the k/v shortconv + conv_rec | **6.33** | 21.9 | 6.41 | 17.3 |
| routing — router GEMM + `route` + its D2H + the wait | **3.13** | 10.8 | 3.19 | 8.6 |
| norms — the attn-input and MoE-input `attn_res_rms_f16`/`loop_gates` | 2.20 | 7.6 | 2.26 | 6.1 |
| LM head — `mv1(out_w)` + argmax + D2H + sync | 2.08 | 7.2 | 2.20 | 5.9 |
| combine + residual — `moe_combine_conv` / `combine_f32`+`conv4_res` | 0.87 | 3.0 | 0.85 | 2.3 |
| embed — `rms(embd)` + pos | 0.03 | 0.1 | 0.04 | 0.1 |
| **sum of the groups** | **24.52** | 84.8 | **32.34** | 87.1 |
| **residual** (wall − sum): launch gaps, the CPU lane's join, the sampler, the CLI | **4.40** | 15.2 | **4.77** | 12.9 |
| wall (instrumented run) | 28.92 | 100 | 37.11 | 100 |

Per-byte, with the traffic each group actually moves:

| group | bytes/token | shallow GB/s | deep GB/s | roofline |
|---|---|---|---|---|
| experts | 1,607 MB | 207 | 202 | instruction-bound (8.98-10.7 instr/weight; the shape alone reaches 421) |
| projections, GEMV part | ~918 MB | ~145 as bracketed | ~143 | 260 measured on the same path — so the block is carrying ~2.8 ms of shortconv/conv_rec launches beside the GEMVs |
| head | 318.42 MB | 153 | 145 | 260 on `mv1` |
| attention | 6 MB shallow / ~0.97 GB deep | latency | **103** | 421 (the pattern's measured ceiling) |
| routing | ~1 KB a visit | — | — | **65 us a visit**, no bandwidth term at all |
| norms, combine, embed | ~5 MB | — | — | 48-192 launches, launch-bound |

**What the table says.** At the shallow token the two largest rows are the ones already known to be at their limits — the experts (7.78 ms at 207 GB/s, instruction-bound: the EXPC round showed a 20.6 pct instruction cut converts at exactly its issue share and nothing more, and the access pattern alone sustains 421 GB/s) and the projection GEMVs (~3.5 ms of the 6.33 at ~260 GB/s, which is the practical ceiling for a strided q8 GEMV). **The largest cost in the table that is not at any roofline is routing: 3.13 ms a token, 65 us a visit, for a round trip whose payload is about a kilobyte** — it is a host dependency, not work, and it is 11 pct of the shallow token. At the 54k prompt the picture changes completely: **attention is 9.43 ms (25.4 pct), the largest single row, at ~103 GB/s against the 421 GB/s the same access pattern reaches in isolation, and it grows ~0.18 ms per 1,000 tokens** (2.1 ms at 65 ids, 9.4 at 54k) — so at the owner's 100k prompts it is ~18 ms and nothing else is close. If one project is to be picked: the attention's 4x gap to its own pattern is the only large row that is both off a roofline and growing, and routing is the cheapest 3 ms in the table if the round trip can be moved to the device.

*Method note for the next round:* the first cut of this instrument recorded its events on stream 0 while the kernels run on `g_s`, which reported 46.7 ms of groups against a 35.9 ms wall and would have been read as a finding. Two things catch that: the head's calibration check (it read 2.16 against a known 2.2-2.4, only by luck of the gap structure) and the sum exceeding the wall. Check both before believing a column.

#### AT4 on Windows: the decode attention the box never ran

`IK2_AT4` is in the tree (`attn_split_at4_kernel`, merged `c4c2fa19`) and enabled on the lab, but the Windows config names only `IK2_AT2S`, so this box had never run it at decode. Measured here: it fires, and it is **1.35 ms slower**, not faster.

**1. The guard, proven rather than assumed.** `attn_split_launch` (`ik2_kernels.cu:8483-8504`) takes AT4 only on `!kv4 && !kv4k && at4_on() && H % Hkv == 0 && R in [1, kSpHeadMax=4] && d_rel <= kSpDRelMax=32 && window >= (1<<30) && nk >= 1024`. With the live geometry H=24, Hkv=8, d_rel=16 that reduces to "a full layer at nk >= 1024", and a temporary print in the branch reports what actually launched:

```
attention: the full layers' decode split, a lane a key (IK2_AT4), nk >= 1024
at4: LAUNCHED attn_split_at4_kernel<KV,3> H 24 Hkv 8 R 3 nk 54001 P 128 nq 1
```

At the 65-id prompt it cannot fire at all (nk = 65 < 1024), which is why the shallow A/B is a no-op, and is itself a check on the guard.

**2. Wall, same window, rotated and interleaved.**

| | OFF | ON | Δ |
|---|---|---|---|
| shallow, 65 ids, 255 tokens, 6 rounds | 36.53 tok/s median (27.38 ms) | 36.58 (27.34 ms) | +0.14 pct — noise, and AT4 is not reached |
| **deep, 54k, 127 tokens, 3 v 3** | 28.36 tok/s median (**35.26 ms**) | 27.37 (**36.54 ms**) | **+1.28 ms, +3.6 pct slower** |

**3. Attention itself, instrumented (`IK2_ATTPROF`, one ring round the prep+decode+gate_mul block, one visit in eight sampled, offset rotating, drained at exit), both arms inside one window at 54k:**

| arm | ms a call | **attention ms/token** | wall | GB/s |
|---|---|---|---|---|
| AT4 OFF | 0.1968 | **9.44** | 36.39 ms | 103 |
| AT4 ON | 0.2248 | **10.79** | 37.11 ms | 90 |

Bytes are 473k keys a token x 2 (K and V) x 8 KV heads x 128 dims x 1 B (fp8) = **969 MB**, from the sampled key count the instrument reports (6,386,808 over 642 calls, scaled by 8). So AT4 is 14 pct slower on the term it was written for, and 13 GB/s worse on the rate. The likely cause is the split count it is handed: `P = 128` at nk = 54k (the caller reuses `attn_decode_mma_blocks`' figure), so each of the 1024 blocks reduces only 422 keys and the partials reduction is paid 128 ways; the lab's 3.26x was measured at its own geometry. That is an inference — P was not varied here, because the round's brief was to measure the kernel as dispatched.

**4. Numerics — it is not bit-exact, and it does not need to be.** `--score --chunk 1` over 4,199 positions (4,200 ids, so nk passes 1024 and AT4 really runs): **NLL 2.189619 OFF against 2.190020 ON, +0.0004** — two orders inside the +0.02 stop. mean |dlp| 0.049, max |dlp| 2.15 (one outlier position), **0 argmax flips in 4,199**, and the 31-token greedy stream at 54k is **identical** token for token. The 31-position gate cannot see AT4 at all (nk=32 < 1024) and returns 4.761659 in both arms — that agreement is not evidence about AT4, and is reported only so it is not mistaken for one.

**Verdict: do not enable `IK2_AT4` on this box.** It is **+1.35 ms of attention and +0.7 to +1.3 ms of wall at 54k (3.6 pct slower)**, for numerics that are neutral (NLL +0.0004, 0 flips of 4,199) — a slowdown with nothing bought. The config is left unset, as instructed. If AT4 is ever revisited here, the experiment to run is P: the kernel is being handed 128 splits for a 422-key reduction each, and the one thing the lab's win proves is that the shape can work at a different geometry.

#### The routing round trip, priced before it was built (Step 0 only, no code)

The instrumented table put routing + D2H at 3.13 ms a token (10.8 pct) and ~65 us a visit, and the brief's premise was that a ~1 KB host exchange was the cost, with a device-side table build (PolyStrata's `STRATA_INK_KERNEL_TABLES`) as the fix. **Step 0 says the exchange is already minimal and the assembly is a fifth of the host work, so no kernel was written.** Numbers below are one run, 119 tokens, 5,712 visits, live env, host stamps plus one event pair per visit (`IK2_RTPROF`, reverted — 0 marker hits in `src/`).

| leg of the round trip | us a visit (mean of 5,712) |
|---|---|
| router GEMM launch (`gemm16` → cuBLAS, 128 x 2304) | 14.00 |
| **tables** (host `route_tables`: the tier's bias / tail-skip table) | **11.19** |
| route kernel launch | 15.28 |
| **D2H launch** — **1 copy, 99.0 bytes a visit** | **14.07** |
| **sync** (`cudaStreamSynchronize`) | **268.29** |
| *router + route on the device, for comparison* | *26.09* |
| **placement** (host: the hit/miss classify, `EC.get`, the pack's fields) | **10.40** |
| pack H2D launch (1,792 B) | 10.40 |
| **sum of the legs** | **343.62** |

One visit, printed raw rather than averaged (the second visit of the run, before the pipeline settles): router 15.60, tables 5.40, route 52.40, D2H 17.70, sync 179.60, device 18.43, placement 68.80, pack 10.30 — **349.80 us**. The single-visit shape matches the mean's.

**What that says, leg by leg.**

- **The D2H is not the cost.** One async copy of `S * 8 = 99` bytes a visit, i.e. one 99-byte transaction; there is nothing to batch or widen. Its 14 us is the *launch* (a driver call), not the transfer, and the transfer of 99 bytes over PCIe 4.0 is under a microsecond. The brief's "cut the exchange to one packed transfer" shape is **already the state of the tree**.
- **The sync is not routing.** 268 us against 26 us of actual router-GEMM + route-kernel device time is 10x: it is the host stopping to let the GPU drain everything queued so far, not the round trip's own work. It is also why the span is not a stable quantity — see the cross-check below.
- **Host assembly is 21.6 us of a 75.4 us host cost** (tables 11.2 + placement 10.4). The other 53.8 us is four driver calls (cuBLAS GEMM, route, D2H, pack), which a device-side table build does *not* remove — the host still launches the router, the route kernel and the pack, and still has to classify hits and misses for the fetch and the CPU-lane split, which the brief correctly says must stay.
- **The ceiling for the preferred shape is therefore ~1.04 ms a token** (21.6 us x 48 visits), and that is before the instrument's own inflation.

**Cross-check, and why the span is soft.** An independent instrument from the previous round (`IK2_TOKPROF`, event pairs, one visit in eight sampled) put the same bracket — router note to after the sync — at **65 us a visit**, 3.13 ms a token. This one puts the host legs alone at ~54 us and the span at 344 us. Both cannot describe the same steady state, and the reason is that the sync is where a host running ahead meets a GPU catching up: any instrument that changes host speed moves the meeting point. It is measurable: this run is **30.8 ms a token against 28.2 ms without the instrument** (+54 us a visit), and the per-visit `cudaEventElapsedTime` call that the sync needs is most of that. So treat this table's *composition* as the finding and its *absolute* sync term as an artefact; the D2H bytes, the copy count and the assembly legs are the parts that do not move.

**Verdict: null, and the premise is retired rather than postponed.** The exchange is one 99-byte copy — already minimal — and the assembly a device-side build would take over is 21.6 us of a 75.4 us host cost whose remainder is four driver calls it cannot touch. Even at the nominal 1.04 ms, and at the ~0.5 ms the instrument's inflation implies, that is at or under the >= 0.5 ms bar with none of it demonstrated, for a change that has to preserve the pack ring's ordering contract and the hit/miss classification on the host. **No `IK2_RTAB` gate was created, no kernel was written, and there is no `hill-climb/rtab-null.patch` because there is no diff to keep** — the tree is at `30775688` plus this record, `src/` untouched, exe rebuilt to 10,881,024 B, and the gates re-run on it (greedy `7c90ec21…`, NLL 4.761659 / PPL 116.9398, `ik2_kernels_test` all passed, config md5 `B745DBD4…` unchanged).

If this is ever reopened, the only piece that survives the arithmetic is `route_tables` alone (11.2 us a visit, ~0.5 ms a token, the host's per-visit rebuild of the tier's bias table) — and the same objection applies: it is a fifth of a host cost that is dominated by driver calls, and the sync in front of it absorbs whatever the host saves.
### Lab 2026-12-03: three decode candidates (D5, D1, D8) - one shipped, two nulls

Ran on `/home/lab/maya` (branch `lab-a2`, from `4e9c3903`) at the owner's order, sequentially. Server restored at the end; config md5 `0adbd0f6408838be50244522ea6c822d` never modified.

**D5 - warm-profile refresh: NULL.** Three distinct 24x128 captures existed (`natural` 1,216,896 picks / 3054 nonzero; `ik2mini` 786,426 / 3066; `live` 25,728 / 1301) plus the merge tool `hill-climb/merge_profiles.py`. Merged all three = 2,029,050 picks. 6 rotated interleaved shallow rounds (`/tmp/prompt65.txt --gen 256`, WARM the only variable): control median 23.360 tok/s (42.80 ms/tok), merge 23.385 (+0.11 pct); tier 301 -> 302; NLL 2.298304 -> 2.295561 (-0.0027). Verdict: not enabled - `natural` already saturates the picks ordering (3,054 of 3,072 experts non-zero), so a broader merge has nothing to add. Live capture backed up before any engine run (`/tmp/expert-profile-live.pre-d5.bin`, `data/expert-profile-live.bin.bak-pre-d5`).

**D1 - AT4 split count: SHIPPED `e4e00d1f` (default off).** P is `min(128, max(1, (nk+63)/64))` from `attn_decode_impl` / `attn_multi_split` - printed at 40k as `AT4 split count: 1 a head (engine 128; nk 40001, full layer)` and 16 on the sliding layers; 128 at 100k. New `IK2_AT4_P` (default 0 = engine's own), capped at the caller's own P and 128 - the cap is load-bearing, without it `ik2_kernels_test` at `IK2_AT4_P=64` dies with an illegal memory access (the test sizes its partials scratch from its own P). 40k `--gen 128`, 3 interleaved reps: P=8 56.352, P=16 57.585, P=32 54.882, **P=64 53.570**, P=128 54.619 (today) => **-1.05 ms/token at P=64**, tight in every rep. NLL (`--score @ids-4200 --chunk 1`): 64 = 2.289986 vs 128 = 2.293918 (-0.0039, inside the +0.02 bar); P=16 2.292997, P=32 2.296044. 100k `--gen 32` x2: P=64 67.90 vs P=128 67.58 = +0.32 ms, no deep gain. Default-off identity: payload `1c874e32e7023ab4` / NLL 2.754963 / PPL 15.720465 twice. Greedy leg NOT re-run - `gate65.txt` is absent from the lab and was never tracked in git (stated, not silently skipped).

**D8 - ELASTIC/DECAY at depth: KEEP AS-IS.** Four env-only arms (E1D1 control, ELASTIC 0, DECAY 0, both 0), live env otherwise. 100k `--gen 32` ms/token: control 66.77, E 67.10, D 66.77, B 67.10; prefill 415.07-416.27 s in every arm (unchanged - the management is lossless on prompts); tier 301 all arms. 40k `--gen 128`: control 54.25, E 54.49, D 54.25/D 54.33, B 54.57/54.80. NLL (bar +0.02): control 2.287365, E 2.300828, D 2.284454, B 2.295309. No arm is >= 1.3 pct better, so both knobs stay on; `DECAY=0` is a free -0.003 NLL at no speed cost if ever wanted.

Method notes: every ms/token computed as `seconds / measured tokens` from the same engine line (never a cached baseline); the lab is not bit-reproducible with the CPU lane on, so NLL means carry verdicts; downtime 3 h 26 min (22:47 -> 02:13:31) including two build cycles; the server was already DOWN when the lane started (nothing to stop), started at the end with `lab-serve-start.sh` (ready 22 s, `/v1/models` 200, chat 200, 0 strays). History: one local commit, amended once to carry the P clamp (no reset, nothing else touched).
- Enabled on the lab: `IK2_AT4_P: "64"` added to the env block (22 keys; config md5 `0adbd0f6408838be50244522ea6c822d` -> `4e07a7f3fa1442609b4885c96c5401c9`, backup `maya-inkling-2-mini-lab.json.bak-pre-at4p`). Restart: stop 52 s, ready 25 s, engine env shows `IK2_AT4=1 IK2_AT4_P=64`, `/v1/models` 200, live chat 200 (32 tokens / 1.98 s, budget eaten by thinking as usual). Pushed: `e4e00d1f` + this records commit to `fork/ik2-tuned`.
### Lab 2026-12-03: D3, D7, D11 - one inefficiency named, two closed by their own numbers

Third lab round of the day (after D5/D1/D8). Branch `lab-a2` @ `e4e00d1f`, config md5 `4e07a7f3fa1442609b4885c96c5401c9` (22 keys) never edited; nothing committed; downtime 23.2 min.

**D3 - the norms/residual row: 2.44-2.47 ms/token, launch-bound, closed.** Instrument `IK2_TOKPROF3` (event brackets inside the six host wrappers `rms`, `rms_f16`, `attn_res`, `attn_res_rms_f16`, `moe_combine_f32`, `moe_combine_conv`, `conv4_res`; 64-slot ring a group, `cudaEventQuery` poll on slot reuse, atexit print, no in-loop sync, 0 untimed calls), decode-only. Groups, shallow / 40k: rms 0.50 / 0.50 ms (98 calls), attn_res 0.99 / 0.98 (88), combine 0.30 / 0.29 (48), conv4_res 0.68 / 0.67 (192) = **2.47 / 2.44 ms of a 43.8 / 55.0 ms token (5.6 / 4.4 pct)** with 426 calls a token at ~5.7 us against a 0.1-0.4 us roofline (an rms over 2304 floats is 18 KB). Instrument cost measured either side +0.98 / +0.87 ms; group sum <= wall in both. Every group is launch-bound; the Windows 2.20/2.26 row transfers. Largest group (attn_res, 0.98) is under the 1.0 ms bar and the only fix is fusing ~426 tiny launches, not bit-exact by construction, and `IK2_FUSE` was already measured at +0.2 pct on this box - closed, instrument reverted (`tokprof3` strings 0).

**D7 - CPU lane: 7 workers already optimal, lane is compute-bound, its NVFP4 rows are 2-4x slow.** `--threads 5/8/9` = 4/7/8 workers: 22.970 / **23.300** / 22.920 tok/s (per-expert 0.37-0.38 / 0.26-0.27 / 0.31-0.34 ms; queue 0.44-0.53 / 0.29-0.32 / 0.38-0.55). Knobs: `IK2_CPU_LAZY` is inert when FRAC>0, `IK2_CPU_MEAS` is a split policy, `IK2_CPU_BENCH` is the lane bench, `IK2_LANE_THREADS` belongs to lane parity (not this lane). Lane reached 1.0-1.3 experts a visit with queue under the link; split balanced. Ceiling from `IK2_CPU_BENCH` (4096 rows, 7 threads, GB/s of weight bytes): hand nvfp4 **3.92-7.49**, hand q3_K 12.97-13.26, hand iq4_nl 15.43-20.34 vs **ggml nvfp4 16.54-18.31**, ggml q3_K 11.98-12.77, ggml iq4_nl 15.95-19.25; box RAM 23.81 GB/s (1 thread) / **38.43 GB/s (7 threads)**. So NOT DRAM-bound (hot rows in the 8 MB L3 => XMP would not help), and the one real inefficiency is **our hand-written NVFP4 lane rows running 2-4x slower than ggml-cpu's on this CPU**; with NVFP4 ~60 pct of the gate/up bytes that is potentially ~1-2 ms/token. Named, not implemented (lane kernel build + bit-exact gate).

**D11 - lookup drafting: gate FAILED.** No usable corpus on the box: `answers/` holds one 16,247 B streaming-text transcript with no ids, and the log has 5,208 `done:` counts without text; so the probe used the engine's own generated id streams on the lab's two real prompts (22 runs each). Acceptance per W/G: 40k-prompt family W=4 86.2/87.6/90.8, W=8 89.5/90.1/91.4, W=12 90.3/91.0/91.0 (no-candidate 8.3-8.6 pct); **208-token natural prompt W=4 25.1/25.1/25.1, W=8 16.1, W=12 9.9 (no-candidate 70.8-89.0 pct)**. Both families are single greedy samples repeated (22 runs at temperature 0 => one 128- and one 256-token sample), and the 40k figure is an artefact of low-entropy filler (6.0 pct unique, 2,463 of 2,500 sampled 8-grams distinct) - the drafter is echoing the prompt's phrasing. The natural prompt - the shape of a chat turn - gives **25.1 pct top-2, half the 50 pct gate**. Also: the mechanism already exists (`ik2_main.cu:4280 g_lookup`, "the prompt lookup (src/spec/suffix_drafter)") switched by `--drafting`, which the live engine runs as `off`; no config key needed, a launch flag. Verify-forward project closed on this evidence; if revisited the corpus must be real server transcripts with ids, ideally long-document requests (where the 40k shape suggests lookup has material, but that has not been measured on real documents).

Deviations: the D3 instrument needed two build fixes (`g_s` is not visible from `ik2_kernels.cu`, and the first cut bracketed nothing until the stream was threaded through), so the groups are by host wrapper rather than a five-way split; D7's O_DIRECT model read gave 0.48 GB/s = the SATA SSD, not the lane's path (the lane reads the pinned 10.2 GiB in RAM), so the RAM bench is the ceiling; D11's gate is judged on the natural-prompt family and that is stated rather than buried. Machine time ~3.4 h.
### Lab 2026-12-03 (second round): lane NVFP4 rows null, request-id capture live

**A - the CPU lane's NVFP4 rows: NULL, reverted.** The 2-4x gap measured yesterday was **scalar vs AVX2 width, not layout or LUT**: the production entry `native_dot_rows()` (`src/kernels/cpu/native_expert.cpp:456`) takes ik2's hand row, and for NVFP4 that hand row is a scalar loop (the file's own comment says so), while the bench's "ggml" column is `ggml_vec_dot_nvfp4_q8_0` (`third_party/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:295`, AVX2 dispatch of `quants.c:330`). Gate `IK2_LANE_NVFP4=1` (5 lines, default off) skipped the hand row for `GGML_TYPE_NVFP4` and reused ggml's dot.
- **Exactness on real rows first**: 12 NVFP4 tensors (6 gate/up, 6 down) x 2 rows x 16 deterministic x-vectors = **384 values, max |hand - ggml| = 0, 0 differing**; the engine's own `cpu dot selftest: nvfp4 rel 0.00e+00` agrees.
- `ik2_kernels_test` all passed both states; canonical identity `1c874e32e7023ab4` / 2.754963 / 15.720465 twice (FRAC=0 does not touch the lane, so that only proves the default binary is untouched).
- **Speed: null.** Shallow 23.335 -> 23.330 tok/s (-0.02 pct); 40k 53.99 -> 54.04 ms/token (+0.10 pct). The lane's own per-expert line reads 0.24-0.28 ms in both arms: a ~3.8 MB expert row in 0.26 ms is ~14.6 GB/s a worker, i.e. **memory/latency bound with hot rows in L3** - which is why the bench's scalar-vs-AVX2 gap does not survive the real access pattern. Reverted (4 files), binary back to 27,023,088 B, tree clean. The keeper is the finding: the two dots are bit-identical on real NVFP4 rows, and the lane's NVFP4 cost is the access pattern, not the ALU.

**B - real request ids: LIVE (`MAYA_LOG_IDS`), committed `b322618f`.** Ids were already in scope server-side: prompt ids as `ids` (`serve/server.py:4924`) and generated ids as `raw_ids.append(t)` in the token loop (~`:5071`), both live at the request's final `done` (~`:5351`) - no engine hook needed. `log_ids_record()` + `_log_ids_on()` append to `answers/ids-<YYYYMMDD>.jsonl` one record per finished request `{ts, model, prompt_tokens, cached_tokens, prompt_ids, completion_ids, finish}`, **ids only - no decoded text, no headers, no client address**; 256 MiB/day cap with one log line, a failed write prints and is swallowed, written once at the end (~1 ms) never per token. Enabled: `"MAYA_LOG_IDS": "1"`, config **22 -> 23 keys**, md5 `4e07a7f3â€¦` -> **`beec7e2ede94d1dbc42a6e962811775c`**, backup `.bak-pre-logids`.
- Proof on 4 live requests (41 / 1,043 / 38 chars): `usage.prompt_tokens` 25 / 274 / 23, completion 48 / 64 / 32; record array lengths match exactly; a word-scan finds only field names; `model` came out null on the first three (a Service attribute that does not exist) and was fixed to fall back to the model id, re-proved with the fourth.
- Simulator on the real records (`python3 /tmp/ngram_real.py answers/ids-*.jsonl`): W=4 15.6 pct, W=8 8.8, W=12 5.6 acceptance, no-candidate 82.5-93.8 pct - on **160 completion ids**, below the ~1,000 needed to be meaningful, so **no acceptance claim is made**. It points the same way as D11. Re-run the command once real traffic accumulates.

Deviations: Task A's compare instrument needed three build fixes before compiling (`native_act_bytes_for` lives in `strata::kernels::cpu::â€¦`, and the helper had to be declared in `include/strata/â€¦/native_expert.hpp`); **the first Task 2 config edit inserted the key after a last key with no trailing comma and produced invalid JSON - the server refused to start (http 000) for ~30 s** until the comma was removed (lesson: when appending a key textually, add the comma to the PREVIOUS line); two start cycles in Task B instead of one. Downtime ~31 min total.
### CAMPAIGN CLOSE 2 (2026-12-03): the full hill-climb result, both boxes

Reported from measurements already in the record; nothing new run. Starts are the first *same-metric* reading of each campaign, not the oldest log line.

#### Lab (GTX 1070 8 GB, sm_61, i7-7700K) - the serving box
| metric | start | now | ratio |
|---|---|---|---|
| decode, shallow CLI | 18.0 tok/s (55.5 ms) | **23.30-23.34 tok/s (42.8-43.5 ms)** | +29 pct |
| decode, 40k prompt | 107.0 ms/token | **53.6-54.0 ms** | 2.0x |
| decode, 100k prompt | 170.5 ms/token | **66.8-67.6 ms** | 2.55x |
| prefill, 100k prompt | 1,065 s (93.6 tok/s) | **415.5 s (239-241 tok/s)** | 2.56x |
| whole 100k request | ~1,087 s | **~425 s** | 2.56x |

What produced it, in order of contribution:
1. **A2S** split decode attention (one block a K/V head sharing the row across R=3 heads): kernel 381.8 -> 117.3 us (3.26x), +3.2 pct shallow, **+36.4 pct at 20.7k**, and **2.05x at 99.7k** (170.5 -> 83.0 ms) with the needle verbatim.
2. **A0 `IK2_SCFP16`** fp16 attention-score buffer (raises Tq, halves the per-block prefix re-unpack): **1,065 -> 710 s** prefill at 100k (+50 pct) for NLL +0.0134 and 37/511 argmax flips (prefill path only).
3. **`IK2_SC_MB` 512** score budget: **710 -> 528 s** prefill (+29.5 pct more), decode flat (+0.10 pct) despite -20 pct tier.
4. **PV split-K (`IK2_PVSK=4`)**: PV GEMM 171.7 -> 59.5 s, **528 -> 415.7 s** prefill (-21.3 pct), +0.0025 NLL over 4,096 tokens, 0/4095 flips.
5. **EXPA** NVFP4 decode experts specialised for T=1: shallow 18.05 -> 21.33 tok/s, deep -8.2 ms (-12 pct).
6. **HEADQ** (head 6.82 -> 4.44 ms, -35 pct, bit-exact) and **EXPB** (rows turned inside out over one x decode: -1.5 ms, +0.0074 NLL).
7. **PROMOTE + the #1262-safer token path**: +7.5 pct over the promoted path's own predecessor (23.0 vs 21.4), restoring the pre-#1262 23.3.
8. **AT4 + `IK2_AT4_P=64`**: the full-layer decode attention a lane a key, plus the split count at 64 (-1.05 ms/token at 40k, NLL -0.0039, neutral at 100k).
9. **DOWNREG** (-0.74 ms), **CCACHE** (prefix restore, 2.11 -> 0.12 s TTFT on a hit), **KVLEND**, **cache bias 0.15 + tail skip 4** (defaults; the pair is +25.5 pct shallow / -25.7 pct at 40k for +0.0591 NLL).
10. Six correctness fixes that came out of the campaign: tail-skip fill-slot OOB (long-prompt crash), the fatal-exit deadlock (a wedge that looked like an idle engine), the prefix cache restoring the *wrong* conversation's KV, the aborted-prefill uninterruptible pass, the 1-s disconnect hold, and the #1262 offload guard.

#### Windows (RTX 3060 Ti 8 GB, sm_86) - the dev box
| metric | start | now | ratio |
|---|---|---|---|
| engine, shallow CLI | 28.97 tok/s | **33.5-36 tok/s** (27.3-28.0 ms) | ~+17 pct |
| engine, 54k prompt | 41.5 ms/token | **34.3-34.5 ms** | 1.21x |
| served, dashboard page | 24.2-25.4 tok/s | **32.6-33.6 tok/s** | ~1.35x |
| served, whole-run spread | 17.9-23.9 (stale exe) | **27-34** (box swings) | - |

1. **Cache bias 0.15** as a code default: 28.97 -> 31.86 tok/s (+10 pct), NLL +0.028, top-1 identical over 2,558 scored positions.
2. **Tail skip 4** default with the T=1 fast path: +2 pct, misses -45 pct, +0.031 NLL at T=1.
3. **EXPA** NVFP4 expert kernels: 29.04 -> 30.78 tok/s (+6.0 pct) shallow, -2.0 pct deep; bit-exact.
4. **PROMOTE** forced on the tree binary: +17 pct vs the tree binary without it (26.1 -> 31.6) - the swap is only cost-neutral with it.
5. **ROOM_MB 64 -> 512**: the "prompt stuck / 2.2 tok/s" class was **zero free VRAM** - 120 stalls in 546 requests, worst 69.9 s, 7 engine deaths; after: **0 stalls in 13**, 268-637 MiB free. This was the single biggest user-visible fix on either box.
6. **Dashboard CSS** (continuous streaming animations -> static indicators): page send 25.4 -> **32.6-33.6 tok/s**, renderer TaskDuration 1.11 -> 0.35 s. Paint volume was irrelevant; *any* running frame timeline cost ~7 tok/s.
7. **Loop-guard pacing** (one token per engine token unless a loop is detected): SSE p90 gap 63.7 -> 33.9 ms.
8. **Warm-up + per-request cache logging**: TTFT on a tool-bearing first request 0.738 -> 0.53 s, and `cached_tokens` made visible - which is how the "24 tok/s" mystery closed (a prefix miss costs 0.4-0.7 s inside a 3 s answer).
9. **Cancel fixes** (in-pass abort, 1-s disconnect poll): a cancelled 28k prefill blocked the next request 24.8-26.6 s; now 0.24-0.51 s.

#### Closed by measurement (do not reopen)
Lab: 4-bit KV and K8V4 (token-exactness fails; needle 100 pct, KL 0.002-0.007), UD-Q4_K_M (-4.6 pct), E4LUT (-4 pct, sm_61), tier-order layers (-27 pct), A2 key-tiled attention (3.9 pct ceiling), Quest page bounds (**0.0009 pct** skippable), vec16 unpack (-0.3 pct), softmax load width (16 pct slower), fused sm_61 prefill kernel (needs 51.3 pct of FFMA peak; refused), dp4a int8 prefill (0.87x vs a 1.4x bar), norm/residual fusion (`IK2_FUSE` +0.2 pct; 426 launches at 5.7 us but no group over 1.0 ms), lane NVFP4 rows (bit-identical dots; lane is access-pattern bound at 14.6 GB/s a worker), lookup drafting (25.1 pct top-2 on natural traffic), warm-profile refresh (+0.11 pct), ELASTIC/DECAY off at depth (no arm >= 1.3 pct), XMP (L3-hot, 38.4 GB/s ceiling).
Windows: lm_head vocab subset (1.0-1.6 ms, rejected), EXPC (20.6 pct fewer instructions = 0.26 ms), EXPD (experts at 202 GB/s = 45 pct of HBM; probe hits 421), AT4 on sm_86 geometry (+1.28 ms slower at 54k), routing round trip (one 99-byte copy; ceiling under bar), fp32 SGEMM (1.42x, under bar), 2-warp GEMV (noise), A0/PVSK (flash path already), HEADQ on Windows (flat), EXPB on Windows (+0.8 pct for a numeric change).

#### State
- **Lab**: `/home/lab/maya`, `lab-a2` @ `b322618f` (one records commit + the id-capture feature ahead of the fork tip `17273519`), config md5 **`beec7e2ede94d1dbc42a6e962811775c`** (23 keys, the 21 + `IK2_AT4_P=64` + `MAYA_LOG_IDS`), server up on 8095, request-id capture writing `answers/ids-<date>.jsonl`.
- **Windows**: `C:\LLM models\project-maya`, `ik2-tuned` @ `17273519` = `fork/ik2-tuned`, config md5 `B745DBD467556E262B009AE45C0A1BE8` (15 keys), no server (clients use the lab).
- Gates: lab canonical on `/tmp/ids-512.txt` -> payload `1c874e32e7023ab4`, NLL 2.754963, PPL 15.720465, 40k depth `e3830cb138`; Windows on `labport\gate65.txt` -> greedy `7c90ec21â€¦`, NLL 4.761659 (XGLOBAL unset). nvcc is not byte-reproducible on either box; nsys is dead on Windows.

#### What is left, unpriced-in
1. Env-only, ~1.5 h: chunk 5120/6144 at 100k, the `--drafting` lookup A/B on a long document, a fine AT4_P sweep at 100k.
2. One build: 100k token re-attribution (the map, not a win).
3. Weeks, lossy: dp4a int8 prefill done properly (-60 to -80 s per 100k prompt; the only order-of-magnitude item in-engine).
4. Hardware: a 12-16 GB card in the lab lifts expert residency from 10 pct toward 25-50 pct - the largest remaining decode lever on this hardware.
