# Agent handoff — the Maya / Inkling-2-Mini inference campaign

Written 2026-12-02. Audience: an agent (or engineer) picking this up cold.
Read this, then `hill-climb/PLAN.md` for the experiment-by-experiment detail, then
`hill-climb/ledger.jsonl` for one line per run/verdict.

---

## 1. What this project is

We run **Inkling-2-Mini** (a looped MoE, 24 blocks looped 3× over blocks 6..17 = **48 layer
visits per token**, 128 experts, top-8, hidden 2304, head 200,058 rows) on **two small
consumer GPUs**, using a fork of [`mw00/project-maya`](https://github.com/mw00/project-maya)
branched as **`ik2-tuned`**, pushed to `fork` = `https://github.com/TokenTinkererAI/project-maya.git`.

Goal: maximum decode and prefill speed, lossless by default, with every lossy trade labelled,
measured and authorised by the owner before it is enabled. Everything below was measured on
the box it names; nothing is from spec sheets.

**Do not confuse this with** PR #1133 / branch `ik2-ud-quants-offload` (a different effort) or
with `project-maya-new` (a plain upstream clone kept for reference at v1.1.83).

### The two boxes

| | **Windows box** | **Lab box** |
|---|---|---|
| host | `C:\LLM models\project-maya` (`192.168.1.56`) | `/home/lab/maya` (`192.168.1.82`), `ssh lab` |
| GPU | RTX 3060 Ti, 8 GB, sm_86, ~448 GB/s | GTX 1070, 8 GB, **sm_61** (15 SMs, 1.7845 GHz, 256 GB/s, **48 KB** dynamic smem, **6.85 TFLOPS FFMA ceiling**) |
| CPU | — | i7-7700K 4c/8t, 31 GB DDR4 (no XMP) |
| role | dev + bench; **serves nothing** | **the live serving host**; owner-busy, treat as production |
| model | UD-Q3_K_XL (13.6 GB) | same file, `/home/lab/lab/inkling/models/` |
| branch | `ik2-tuned` @ `4e9c3903` = `fork/ik2-tuned` | `lab-a2` @ `30775688` (sync in progress at the time of writing) |

The lab is what users talk to. The Windows box is where we experiment, because it can be
rebooted and rebuilt freely.

### Where the records live
- `hill-climb/PLAN.md` — the experiment log (thousands of lines, chronological, every number).
- `hill-climb/ledger.jsonl` — one JSON row per run with the verdict.
- Obsidian vault `Hermes Agent/Reference/Project Maya.md` — the owner-facing summary.
- **This file** — the orientation document.

---

## 2. How the engine works (the parts you need)

- **Experts** are the cost. 3,072 expert tensors total (24 blocks × 128). A VRAM **tier**
  holds as many as fit (Windows: 375; lab: ~301 of 3,072, ≈1.5 GiB); the rest are fetched from
  pinned host memory over PCIe, and a **CPU lane** (`IK2_CPU_FRAC`) computes a share of the
  misses to hide the link.
- **Per token** the engine does 48 layer visits; each visit routes 8 experts, fetches the
  misses, runs gate/up/swiglu + down GEMVs, plus attention, dense projections, norms, head.
- **Weights**: experts are NVFP4 (36-byte block = 4×ue4m3 scale bytes + 32 B E2M1 nibbles,
  9 B per 16 weights, 4.5 bits/weight) for 32 of the tensors; the rest are IQ3_XXS / IQ4_NL /
  IQ2_S / IQ2_XS / Q3_K / Q5_K. Head is **Q5_K**, 1,584 B/row, 318.4 MB.
- **KV** is fp8 E4M3 with one fp32 scale per row; 20 of 24 blocks are sliding-window 1024,
  4 are full attention → only 8 visits (loop ×3 of 4 full blocks) scan the whole context.
- **Attention paths**: Windows (sm_86) runs `attn_flash_f16_kernel` for prefill, so the lab's
  prefill work (A0/SC_MB/PVSK) is **moot there**. The lab (sm_61) can't launch it (needs 88 KB
  shared vs a 48 KB/block cap) and uses decomposed cuBLAS QK + softmax kernel + cuBLAS PV.
- **The `_g` / `_mem` expert kernels never run at T=1**; at decode the `_t1` pair dispatches
  `experts_*_nvfp4_kernel` for NVFP4 tensors and `experts_gate_up_swiglu_kernel<4,2>` /
  `experts_down_kernel<4,4>` otherwise.

---

## 3. Where the speed is now

### Lab (GTX 1070) — the headline result

| metric | campaign start | now | |
|---|---|---|---|
| shallow decode | 18.0 tok/s | **23.3 tok/s** | +29% |
| 40k-context decode | 107.0 ms/token | **54.4 ms/token** | 2.0× |
| 100k-context decode | 170.5 ms/token | **~68 ms/token** | 2.5× |
| 100k prefill | 1,065 s (93.6 tok/s) | **~416 s (240 tok/s)** | 2.6× |
| a 100k request, end to end | ~1,087 s | **~425 s** | 2.6× |

### Windows (RTX 3060 Ti)

| metric | value |
|---|---|
| shallow decode | 27.3-28.0 ms/token ≈ 33.5-36 tok/s (box swings 27-32 whole-run) |
| 54k-context decode | 34.3-34.5 ms/token ≈ 29 tok/s |
| expert kernels | 7.78 ms shallow / 7.97 ms deep = 27% / 21.5% of the token, at 202-207 GB/s |
| attention | 2.12 ms shallow; **9.43 ms at 54k = 25.4%**, ~103 GB/s |
| dense projections | 6.33 ms (21.9%), ~260 GB/s on the GEMV part |
| LM head | 2.44 ms (7.8%), 130 GB/s |
| norms / combine / residual+gaps | 2.20 / 0.87 / 4.40 ms |

---

## 4. What shipped (and what each thing bought)

### 4.1 Engine behaviour / router knobs
| item | gate / default | effect |
|---|---|---|
| **fp8 KV** | `IK2_KV=fp8` (now a code default) | half KV bytes, lossless for our purposes |
| **KV lending** (`IK2_KVLEND`) | on | lends unreached KV rows to experts; worth ~10% |
| **Prefix cache** (`IK2_CCACHE`) | on | repeat prefix: TTFT 2.11 s → 0.119 s on the lab, 0.67 s → 0.000 s on Windows |
| **Cache bias** `IK2_CACHE_BIAS=0.15` | code default | +10% decode for +0.03 NLL; steers the router toward resident experts |
| **Tail skip** `IK2_TAIL_SKIP=4` | code default | drops a deep pick only when nothing else fetches that expert; +2% decode, +0.05 NLL |
| **Expert promotion** `IK2_PROMOTE=1` | on both | a link miss takes an idle tier slot (cache-policy victim): +7.5% over no promotion |
| **CPU lane** `IK2_CPU_FRAC=0.5` | on | +24% shallow / −17% deep, +0.044 NLL. 1.0 is inside noise of 0.5 and saturates the lane |
| **`IK2_E4LUT`** | on Windows, **off on the lab** | byte-identical by construction; measured **−4% on Pascal**, so the lab config pins 0 |
| **`IK2_XGLOBAL`** | on Windows, on lab | neutral/±0.2%; harmless |
| **ROOM_MB** | **512 on Windows**, 256 on lab | see §7 — this is what stopped the paging stalls |

### 4.2 Kernels (all env-gated, measured, most default-off)
| kernel | gate | measured |
|---|---|---|
| **A2S** split decode attention (a block per K/V head, loads converted once, shared by the 3 heads) | `IK2_AT2S` (on everywhere) | kernel 381.8 → 117.3 µs (**3.26×**); +36% deep decode at 20.7k; **2.05× at 100K** (170.5 → 83.0 ms) |
| **A0** fp16 score buffer | `IK2_SCFP16` (lab only) | 100k prefill 1,065 → 710 s (**1.50×**), NLL +0.0134 |
| **Score budget** | `IK2_SC_MB=512` (lab) | 710 → 548 s (+29.5%); doubles Tq 56 → 112; costs ~490 MiB of tier, decode flat |
| **PV split-K** | `IK2_PVSK=4` (lab) | prefill 527 → 415.7 s (**−21.3%**); PV GEMM 1,484 → 4,524 GFLOPS |
| **EXPA** NVFP4 decode experts (`_t1`, `__launch_bounds__(128,4)`, prefetch next sub-block) | `IK2_EXPA` (both) | lab 18.05 → 21.33 tok/s (+15%); Windows +6.0% shallow |
| **EXPB** rows turned inside out over one x decode | `IK2_EXPB` (lab only) | −1.50 ms/token at 40k on the lab; +0.8% shallow Windows → left off there |
| **HEADQ** Q5_K head GEMV, 2 rows in flight | `IK2_HEADQ` (lab only) | head 6.82 → 4.44 ms bit-exact on the lab; **flat on Windows** (already 130 GB/s) |
| **DOWNREG** 4th block/SM for `experts_down_kernel` (REG 168 → 115) | `IK2_DOWNREG` (lab) | −0.74 ms/token, +1.8% shallow |
| **PROMOTE** (see above) | on | — |
| **AT4** lane-per-key decode attention | `IK2_AT4` (**lab only**) | −2.2% at 40k on the lab; **+3.6% slower at 54k on Windows** (P=128 partial-reduction) → off there |
| `.md` | | |
| **Cancel fixes** | always | in-pass abort (`67e36fd`) + 1 s disconnect poll: a cancelled long prefill no longer blocks the next request for 25 s |
| **Fatal-exit fix** | always | a fatal CUDA error now `_Exit(1)` instead of deadlocking in stdio teardown |
| **Prefill OOB fix** | always | a tail-skip fill slot counted as a row → `cnt_e > T` → OOB write; long prompts crashed above ~20.6k |
| **Prefix-cache leak fix** | always | a restore matched the snapshot's own ids instead of the true common prefix → answers quoting a *previous* conversation |
| **#1262 guard + lane fix** | always | upstream's `&& !g_off` one-liner cost **2.28×** on this box until the token path was allowed to keep its CPU lane |
| **Serve warm-up** | `MAYA_WARMUP` | 8 greedy tokens before READY: a tool-bearing first request's TTFT 0.74 → 0.53 s |
| **Loop-guard pacing** | `MAYA_LOOP_GUARD_PACE` | release one token per engine token: streamed p90 gap 63.7 → 33.9 ms |
| **Dashboard CSS** | — | the streaming indicators' frame timeline cost **7 tok/s**; static indicators: page send 25.4 → 32.6-33.6 |

---

## 5. What we measured and REJECTED (do not re-run these)

| idea | verdict |
|---|---|
| **KV 4-bit (V only, or both)** | token-exactness fails at knife-edge argmax. Kept as `IK2_KV4*` options, default off. Lab K8V4 = 3.6× slower prefill |
| **UD-Q4_K_M instead of Q3_K_XL** | −4.6% decode, +22% expert bytes |
| **fp8 prefill GEMM** | **platform wall**: sm_86/sm_61 have no fp8 tensor-core MMA (Ada sm_89+). Storage-only path 1.3-1.6× for weeks |
| **int8/dp4a prefill GEMM** | gate **failed at 0.87×** (bar 1.4×). cuBLAS fp16 is already 69% of the FFMA peak; our dp4a first cut was 15% of the *dp4a* peak |
| **Grouped 64-row M-block (prefill)** | not built: this engine's prefill MoE is **M=1 by design** (one token per weight decode); the grouped path caps at 8, the packer window at 64 slots. A 64-token kernel is a 3-5 day rewrite for prefill only |
| **Launch fusion** | ceiling measured at **11 µs/visit total launches** → ≤0.24 ms/token |
| **Routing D2H / device-side tables** | the exchange is **already one 99-byte copy**; host assembly is 21.6 of 75 µs, the rest is four driver calls. Ceiling ~0.5-1.0 ms, under the bar |
| **Expert instruction count (EXPC)** | 20.6% fewer instructions = +0.7-1.0% wall. The down kernel's *whole* issue floor is 1.28 ms of a 27-34 ms token |
| **Expert load-shape / MLP (EXPD)** | my 54 GB/s figure was an accounting artefact; ablating the experts shows they run at **202-207 GB/s**, and a synthetic probe of the exact access shape hit 421-423 GB/s flat from ILP 1-8 and 8-36 warps/SM → no outstanding-load shortage |
| **AT4 shared-memory staging** | +9.7% slower (26.6 KB smem → 3 blocks/SM instead of 4) |
| **Quest page-bounded sparse attention** | **0.0009%** of pages skippable at 100K — q·k is flat per dim, so bounds are 10-20× too loose |
| **lm_head vocab subset** | best case 1.0-1.6 ms/token (bar was 3), and P1 drops em-space/NBSP from the sampling tail |
| **`IK2_TIER_ORDER=layers`** | −27% on our box (tier is only 10% of experts; whole layers keeps 17.7% of picks) |
| **Dense-projection batching / 2-warp GEMV / fp32 SGEMM** | 0.2% / noise / 1.42× best (with +118 MiB), all under bar |
| **Prefill micro-optimisation** | CLOSED by in-engine measurement: unpack 6.83 s at 227 GB/s (89% of floor), softmax 38.4 s at 172 GB/s, and the score row (199 KB) can't fit in 48 KB shared |
| **Upstream vs fork shallow bench** | CANCELLED — **no numbers exist, do not quote any** |

---

## 6. The measurement discipline (non-negotiable)

1. **One change per experiment**, its own config, derived from the current best.
2. **Medians of ≥6 runs**, controls bracketed, interleaved and **rotated** so drift can't
   fake a curve. Accept beyond ±1.3% noise. Re-run surprises.
3. **Verify outputs, not just speed.** A suspiciously fast result is usually broken output.
4. **Behavioural gates, not binary hashes** — **nvcc is not byte-reproducible on these boxes**,
   so md5/mtime comparisons of the exe are worthless as identity gates.
5. **Bench binaries must not be rebuilt under a running bench.** Never bench the Windows exe
   while a fixer is editing that tree.
6. Lossy trades need the owner's authorisation **with the numbers in hand**. Never enable a
   lossy gate yourself.

### The identity gates (memorise these)

**Lab** (`/tmp/ids-512.txt`, md5 `117984b698518172f3c0edcc50d8a8e8` — in `/tmp`, recreate it):
```
IK2_CPU_FRAC=0 IK2_CACHE_BIAS=0 IK2_TAIL_SKIP=0
IK2_POP_OUT=<set>   IK2_PVSK / IK2_XGLOBAL / IK2_SCFP16 / IK2_SC_MB  <unset>
--score "@ids-512.txt" --chunk 1   ->  payload 1c874e32e7023ab4
                                       NLL 2.754963, PPL 15.720465
greedy 40 tokens                   ->  de1aa7dbdeb2be5a
40k depth greedy (live gates)      ->  e3830cb138
```
**Windows** (`labport\gate65.txt`):
```
same recipe, IK2_XGLOBAL UNSET (it perturbs the gate)
greedy 40  -> 7c90ec21…
--score --chunk 1  ->  NLL 4.761659 / PPL 116.9398
```
The payload digest is **not** reconstructible from the CLI alone (the harness isn't in the
tree) — don't fake it. The 31-position canonical run cannot see a *decode-only* change; say so
instead of presenting it as evidence.

### Traps that cost us real time
- **`--tokens` splits on COMMAS only.** A space-separated id file silently benches a 1-token
  prompt.
- `--score` needs its **own `@file` argument**; `IK2_SCORE_OUT` writes the per-position lines;
  `--chunk N` picks the prefill chunking used for scoring (chunk 1 = decode-true T=1 routing).
- **`IK2_CPU_FRAC=0.5` makes greedy decode non-reproducible** (the lane split is
  timing-driven). All identity gates run with it at 0.
- **`--serve` mode prints none of the knob banners** — prove enablement from
  `/proc/<engine>/environ` (lab) or the config + behaviour (Windows), never from the log.
- `IK2_LANE_THREADS` is **not** the CPU_FRAC lane's knob (it sizes a different parity server).
- **nsys is dead on the Windows box** (collects zero CUDA events, two versions). Use a
  temporary `cudaEvent` ring added to `src/`, always reverted, with a sum-exceeds-wall check.
- `/opt/cuda` (13.4) cannot disassemble sm_61 — use `/opt/cuda-12.8/bin/cuobjdump`.

---

## 7. Operational knowledge (both boxes)

### The lab
- `ssh -o BatchMode=yes lab` — the login shell is **fish**. Simple argument lists work; anything
  compound needs a script written **locally with LF endings**, `scp`'d, then
  `ssh lab "bash /tmp/x.sh"`. PowerShell here-strings inject CRLF and break the shebang.
- **No git credentials.** Pushes must travel as a bundle from Windows:
  `git bundle create x.bundle <base>..ik2-tuned` → scp → `git fetch --force` on the lab.
  `--force` is mandatory: after history rewrites the ref is non-fast-forward.
  **Reset to an explicit sha, never to a ref**, and assert `HEAD == sha` — a stale
  `refs/remotes/bundle/*` once sent the tree back to a months-old commit.
- Server stop is **SIGTERM** (~51 s drain). SIGINT is ignored on detached starts.
  Restart:
  ```bash
  cd /home/lab/maya; setsid nohup .venv/bin/python -u serve/server.py --engine maya \
    --config maya-inkling-2-mini-lab.json --host 0.0.0.0 >> server-relaunch.log 2>&1 < /dev/null &
  ```
  Ready in ~20-25 s. Rebuild target is `maya-ik2 ik2_kernels_test` (the full `cmake --build build`
  fails on an unrelated `ds4_gguf_test` wmma case).
- **Desktop control (owner's shortcut):** `Lab Server (Maya).lnk` on the Windows desktop runs
  `C:\LLM models\lab-ctl\lab-server-toggle.ps1` — down ⇒ start, up ⇒ confirm-then-stop, with the
  result in a message box. It calls `ssh lab bash /home/lab/maya/lab-serve-start.sh` /
  `lab-serve-stop.sh` (both idempotent; the stop script takes a `PORT=` override so it can be
  tested against a dummy listener instead of the live server). Measured: stop 52 s, start 24 s.
  `-Check` prints UP/DOWN without a dialog.
- **`ik2_kernels_test` cannot run with the server up** (cudaMalloc OOM) — a gate round costs
  ~44 min of downtime.
- ~31 untracked bench scripts were moved to `/home/lab/bench-archive/2026-11-30`.
- **The lab is the production server.** Ask before touching it.

### Windows
- Launch detached with
  `Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=...; CurrentDirectory=...}`.
  `Start-Process` children die when the launching shell tears down — and
  `Start-Process -RedirectStandardOutput` **truncates** the run log.
- `serve/server.py:3407 _save_port` **silently bumps** a second launch to 8096+ and rewrites
  the config. That is how historical 8097-8100 launches happened.
- The live config must be **valid JSON**: single backslashes in paths (e.g. `"C:\LLM models\…"`)
  make it unparseable and the server simply won't start.
- Pushes to GitHub take 2-8 minutes and silently outrun short timeouts (exit 143 = SIGTERM,
  no output) — they do succeed. Use `GIT_TERMINAL_PROMPT=0` + a 480 s timeout, and confirm with
  `git ls-remote fork refs/heads/ik2-tuned` against `git rev-parse HEAD`.
- Bench prompt `labport\gate65.txt`; deep prompt is a comma-joined id list (~54k).
- #1 cause of "prompt stuck / 1-2 tok/s": **zero free VRAM** (see below).

### The single most expensive bug we hit
`IK2_ROOM_MB=64` left the card at **0 MiB free**. The driver pages in the middle of a routing
D2H wait: 120 stalls in 546 requests, worst **69.9 s**, and 7 engine deaths by our own watchdog
(`ik2_watch.h` exits 3 after 8 s). Raising it to **512** on Windows (256 on the lab) removed
all of it. If a user reports "the prompt froze and then it was very slow", check free VRAM
first.

---

## 8. Current state

### Windows — `ik2-tuned` @ `4e9c3903` = `fork/ik2-tuned` (pushed, identity TokenTinkererAI)
- config `maya-inkling-2-mini.json` md5 **`B745DBD467556E262B009AE45C0A1BE8`**, 15 env keys:
  `IK2_UNSUPPORTED`, `KV=fp8`, `WARM`, `ROOM_MB=512`, `POP_OUT`, `CCACHE`, `XGLOBAL`, `E4LUT`,
  `KT_WARPS`, `KVLEND`, `CPU_FRAC=0.5`, `AT2S`, `PROMOTE`, `EXPA`, `WATCH`.
- binary `build\Release\maya-ik2.exe` 10,881,024 B; backups `maya-ik2.pre-{expc,expd,abl,headrec,tokprof,at4win,rtab,shortpf}.exe`, `maya-ik2.tree.exe`.
- no server running (clients use the lab).

### Lab — `lab-a2` @ `4e9c3903` (synced 2026-12-02: same code as Windows, kernel tests all passed)
- binary `build/maya-ik2` 27,018,560 B built from that tree; served spot-check after the sync
  read **23.9 / 24.0 tok/s** on a 16- and a 22-token prompt, coherent answers, `first token
  0.62 / 0.78 s`, `/v1/models` 200, VRAM 7,897 / 208 MiB.
- config `maya-inkling-2-mini-lab.json` md5 **`0adbd0f6408838be50244522ea6c822d`**, unchanged
  across the sync (backup at `/tmp/lab-cfg-backup.json`).
- 21 env keys incl. `IK2_AT4=1`, `IK2_SCFP16=1`, `IK2_SC_MB=512`, `IK2_PVSK=4`, `IK2_EXPA=1`,
  `IK2_EXPB=1`, `IK2_HEADQ=1`, `IK2_PROMOTE=1`, `IK2_DOWNREG=1`, `IK2_ROOM_MB=256`,
  `IK2_E4LUT=0`. Args end `--drafting off --chunk 4096`.
- Note: the lab **does not** have `ROOM_MB 512` (it never needed it) but the sync brings the
  serve fixes (warm-up, loop-guard pacing, dashboard CSS) automatically.

### Known untracked / deliberate leftovers
`labport/` (Windows gate harness), `stall-watch.ps1`, and four `serve/*.bak-*` backups.
A corrupt pre-existing ledger row sits at `ledger.jsonl` line 41 (`e5-round1`) — noted, untouched.

---

## 9. Open items, ranked

1. ~~**Lab sync verification**~~ — **done 2026-12-02**: lab on `4e9c3903`, kernel tests
   `all passed`, `/v1/models` 200, config md5 unchanged, served 23.9-24.0 tok/s on short
   prompts (no decode regression), and the new serve code is visibly live
   (`warm-up: 1.0 s (cold kernels captured)`).
2. **Shallow per-visit fixed cost** — the instrumented table leaves `norms 2.20 ms` and
   `attention 2.12 ms at only 65 keys` off-roofline by an order of magnitude, plus `4.40 ms` of
   launch gaps. Neither has been priced. Norms for 48 launches of 9 KB each should be ~0.2 ms.
3. **Deep attention (9.43 ms, 25.4% at 54k)** — proven *reduction*-bound, not bandwidth
   (969 MB/token at 103 GB/s vs a 421 GB/s pattern ceiling). The one untried knob is the
   **split count**: AT4 used P=128 and paid the partial reduction 128×, which is exactly why it
   lost on Windows while winning on the lab's geometry. Sweep P before rewriting anything.
4. **Push discipline** — anything left unpushed is listed above; pushes are slow but they work.
5. **Lab housekeeping** — untracked files are archived; the lab clone still has no credentials.

---

## 10. Rules for whoever picks this up

- Commits are authored **and** committed as
  `TokenTinkererAI <337681514+TokenTinkererAI@users.noreply.github.com>` (repo-local `git config`
  is set on all three trees). Never `maya@localhost`, `lab@lab`, `Nico`, or `Digitals06`.
- **Lossless first.** Every gate defaults OFF unless the owner enabled it after seeing numbers.
- **Never enable a lossy knob yourself**, and never change the live configs to "help".
- **Never touch the lab while it is serving** unless the owner asked for downtime, and always
  report the downtime you caused.
- A **null result is a result** — record it with the number that killed it, keep the patch
  outside git, and say plainly that it did not clear the bar.
- Instrument, then revert. `grep` the marker to prove it's gone, rebuild, re-run the identity
  gate.
