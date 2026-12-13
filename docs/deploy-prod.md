# Prod deployment of tideLM on the DGX Spark (GLM-5.3-Flash, drop-in for TensorFold)

Recipe to serve GLM-5.3-Flash SAGE-REXL3 2.48bpw from tideLM on the prod port (:8083) in place of
`glm53-tensorfold.service`, and to go back. **Nothing here switches prod by itself**: `install.sh`
only puts the files in place; `switch-to-tidelm.sh` is the one step that does, and it rolls back on
its own if the checks fail.

Files (`deploy/prod/`):

| file | what |
|---|---|
| `glm53-tidelm.service` | systemd **user** unit; `Conflicts=glm53-tensorfold.service` (both ways) |
| `glm53-tidelm.env.example` | the frozen, validated profile (copied to `~/.config/tidelm-prod/glm53-tidelm.env`) |
| `install.sh` | copies the unit and the profile, `daemon-reload`; starts and enables nothing |
| `switch-to-tidelm.sh` | refuses if `~/gpu.lock` is held; stops TensorFold, starts tideLM, waits for `/health`, runs `check.sh`, updates Hermes (`hermes.sh apply` + a request through Hermes), then makes tideLM the boot default; any failure → rollback |
| `rollback-to-tensorfold.sh` | stops tideLM, starts TensorFold (default reserve, then transient `EXTRA_ENV=TENSORFOLD_MEMORY_RESERVE_GIB=4.3`, unset right after; `serve.sh` is never edited), restores the boot default and the Hermes config |
| `hermes.sh apply\|restore\|ping\|show` | Hermes (`hermes-agent` container, `~/Documents/Docker/Hermes/.hermes/config.yaml`): `apply` backs up to `config.yaml.bak-tidelm-<ts>`, sets the `glm` provider's `context_length` to 524288 (only that line), restarts Hermes; `restore` puts the previous value back |
| `check.sh [PORT] [MODEL]` | `/health` 200, `/v1/models` 200 listing the model, a short chat, and the thinking cap (reasoning ≤ 1025, answer ≤ `max_tokens`) |

Both scripts log to `~/tidelm-prod-switch.log`.

## The frozen profile

| setting | value | why |
|---|---|---|
| port / model id | `PORT=8083`, `SERVED_MODEL_NAME=GLM-5.3-Flash` | what the clients (mercury 192.168.1.70 / .71, Hermes) call today |
| context | `GLM_MAX_SEQ=524288`, `GLM_KV_TOKENS=1048576`, `GLM_LANES=2` | 2 requests at once, 524,288 positions each, KV 7.35 GB (TensorFold: 262,144) |
| expert slots | `GLM_SLOTS=9300` | what fits beside the 2 × 524288 KV with ≥ 7 GiB MemAvailable |
| expert skip | `TIDELM_EXPERT_SKIP_DECODE=0.07` | PR #6: decode +4 % prose / +8 % code, gate 6/6, NLL +0.045 |
| INT8 dense prefill | `TIDELM_INT8_DENSE=1`, `_MIN=256` | PR #8: TTFT −6 % |
| prefill_fat_kernel specialization | compiled in (no flag) | PR #13: live m-block count (1..4) specialized at compile time; bit-exact, TTFT 8k −3.5 % / 27k −3.0 % |
| adapt out of the TTFT | `TIDELM_ADAPT_ASYNC_TTFT=1` | PR #14: `eng.adapt(512)` after the first token; mode 1 bit-exact, cold 8k TTFT −0.8 s (−10 %), domain shift −0.45 s; the 2nd token waits for the cold adapt |
| copier + lookup drafts | `GLM_COPY=1`, `GLM_LOOKUP=8` | rounds copying a span of the prompt (file rewrite / JSON replay) 47 → 78 tok/s (+66 %), short n=1 −2.9 %, n=2 +0.8 %, gate 6/6, MemAvailable min −0.19 GiB |
| listed draft head (EXL3) | `GLM_DRAFT_VOCAB_EXL3=1` | PR #17: 57,344-id FP8 draft head built from the EXL3 `lm_head` at load (verifier unchanged, greedy same tokens); short n=1 +10.1 %, n=2 +2.3 %, gate 6/6, +0.22 GiB |
| shared prefix KDA store | `TIDELM_SHARED_PREFIX_KDA=1`, `TIDELM_PREFIX_CACHE_DIR=…/tidelm-rust-state/prefix-cache`, `_MAX_ENTRIES=8`, `_GB=16`, `_MIN=512`, `TIDELM_PREFIX_CUTS=2`, `TIDELM_PREFIX_STAGE_MB=16` | PR #19: disk segments with the KDA state shared by both lanes, message-boundary cuts; 7k prompt concurrent TTFT ÷10.5 / ÷70, after eviction ÷31, restore 40 ms, `O_DIRECT` (no page-cache leak), gate 6/6, MemAvailable min flat |
| c4s75 | `GLM_LANE_CHUNK=4096`, `GLM_PREFILL_SHARE=0.75` | 2nd-request TTFT beside a decoding lane |
| thinking | `TIDELM_THINKING_BUDGET=1024`, `TIDELM_THINKING_RESERVE=1024` | TensorFold's `--thinking-budget 1024 --thinking-reserve 1024` (PR #9 + #10) |
| reasoning effort | `GLM_REASONING_EFFORT=max` | the chat template's default (`low`/`high` honoured, anything else → Max): what TensorFold renders when a request sends no effort. `low` makes the model close `</think>` at once |
| drafting | MTP depth 7, cal 0.36 (+ copier/lookup and the listed EXL3 draft head above) | DFlash2 stays **off** (open question, below) |
| vision | `GLM_VISION=1` | image input as TensorFold (`--vision`) |
| routing state | `RUST_GLM_STATE_DB=…/prod.npz` | prod's own file, never the bench's `pg-work.npz` |

Requires: PR #10 (the GLM decode loop applying the budget and answer limit). Without it the budget
never fires on GLM and the answer is not limited after an early `</think>`. `TIDELM_ADAPT_ASYNC_TTFT`
needs PR #14 (`scripts/rust-up.sh` forwards it; without it the variable is silently dropped). `GLM_DRAFT_VOCAB_EXL3`
needs PR #17 (the engine and `scripts/rust-up.sh`'s forwarding; with an older binary or checkout it is a no-op). `TIDELM_SHARED_PREFIX_KDA`
needs PR #19 (same; `deploy/prod/install.sh` creates `TIDELM_PREFIX_CACHE_DIR`, which `rust-up.sh` mounts read-write).

## Build

```bash
git clone https://github.com/kinetick-labs/tideLM.git ~/tidelm-prod   # or a worktree
cd ~/tidelm-prod && git checkout main                                 # with #13 + #14 + #17 + #19 merged
# the build cache keeps old object files when the checkout's mtimes are older than the cached ones:
# touch the sources so tidelm-kernels / tidelm-glm really recompile (~7 min, not seconds)
find . -path ./.git -prune -o -type f -exec touch {} +
DOCKER_BUILDKIT=1 docker build --target rust -t tidelm-rust:prod .
cid=$(docker create tidelm-rust:prod)
docker cp "$cid:/usr/local/bin/tidelm-server" ~/tidelm-rust-bin/tidelm-server-prod; docker rm -f "$cid"
```

Check the binary is the new one before swapping it in: `strings tidelm-server-prod | grep -c
TIDELM_ADAPT_ASYNC_TTFT`, `GLM_DRAFT_VOCAB_EXL3` (PR #17) and `TIDELM_SHARED_PREFIX_KDA` (PR #19) above 0 and ~102.3 MB (the #13 specializations add ~4.3 MB; nvcc 108 s → 384 s).

`IMAGE=tidelm:pg` is the serving image (CUDA libs, NCCL); the binary is mounted from `RUST_BIN`.

## Switch / rollback

```bash
cd ~/tidelm-prod
deploy/prod/install.sh                 # once; check ~/.config/tidelm-prod/glm53-tidelm.env
deploy/prod/switch-to-tidelm.sh        # TF -> tideLM, auto-rollback on failure (~2-3 min)
deploy/prod/check.sh 8083 GLM-5.3-Flash
deploy/prod/rollback-to-tensorfold.sh  # back to TF at any time
```

### Boot default

After its checks pass, `switch-to-tidelm.sh` enables `glm53-tidelm` and disables `glm53-tensorfold`,
so a reboot keeps tideLM (otherwise TensorFold would come back at 262,144 while Hermes expects
524,288). `rollback-to-tensorfold.sh` undoes it; by hand:

```bash
systemctl --user disable glm53-tidelm.service && systemctl --user enable glm53-tensorfold.service
```

## Validation (2026-11-30, one Spark, budget 1024/1024 + INT8 + c4s75 + effort max)

TensorFold numbers: prod, same benches (`conc2.py`, `benchtok2.py`, 384-token answers with
`ignore_eos`, 1408 tokens a request both sides, both reasoning 1025 tokens).

| | TensorFold a / b | tideLM a / b |
|---|---|---|
| TTFT 8k (s) | 9.30 / 9.28 | **7.71 / 7.74** |
| TTFT 27k (s) | 29.71 / 29.74 | **25.56 / 25.59** |
| 2×7.1k, 2nd TTFT (s) | 16.74, 16.65 / 16.70, 16.64 | **14.60, 15.68 / 14.59, 14.46** |
| decode n=1 (tok/s) | **31.4 / 32.2** | 29.8 / 28.8 |
| n=2 aggregate (tok/s) | **42.3 / 42.6** | 39.8 / 39.0 |
| n=4 TTFT median / max (s), aggregate | 30.8 / 70.2, 43.7 · 32.2 / 69.7, 43.5 | 28.8 / 72.5, 42.0 · 33.2 / 71.5, 41.9 |
| n=8 TTFT median / max (s) | 87.6 / 182 · 86.3 / 186 | 94.2 / 204 · 102.4 / 203 |
| n=8 aggregate (tok/s), wall (s) | **45.4, 248 / 45.0, 251** | 42.6, 264 / 42.0, 268 |
| reasoning / answer tokens (shorts) | 1025 / 383 | 1025 / 383 |
| MemAvailable min (GiB) | 3.36 / 2.01 | **8.95 / 8.94** |
| gate | 6/6 | 6/6 |
| vision (64×64 red PNG) | `Red`, 0.94 s | `Red`, 2.6 s |
| reasoning quality set (6 prompts) | 6/6 | 6/6 |

Prefill and memory favour tideLM; decode under real reasoning favours TensorFold (~5-10 %), which
drafts with DFlash2 where tideLM uses MTP-7.

## 2 × 524288 test and switch (2026-11-30, 22:00–22:24 UTC)

Prod profile on :8000 before the switch (`~/pg-logs/prodw.sh`):

| | result |
|---|---|
| boot, slots 9700 | MemAvailable 4.37 GiB → rejected (memguard kills under 4) |
| boot, slots 9300 | 46 s, MemAvailable 7.81 GiB, KV 7.35 GB (524,288 a lane, 1,048,576 over 2) |
| 499,855-token request (needle) | answered `48213-ORCHID`, TTFT 643 s, then 40.9 tok/s |
| lane 2 during that prefill | 3 budget prompts served (~9.6 tok/s), BUDGET PASS (reasoning 1025) |
| MemAvailable min (whole window) | **7.36 GiB** |
| vision / ignore_eos | PASS (2.2 s) / PASS |
| quality set | 6/6 (the grader logged 5/6: `17 \times 23` in LaTeX missed its regex; the answer is right) |
| decode n=1 / n=2 aggregate (tok/s) | 34.3 / 44.2 |
| gate | 6/6 |

Then `switch-to-tidelm.sh`: health/models 200, chat, budget (rt 1025), Hermes 262144 → 524288,
restarted, request through Hermes `OK`, boot default switched. On :8083 after: check.sh, vision and
Hermes all pass, MemAvailable 7.6 GiB.

## opt1 + opt4 (2026-12-13)

Spark E2E on `:8000`, prod profile, ABAB, before the prod rebuild:

| | off | on | |
|---|---|---|---|
| #13 TTFT 8k (median of 3) | 7762 ms | 7494 ms | −3.5 % |
| #13 TTFT 27k | 25717 ms | 24941 ms | −3.0 % |
| #13 NLL s128 / long8k / long27k | 1.8294 / 1.3958 / 0.7929 | byte-identical | gate 6/6 |
| #14 mode 1, cold 8k TTFT | | −0.8 s (−10 %) | bit-exact 9/9 + 6/6, gate 6/6 |
| #14 mode 1, domain-shift 8k TTFT | | −0.45 s | no decode regression |

Neither adds memory (MemAvailable min within ±0.2 GiB of the reference).

## copier + lookup and listed EXL3 draft head (2026-12-13)

Spark E2E on `:8000`, prod profile, A1 off / B1 on / A2 off:

| | off | on | |
|---|---|---|---|
| `GLM_COPY=1` + `GLM_LOOKUP=8`: file rewrite / JSON replay | 47 tok/s | 78 tok/s | +66 % |
| `GLM_COPY=1` + `GLM_LOOKUP=8`: short n=1 / n=2 | | | −2.9 % / +0.8 % |
| `GLM_COPY=1` + `GLM_LOOKUP=8`: gate, MemAvailable min | 6/6, 7.10 GiB | 6/6, 6.91 GiB | |
| #17 GPU test `exl3_draft_head_fp8_matches_the_exl3_head` | | PASS, rel 2.67e-2, 0/160 scales off | |
| #17 short n=1 | 30.15 tok/s | 33.21 tok/s | +10.1 % |
| #17 short n=2 | 44.20 tok/s | 45.21 tok/s | +2.3 % |
| #17 mean over 18 requests (greedy, sampled, pf8k) | 34.71 tok/s | 35.64 tok/s | +2.7 %, pf8k TTFT flat |
| #17 gate, MemAvailable min | 6/6, 6.92 GiB | 6/6, 6.69 GiB | draft head 57,344 ids, 235 MB |

## shared prefix KDA store (2026-12-13, PR #19)

Spark E2E on `:8000`, prod profile, A1 off / B1 `TIDELM_SHARED_PREFIX_KDA=1` / A2 off, 6,930-token prompt (shared ~6.9k prefix):

| request | A1 off | B1 on | A2 off | B1 |
|---|---|---|---|---|
| cold A | 6305 ms | 6484 ms | 6346 ms | +2.5 % (cut [6916] saved in 70 ms) |
| concurrent, lane C | 9882 ms | 940 ms | 9884 ms | ÷10.5 (restore 40 ms) |
| concurrent, 2nd lane B | 13564 ms | 193 ms | 13567 ms | ÷70 (restore 40 ms) |
| after eviction D | 6322 ms | 203 ms | 6334 ms | ÷31 (restore 40 ms) |

Gate 6/6, short n=1 flat (32.1 → 31.9 tok/s), pf8k TTFT flat (7337 → 7379 ms), MemAvailable min 6.97 GiB
(vs 6.95 / 7.01), Cached +0.10 GiB (vs +0.09 off: no page-cache leak for 685 MB / 4 segments written).
Greedy A1==A2 6/6 but A1==B1 0/6: splitting the prefill at the cut changes the FP accumulation slightly.

## Open

- DFlash2 vs MTP-7: TensorFold's decode lead with reasoning text is the drafter. tideLM's DFlash2
  path exists (`GLM_DRAFTER=dflash2`) but measured accept 1.04 (docs/dflash2-campaign.md).
- Vision is ~1.7 s slower (tower loaded on demand).
