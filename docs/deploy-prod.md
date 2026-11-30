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
| `switch-to-tidelm.sh` | refuses if `~/gpu.lock` is held; stops TensorFold, starts tideLM, waits for `/health`, runs `check.sh`; any failure → rollback |
| `rollback-to-tensorfold.sh` | stops tideLM, starts TensorFold (default reserve, then transient `EXTRA_ENV=TENSORFOLD_MEMORY_RESERVE_GIB=4.3`, unset right after; `serve.sh` is never edited) |
| `check.sh [PORT] [MODEL]` | `/health` 200, `/v1/models` 200 listing the model, a short chat, and the thinking cap (reasoning ≤ 1025, answer ≤ `max_tokens`) |

Both scripts log to `~/tidelm-prod-switch.log`.

## The frozen profile

| setting | value | why |
|---|---|---|
| port / model id | `PORT=8083`, `SERVED_MODEL_NAME=GLM-5.3-Flash` | what the clients (mercury 192.168.1.70 / .71) call today |
| INT8 dense prefill | `TIDELM_INT8_DENSE=1`, `_MIN=256` | PR #8: TTFT −6 % |
| c4s75 | `GLM_LANE_CHUNK=4096`, `GLM_PREFILL_SHARE=0.75` | 2nd-request TTFT beside a decoding lane |
| thinking | `TIDELM_THINKING_BUDGET=1024`, `TIDELM_THINKING_RESERVE=1024` | TensorFold's `--thinking-budget 1024 --thinking-reserve 1024` (PR #9 + #10) |
| reasoning effort | `GLM_REASONING_EFFORT=max` | the chat template's default (`low`/`high` honoured, anything else → Max): what TensorFold renders when a request sends no effort. `low` makes the model close `</think>` at once |
| drafting | MTP depth 7, cal 0.36 | DFlash2 stays **off** (open question, below) |
| vision | `GLM_VISION=1` | image input as TensorFold (`--vision`) |
| routing state | `RUST_GLM_STATE_DB=…/prod.npz` | prod's own file, never the bench's `pg-work.npz` |

Requires: PR #10 (the GLM decode loop applying the budget and answer limit). Without it the budget
never fires on GLM and the answer is not limited after an early `</think>`.

## Build

```bash
git clone https://github.com/kinetick-labs/tideLM.git ~/tidelm-prod   # or a worktree
cd ~/tidelm-prod && git checkout glm-flash-exl3-dense                 # with #10 merged
DOCKER_BUILDKIT=1 docker build --target rust -t tidelm-rust:prod .
cid=$(docker create tidelm-rust:prod)
docker cp "$cid:/usr/local/bin/tidelm-server" ~/tidelm-rust-bin/tidelm-server-prod; docker rm -f "$cid"
```

`IMAGE=tidelm:pg` is the serving image (CUDA libs, NCCL); the binary is mounted from `RUST_BIN`.

## Switch / rollback

```bash
cd ~/tidelm-prod
deploy/prod/install.sh                 # once; check ~/.config/tidelm-prod/glm53-tidelm.env
deploy/prod/switch-to-tidelm.sh        # TF -> tideLM, auto-rollback on failure (~2-3 min)
deploy/prod/check.sh 8083 GLM-5.3-Flash
deploy/prod/rollback-to-tensorfold.sh  # back to TF at any time
```

### Make it stick (only after a few hours on tideLM)

`switch-to-tidelm.sh` enables nothing, so a reboot brings TensorFold back (it is the enabled unit).
To make tideLM the boot default:

```bash
systemctl --user disable glm53-tensorfold.service && systemctl --user enable glm53-tidelm.service
```

and the reverse to undo it.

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

## Open

- DFlash2 vs MTP-7: TensorFold's decode lead with reasoning text is the drafter. tideLM's DFlash2
  path exists (`GLM_DRAFTER=dflash2`) but measured accept 1.04 (docs/dflash2-campaign.md).
- Vision is ~1.7 s slower (tower loaded on demand).
