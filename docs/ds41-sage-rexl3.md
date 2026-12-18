# DeepSeek-V4.1-Flash SAGE-REXL3 1.55bpw on 1× DGX Spark

Recipe for serving [`vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw`](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) natively in TideLM's Rust engine (`tidelm-engine` / `tidelm-server`) on a **single NVIDIA DGX Spark (GB10, 128 GiB unified memory, `sm_121a`)** with **MTP (DSpark)** enabled.

## Checkpoint layout

- **Disk footprint:** 298.28 GiB (35 files, 17 safetensors shards).
  - Shards 1–15 (~108.2 GiB text): GPU-resident weights in mixed native FP8 + EXL3 (`CB_MUL1`).
  - Shards 16–17 (~189.1 GiB): Engram lookup tables streamed on demand from NVMe (`engram_token_map.u32`).
- **Quantization:**
  - Routed experts (trunk `40 × 384 = 15,360`, MTP `3 × 128 = 384`): variable half-bit EXL3 `K2 = 2..8` (1.0–4.0 bpw, avg 1.55 bpw; trunk = 98.32 GiB, MTP = 2.39 GiB).
  - Dense EXL3 projections (`wq_b`, `wo_b`, `shared_experts.w{1,3,2}`, `head`): `K2 = 10..12` (5.0–6.0 bpw). `head` is dequantized at boot into FP8 32×32 block-scaled (663 MB via `TIDELM_DS_HEAD_FP8=1`).
  - Remaining weights (`wq_a`, `wkv`, `wo_a`, indexer, MTP non-experts): native FP8.
  - Root Hugging Face `config.json` (nested `text_config` + `vision_config`) is parsed automatically by `Config::load`.

## Quick start

### Option A: via `scripts/tide.sh`

```bash
cp configs/ds41-flash-155-exl3.env.example .env.ds41-flash-155
# Edit MODEL_DIR in .env.ds41-flash-155
scripts/tide.sh build .env.ds41-flash-155
scripts/tide.sh start .env.ds41-flash-155
```

### Option B: standalone `docker run`

```bash
docker run -d --name tidelm-ds41-exl3 --gpus all --ipc=host --network host \
  -v /path/to/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw:/models/ds41-155:ro \
  -e TIDELM_DS_HEAD_FP8=1 \
  -e TIDELM_PACKED_KV=1 \
  --entrypoint /usr/local/bin/tidelm-server \
  tidelm:local \
  --resident --graphs \
  --model-dir /models/ds41-155 \
  --served-model-name deepseek-v4.1-flash-exl3 \
  --host 0.0.0.0 --port 8000 \
  --max-seq 65536 --lanes 1 --vision 0 \
  --depth confidence --copy-draft 1 \
  --hot-ring 0 --pf-load 0 \
  --swa-replay 1 --prefix-cache 1 --prefix-snapshots 16
```

## GPU parity verification (`exl3_ds41_check`)

Run on GB10 (`sm_121a`) across dense shapes (`wq_b`, `wo_b`, `sh_w1`, `sh_w2`, `head_sl`, `K2 = 2..12`, `T = 1, 16`) and variable-`K2` MoE (`H = 5120`, `inter = 2304`, `K2 = 2..8`, `T = 1, 4, 16, 32`):

- All 22 dense linear checks PASS (`max_abs_diff` = `1.63e-2` to `6.79e-2` in BF16 vs dequantized reference; `to_fp8_block32` PASS).
- All 4 variable-`K2` MoE decode & prefill checks PASS (finite, zero CUDA errors).

## Measured Spark benchmarks (1× DGX Spark GB10, 2026-12-18)

Configuration: 100% resident (`112.71 GiB` device memory, boot `73.2 s`), `--graphs`, `--max-seq 65536`, `--lanes 1`, `--vision 0`, `--depth confidence`, `--copy-draft 1`, `TIDELM_DS_HEAD_FP8=1`, `TIDELM_PACKED_KV=1`, greedy `temperature = 0.0`.

### Prefill (fresh prompts, 0 cached tokens)

| Prompt tokens | Engine prefill time | Engine prefill speed | Client TTFT |
|---:|---:|---:|---:|
| 493 | 0.82 s | **603 tok/s** | 882.6 ms |
| 2,027 | 1.76 s | **1,154 tok/s** | 1,762.1 ms |
| 4,000 | 3.69 s | **1,085 tok/s** | 3,699.8 ms |
| 8,009 | 6.33 s | **1,264 tok/s** | 6,353.6 ms |

### Decode (MTP DSpark `--depth confidence`, 384 output tokens, greedy)

| Workload | Output tokens | Engine decode speed | MTP tok/step |
|---|---:|---:|---:|
| Prose FR #1 | 384 | **33.67 tok/s** | 2.50 |
| Prose FR #2 | 384 | **31.37 tok/s** | 2.14 |
| Prose EN #1 | 384 | **30.01 tok/s** | 2.13 |
| Prose EN #2 | 384 | **29.52 tok/s** | 2.09 |
| Code (Python) | 384 | **37.04 tok/s** | 2.86 |
| Code (CUDA C++) | 384 | **41.46 tok/s** | 3.25 |
| Math reasoning | 384 | **41.04 tok/s** | 3.65 |

### Memory footprint

- **Device at boot:** `112.71 GiB` (trunk experts `98.32 GiB`, MTP experts `2.39 GiB`, FP8 head `663 MB`, pinned `0.20 GiB`).
- **CUDA graphs (127 captured):** `0.46 GiB` device + `0.35 GiB` host heap.
- **Host `MemAvailable`:** `1.62 GiB` median steady, `1.19 GiB` minimum under 8k prefill + 127 graphs. Keep `KEEP_FREE_GB=1` for 100% resident single-Spark serving (or lower `RUST_BUDGET` if running alongside other memory-heavy services).
