# NemoChonk trunk overlay (`--trunk-overlay`, opt-in)

Status: implemented on `feat/nemochonk-trunk-overlay` (from `main` @ `d91f775`), compiled, loader
validated on the real Basalt overlay; **no live speed / quality number yet** (see "Bench plan").

Without `--trunk-overlay` nothing changes: `NemoChonkWeights::load` calls
`load_with_overlay(.., None)`, the fused-projection fields stay `None`, and every forward path
takes the original branch. The default path stays bit-exact.

## Active weight bytes per decoded token today (Hybrid-3.14, measured from the safetensors headers)

| category | bytes / token | share |
| --- | ---: | ---: |
| GDP attention, 32 layers (wq/wk/wv/wo_gate/wo; wk is 6-bit) | 1.210 GB | 36.0 % |
| Sparse-MQA attention, 8 layers (all 6-bit) | 0.161 GB | 4.8 % |
| dense MLP, 4 layers (6-bit) | 0.227 GB | 6.7 % |
| shared experts, 28 layers (4-bit) | 0.353 GB | 10.5 % |
| latent down/up projections, 28 layers (4-bit) | 0.066 GB | 2.0 % |
| routed experts, top-10 (8 layers 3.5 bpw, 20 layers 3.0 bpw) | 0.698 GB | 20.7 % |
| BF16 trunk (GDP decay/beta, conv, DSA indexer, routers, norms) | 0.144 GB | 4.3 % |
| lm_head (5-bit EXL3, `lm_head_5b.safetensors`) | 0.504 GB | 15.0 % |
| **total weights** | **3.363 GB** | |

The engine's own load-time report prints the same total (3.363 GB). KV / GDP state traffic is
extra and small at short context (8 SMQA layers, FP8 KV: ~4 KB/token of context).

So **Hybrid-3.14 already has a quantized trunk** (H2 pack: 4-bit and 6-bit EXL3, `exl3_h2_full.safetensors`,
2.62 GB including an unused 6-bit `output`) **and a 5-bit EXL3 lm_head**. `0xBakeer/...EXL3-H2-MXFP4`
ships the same `exl3_h2_full.safetensors` (2,621,973,988 bytes) and the same `lm_head_5b`.
Basalt's "5.44 -> 3.16 GB/tok" starts from a lossless MXFP8 trunk + BF16 head; its overlay endpoint
(3.36 GB/tok for trunk 4-bit + head 6-bit) is where tideLM already is.

## What the public overlays contain

- `aktor-lab/NemoChonk-Nano-95B-A7B-Basalt` `.ncto` v1, EXL3 mul1, trunk 4.0 bpw:
  `nemochonk_trunk_exl3_4.0bpw.ncto` (1.70 GB, MXFP8 head), `..._head_6.0bpw.ncto` (2.30 GB),
  `..._head_4.0bpw.ncto` (2.10 GB). GDP `wq|wk|wv|wo_gate` fused into `blk.B.gdp_qkvz` [3072, 18432],
  Sparse-MQA `wq|wk|wv` fused into `blk.B.attn_qkv` [3072, 4608]; trellis stored output-major.
  Also 7 MTP projections (not applied: tideLM runs MTP in BF16).
- `kindlingai/mistral-5-nano-95b-dense-exlr8`: 44 shards, ~1.4 GiB, EXLR8 `k4 pmcgx`
  (E4M3-rounded codebook, 128-channel units, its own record layout). Not loadable by this code; refused with a message.

Expected traffic with the Basalt t4h6 overlay on Hybrid-3.14 (from the overlay directory):
trunk EXL3 2.017 -> ~1.66 GB, lm_head 0.504 -> 0.605 GB, total about 3.10 GB/tok (-7.7 %).
With the t4h4 overlay: lm_head 0.403 GB, total about 2.90 GB/tok (-13.7 %).
Bandwidth ceiling at 273 GB/s: 81 tok/s today, ~88 (t4h6) / ~94 (t4h4). tideLM plain decode is
48.5 tok/s, i.e. ~160 GB/s effective, so the gain is bounded by kernel efficiency as much as by bytes.

## Usage

```bash
tidelm-server --model-dir ~/models/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-Hybrid-3.14 \
  --trunk-overlay ~/tidelm-overlay-build/overlays/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto ...
```

`--trunk-overlay` takes a `.ncto` file, a native EXL3 safetensors file (H2 naming), or a directory
holding either. Load-time checks: magic/version/size, `type == 160 + k2`, trellis bytes, suh/svh
lengths, K/N against the model, mul1 marker for native files, every overlay tensor consumed.
The log prints per-tensor replacements and active GB/token before and after.

## Bench plan (needs a GPU window with `~/gpu.lock.d`, :8083 stopped)

1. Smoke + greedy parity-of-kind: base vs overlay, `--mtp 0` and `--mtp 3`, compare tokens (overlay is lossy,
   so compare agreement rate, not bit-exactness) and tok/s.
2. Same prose / code / tool / 8K prompts as the DFlash2 diagnostic, greedy and stochastic, mtp 0 / 3.
3. Quality: held-out NLL or KL against the default weights on a few thousand tokens.
4. Also try `nemochonk_trunk_4.0bpw_head_4.0bpw.ncto` (max-speed head).
