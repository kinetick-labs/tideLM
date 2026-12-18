//! EXL3 hybrid pack layout & per-tensor codebook marker validation for
//! `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-Hybrid-3.14`.
//!
//! CRITICAL: `experts_exl3/pack.json` in this checkpoint lists `"mul1": "0x94d049bb"`,
//! whereas every actual safetensors tensor (`*.mul1` in `exl3_h2_full.safetensors` and
//! `lm_head_5b.safetensors`, and `mul1` in `experts_LXX_bXX.safetensors`) stores
//! `0x83dcd12d` (matching `tideLM` `CB_MUL1 = 2`). We ALWAYS read and verify the actual
//! tensor marker and never trust the JSON string.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use serde_json::Value;
use crate::Result;

/// Expected EXL3 `mul1` codebook constant matching `exl3_moe_cuda.cu` `CB_MUL1 = 2`.
pub const MUL1_EXPECTED: u32 = 0x83dcd12d;

/// EXL3 `K2` (half-bits per weight) from a trellis tensor's trailing int16 dimension `tw`.
/// Each 16x16 tile has `tw = bpw * 16` int16 elements = `8 * K2` int16 elements.
pub fn k2_from_trellis_width(tw: usize) -> Result<i32> {
    if tw == 0 || (tw % 8) != 0 {
        return Err(format!("invalid EXL3 trellis width {tw}: must be a positive multiple of 8").into());
    }
    let k2 = (tw / 8) as i32;
    if !(2..=16).contains(&k2) {
        return Err(format!("EXL3 K2={k2} (tw={tw}) outside supported range 2..=16").into());
    }
    Ok(k2)
}

/// Parse a little-endian `I32` (4-byte) or `I64` (8-byte) `.mul1` tensor value and verify
/// that it equals `MUL1_EXPECTED` (`0x83dcd12d`).
pub fn verify_mul1_bytes(tensor_name: &str, bytes: &[u8]) -> Result<u32> {
    let val = match bytes.len() {
        4 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        8 => u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as u32,
        n => return Err(format!("{tensor_name}: expected 4 or 8 bytes for mul1 marker, got {n}").into()),
    };
    if val != MUL1_EXPECTED {
        return Err(format!(
            "{tensor_name}: unsupported EXL3 mul1 marker 0x{val:08x} (expected 0x{MUL1_EXPECTED:08x})"
        ).into());
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpertShardSpec {
    pub block_idx: usize,
    pub path: PathBuf,
    pub rate_bpw: f32,
}

#[derive(Debug, Clone)]
pub struct PackLayout {
    pub model_dir: PathBuf,
    /// Base BF16/F32 trunk shard (`model-00001-of-00002.safetensors`).
    pub trunk_shard: PathBuf,
    /// EXL3 H2 dense projections (`exl3_h2_full.safetensors`).
    pub exl3_trunk: PathBuf,
    /// Optional EXL3 5-bit lm_head override (`lm_head_5b.safetensors`), falls back to `exl3_trunk`.
    pub lm_head: Option<PathBuf>,
    /// Optional NVFP4 48k draft head (`draft_head_48k.safetensors`).
    pub draft_head: Option<PathBuf>,
    /// Per-MoE-block EXL3 routed expert shard specs keyed by `block_idx` (`0..40`).
    pub expert_shards: BTreeMap<usize, ExpertShardSpec>,
}

/// Parse `experts_exl3/pack.json` into a block-indexed map of expert shards.
/// Deliberately ignores the top-level `"mul1"` JSON metadata field; per-shard `mul1` tensors
/// are validated when each safetensors shard is opened.
pub fn parse_experts_pack_json(raw: &Value, experts_dir: &Path) -> Result<BTreeMap<usize, ExpertShardSpec>> {
    let layers = raw
        .get("layers")
        .and_then(|v| v.as_object())
        .ok_or("experts_exl3/pack.json: missing `layers` object")?;
    let mut out = BTreeMap::new();
    for (k, entry) in layers {
        let block_idx: usize = k.parse().map_err(|_| format!("invalid block key {k:?}"))?;
        let rel = entry
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("block {block_idx}: missing `file`"))?;
        let rate = entry
            .get("rate")
            .and_then(|v| v.as_f64())
            .unwrap_or(3.0) as f32;
        out.insert(block_idx, ExpertShardSpec {
            block_idx,
            path: experts_dir.join(rel),
            rate_bpw: rate,
        });
    }
    Ok(out)
}

impl PackLayout {
    pub fn discover(model_dir: &Path) -> Result<Self> {
        let trunk_shard = model_dir.join("model-00001-of-00002.safetensors");
        if !trunk_shard.is_file() {
            return Err(format!("missing {}", trunk_shard.display()).into());
        }
        let exl3_trunk = model_dir.join("exl3_h2_full.safetensors");
        if !exl3_trunk.is_file() {
            return Err(format!("missing {}", exl3_trunk.display()).into());
        }
        let lm_head = [model_dir.join("lm_head_5b.safetensors")]
            .into_iter()
            .find(|p| p.is_file());
        let draft_head = [model_dir.join("draft_head_48k.safetensors")]
            .into_iter()
            .find(|p| p.is_file());

        let experts_dir = model_dir.join("experts_exl3");
        let pack_json_path = experts_dir.join("pack.json");
        let raw: Value = serde_json::from_slice(&std::fs::read(&pack_json_path)?)?;
        let expert_shards = parse_experts_pack_json(&raw, &experts_dir)?;

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            trunk_shard,
            exl3_trunk,
            lm_head,
            draft_head,
            expert_shards,
        })
    }
}
