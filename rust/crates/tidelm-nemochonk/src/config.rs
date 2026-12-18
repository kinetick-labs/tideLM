//! NemoChonk (Mistral 5) configuration parser and `hybrid_layer_pattern` decoder.

use std::path::Path;
use serde_json::Value;
use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// `M` in `hybrid_layer_pattern`: 3-step Householder Gated Delta-Product (GDP-3).
    Gdp,
    /// `*` in `hybrid_layer_pattern`: NoPE Sparse MQA with DSA lightning indexer.
    SparseMqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    /// `-` in `hybrid_layer_pattern`: non-gated clamped-ReLU^2 dense MLP.
    Dense,
    /// `E` in `hybrid_layer_pattern`: dual-input shortcut LatentMoE + shared clamped-ReLU^2 MLP.
    MoE,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    /// Logical decoder block index `0..num_blocks` (40 for NemoChonk-Nano-95B).
    pub block_idx: usize,
    /// Megatron sublayer index in `layers.<idx>.attention.*`.
    pub mixer_sublayer: usize,
    /// Megatron sublayer index for FFN weights (`mixer_sublayer + 1` for Dense, `mixer_sublayer` for shortcut MoE).
    pub ffn_sublayer: Option<usize>,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    /// Sequential index among GDP layers (`0..32`) or Sparse MQA layers (`0..8`).
    pub mixer_slot: usize,
}

#[derive(Debug, Clone)]
pub struct PixtralVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub max_image_size: usize,
    pub rope_theta: f32,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tied_embeddings: bool,

    // Sparse MQA + DSA
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    pub dsa_fp8_kv_cache: bool,

    // GDP-3 linear attention
    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel_size: usize,
    pub gdp_num_householder: usize,
    pub gdp_decay_lower_bound: Option<f32>,

    // Wide residual
    pub wide_residual_streams: usize,
    pub wide_residual_max_forget: f32,

    // Activation & MoE
    pub activation_clamp_scale: f32,
    pub moe_num_experts: usize,
    pub moe_num_experts_per_tok: usize,
    pub moe_routed_scale: f32,
    pub moe_expert_hidden_dim: usize,
    pub moe_expert_latent_dim: usize,
    pub moe_expert_latent_rms_norm: bool,
    pub moe_shortcut: bool,

    // Pattern & decoded block table
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<BlockSpec>,
    pub num_gdp_layers: usize,
    pub num_smqa_layers: usize,
    pub num_moe_layers: usize,
    pub num_dense_layers: usize,
    pub vision: Option<PixtralVisionConfig>,
}

impl NemoChonkConfig {
    pub fn num_blocks(&self) -> usize { self.blocks.len() }
    pub fn gdp_q_dim(&self) -> usize { self.gdp_n_qk_heads * self.gdp_qk_head_dim }
    pub fn gdp_k_dim(&self) -> usize { self.gdp_n_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim }
    pub fn gdp_v_dim(&self) -> usize { self.gdp_n_v_heads * self.gdp_num_householder * self.gdp_v_head_dim }
    pub fn gdp_conv_channels(&self) -> usize { self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim() }
    pub fn gdp_out_dim(&self) -> usize { self.gdp_n_v_heads * self.gdp_v_head_dim }
}

/// Detect a NemoChonk / Mistral-Large-5 JSON config without colliding with GLM/DS41/Inkling.
pub fn detect_nemochonk(raw: &Value) -> bool {
    let Some(obj) = raw.as_object() else { return false; };
    if matches!(obj.get("model_type").and_then(|v| v.as_str()), Some("nemochonk") | Some("mistral_large_5")) {
        return true;
    }
    let Some(pat) = obj.get("hybrid_layer_pattern").and_then(|v| v.as_str()) else { return false; };
    if !pat.contains('M') || !pat.contains('*') { return false; }
    let has_gdp = obj.get("gdp").is_some_and(|v| v.is_object());
    let has_dsa = obj.get("dsa").is_some_and(|v| v.is_object());
    let has_wide = obj.get("residual").and_then(|r| r.get("wide_residual")).is_some_and(|v| v.is_object());
    has_gdp && has_dsa && has_wide
}

pub fn is_nemochonk_dir(model_dir: &Path) -> bool {
    for name in ["config.json", "params.json"] {
        let p = model_dir.join(name);
        if let Ok(bytes) = std::fs::read(&p) {
            if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
                if detect_nemochonk(&val) {
                    return true;
                }
            }
        }
    }
    false
}

/// Parse `hybrid_layer_pattern` into `Vec<BlockSpec>` matching Megatron layer naming.
///
/// When `shortcut_moe` is true (`shortcut_moe_pos1`), an `E` sublayer shares its preceding
/// mixer's Megatron layer index (`ffn_sublayer = Some(mixer_sublayer)`), whereas a dense `-`
/// sublayer occupies its own index (`ffn_sublayer = Some(pattern_idx)`).
pub fn parse_hybrid_layer_pattern(pattern: &str, shortcut_moe: bool) -> Result<Vec<BlockSpec>> {
    let mut blocks: Vec<BlockSpec> = Vec::new();
    let mut gdp_slot = 0usize;
    let mut smqa_slot = 0usize;

    for (i, ch) in pattern.chars().enumerate() {
        match ch {
            'M' => {
                let block_idx = blocks.len();
                blocks.push(BlockSpec {
                    block_idx,
                    mixer_sublayer: i,
                    ffn_sublayer: None,
                    mixer: MixerKind::Gdp,
                    ffn: FfnKind::None,
                    mixer_slot: gdp_slot,
                });
                gdp_slot += 1;
            }
            '*' => {
                let block_idx = blocks.len();
                blocks.push(BlockSpec {
                    block_idx,
                    mixer_sublayer: i,
                    ffn_sublayer: None,
                    mixer: MixerKind::SparseMqa,
                    ffn: FfnKind::None,
                    mixer_slot: smqa_slot,
                });
                smqa_slot += 1;
            }
            '-' => {
                let last = blocks.last_mut().ok_or_else(|| format!("leading '-' at index {i}"))?;
                if last.ffn != FfnKind::None {
                    return Err(format!("duplicate FFN '-' at index {i}").into());
                }
                last.ffn = FfnKind::Dense;
                last.ffn_sublayer = Some(i);
            }
            'E' => {
                let last = blocks.last_mut().ok_or_else(|| format!("leading 'E' at index {i}"))?;
                if last.ffn != FfnKind::None {
                    return Err(format!("duplicate FFN 'E' at index {i}").into());
                }
                last.ffn = FfnKind::MoE;
                last.ffn_sublayer = Some(if shortcut_moe { last.mixer_sublayer } else { i });
            }
            other => {
                return Err(format!("unexpected symbol {other:?} at index {i} of hybrid_layer_pattern").into());
            }
        }
    }
    if blocks.is_empty() {
        return Err("hybrid_layer_pattern produced 0 blocks".into());
    }
    Ok(blocks)
}

fn u(v: &Value, key: &str, default: usize) -> usize {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(default)
}
fn f(v: &Value, key: &str, default: f32) -> f32 {
    v.get(key).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(default)
}
fn b(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}

pub fn parse_config_value(raw: &Value) -> Result<NemoChonkConfig> {
    if !detect_nemochonk(raw) {
        return Err("config is not a NemoChonk / Mistral-Large-5 checkpoint".into());
    }
    let pat = raw
        .get("hybrid_layer_pattern")
        .and_then(|v| v.as_str())
        .ok_or("missing hybrid_layer_pattern")?
        .to_string();
    let dsa = raw.get("dsa").unwrap_or(&Value::Null);
    let gdp = raw.get("gdp").unwrap_or(&Value::Null);
    let moe = raw.get("moe").unwrap_or(&Value::Null);
    let wide = raw.get("residual").and_then(|r| r.get("wide_residual")).unwrap_or(&Value::Null);
    let wide_ret = wide.get("retention").unwrap_or(&Value::Null);
    let gdp_decay = gdp.get("decay").unwrap_or(&Value::Null);

    let moe_shortcut = b(moe, "shortcut_moe_pos1", true);
    let blocks = parse_hybrid_layer_pattern(&pat, moe_shortcut)?;
    let num_gdp_layers = blocks.iter().filter(|x| x.mixer == MixerKind::Gdp).count();
    let num_smqa_layers = blocks.iter().filter(|x| x.mixer == MixerKind::SparseMqa).count();
    let num_moe_layers = blocks.iter().filter(|x| x.ffn == FfnKind::MoE).count();
    let num_dense_layers = blocks.iter().filter(|x| x.ffn == FfnKind::Dense).count();

    Ok(NemoChonkConfig {
        vocab_size: u(raw, "vocab_size", 262144),
        hidden_size: u(raw, "dim", u(raw, "hidden_size", 3072)),
        intermediate_size: u(raw, "hidden_dim", u(raw, "intermediate_size", 12288)),
        max_position_embeddings: u(raw, "max_position_embeddings", 1048576),
        rms_norm_eps: f(raw, "norm_eps", f(raw, "rms_norm_eps", 1e-5)),
        tied_embeddings: b(raw, "tied_embeddings", false),

        num_attention_heads: u(raw, "n_heads", 16),
        num_key_value_heads: u(raw, "n_kv_heads", 1),
        head_dim: u(raw, "head_dim", 256),
        dsa_topk: u(dsa, "topk", 2048),
        dsa_n_heads: u(dsa, "n_heads", 4),
        dsa_head_dim: u(dsa, "head_dim", 128),
        dsa_norm_eps: f(dsa, "norm_eps", 1e-6),
        dsa_fp8_kv_cache: b(dsa, "fp8_kv_cache", true),

        gdp_n_qk_heads: u(gdp, "n_qk_heads", 24),
        gdp_n_v_heads: u(gdp, "n_v_heads", 24),
        gdp_qk_head_dim: u(gdp, "qk_head_dim", 128),
        gdp_v_head_dim: u(gdp, "v_head_dim", 64),
        gdp_conv_kernel_size: u(gdp, "conv_kernel_size", 4),
        gdp_num_householder: u(gdp, "num_householder", 3),
        gdp_decay_lower_bound: gdp_decay.get("lower_bound").and_then(|v| v.as_f64()).map(|v| v as f32),

        wide_residual_streams: u(wide, "num_residuals", 3),
        wide_residual_max_forget: f(wide_ret, "max_forget", 0.1),

        activation_clamp_scale: f(raw, "squared_relu_tanh_clamp_scale", 16.0),
        moe_num_experts: u(moe, "num_experts", 512),
        moe_num_experts_per_tok: u(moe, "num_experts_per_tok", 10),
        moe_routed_scale: f(moe, "routed_scale", 3.16),
        moe_expert_hidden_dim: u(moe, "expert_hidden_dim", 4096),
        moe_expert_latent_dim: u(moe, "expert_latent_dim", 768),
        moe_expert_latent_rms_norm: b(moe, "expert_latent_rms_norm", true),
        moe_shortcut,

        hybrid_layer_pattern: pat,
        blocks,
        num_gdp_layers,
        num_smqa_layers,
        num_moe_layers,
        num_dense_layers,
        vision: raw.get("vision_encoder").and_then(|v| v.as_object()).map(|_| {
            let ve = &raw["vision_encoder"];
            PixtralVisionConfig {
                hidden_size: u(ve, "hidden_size", 2048),
                intermediate_size: u(ve, "intermediate_size", 6144),
                num_hidden_layers: u(ve, "num_hidden_layers", 30),
                num_attention_heads: u(ve, "num_attention_heads", 16),
                patch_size: u(ve, "patch_size", 14),
                spatial_merge_size: u(ve, "spatial_merge_size", 2),
                max_image_size: u(ve, "max_image_size", u(ve, "image_size", 1540)),
                rope_theta: f(ve, "rope_theta", 10000.0),
                image_token_id: u(ve, "image_token_id", 10) as u32,
                image_break_token_id: u(ve, "image_break_token_id", 12) as u32,
                image_end_token_id: u(ve, "image_end_token_id", 13) as u32,
            }
        }),
    })
}

pub fn load_config(model_dir: &Path) -> Result<NemoChonkConfig> {
    for name in ["config.json", "params.json"] {
        let p = model_dir.join(name);
        if p.is_file() {
            let bytes = std::fs::read(&p)?;
            let raw: Value = serde_json::from_slice(&bytes)?;
            return parse_config_value(&raw);
        }
    }
    Err(format!("neither config.json nor params.json found in {}", model_dir.display()).into())
}
