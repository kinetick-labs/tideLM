//! `inference/config.json` (flat `Args` schema) or Hugging Face root `config.json`
//! (nested `text_config` + optional `vision_config`), the fields the engine reads
//! (`tools/v41_ref.py::Args`).

use std::path::Path;

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_inter_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_routed_experts: usize,
    pub n_activated_experts: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub q_lora_rank: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub norm_eps: f32,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window_size: usize,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub original_seq_len: usize,
    pub rope_theta: f32,
    pub rope_factor: f32,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: i64,
    pub compress_rope_theta: f32,
    pub compress_ratios: Vec<usize>,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_vocab_size: i64,
    pub engram_num_embeddings: Vec<i64>,
    pub engram_max_ngram_size: usize,
    pub engram_pad_id: usize,
    pub engram_compressed_vocab_size: i64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub n_mtp_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_n_activated_experts: usize,
    /// the vision tower (inference/vision.py); a text-only checkpoint has no vision_* keys
    #[serde(default)]
    pub vision_n_layers: usize,
    #[serde(default)]
    pub vision_dim: usize,
    #[serde(default)]
    pub vision_n_heads: usize,
    #[serde(default)]
    pub vision_inter_dim: usize,
    #[serde(default)]
    pub vision_patch_size: usize,
    #[serde(default)]
    pub vision_downsample_ratio: usize,
    #[serde(default)]
    pub vision_max_n_token: usize,
    #[serde(default)]
    pub vision_min_pixels: usize,
    #[serde(default)]
    pub vision_max_wh_ratio: Option<f64>,
    #[serde(default)]
    pub vision_rope_theta: f32,
    #[serde(default)]
    pub image_token_id: u32,
}

#[derive(Debug, serde::Deserialize)]
struct HfRootConfig {
    #[serde(default)]
    image_token_id: u32,
    text_config: HfTextConfig,
    #[serde(default)]
    vision_config: Option<HfVisionConfig>,
}

#[derive(Debug, serde::Deserialize)]
struct HfRopeScaling {
    #[serde(default = "default_rope_factor")]
    factor: f32,
    #[serde(default = "default_beta_fast")]
    beta_fast: f64,
    #[serde(default = "default_beta_slow")]
    beta_slow: f64,
    #[serde(default = "default_orig_seq_len")]
    original_max_position_embeddings: usize,
}

fn default_rope_factor() -> f32 {
    1.0
}
fn default_beta_fast() -> f64 {
    32.0
}
fn default_beta_slow() -> f64 {
    1.0
}
fn default_orig_seq_len() -> usize {
    65536
}

#[derive(Debug, serde::Deserialize)]
struct HfTextConfig {
    vocab_size: usize,
    hidden_size: usize,
    moe_intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    routed_scaling_factor: f32,
    swiglu_limit: f32,
    q_lora_rank: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    rms_norm_eps: f32,
    o_groups: usize,
    o_lora_rank: usize,
    sliding_window: usize,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    rope_theta: f32,
    #[serde(default)]
    rope_scaling: Option<HfRopeScaling>,
    #[serde(default = "default_orig_seq_len")]
    max_position_embeddings: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    candidate_source_layer_id: i64,
    compress_rope_theta: f32,
    compress_ratios: Vec<usize>,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f32,
    engram_layer_ids: Vec<usize>,
    engram_vocab_size: i64,
    engram_num_embeddings: Vec<i64>,
    engram_max_ngram_size: usize,
    engram_pad_token_id: usize,
    engram_compressed_vocab_size: i64,
    engram_n_heads: usize,
    engram_head_dim: usize,
    num_nextn_predict_layers: usize,
    dspark_block_size: usize,
    dspark_noise_token_id: u32,
    dspark_target_layer_ids: Vec<usize>,
    dspark_markov_rank: usize,
    dspark_n_routed_experts: usize,
    dspark_num_experts_per_tok: usize,
}

#[derive(Debug, serde::Deserialize)]
struct HfVisionConfig {
    #[serde(default)]
    num_hidden_layers: usize,
    #[serde(default)]
    hidden_size: usize,
    #[serde(default)]
    num_attention_heads: usize,
    #[serde(default)]
    intermediate_size: usize,
    #[serde(default)]
    patch_size: usize,
    #[serde(default)]
    downsample_ratio: usize,
    #[serde(default)]
    max_image_tokens: usize,
    #[serde(default)]
    min_pixels: usize,
    #[serde(default)]
    max_wh_ratio: Option<f64>,
    #[serde(default)]
    rope_theta: f32,
}

impl From<HfRootConfig> for Config {
    fn from(hf: HfRootConfig) -> Self {
        let t = hf.text_config;
        let (rope_factor, beta_fast, beta_slow, original_seq_len) = match t.rope_scaling {
            Some(rs) => (
                rs.factor,
                rs.beta_fast,
                rs.beta_slow,
                rs.original_max_position_embeddings,
            ),
            None => (1.0, 32.0, 1.0, t.max_position_embeddings),
        };
        let (
            vision_n_layers,
            vision_dim,
            vision_n_heads,
            vision_inter_dim,
            vision_patch_size,
            vision_downsample_ratio,
            vision_max_n_token,
            vision_min_pixels,
            vision_max_wh_ratio,
            vision_rope_theta,
        ) = match hf.vision_config {
            Some(v) => (
                v.num_hidden_layers,
                v.hidden_size,
                v.num_attention_heads,
                v.intermediate_size,
                v.patch_size,
                v.downsample_ratio,
                v.max_image_tokens,
                v.min_pixels,
                v.max_wh_ratio,
                v.rope_theta,
            ),
            None => (0, 0, 0, 0, 0, 0, 0, 0, None, 0.0),
        };
        Config {
            vocab_size: t.vocab_size,
            dim: t.hidden_size,
            moe_inter_dim: t.moe_intermediate_size,
            n_layers: t.num_hidden_layers,
            n_heads: t.num_attention_heads,
            n_routed_experts: t.n_routed_experts,
            n_activated_experts: t.num_experts_per_tok,
            route_scale: t.routed_scaling_factor,
            swiglu_limit: t.swiglu_limit,
            q_lora_rank: t.q_lora_rank,
            head_dim: t.head_dim,
            rope_head_dim: t.qk_rope_head_dim,
            norm_eps: t.rms_norm_eps,
            o_groups: t.o_groups,
            o_lora_rank: t.o_lora_rank,
            window_size: t.sliding_window,
            kv_source_layers: t.kv_source_layer_ids,
            index_source_layers: t.index_source_layer_ids,
            original_seq_len,
            rope_theta: t.rope_theta,
            rope_factor,
            beta_fast,
            beta_slow,
            index_n_heads: t.index_n_heads,
            index_head_dim: t.index_head_dim,
            index_topk: t.index_topk,
            candidate_source_layer: t.candidate_source_layer_id,
            compress_rope_theta: t.compress_rope_theta,
            compress_ratios: t.compress_ratios,
            hc_mult: t.hc_mult,
            hc_sinkhorn_iters: t.hc_sinkhorn_iters,
            hc_eps: t.hc_eps,
            engram_layer_ids: t.engram_layer_ids,
            engram_vocab_size: t.engram_vocab_size,
            engram_num_embeddings: t.engram_num_embeddings,
            engram_max_ngram_size: t.engram_max_ngram_size,
            engram_pad_id: t.engram_pad_token_id,
            engram_compressed_vocab_size: t.engram_compressed_vocab_size,
            engram_n_heads: t.engram_n_heads,
            engram_head_dim: t.engram_head_dim,
            n_mtp_layers: t.num_nextn_predict_layers,
            dspark_block_size: t.dspark_block_size,
            dspark_noise_token_id: t.dspark_noise_token_id,
            dspark_target_layer_ids: t.dspark_target_layer_ids,
            dspark_markov_rank: t.dspark_markov_rank,
            dspark_n_routed_experts: t.dspark_n_routed_experts,
            dspark_n_activated_experts: t.dspark_num_experts_per_tok,
            vision_n_layers,
            vision_dim,
            vision_n_heads,
            vision_inter_dim,
            vision_patch_size,
            vision_downsample_ratio,
            vision_max_n_token,
            vision_min_pixels,
            vision_max_wh_ratio,
            vision_rope_theta,
            image_token_id: hf.image_token_id,
        }
    }
}

impl Config {
    pub fn from_json_slice(raw: &[u8]) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let val: serde_json::Value = serde_json::from_slice(raw)?;
        let mut cfg: Config = if val.get("text_config").is_some() {
            let hf: HfRootConfig = serde_json::from_value(val)?;
            hf.into()
        } else {
            serde_json::from_value(val)?
        };
        // The engine serves a wider index window than the checkpoint's reference 512
        // (v41_engine.py: DSV41_INDEX_TOPK default 1024); it only matters past 1024
        // compressed positions, where the indexer starts pruning.
        cfg.index_topk = 1024;
        Ok(cfg)
    }

    pub fn load(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let inf_path = model_dir.join("inference/config.json");
        let raw = if inf_path.exists() {
            std::fs::read(&inf_path)?
        } else {
            std::fs::read(model_dir.join("config.json"))?
        };
        Self::from_json_slice(&raw)
    }

    /// The layer whose compressed KV layer `l` attends over (the latest kv source at or
    /// below it), or None for window-only layers.
    pub fn kv_source_of(&self, l: usize) -> Option<usize> {
        if self.compress_ratios[l] == 0 {
            return None;
        }
        self.kv_source_layers.iter().copied().filter(|&s| s <= l).max()
    }

    pub fn hc_mix_width(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_hf_nested_ds41_sage_rexl3_config() {
        let json = r#"{
          "architectures": ["DeepseekV41ForCausalLM"],
          "model_type": "deepseek_v41",
          "dtype": "bfloat16",
          "transformers_version": "5.6.0",
          "bos_token_id": 0,
          "eos_token_id": 1,
          "pad_token_id": 2,
          "image_token_id": 129264,
          "quantization_config": { "quant_method": "exl3" },
          "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "max_position_embeddings": 1048576,
            "rope_theta": 10000,
            "rope_scaling": {
              "rope_type": "yarn",
              "factor": 16,
              "beta_fast": 32,
              "beta_slow": 1,
              "original_max_position_embeddings": 65536
            },
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "routed_scaling_factor": 1.5,
            "sliding_window": 128,
            "compress_ratios": [
              0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
              1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              0, 0, 0
            ],
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-06,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 16000000,
            "engram_n_heads": 8,
            "engram_head_dim": 256,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 99092,
            "num_nextn_predict_layers": 3,
            "dspark_block_size": 5,
            "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [37, 38, 39],
            "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3
          },
          "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": null
          }
        }"#;

        let cfg = Config::from_json_slice(json.as_bytes()).expect("parse HF config");
        assert_eq!(cfg.vocab_size, 129280);
        assert_eq!(cfg.dim, 5120);
        assert_eq!(cfg.moe_inter_dim, 2304);
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.n_heads, 64);
        assert_eq!(cfg.n_routed_experts, 384);
        assert_eq!(cfg.n_activated_experts, 6);
        assert_eq!(cfg.route_scale, 1.5);
        assert_eq!(cfg.swiglu_limit, 10.0);
        assert_eq!(cfg.q_lora_rank, 1280);
        assert_eq!(cfg.head_dim, 512);
        assert_eq!(cfg.rope_head_dim, 64);
        assert_eq!(cfg.norm_eps, 1e-20);
        assert_eq!(cfg.o_groups, 8);
        assert_eq!(cfg.o_lora_rank, 1024);
        assert_eq!(cfg.window_size, 128);
        assert_eq!(cfg.kv_source_layers, vec![2, 8, 14, 20]);
        assert_eq!(cfg.index_source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(cfg.original_seq_len, 65536);
        assert_eq!(cfg.rope_theta, 10000.0);
        assert_eq!(cfg.rope_factor, 16.0);
        assert_eq!(cfg.beta_fast, 32.0);
        assert_eq!(cfg.beta_slow, 1.0);
        assert_eq!(cfg.index_n_heads, 32);
        assert_eq!(cfg.index_head_dim, 128);
        assert_eq!(cfg.index_topk, 1024);
        assert_eq!(cfg.candidate_source_layer, 20);
        assert_eq!(cfg.compress_rope_theta, 160000.0);
        assert_eq!(cfg.compress_ratios.len(), 43);
        assert_eq!(cfg.hc_mult, 4);
        assert_eq!(cfg.hc_sinkhorn_iters, 20);
        assert_eq!(cfg.hc_eps, 1e-6);
        assert_eq!(cfg.engram_layer_ids, vec![1, 14]);
        assert_eq!(cfg.engram_vocab_size, 16000000);
        assert_eq!(cfg.engram_num_embeddings, vec![384006168, 384016682]);
        assert_eq!(cfg.engram_max_ngram_size, 4);
        assert_eq!(cfg.engram_pad_id, 2);
        assert_eq!(cfg.engram_compressed_vocab_size, 99092);
        assert_eq!(cfg.engram_n_heads, 8);
        assert_eq!(cfg.engram_head_dim, 256);
        assert_eq!(cfg.n_mtp_layers, 3);
        assert_eq!(cfg.dspark_block_size, 5);
        assert_eq!(cfg.dspark_noise_token_id, 128799);
        assert_eq!(cfg.dspark_target_layer_ids, vec![37, 38, 39]);
        assert_eq!(cfg.dspark_markov_rank, 256);
        assert_eq!(cfg.dspark_n_routed_experts, 128);
        assert_eq!(cfg.dspark_n_activated_experts, 3);
        assert_eq!(cfg.vision_n_layers, 32);
        assert_eq!(cfg.vision_dim, 1024);
        assert_eq!(cfg.vision_n_heads, 16);
        assert_eq!(cfg.vision_inter_dim, 2816);
        assert_eq!(cfg.vision_patch_size, 14);
        assert_eq!(cfg.vision_downsample_ratio, 3);
        assert_eq!(cfg.vision_max_n_token, 1024);
        assert_eq!(cfg.vision_min_pixels, 295936);
        assert_eq!(cfg.vision_max_wh_ratio, None);
        assert_eq!(cfg.vision_rope_theta, 10000.0);
        assert_eq!(cfg.image_token_id, 129264);
    }

    #[test]
    fn load_prefers_inference_config_and_falls_back_to_root() {
        let dir = std::env::temp_dir().join(format!(
            "tidelm_cfg_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let hf_json = r#"{
          "image_token_id": 129264,
          "text_config": {
            "vocab_size": 129280, "hidden_size": 5120, "moe_intermediate_size": 2304,
            "num_hidden_layers": 40, "num_attention_heads": 64, "n_routed_experts": 384,
            "num_experts_per_tok": 6, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
            "q_lora_rank": 1280, "head_dim": 512, "qk_rope_head_dim": 64,
            "rms_norm_eps": 1e-20, "o_groups": 8, "o_lora_rank": 1024,
            "sliding_window": 128, "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "rope_theta": 10000, "index_n_heads": 32, "index_head_dim": 128,
            "index_topk": 512, "candidate_source_layer_id": 20,
            "compress_rope_theta": 160000, "compress_ratios": [0, 0, 2],
            "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "engram_layer_ids": [1, 14], "engram_vocab_size": 16000000,
            "engram_num_embeddings": [384006168, 384016682], "engram_max_ngram_size": 4,
            "engram_pad_token_id": 2, "engram_compressed_vocab_size": 99092,
            "engram_n_heads": 8, "engram_head_dim": 256, "num_nextn_predict_layers": 3,
            "dspark_block_size": 5, "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [37, 38, 39], "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3
          }
        }"#;
        std::fs::write(dir.join("config.json"), hf_json).unwrap();
        let cfg = Config::load(&dir).expect("fallback to root config.json");
        assert_eq!(cfg.dim, 5120);
        assert_eq!(cfg.vision_n_layers, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
