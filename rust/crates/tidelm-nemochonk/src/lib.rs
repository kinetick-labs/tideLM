//! NemoChonk (Mistral 5 hybrid: 3-stream wide residual + GDP-3 linear attention +
//! DSA lightning indexer / Sparse MQA + clamped-ReLU^2 Shortcut LatentMoE) EXL3 engine.
//!
//! - `config`: `config.json` / `params.json` parser and `hybrid_layer_pattern` block table
//! - `pack`: EXL3 hybrid pack layout (`exl3_h2_full`, `lm_head_5b`, `experts_exl3/`, base shards)
//!   with strict per-tensor `mul1` (`0x83dcd12d`) codebook marker validation
//! - `reference`: exact CPU reference math for every NemoChonk op + host unit tests
//! - `weights`, `state`, `forward` (`cuda` feature): GPU weights, persistent GDP/KV state, forward pass

pub mod config;
pub mod pack;
pub mod reference;

#[cfg(feature = "cuda")]
pub mod weights;
#[cfg(feature = "cuda")]
pub mod state;
#[cfg(feature = "cuda")]
pub mod forward;
#[cfg(feature = "cuda")]
pub mod vision;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(feature = "cuda")]
pub fn ck(rc: i32, what: &str) -> Result<()> {
    if rc == 0 { Ok(()) } else { Err(format!("{what}: CUDA error {rc}").into()) }
}

pub use tidelm_dflash::dflash2::DFlashSampleParams;
#[cfg(feature = "cuda")]
pub use forward::DFlashRoundStats;
