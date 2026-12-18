//! Per-sequence persistent GPU state for NemoChonk:
//! - 32 GDP-3 linear-attention layers: FP32 state `S [24, 64, 128]` (768 KiB/layer = 24 MiB) +
//!   BF16 causal conv1d state `[16896, 3]` (~3 MiB total).
//! - 8 Sparse MQA / DSA layers: FP8 E4M3 KV cache (`[cap, 256]` + `[cap, 2]` scales) +
//!   FP8 E4M3 DSA indexer key cache (`[cap, 128]` + `[cap]` scales).

use tidelm_cuda::{DeviceBuffer, Stream};
use crate::config::NemoChonkConfig;
use crate::Result;

pub struct GdpLayerState {
    pub s: DeviceBuffer<f32>,
    pub conv: DeviceBuffer<u16>,
}

pub struct SmqaLayerState {
    pub k_cache_fp8: DeviceBuffer<u8>,
    pub v_cache_fp8: DeviceBuffer<u8>,
    pub ks_cache: DeviceBuffer<f32>,
    pub vs_cache: DeviceBuffer<f32>,
    pub dsa_k_cache: DeviceBuffer<u8>,
    pub dsa_ks_cache: DeviceBuffer<f32>,
}

pub struct NemoChonkState {
    pub cap: usize,
    pub pos: usize,
    pub gdp: Vec<GdpLayerState>,
    pub smqa: Vec<SmqaLayerState>,
}

impl NemoChonkState {
    pub fn new(cfg: &NemoChonkConfig, cap: usize) -> Result<Self> {
        let s_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        let conv_elems = cfg.gdp_conv_channels() * (cfg.gdp_conv_kernel_size - 1);
        let mut gdp = Vec::with_capacity(cfg.num_gdp_layers);
        for _ in 0..cfg.num_gdp_layers {
            gdp.push(GdpLayerState {
                s: DeviceBuffer::zeroed(s_elems)?,
                conv: DeviceBuffer::zeroed(conv_elems)?,
            });
        }
        let mut smqa = Vec::with_capacity(cfg.num_smqa_layers);
        for _ in 0..cfg.num_smqa_layers {
            smqa.push(SmqaLayerState {
                k_cache_fp8: DeviceBuffer::zeroed(cap * cfg.head_dim)?,
                v_cache_fp8: DeviceBuffer::zeroed(cap * cfg.head_dim)?,
                ks_cache: DeviceBuffer::zeroed(cap * (cfg.head_dim / 128))?,
                vs_cache: DeviceBuffer::zeroed(cap * (cfg.head_dim / 128))?,
                dsa_k_cache: DeviceBuffer::zeroed(cap * cfg.dsa_head_dim)?,
                dsa_ks_cache: DeviceBuffer::zeroed(cap)?,
            });
        }
        Ok(Self { cap, pos: 0, gdp, smqa })
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.pos = 0;
        for g in &self.gdp {
            g.s.zero_async(stream)?;
            g.conv.zero_async(stream)?;
        }
        for s in &self.smqa {
            s.k_cache_fp8.zero_async(stream)?;
            s.v_cache_fp8.zero_async(stream)?;
            s.ks_cache.zero_async(stream)?;
            s.vs_cache.zero_async(stream)?;
            s.dsa_k_cache.zero_async(stream)?;
            s.dsa_ks_cache.zero_async(stream)?;
        }
        Ok(())
    }
}
