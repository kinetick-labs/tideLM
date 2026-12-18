//! Per-sequence persistent GPU state for NemoChonk:
//! - 32 GDP-3 linear-attention layers: FP32 state S [24, 64, 128] + BF16 conv1d state [16896, 3]
//!   plus rollback snapshot slots for multi-token MTP verification.
//! - 8 Sparse MQA / DSA layers + 1 MTP Sparse MQA / DSA layer: FP8 E4M3 KV & DSA K caches.

use tidelm_cuda::{memcpy_async, DeviceBuffer, Stream, MEMCPY_DEVICE_TO_DEVICE};
use crate::config::NemoChonkConfig;
use crate::Result;

pub const MAX_MTP_SNAPS: usize = 4;

pub struct GdpLayerState {
    pub s: DeviceBuffer<f32>,
    pub conv: DeviceBuffer<u16>,
    pub s_snaps: DeviceBuffer<f32>,
    pub conv_snaps: DeviceBuffer<u16>,
    pub s_elems: usize,
    pub conv_elems: usize,
}

pub struct SmqaLayerState {
    pub k_cache_fp8: DeviceBuffer<u8>,
    pub v_cache_fp8: DeviceBuffer<u8>,
    pub ks_cache: DeviceBuffer<f32>,
    pub vs_cache: DeviceBuffer<f32>,
    pub dsa_k_cache: DeviceBuffer<u8>,
    pub dsa_ks_cache: DeviceBuffer<f32>,
}

impl SmqaLayerState {
    fn new(cfg: &NemoChonkConfig, cap: usize) -> Result<Self> {
        Ok(Self {
            k_cache_fp8: DeviceBuffer::zeroed(cap * cfg.head_dim)?,
            v_cache_fp8: DeviceBuffer::zeroed(cap * cfg.head_dim)?,
            ks_cache: DeviceBuffer::zeroed(cap * (cfg.head_dim / 128))?,
            vs_cache: DeviceBuffer::zeroed(cap * (cfg.head_dim / 128))?,
            dsa_k_cache: DeviceBuffer::zeroed(cap * cfg.dsa_head_dim)?,
            dsa_ks_cache: DeviceBuffer::zeroed(cap)?,
        })
    }

    fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.k_cache_fp8.zero_async(stream)?;
        self.v_cache_fp8.zero_async(stream)?;
        self.ks_cache.zero_async(stream)?;
        self.vs_cache.zero_async(stream)?;
        self.dsa_k_cache.zero_async(stream)?;
        self.dsa_ks_cache.zero_async(stream)?;
        Ok(())
    }
}

pub struct NemoChonkState {
    pub cap: usize,
    pub pos: usize,
    pub gdp: Vec<GdpLayerState>,
    pub smqa: Vec<SmqaLayerState>,
    pub mtp_smqa: SmqaLayerState,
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
                s_snaps: DeviceBuffer::zeroed(MAX_MTP_SNAPS * s_elems)?,
                conv_snaps: DeviceBuffer::zeroed(MAX_MTP_SNAPS * conv_elems)?,
                s_elems,
                conv_elems,
            });
        }
        let mut smqa = Vec::with_capacity(cfg.num_smqa_layers);
        for _ in 0..cfg.num_smqa_layers {
            smqa.push(SmqaLayerState::new(cfg, cap)?);
        }
        let mtp_smqa = SmqaLayerState::new(cfg, cap)?;
        Ok(Self { cap, pos: 0, gdp, smqa, mtp_smqa })
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.pos = 0;
        for g in &self.gdp {
            g.s.zero_async(stream)?;
            g.conv.zero_async(stream)?;
        }
        for s in &mut self.smqa {
            s.reset(stream)?;
        }
        self.mtp_smqa.reset(stream)?;
        Ok(())
    }

    /// Restore all 32 GDP-3 layers from snapshot slot snap_idx (0..MAX_MTP_SNAPS).
    pub fn restore_gdp_snap(&self, snap_idx: usize, stream: &Stream) -> Result<()> {
        for g in &self.gdp {
            unsafe { memcpy_async(
                g.s.raw(),
                g.s_snaps.ptr_at(snap_idx * g.s_elems),
                g.s_elems * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ) }?;
            unsafe { memcpy_async(
                g.conv.raw(),
                g.conv_snaps.ptr_at(snap_idx * g.conv_elems),
                g.conv_elems * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ) }?;
        }
        Ok(())
    }
}
