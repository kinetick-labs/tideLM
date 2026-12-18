//! Per-sequence persistent GPU state for NemoChonk:
//! - 32 GDP-3 linear-attention layers: contiguous FP32 state S [32, 24, 64, 128] + BF16 conv1d state [32, 16896, 3]
//!   plus contiguous rollback snapshot slots [MAX_MTP_SNAPS, 32, ...] so MTP rollback is 2 D2D copies instead of 64.
//! - 8 Sparse MQA / DSA layers + 1 MTP Sparse MQA / DSA layer: FP8 E4M3 KV & DSA K caches.

use std::os::raw::c_void;
use tidelm_cuda::{memcpy_async, DeviceBuffer, Stream, MEMCPY_DEVICE_TO_DEVICE};
use crate::config::NemoChonkConfig;
use crate::Result;

pub const MAX_MTP_SNAPS: usize = 4;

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
    pub num_gdp: usize,
    pub gdp_s_elems: usize,
    pub gdp_conv_elems: usize,
    pub gdp_s_all: DeviceBuffer<f32>,
    pub gdp_conv_all: DeviceBuffer<u16>,
    /// Layout: [snap_idx][layer][gdp_s_elems] so snap_stride = num_gdp * gdp_s_elems.
    pub gdp_s_snaps_all: DeviceBuffer<f32>,
    /// Layout: [snap_idx][layer][gdp_conv_elems] so snap_stride = num_gdp * gdp_conv_elems.
    pub gdp_conv_snaps_all: DeviceBuffer<u16>,
    pub smqa: Vec<SmqaLayerState>,
    pub mtp_smqa: SmqaLayerState,
}

impl NemoChonkState {
    pub fn new(cfg: &NemoChonkConfig, cap: usize) -> Result<Self> {
        let num_gdp = cfg.num_gdp_layers;
        let gdp_s_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        let gdp_conv_elems = cfg.gdp_conv_channels() * (cfg.gdp_conv_kernel_size - 1);
        let gdp_s_all = DeviceBuffer::zeroed(num_gdp * gdp_s_elems)?;
        let gdp_conv_all = DeviceBuffer::zeroed(num_gdp * gdp_conv_elems)?;
        let gdp_s_snaps_all = DeviceBuffer::zeroed(MAX_MTP_SNAPS * num_gdp * gdp_s_elems)?;
        let gdp_conv_snaps_all = DeviceBuffer::zeroed(MAX_MTP_SNAPS * num_gdp * gdp_conv_elems)?;
        let mut smqa = Vec::with_capacity(cfg.num_smqa_layers);
        for _ in 0..cfg.num_smqa_layers {
            smqa.push(SmqaLayerState::new(cfg, cap)?);
        }
        let mtp_smqa = SmqaLayerState::new(cfg, cap)?;
        Ok(Self {
            cap,
            pos: 0,
            num_gdp,
            gdp_s_elems,
            gdp_conv_elems,
            gdp_s_all,
            gdp_conv_all,
            gdp_s_snaps_all,
            gdp_conv_snaps_all,
            smqa,
            mtp_smqa,
        })
    }

    pub fn gdp_s_ptr(&self, slot: usize) -> *mut c_void {
        self.gdp_s_all.ptr_at(slot * self.gdp_s_elems)
    }

    pub fn gdp_conv_ptr(&self, slot: usize) -> *mut c_void {
        self.gdp_conv_all.ptr_at(slot * self.gdp_conv_elems)
    }

    pub fn gdp_s_snap_base(&self, slot: usize) -> *mut c_void {
        self.gdp_s_snaps_all.ptr_at(slot * self.gdp_s_elems)
    }

    pub fn gdp_conv_snap_base(&self, slot: usize) -> *mut c_void {
        self.gdp_conv_snaps_all.ptr_at(slot * self.gdp_conv_elems)
    }

    pub fn gdp_s_snap_stride(&self) -> i64 {
        (self.num_gdp * self.gdp_s_elems) as i64
    }

    pub fn gdp_conv_snap_stride(&self) -> i64 {
        (self.num_gdp * self.gdp_conv_elems) as i64
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.pos = 0;
        self.gdp_s_all.zero_async(stream)?;
        self.gdp_conv_all.zero_async(stream)?;
        for s in &mut self.smqa {
            s.reset(stream)?;
        }
        self.mtp_smqa.reset(stream)?;
        Ok(())
    }

    /// Restore all 32 GDP-3 layers from snapshot slot snap_idx (0..MAX_MTP_SNAPS) in 2 contiguous D2D copies.
    pub fn restore_gdp_snap(&self, snap_idx: usize, stream: &Stream) -> Result<()> {
        let total_s = self.num_gdp * self.gdp_s_elems;
        let total_c = self.num_gdp * self.gdp_conv_elems;
        unsafe {
            memcpy_async(
                self.gdp_s_all.raw(),
                self.gdp_s_snaps_all.ptr_at(snap_idx * total_s),
                total_s * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.gdp_conv_all.raw(),
                self.gdp_conv_snaps_all.ptr_at(snap_idx * total_c),
                total_c * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
        }
        Ok(())
    }
}
