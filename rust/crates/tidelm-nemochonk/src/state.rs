//! Per-sequence persistent GPU state and shared 256-token paged KV pool for NemoChonk:
//! - Shared `KvPool`: 8 Sparse MQA / DSA layers + 1 MTP Sparse MQA / DSA layer, FP8 E4M3 KV & DSA K
//!   caches organized into 256-token pages (5,940 bytes/token across all 9 layers -> 5.80 GiB for 1M tokens).
//! - Per-session `SessionState`:
//!   - 32 GDP-3 linear-attention layers: contiguous FP32 state S [32, 24, 64, 128] (24.0 MiB)
//!     + BF16 conv1d state [32, 16896, 3] (3.1 MiB)
//!   - Logical-to-physical `page_table` (host + fixed-address GPU buffer for CUDA-graph compatibility)
//! - Shared `MtpSnaps`: contiguous rollback snapshot slots [MAX_MTP_SNAPS, 32, ...] (108.4 MiB)
//!   so MTP rollback is 2 D2D copies instead of 64.

use std::os::raw::c_void;
use tidelm_cuda::{memcpy_async, DeviceBuffer, Stream, MEMCPY_DEVICE_TO_DEVICE};
use crate::config::NemoChonkConfig;
use crate::Result;

pub const MAX_MTP_SNAPS: usize = 4;
pub const KV_PAGE_SIZE: usize = 256;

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
}

/// Shared paged KV pool across all concurrent sessions.
pub struct KvPool {
    pub num_pages: usize,
    pub total_tokens: usize,
    pub free_pages: Vec<i32>,
    pub smqa: Vec<SmqaLayerState>,
    pub mtp_smqa: SmqaLayerState,
}

impl KvPool {
    pub fn new(cfg: &NemoChonkConfig, kv_tokens: usize) -> Result<Self> {
        let num_pages = kv_tokens.div_ceil(KV_PAGE_SIZE).max(1);
        let total_tokens = num_pages * KV_PAGE_SIZE;
        let mut smqa = Vec::with_capacity(cfg.num_smqa_layers);
        for _ in 0..cfg.num_smqa_layers {
            smqa.push(SmqaLayerState::new(cfg, total_tokens)?);
        }
        let mtp_smqa = SmqaLayerState::new(cfg, total_tokens)?;
        // Stack order so page 0 is allocated first
        let free_pages: Vec<i32> = (0..num_pages as i32).rev().collect();
        Ok(Self { num_pages, total_tokens, free_pages, smqa, mtp_smqa })
    }

    pub fn free_tokens(&self) -> usize {
        self.free_pages.len() * KV_PAGE_SIZE
    }

    pub fn alloc_pages(&mut self, count: usize) -> Result<Vec<i32>> {
        if self.free_pages.len() < count {
            return Err(format!(
                "KV pool exhausted: need {count} pages ({} tokens), only {} pages ({} tokens) free",
                count * KV_PAGE_SIZE,
                self.free_pages.len(),
                self.free_tokens()
            )
            .into());
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free_pages.pop().unwrap());
        }
        Ok(out)
    }

    pub fn release_pages(&mut self, pages: &[i32]) {
        self.free_pages.extend_from_slice(pages);
    }
}

/// Shared contiguous GDP-3 rollback snapshots for single-session MTP speculative decoding.
pub struct MtpSnaps {
    pub num_gdp: usize,
    pub gdp_s_elems: usize,
    pub gdp_conv_elems: usize,
    pub gdp_s_snaps_all: DeviceBuffer<f32>,
    pub gdp_conv_snaps_all: DeviceBuffer<u16>,
}

impl MtpSnaps {
    pub fn new(cfg: &NemoChonkConfig) -> Result<Self> {
        let num_gdp = cfg.num_gdp_layers;
        let gdp_s_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        let gdp_conv_elems = cfg.gdp_conv_channels() * (cfg.gdp_conv_kernel_size - 1);
        Ok(Self {
            num_gdp,
            gdp_s_elems,
            gdp_conv_elems,
            gdp_s_snaps_all: DeviceBuffer::zeroed(MAX_MTP_SNAPS * num_gdp * gdp_s_elems)?,
            gdp_conv_snaps_all: DeviceBuffer::zeroed(MAX_MTP_SNAPS * num_gdp * gdp_conv_elems)?,
        })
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
}

/// Isolated per-session GPU state (GDP-3 recurrent state + logical-to-physical KV page table).
pub struct SessionState {
    pub max_seq: usize,
    pub pos: usize,
    pub mtp_pos: usize,
    pub active: bool,
    pub num_gdp: usize,
    pub gdp_s_elems: usize,
    pub gdp_conv_elems: usize,
    pub gdp_s_all: DeviceBuffer<f32>,
    pub gdp_conv_all: DeviceBuffer<u16>,
    pub page_table: Vec<i32>,
    pub page_table_dev: DeviceBuffer<i32>,
}

impl SessionState {
    pub fn new(cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self> {
        let num_gdp = cfg.num_gdp_layers;
        let gdp_s_elems = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        let gdp_conv_elems = cfg.gdp_conv_channels() * (cfg.gdp_conv_kernel_size - 1);
        let max_pages = max_seq.div_ceil(KV_PAGE_SIZE).max(1);
        Ok(Self {
            max_seq,
            pos: 0,
            mtp_pos: 0,
            active: false,
            num_gdp,
            gdp_s_elems,
            gdp_conv_elems,
            gdp_s_all: DeviceBuffer::zeroed(num_gdp * gdp_s_elems)?,
            gdp_conv_all: DeviceBuffer::zeroed(num_gdp * gdp_conv_elems)?,
            page_table: Vec::new(),
            page_table_dev: DeviceBuffer::zeroed(max_pages)?,
        })
    }

    pub fn gdp_s_ptr(&self, layer_slot: usize) -> *mut c_void {
        self.gdp_s_all.ptr_at(layer_slot * self.gdp_s_elems)
    }

    pub fn gdp_conv_ptr(&self, layer_slot: usize) -> *mut c_void {
        self.gdp_conv_all.ptr_at(layer_slot * self.gdp_conv_elems)
    }

    pub fn page_table_ptr(&self) -> *const c_void {
        self.page_table_dev.raw() as *const c_void
    }

    /// Ensure physical KV pages are allocated for logical positions `0..needed_tokens`.
    pub fn ensure_pages(&mut self, pool: &mut KvPool, needed_tokens: usize, stream: &Stream) -> Result<()> {
        if needed_tokens > self.max_seq {
            return Err(format!("sequence overflow: {needed_tokens} > max_seq {}", self.max_seq).into());
        }
        let needed_pages = needed_tokens.div_ceil(KV_PAGE_SIZE);
        if needed_pages > self.page_table.len() {
            let extra = needed_pages - self.page_table.len();
            let start_idx = self.page_table.len();
            let new_pages = pool.alloc_pages(extra)?;
            self.page_table.extend_from_slice(&new_pages);
            self.page_table_dev.upload_async(start_idx, &new_pages, stream)?;
        }
        Ok(())
    }

    /// Reset GDP-3 state and release all KV pages back to the shared pool.
    pub fn reset(&mut self, pool: &mut KvPool, stream: &Stream) -> Result<()> {
        self.pos = 0;
        self.mtp_pos = 0;
        if !self.page_table.is_empty() {
            pool.release_pages(&self.page_table);
            self.page_table.clear();
        }
        self.gdp_s_all.zero_async(stream)?;
        self.gdp_conv_all.zero_async(stream)?;
        Ok(())
    }

    /// Restore all 32 GDP-3 layers from snapshot slot `snap_idx` (0..MAX_MTP_SNAPS) in 2 D2D copies.
    pub fn restore_gdp_snap(&self, snaps: &MtpSnaps, snap_idx: usize, stream: &Stream) -> Result<()> {
        let total_s = self.num_gdp * self.gdp_s_elems;
        let total_c = self.num_gdp * self.gdp_conv_elems;
        unsafe {
            memcpy_async(
                self.gdp_s_all.raw(),
                snaps.gdp_s_snaps_all.ptr_at(snap_idx * total_s),
                total_s * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.gdp_conv_all.raw(),
                snaps.gdp_conv_snaps_all.ptr_at(snap_idx * total_c),
                total_c * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
        }
        Ok(())
    }
}
