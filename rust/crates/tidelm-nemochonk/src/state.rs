//! Per-sequence persistent GPU state, refcounted 256-token paged KV pool, and bounded LRU
//! prefix cache (paged KV sharing with COW tail page + GDP-3 recurrent state snapshots).
//! - Shared `KvPool`: 8 Sparse MQA / DSA layers + 1 MTP Sparse MQA / DSA layer, FP8 E4M3 KV & DSA K
//!   caches organized into 256-token pages (5,940 bytes/token across all 9 layers -> 5.80 GiB for 1M tokens).
//! - Per-session `SessionState`:
//!   - 32 GDP-3 linear-attention layers: contiguous FP32 state S [32, 24, 64, 128] (24.0 MiB)
//!     + BF16 conv1d state [32, 16896, 3] (3.1 MiB)
//!   - Logical-to-physical `page_table` (host + fixed-address GPU buffer for CUDA-graph compatibility)
//!   - `fed_tokens`: exact token IDs currently committed to KV & GDP-3 state (`fed_tokens.len() == pos`)
//! - Shared `MtpSnaps`: contiguous rollback snapshot slots [MAX_MTP_SNAPS, 32, ...] (108.4 MiB)
//!   so MTP rollback is 2 D2D copies instead of 64.
//! - `PrefixCache`: bounded LRU cache of refcounted KV pages + 27.1 MiB GDP-3 state snapshots.

use std::os::raw::c_void;
use tidelm_cuda::{memcpy_async, DeviceBuffer, Stream, MEMCPY_DEVICE_TO_DEVICE};
use crate::config::NemoChonkConfig;
use crate::Result;

pub const MAX_MTP_SNAPS: usize = 4;
pub const KV_PAGE_SIZE: usize = 256;

/// Identity of one image's token span inside a prompt. An image's KV rows are computed from
/// its ViT embeddings while the prompt only carries `[IMG]` placeholder token IDs shared by
/// every image — so a cached prefix may only be reused when every image span it covers has
/// the same boundaries and the same image fingerprint, and the restore boundary never falls
/// inside an image span (an image is restored whole or not at all).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpanSig {
    /// Prompt token offset of the image's first `[IMG]` token (row 0, column 0).
    pub start: usize,
    /// One past the image's last prompt token (the trailing `[IMG_BREAK]`/`[IMG_END]` of its last row).
    pub end: usize,
    /// SHA-256 of the image input, keyed the way the vision embed cache keys it.
    pub hash: [u8; 32],
}

/// True when the cached entry's image spans (`entry_spans`, all ending at or before `pos`)
/// agree with the request's image spans (`req_spans`, sorted by `start`) for every token
/// before `pos`, and `pos` does not fall strictly inside a request image span.
pub fn image_spans_compatible(entry_spans: &[ImageSpanSig], req_spans: &[ImageSpanSig], pos: usize) -> bool {
    if req_spans.iter().any(|s| s.start < pos && pos < s.end) {
        return false;
    }
    let mut i = 0usize;
    for s in req_spans.iter().take_while(|s| s.end <= pos) {
        let Some(e) = entry_spans.get(i) else { return false };
        if e.start != s.start || e.end != s.end || e.hash != s.hash {
            return false;
        }
        i += 1;
    }
    i == entry_spans.len()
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

    fn copy_page(&self, src_page: i32, dst_page: i32, head_dim: usize, dsa_head_dim: usize, stream: &Stream) -> Result<()> {
        let sp = src_page as usize * KV_PAGE_SIZE;
        let dp = dst_page as usize * KV_PAGE_SIZE;
        let ks_per_tok = head_dim / 128;
        unsafe {
            memcpy_async(
                self.k_cache_fp8.ptr_at(dp * head_dim),
                self.k_cache_fp8.ptr_at(sp * head_dim),
                KV_PAGE_SIZE * head_dim,
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.v_cache_fp8.ptr_at(dp * head_dim),
                self.v_cache_fp8.ptr_at(sp * head_dim),
                KV_PAGE_SIZE * head_dim,
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.ks_cache.ptr_at(dp * ks_per_tok),
                self.ks_cache.ptr_at(sp * ks_per_tok),
                KV_PAGE_SIZE * ks_per_tok * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.vs_cache.ptr_at(dp * ks_per_tok),
                self.vs_cache.ptr_at(sp * ks_per_tok),
                KV_PAGE_SIZE * ks_per_tok * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.dsa_k_cache.ptr_at(dp * dsa_head_dim),
                self.dsa_k_cache.ptr_at(sp * dsa_head_dim),
                KV_PAGE_SIZE * dsa_head_dim,
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                self.dsa_ks_cache.ptr_at(dp),
                self.dsa_ks_cache.ptr_at(sp),
                KV_PAGE_SIZE * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
        }
        Ok(())
    }
}

/// Shared refcounted paged KV pool across all concurrent sessions and cached prefixes.
pub struct KvPool {
    pub num_pages: usize,
    pub total_tokens: usize,
    pub head_dim: usize,
    pub dsa_head_dim: usize,
    pub free_pages: Vec<i32>,
    pub refcounts: Vec<u32>,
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
        let refcounts = vec![0u32; num_pages];
        Ok(Self {
            num_pages,
            total_tokens,
            head_dim: cfg.head_dim,
            dsa_head_dim: cfg.dsa_head_dim,
            free_pages,
            refcounts,
            smqa,
            mtp_smqa,
        })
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
            let p = self.free_pages.pop().unwrap();
            self.refcounts[p as usize] = 1;
            out.push(p);
        }
        Ok(out)
    }

    pub fn retain_pages(&mut self, pages: &[i32]) {
        for &p in pages {
            debug_assert!(self.refcounts[p as usize] > 0);
            self.refcounts[p as usize] += 1;
        }
    }

    pub fn release_pages(&mut self, pages: &[i32]) {
        for &p in pages {
            let rc = &mut self.refcounts[p as usize];
            debug_assert!(*rc > 0);
            *rc -= 1;
            if *rc == 0 {
                self.free_pages.push(p);
            }
        }
    }

    /// Copy-on-Write clone of a single 256-token physical page across all SMQA + MTP layers.
    pub fn clone_page(&mut self, src_page: i32, stream: &Stream) -> Result<i32> {
        let dst_page = self.alloc_pages(1)?[0];
        for layer in &self.smqa {
            layer.copy_page(src_page, dst_page, self.head_dim, self.dsa_head_dim, stream)?;
        }
        self.mtp_smqa.copy_page(src_page, dst_page, self.head_dim, self.dsa_head_dim, stream)?;
        Ok(dst_page)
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
    pub fed_tokens: Vec<u32>,
    pub has_vision: bool,
    /// Image span signatures of the prompt this session has been fed (see [`ImageSpanSig`]).
    pub image_spans: Vec<ImageSpanSig>,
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
            fed_tokens: Vec::new(),
            has_vision: false,
            image_spans: Vec::new(),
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
        self.fed_tokens.clear();
        self.has_vision = false;
        self.image_spans.clear();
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

/// One cached prefix checkpoint: immutable refcounted KV pages + 27.1 MiB GDP-3 state + h_last.
pub struct PrefixEntry {
    pub tokens: Vec<u32>,
    /// Image spans covered by this snapshot's tokens; they bind the cached KV rows to the
    /// exact image inputs that produced them.
    pub image_spans: Vec<ImageSpanSig>,
    pub kv_pages: Vec<i32>,
    pub pos: usize,
    pub mtp_pos: usize,
    pub gdp_s_all: DeviceBuffer<f32>,
    pub gdp_conv_all: DeviceBuffer<u16>,
    pub h_last: DeviceBuffer<u16>,
    pub last_used: u64,
}

/// Bounded LRU prefix cache for multi-turn / agentic prompt reuse.
pub struct PrefixCache {
    pub max_entries: usize,
    pub entries: Vec<PrefixEntry>,
    clock: u64,
}

impl PrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: Vec::with_capacity(max_entries),
            clock: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn total_tokens(&self) -> usize {
        self.entries.iter().map(|e| e.pos).sum()
    }

    /// Estimate tokens that would be freed if all exclusively-cached pages were evicted.
    pub fn evictable_tokens(&self, pool: &KvPool) -> usize {
        let mut pages = 0usize;
        for e in &self.entries {
            for &p in &e.kv_pages {
                if pool.refcounts[p as usize] == 1 {
                    pages += 1;
                }
            }
        }
        pages * KV_PAGE_SIZE
    }

    pub fn evict_lru(&mut self, pool: &mut KvPool) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let mut victim = 0usize;
        for i in 1..self.entries.len() {
            if self.entries[i].last_used < self.entries[victim].last_used {
                victim = i;
            }
        }
        let removed = self.entries.swap_remove(victim);
        pool.release_pages(&removed.kv_pages);
        true
    }

    /// Find the longest cached prefix that strictly matches `prompt[0..entry.pos]` with
    /// `entry.pos < prompt.len()` and whose image spans agree with `image_spans`.
    pub fn find_longest_match(&mut self, prompt: &[u32], image_spans: &[ImageSpanSig]) -> Option<usize> {
        if self.max_entries == 0 || prompt.len() <= 1 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.entries.iter().enumerate() {
            if e.pos < prompt.len()
                && e.pos > best_len
                && prompt[..e.pos] == e.tokens[..]
                && image_spans_compatible(&e.image_spans, image_spans, e.pos)
            {
                best_len = e.pos;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            self.clock += 1;
            self.entries[i].last_used = self.clock;
        }
        best_idx
    }

    /// Save an immutable snapshot of `sess` (must have `sess.pos == sess.fed_tokens.len()`).
    /// Image sessions are saved too: the snapshot records the session's image spans so a later
    /// request can only reuse it when those images are identical (see [`ImageSpanSig`]).
    /// If `copy_partial_tail` is true and `sess.pos % KV_PAGE_SIZE != 0`, the partial tail page is COW-cloned
    /// so the active session can keep mutating its own tail page without corrupting the cache.
    pub fn save_session(
        &mut self,
        sess: &SessionState,
        h_last_src: &DeviceBuffer<u16>,
        pool: &mut KvPool,
        stream: &Stream,
        copy_partial_tail: bool,
    ) -> Result<bool> {
        if self.max_entries == 0 || sess.pos < KV_PAGE_SIZE || sess.fed_tokens.len() != sess.pos {
            return Ok(false);
        }
        let spans: Vec<ImageSpanSig> = sess
            .image_spans
            .iter()
            .filter(|s| s.end <= sess.pos)
            .cloned()
            .collect();
        // Refresh LRU if identical prefix already cached
        for e in &mut self.entries {
            if e.pos == sess.pos && e.tokens == sess.fed_tokens && e.image_spans == spans {
                self.clock += 1;
                e.last_used = self.clock;
                return Ok(false);
            }
        }
        while self.entries.len() >= self.max_entries {
            if !self.evict_lru(pool) {
                break;
            }
        }
        let num_pages = sess.pos.div_ceil(KV_PAGE_SIZE);
        if num_pages > sess.page_table.len() {
            return Ok(false);
        }
        let partial_tail = (sess.pos % KV_PAGE_SIZE) != 0;
        let mut pages = Vec::with_capacity(num_pages);
        if partial_tail && copy_partial_tail {
            // Need 1 free page for the COW tail clone; if none free, evict LRU or skip save
            if pool.free_pages.is_empty() && !self.evict_lru(pool) {
                return Ok(false);
            }
            if num_pages > 1 {
                let full_pages = &sess.page_table[..num_pages - 1];
                pool.retain_pages(full_pages);
                pages.extend_from_slice(full_pages);
            }
            let cloned_tail = pool.clone_page(sess.page_table[num_pages - 1], stream)?;
            pages.push(cloned_tail);
        } else {
            let src_pages = &sess.page_table[..num_pages];
            pool.retain_pages(src_pages);
            pages.extend_from_slice(src_pages);
        }

        let total_s = sess.num_gdp * sess.gdp_s_elems;
        let total_c = sess.num_gdp * sess.gdp_conv_elems;
        let gdp_s_all = DeviceBuffer::<f32>::zeroed(total_s)?;
        let gdp_conv_all = DeviceBuffer::<u16>::zeroed(total_c)?;
        let h_last = DeviceBuffer::<u16>::zeroed(h_last_src.len())?;
        unsafe {
            memcpy_async(
                gdp_s_all.raw(),
                sess.gdp_s_all.raw(),
                total_s * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                gdp_conv_all.raw(),
                sess.gdp_conv_all.raw(),
                total_c * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                h_last.raw(),
                h_last_src.raw(),
                h_last_src.len() * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
        }
        self.clock += 1;
        self.entries.push(PrefixEntry {
            tokens: sess.fed_tokens.clone(),
            image_spans: spans,
            kv_pages: pages,
            pos: sess.pos,
            mtp_pos: sess.mtp_pos,
            gdp_s_all,
            gdp_conv_all,
            h_last,
            last_used: self.clock,
        });
        Ok(true)
    }

    /// Restore cached entry `idx` into an empty `sess` (COW-cloning the partial tail page if `pos % 256 != 0`).
    pub fn restore_into_session(
        &mut self,
        idx: usize,
        sess: &mut SessionState,
        h_last_dst: &DeviceBuffer<u16>,
        pool: &mut KvPool,
        stream: &Stream,
    ) -> Result<usize> {
        let entry_pos = self.entries[idx].pos;
        let entry_mtp_pos = self.entries[idx].mtp_pos;
        let partial_tail = (entry_pos % KV_PAGE_SIZE) != 0;
        let num_pages = self.entries[idx].kv_pages.len();

        let mut pages = Vec::with_capacity(num_pages);
        if partial_tail {
            if num_pages > 1 {
                let full_pages = &self.entries[idx].kv_pages[..num_pages - 1];
                pool.retain_pages(full_pages);
                pages.extend_from_slice(full_pages);
            }
            let tail_src = self.entries[idx].kv_pages[num_pages - 1];
            let cloned_tail = pool.clone_page(tail_src, stream)?;
            pages.push(cloned_tail);
        } else {
            pool.retain_pages(&self.entries[idx].kv_pages);
            pages.extend_from_slice(&self.entries[idx].kv_pages);
        }

        let entry = &self.entries[idx];
        let total_s = sess.num_gdp * sess.gdp_s_elems;
        let total_c = sess.num_gdp * sess.gdp_conv_elems;
        unsafe {
            memcpy_async(
                sess.gdp_s_all.raw(),
                entry.gdp_s_all.raw(),
                total_s * std::mem::size_of::<f32>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                sess.gdp_conv_all.raw(),
                entry.gdp_conv_all.raw(),
                total_c * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
            memcpy_async(
                h_last_dst.raw(),
                entry.h_last.raw(),
                h_last_dst.len() * std::mem::size_of::<u16>(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )?;
        }

        sess.page_table = pages;
        sess.page_table_dev.upload_async(0, &sess.page_table, stream)?;
        sess.pos = entry_pos;
        sess.mtp_pos = entry_mtp_pos;
        sess.fed_tokens.clear();
        sess.fed_tokens.extend_from_slice(&entry.tokens);
        sess.image_spans.clear();
        sess.image_spans.extend_from_slice(&entry.image_spans);
        sess.has_vision = !sess.image_spans.is_empty();
        Ok(entry_pos)
    }
}

#[cfg(test)]
mod tests {
    use super::ImageSpanSig;

    fn sig(start: usize, end: usize, tag: u8) -> ImageSpanSig {
        ImageSpanSig { start, end, hash: [tag; 32] }
    }

    #[test]
    fn text_only_prefixes_are_always_compatible() {
        assert!(super::image_spans_compatible(&[], &[], 100));
        assert!(!super::image_spans_compatible(&[], &[sig(10, 20, 1)], 100));
        assert!(!super::image_spans_compatible(&[sig(10, 20, 1)], &[], 100));
    }

    #[test]
    fn identical_image_spans_match() {
        let entry = vec![sig(10, 20, 1)];
        let req = vec![sig(10, 20, 1)];
        assert!(super::image_spans_compatible(&entry, &req, 30));
    }

    #[test]
    fn a_different_image_at_same_span_never_matches() {
        let entry = vec![sig(10, 20, 1)];
        let req = vec![sig(10, 20, 2)];
        assert!(!super::image_spans_compatible(&entry, &req, 30));
    }

    #[test]
    fn restore_never_stops_inside_an_image_span() {
        // Entry saved before the image ends (e.g. pos 15 inside span 10..20) cannot be restored
        assert!(!super::image_spans_compatible(&[], &[sig(10, 20, 1)], 15));
        // The span's exact end boundary is fine (restores the whole image)
        assert!(!super::image_spans_compatible(&[], &[sig(10, 20, 1)], 20));
        assert!(super::image_spans_compatible(&[sig(10, 20, 1)], &[sig(10, 20, 1)], 20));
        // A span starting later does not block an earlier prefix
        assert!(super::image_spans_compatible(&[], &[sig(10, 20, 1)], 10));
    }

    #[test]
    fn spans_after_the_restore_boundary_are_ignored() {
        let entry = vec![sig(10, 20, 1)];
        let req = vec![sig(10, 20, 1), sig(50, 60, 2)];
        assert!(super::image_spans_compatible(&entry, &req, 40));
        assert!(!super::image_spans_compatible(&entry, &req, 70));
    }

    #[test]
    fn entry_missing_or_extra_image_spans_never_matches() {
        let req = vec![sig(10, 20, 1)];
        let entry_without = vec![];
        let entry_more = vec![sig(1, 5, 9), sig(10, 20, 1)];
        assert!(!super::image_spans_compatible(&entry_without, &req, 30));
        assert!(!super::image_spans_compatible(&entry_more, &req, 30));
    }
}
