//! Full 40-block prefill + decode + native MTP speculative decoding forward pass
//! for NemoChonk-Nano-95B-A7B on CUDA.

use std::collections::HashMap;
use std::os::raw::c_void;
use tidelm_cuda::{memcpy_async, DeviceBuffer, Event, GraphExec, Stream, MEMCPY_DEVICE_TO_DEVICE};
use tidelm_kernels::ds41::{ds_linear_bf16, ds_mma_bf16, ds_route_blocks, ds_route_large};
use tidelm_kernels::exl3::{
    exl3m_dense_out, exl3m_dense_prefill_fat, exl3m_dense_rot, exl3m_down_combine_bf,
    exl3m_group, exl3m_grouped_cap, exl3m_grouped_out_strided, exl3m_multi_dense, exl3m_prefill_fat, exl3m_rot_in,
    exl3m_set_evict_first, exl3m_set_pdl, MAX_MEMBERS,
};
use tidelm_kernels::glm::{glm_count_live, glm_member_codes};
use tidelm_kernels::nemochonk::*;

use crate::config::{MixerKind, NemoChonkConfig};
use crate::state::{
    KvPool, MtpSnaps, PrefixCache, SessionState, ImageSpanSig, KV_PAGE_SIZE, MAX_MTP_SNAPS,
};
use crate::vision::PixtralVisionWeights;
use crate::weights::{Bf16Linear, Exl3Linear, Exl3Relu2Bank, FfnWeights, GdpWeights, MixerWeights, MtpWeights, NemoChonkWeights, SparseMqaWeights};
use crate::{ck, Result};

const EXL3_DECODE_MAX_M: usize = 16;
const DSA_GRAPH_BUCKET: usize = 2048;
const DSA_SCORE_ROWS: usize = 64;
const SMQA_DECODE_SPLITS: usize = 16;

/// Decode (rows <= EXL3_DECODE_MAX_M) split-K / tile width of one dense EXL3 matrix: saturate the 48
/// GB10 SMs on small/medium-N projections.
/// - N<=256 (wk/wv/idx_wk): nt=4, SK=8 -> 16-32 CTAs
/// - N<=768 (moe.down_proj): nt=4, SK=4 -> 48 CTAs (1 full wave)
/// - N==3072 (gdp.out, moe.up/shared_w2, dense.w2): nt=8, SK=4 -> 96 CTAs (2 full waves)
/// - N==4096 (smqa.wq, moe.shared_w1): nt=8, SK=3 -> 96 CTAs (2 full waves)
fn exl3_decode_tiling(w: &Exl3Linear) -> (i32, i32) {
    if w.n <= 256 && w.k % 512 == 0 {
        (8, 4)
    } else if w.n <= 768 && w.k % 256 == 0 {
        (4, 4)
    } else if w.n <= 3072 && w.k % 256 == 0 {
        (4, 8)
    } else if w.n == 4096 && w.k % 192 == 0 {
        (3, 8)
    } else {
        (1, 8)
    }
}

pub fn configure_kernels(pdl: bool, evict_first: bool) {
    unsafe {
        exl3m_set_pdl(pdl as i32);
        exl3m_set_evict_first(evict_first as i32);
        nc_set_pdl(0);
    }
}

#[derive(Default, Debug, Clone)]
pub struct ProfileStats {
    pub embed_wide_ms: f64,
    pub gdp_proj_ms: f64,
    pub gdp_conv_db_ms: f64,
    pub gdp_rec_ms: f64,
    pub gdp_gate_norm_ms: f64,
    pub smqa_proj_ms: f64,
    pub smqa_dsa_ms: f64,
    pub smqa_attn_ms: f64,
    pub moe_router_proj_ms: f64,
    pub moe_experts_ms: f64,
    pub moe_shared_ms: f64,
    pub dense_mlp_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
}

impl ProfileStats {
    pub fn print_report(&self, label: &str, tokens: usize) {
        let tot = self.total_ms.max(1e-6);
        let pct = |x: f64| 100.0 * x / tot;
        eprintln!("[profile] {label} (m={tokens}, total={:.2} ms, {:.1} tok/s):", self.total_ms, (tokens as f64) / (self.total_ms / 1000.0));
        eprintln!("  embed+wide    : {:7.2} ms ({:5.1}%)", self.embed_wide_ms, pct(self.embed_wide_ms));
        eprintln!("  gdp_proj      : {:7.2} ms ({:5.1}%)", self.gdp_proj_ms, pct(self.gdp_proj_ms));
        eprintln!("  gdp_conv+db   : {:7.2} ms ({:5.1}%)", self.gdp_conv_db_ms, pct(self.gdp_conv_db_ms));
        eprintln!("  gdp_recurrence: {:7.2} ms ({:5.1}%)", self.gdp_rec_ms, pct(self.gdp_rec_ms));
        eprintln!("  gdp_gate_norm : {:7.2} ms ({:5.1}%)", self.gdp_gate_norm_ms, pct(self.gdp_gate_norm_ms));
        eprintln!("  smqa_proj     : {:7.2} ms ({:5.1}%)", self.smqa_proj_ms, pct(self.smqa_proj_ms));
        eprintln!("  smqa_dsa      : {:7.2} ms ({:5.1}%)", self.smqa_dsa_ms, pct(self.smqa_dsa_ms));
        eprintln!("  smqa_attn     : {:7.2} ms ({:5.1}%)", self.smqa_attn_ms, pct(self.smqa_attn_ms));
        eprintln!("  moe_route+lat : {:7.2} ms ({:5.1}%)", self.moe_router_proj_ms, pct(self.moe_router_proj_ms));
        eprintln!("  moe_experts   : {:7.2} ms ({:5.1}%)", self.moe_experts_ms, pct(self.moe_experts_ms));
        eprintln!("  moe_shared    : {:7.2} ms ({:5.1}%)", self.moe_shared_ms, pct(self.moe_shared_ms));
        eprintln!("  dense_mlp     : {:7.2} ms ({:5.1}%)", self.dense_mlp_ms, pct(self.dense_mlp_ms));
        eprintln!("  lm_head+argm  : {:7.2} ms ({:5.1}%)", self.lm_head_ms, pct(self.lm_head_ms));
    }
}

#[derive(Default, Debug, Clone)]
pub struct MtpStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub emitted: usize,
}

struct Scratch {
    max_m: usize,
    tokens: DeviceBuffer<i32>,
    pos_dev: DeviceBuffer<i32>,
    embed: DeviceBuffer<u16>,
    r: DeviceBuffer<u16>,
    x: DeviceBuffer<u16>,
    x_sc: DeviceBuffer<u16>,
    y: DeviceBuffer<u16>,
    y_sh: DeviceBuffer<u16>,
    mlp_h: DeviceBuffer<u16>,
    gdp_qkv: DeviceBuffer<u16>,
    gdp_y: DeviceBuffer<u16>,
    gdp_gate: DeviceBuffer<u16>,
    gdp_o: DeviceBuffer<u16>,
    gdp_db: DeviceBuffer<u16>,
    gdp_g: DeviceBuffer<f32>,
    gdp_beta: DeviceBuffer<f32>,
    smqa_q: DeviceBuffer<u16>,
    smqa_k: DeviceBuffer<u16>,
    smqa_v: DeviceBuffer<u16>,
    smqa_o: DeviceBuffer<u16>,
    smqa_split_o: DeviceBuffer<f32>,
    smqa_split_m: DeviceBuffer<f32>,
    smqa_split_l: DeviceBuffer<f32>,
    dsa_q_in: DeviceBuffer<u16>,
    dsa_q: DeviceBuffer<u16>,
    dsa_k_raw: DeviceBuffer<u16>,
    dsa_k_norm: DeviceBuffer<u16>,
    dsa_w: DeviceBuffer<u16>,
    dsa_scores: DeviceBuffer<f32>,
    dsa_topk_idx: DeviceBuffer<i32>,
    dsa_topk_ws: DeviceBuffer<i32>,
    moe_logits: DeviceBuffer<f32>,
    moe_ids: DeviceBuffer<i32>,
    moe_wts: DeviceBuffer<f32>,
    moe_z: DeviceBuffer<u16>,
    moe_m: DeviceBuffer<u16>,
    moe_m_norm: DeviceBuffer<u16>,
    exl3_xh: DeviceBuffer<u16>,
    exl3_xd: DeviceBuffer<u16>,
    exl3_z: DeviceBuffer<f32>,
    exl3_uids: DeviceBuffer<i32>,
    exl3_ucount: DeviceBuffer<i32>,
    exl3_members: DeviceBuffer<i32>,
    exl3_block_slot: DeviceBuffer<i32>,
    exl3_block_pair: DeviceBuffer<i32>,
    exl3_block_route: DeviceBuffer<i32>,
    exl3_route_work: DeviceBuffer<i32>,
    exl3_single_uid: DeviceBuffer<i32>,
    exl3_single_cnts: DeviceBuffer<i32>,
    exl3_single_mem: DeviceBuffer<i32>,
    /// Lossless MoE fork (decode/verify, rows <= EXL3_DECODE_MAX_M): private EXL3 scratch for the
    /// routed-MoE side stream so it can overlap the block's mixer + shared expert on the main stream.
    exl3_xh_b: DeviceBuffer<u16>,
    exl3_z_b: DeviceBuffer<f32>,
    /// Routed-MoE output of the side stream (the serial path writes it to 'y').
    y_moe: DeviceBuffer<u16>,
    /// GDP in-projection decode fusion (exl3m_multi_dense): one rotated x a matrix, split-K partials.
    gdp_fuse: bool,
    smqa_fuse: bool,
    gdp_xh4: DeviceBuffer<u16>,
    gdp_z: DeviceBuffer<f32>,
    /// Opt-in trunk overlay: fused [q|k|v(|z)] projection output [max_m, 18432] BF16.
    ov_fused: DeviceBuffer<u16>,
    logits_f32: DeviceBuffer<f32>,
    argmax_id: DeviceBuffer<i32>,
    argmax_val: DeviceBuffer<f32>,
    // MTP speculative decoding scratch
    h_tgt: DeviceBuffer<u16>,
    h_last: DeviceBuffer<u16>,
    mtp_cat: DeviceBuffer<u16>,
    mtp_h0: DeviceBuffer<u16>,
    mtp_h1: DeviceBuffer<u16>,
    mtp_h_in: DeviceBuffer<u16>,
    mtp_h_out: DeviceBuffer<u16>,
    mtp_moe_h: DeviceBuffer<u16>,
    mtp_tok: DeviceBuffer<i32>,
    mtp_pos_dev: DeviceBuffer<i32>,
    draft_logits: DeviceBuffer<f32>,
    draft_id: DeviceBuffer<i32>,
    draft_val: DeviceBuffer<f32>,
    verify_logits: DeviceBuffer<f32>,
    verify_ids: DeviceBuffer<i32>,
    verify_vals: DeviceBuffer<f32>,
    mtp_pack_out: DeviceBuffer<i32>,
    sample_temps: DeviceBuffer<f32>,
    sample_top_ps: DeviceBuffer<f32>,
    sample_seeds: DeviceBuffer<u64>,
}

impl Scratch {
    fn new(cfg: &NemoChonkConfig, max_m: usize, max_seq: usize, max_sessions: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let c = cfg.gdp_conv_channels();
        let gdp_out = cfg.gdp_out_dim();
        let topk = cfg.moe_num_experts_per_tok;
        let max_p = max_m * topk;
        let max_blocks = unsafe { ds_route_blocks(max_p as i32, cfg.moe_num_experts as i32, 64) } as usize;
        let mem_len = (cfg.moe_num_experts * MAX_MEMBERS as usize).max(max_blocks * 64);
        // Per-rows member table: for rows=r (1..=16), entries 0..r are i*32 and r..16 are -1 sentinel.
        // Without -1 sentinels, exl3m_grouped_out writes RMAX rows (up to 4/8/16) instead of `rows`!
        let mut single_mem: Vec<i32> = vec![-1i32; (EXL3_DECODE_MAX_M + 1) * (MAX_MEMBERS as usize)];
        for r in 1..=EXL3_DECODE_MAX_M {
            for i in 0..r {
                single_mem[r * (MAX_MEMBERS as usize) + i] = (i as i32) * 32;
            }
        }
        let single_cnts: Vec<i32> = vec![1i32; EXL3_DECODE_MAX_M + 1];
        let dsa_scores_cap = ((max_seq.max(cfg.dsa_topk) + DSA_GRAPH_BUCKET - 1) / DSA_GRAPH_BUCKET) * DSA_GRAPH_BUCKET;
        let max_verify = (MAX_MTP_SNAPS + 1).max(max_sessions).max(1);
        Ok(Self {
            max_m,
            tokens: DeviceBuffer::zeroed(max_m)?,
            pos_dev: DeviceBuffer::zeroed(max_sessions.max(8))?,
            embed: DeviceBuffer::zeroed(max_m * h)?,
            r: DeviceBuffer::zeroed(max_m * cfg.wide_residual_streams * h)?,
            x: DeviceBuffer::zeroed(max_m * h)?,
            x_sc: DeviceBuffer::zeroed(max_m * h)?,
            y: DeviceBuffer::zeroed(max_m * h)?,
            y_sh: DeviceBuffer::zeroed(max_m * h)?,
            mlp_h: DeviceBuffer::zeroed(max_m * cfg.intermediate_size)?,
            gdp_qkv: DeviceBuffer::zeroed(max_m * c)?,
            gdp_y: DeviceBuffer::zeroed(max_m * c)?,
            gdp_gate: DeviceBuffer::zeroed(max_m * gdp_out)?,
            gdp_o: DeviceBuffer::zeroed(max_m * gdp_out)?,
            gdp_db: DeviceBuffer::zeroed(max_m * cfg.gdp_n_v_heads * (1 + cfg.gdp_num_householder))?,
            gdp_g: DeviceBuffer::zeroed(max_m * cfg.gdp_n_v_heads)?,
            gdp_beta: DeviceBuffer::zeroed(max_m * cfg.gdp_n_v_heads * cfg.gdp_num_householder)?,
            smqa_q: DeviceBuffer::zeroed(max_m * cfg.num_attention_heads * cfg.head_dim)?,
            smqa_k: DeviceBuffer::zeroed(max_m * cfg.head_dim)?,
            smqa_v: DeviceBuffer::zeroed(max_m * cfg.head_dim)?,
            smqa_o: DeviceBuffer::zeroed(max_m * cfg.num_attention_heads * cfg.head_dim)?,
            smqa_split_o: DeviceBuffer::zeroed(EXL3_DECODE_MAX_M * SMQA_DECODE_SPLITS * cfg.num_attention_heads * cfg.head_dim)?,
            smqa_split_m: DeviceBuffer::zeroed(EXL3_DECODE_MAX_M * SMQA_DECODE_SPLITS * cfg.num_attention_heads)?,
            smqa_split_l: DeviceBuffer::zeroed(EXL3_DECODE_MAX_M * SMQA_DECODE_SPLITS * cfg.num_attention_heads)?,
            dsa_q_in: DeviceBuffer::zeroed(max_m * h)?,
            dsa_q: DeviceBuffer::zeroed(max_m * cfg.dsa_n_heads * cfg.dsa_head_dim)?,
            dsa_k_raw: DeviceBuffer::zeroed(max_m * cfg.dsa_head_dim)?,
            dsa_k_norm: DeviceBuffer::zeroed(max_m * cfg.dsa_head_dim)?,
            dsa_w: DeviceBuffer::zeroed(max_m * cfg.dsa_n_heads)?,
            dsa_scores: DeviceBuffer::zeroed(DSA_SCORE_ROWS * dsa_scores_cap)?,
            dsa_topk_idx: DeviceBuffer::zeroed(max_m * cfg.dsa_topk)?,
            dsa_topk_ws: DeviceBuffer::zeroed(8 * 512)?,
            moe_logits: DeviceBuffer::zeroed(max_m * cfg.moe_num_experts)?,
            moe_ids: DeviceBuffer::zeroed(max_p)?,
            moe_wts: DeviceBuffer::zeroed(max_p)?,
            moe_z: DeviceBuffer::zeroed(max_m * cfg.moe_expert_latent_dim)?,
            moe_m: DeviceBuffer::zeroed(max_m * cfg.moe_expert_latent_dim)?,
            moe_m_norm: DeviceBuffer::zeroed(max_m * cfg.moe_expert_latent_dim)?,
            exl3_xh: DeviceBuffer::zeroed((max_m * cfg.intermediate_size).max(max_p * cfg.moe_expert_latent_dim))?,
            exl3_xd: DeviceBuffer::zeroed(max_p * cfg.moe_expert_hidden_dim)?,
            exl3_z: DeviceBuffer::zeroed((max_p * cfg.moe_expert_hidden_dim).max(max_verify * cfg.vocab_size))?,
            exl3_uids: DeviceBuffer::zeroed(cfg.moe_num_experts.max(max_blocks))?,
            exl3_ucount: DeviceBuffer::zeroed(cfg.moe_num_experts.max(1))?,
            exl3_members: DeviceBuffer::zeroed(mem_len)?,
            exl3_block_slot: DeviceBuffer::zeroed(max_blocks.max(1))?,
            exl3_block_pair: DeviceBuffer::zeroed(max_blocks.max(1) * 64)?,
            exl3_block_route: DeviceBuffer::zeroed(max_blocks.max(1) * 64)?,
            exl3_route_work: DeviceBuffer::zeroed(3 * cfg.moe_num_experts.max(1))?,
            exl3_single_uid: DeviceBuffer::from_slice(&[0i32])?,
            exl3_single_cnts: DeviceBuffer::from_slice(&single_cnts)?,
            exl3_single_mem: DeviceBuffer::from_slice(&single_mem)?,
            exl3_xh_b: DeviceBuffer::zeroed((EXL3_DECODE_MAX_M * h).max(EXL3_DECODE_MAX_M * topk * cfg.moe_expert_latent_dim))?,
            exl3_z_b: DeviceBuffer::zeroed((EXL3_DECODE_MAX_M * topk * cfg.moe_expert_hidden_dim).max(EXL3_DECODE_MAX_M * 8 * h))?,
            y_moe: DeviceBuffer::zeroed(EXL3_DECODE_MAX_M * h)?,
            // TIDELM_GDP_FUSE=0 restores the per-matrix launches (bit-identical either way)
            gdp_fuse: std::env::var("TIDELM_GDP_FUSE").map(|v| v != "0").unwrap_or(true),
            smqa_fuse: std::env::var("TIDELM_SMQA_FUSE").map(|v| v != "0").unwrap_or(true),
            gdp_xh4: DeviceBuffer::zeroed(4 * EXL3_DECODE_MAX_M * h)?,
            gdp_z: DeviceBuffer::zeroed(4 * EXL3_DECODE_MAX_M * (c + gdp_out))?,
            ov_fused: DeviceBuffer::zeroed(max_m * (cfg.gdp_conv_channels() + cfg.gdp_out_dim()).max(cfg.num_attention_heads * cfg.head_dim + 2 * cfg.head_dim))?,
            logits_f32: DeviceBuffer::zeroed(cfg.vocab_size)?,
            argmax_id: DeviceBuffer::zeroed(1)?,
            argmax_val: DeviceBuffer::zeroed(1)?,
            h_tgt: DeviceBuffer::zeroed(max_m * h)?,
            h_last: DeviceBuffer::zeroed(h)?,
            mtp_cat: DeviceBuffer::zeroed(max_m * 2 * h)?,
            mtp_h0: DeviceBuffer::zeroed(max_m * h)?,
            mtp_h1: DeviceBuffer::zeroed(max_m * h)?,
            mtp_h_in: DeviceBuffer::zeroed(h)?,
            mtp_h_out: DeviceBuffer::zeroed(h)?,
            mtp_moe_h: DeviceBuffer::zeroed(EXL3_DECODE_MAX_M * topk * cfg.moe_expert_hidden_dim)?,
            mtp_tok: DeviceBuffer::zeroed(max_m)?,
            mtp_pos_dev: DeviceBuffer::zeroed(1)?,
            draft_logits: DeviceBuffer::zeroed(cfg.vocab_size)?,
            draft_id: DeviceBuffer::zeroed(1)?,
            draft_val: DeviceBuffer::zeroed(1)?,
            verify_logits: DeviceBuffer::zeroed(max_verify * cfg.vocab_size)?,
            verify_ids: DeviceBuffer::zeroed(max_verify)?,
            verify_vals: DeviceBuffer::zeroed(max_verify)?,
            mtp_pack_out: DeviceBuffer::zeroed(16)?,
            sample_temps: DeviceBuffer::zeroed(max_verify)?,
            sample_top_ps: DeviceBuffer::zeroed(max_verify)?,
            sample_seeds: DeviceBuffer::zeroed(max_verify)?,
        })
    }
}

/// Vision embedding overlay for prefill: at prompt token offset `token_offset`,
/// replace `count` consecutive token embeddings with `embeds` (`[count, hidden_size]` BF16).
pub struct VisionSpan<'a> {
    pub token_offset: usize,
    pub embed_offset: usize,
    pub count: usize,
    pub embeds: &'a DeviceBuffer<u16>,
}

pub struct NemoChonkEngine {
    pub cfg: NemoChonkConfig,
    pub weights: NemoChonkWeights,
    pub vision: Option<PixtralVisionWeights>,
    pub kv_pool: KvPool,
    pub prefix_cache: PrefixCache,
    pub sessions: Vec<SessionState>,
    pub mtp_snaps: MtpSnaps,
    pub stream: Stream,
    pub use_cuda_graph: bool,
    pub chunk_size: usize,
    scratch: Scratch,
    session_h_last: Vec<DeviceBuffer<u16>>,
    decode_graph_full: HashMap<usize, GraphExec>,
    decode_graphs_dsa: HashMap<(usize, usize), GraphExec>,
    mtp_step_graphs_full: HashMap<(usize, usize), GraphExec>,
    mtp_step_graphs_dsa: HashMap<(usize, usize, usize), GraphExec>,
    mtp_prime_graphs: HashMap<(usize, usize), GraphExec>,
    batch_graphs: HashMap<(Vec<usize>, Vec<usize>, bool), GraphExec>,
    /// Lossless MoE fork: side stream + fork/join events (TIDELM_NC_MOE_FORK=0 disables).
    moe_stream: Stream,
    moe_ev_fork: Event,
    moe_ev_join: Event,
    pub moe_fork: bool,
}

impl NemoChonkEngine {
    pub fn new(cfg: NemoChonkConfig, weights: NemoChonkWeights, max_seq: usize, chunk_size: usize) -> Result<Self> {
        Self::new_multi(cfg, weights, None, max_seq, max_seq, chunk_size, 1)
    }

    pub fn new_multi(
        cfg: NemoChonkConfig,
        weights: NemoChonkWeights,
        vision: Option<PixtralVisionWeights>,
        max_seq: usize,
        kv_tokens: usize,
        chunk_size: usize,
        max_sessions: usize,
    ) -> Result<Self> {
        let max_sessions = max_sessions.max(1);
        let stream = Stream::new()?;
        let kv_pool = KvPool::new(&cfg, kv_tokens.max(256))?;
        let prefix_max_entries = std::env::var("TIDELM_PREFIX_CACHE_MAX_ENTRIES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(24);
        let prefix_cache = PrefixCache::new(prefix_max_entries);
        let mut sessions = Vec::with_capacity(max_sessions);
        let mut session_h_last = Vec::with_capacity(max_sessions);
        for _ in 0..max_sessions {
            sessions.push(SessionState::new(&cfg, max_seq)?);
            session_h_last.push(DeviceBuffer::zeroed(cfg.hidden_size)?);
        }
        let mtp_snaps = MtpSnaps::new(&cfg)?;
        let scratch = Scratch::new(&cfg, chunk_size.max(16).max(max_sessions), max_seq, max_sessions)?;
        Ok(Self {
            cfg,
            weights,
            vision,
            kv_pool,
            prefix_cache,
            sessions,
            mtp_snaps,
            stream,
            use_cuda_graph: true,
            chunk_size,
            scratch,
            session_h_last,
            decode_graph_full: HashMap::new(),
            decode_graphs_dsa: HashMap::new(),
            mtp_step_graphs_full: HashMap::new(),
            mtp_step_graphs_dsa: HashMap::new(),
            mtp_prime_graphs: HashMap::new(),
            batch_graphs: HashMap::new(),
            moe_stream: Stream::new()?,
            moe_ev_fork: Event::new()?,
            moe_ev_join: Event::new()?,
            moe_fork: std::env::var("TIDELM_NC_MOE_FORK").map(|v| v != "0").unwrap_or(true),
        })
    }

    pub fn has_mtp(&self) -> bool { self.weights.mtp.is_some() }
    pub fn has_vision(&self) -> bool { self.vision.is_some() }
    pub fn max_sessions(&self) -> usize { self.sessions.len() }
    pub fn free_kv_tokens(&self) -> usize { self.kv_pool.free_tokens() }
    pub fn prefix_cache_len(&self) -> usize { self.prefix_cache.len() }
    pub fn prefix_cache_tokens(&self) -> usize { self.prefix_cache.total_tokens() }
    pub fn free_kv_tokens_with_eviction(&self) -> usize {
        self.kv_pool.free_tokens() + self.prefix_cache.evictable_tokens(&self.kv_pool)
    }
    pub fn session_pos(&self, slot: usize) -> usize { self.sessions[slot].pos }

    fn ensure_session_pages(&mut self, slot: usize, needed_tokens: usize) -> Result<()> {
        let needed_pages = needed_tokens.div_ceil(KV_PAGE_SIZE);
        while needed_pages > self.sessions[slot].page_table.len() {
            let extra = needed_pages - self.sessions[slot].page_table.len();
            if self.kv_pool.free_pages.len() >= extra {
                break;
            }
            if !self.prefix_cache.evict_lru(&mut self.kv_pool) {
                break;
            }
        }
        self.sessions[slot].ensure_pages(&mut self.kv_pool, needed_tokens, &self.stream)
    }

    /// Try to restore the longest cached prefix matching `prompt[0..L]` (with `L < prompt.len()`)
    /// into empty session `slot`, reusing cached KV only where the image spans agree with
    /// `image_spans`. Returns `L` (0 on cache miss).
    pub fn try_restore_prefix(&mut self, slot: usize, prompt: &[u32], image_spans: &[ImageSpanSig]) -> Result<usize> {
        if self.sessions[slot].pos != 0 {
            return Ok(0);
        }
        let Some(idx) = self.prefix_cache.find_longest_match(prompt, image_spans) else {
            return Ok(0);
        };
        let entry_pos = self.prefix_cache.entries[idx].pos;
        if (entry_pos % KV_PAGE_SIZE) != 0 && self.kv_pool.free_pages.is_empty() {
            // Need 1 free page to COW-clone the partial tail page; if eviction removes idx, abort restore cleanly
            let saved_tokens = self.prefix_cache.entries[idx].tokens.clone();
            if !self.prefix_cache.evict_lru(&mut self.kv_pool) {
                return Ok(0);
            }
            let Some(new_idx) = self
                .prefix_cache
                .find_longest_match(&saved_tokens, image_spans)
                .or_else(|| self.prefix_cache.find_longest_match(prompt, image_spans))
            else {
                return Ok(0);
            };
            return self.prefix_cache.restore_into_session(
                new_idx,
                &mut self.sessions[slot],
                &self.session_h_last[slot],
                &mut self.kv_pool,
                &self.stream,
            );
        }
        self.prefix_cache.restore_into_session(
            idx,
            &mut self.sessions[slot],
            &self.session_h_last[slot],
            &mut self.kv_pool,
            &self.stream,
        )
    }

    /// Record the image span signatures of the prompt being prefilled in `slot`, so prefix
    /// snapshots of the session carry the image inputs their cached KV rows depend on.
    pub fn set_session_image_spans(&mut self, slot: usize, image_spans: &[ImageSpanSig]) {
        self.sessions[slot].image_spans.clear();
        self.sessions[slot].image_spans.extend_from_slice(image_spans);
    }

    /// Save an immutable snapshot of session `slot` into the LRU prefix cache.
    pub fn save_prefix_snapshot(&mut self, slot: usize, copy_partial_tail: bool) -> Result<bool> {
        self.prefix_cache.save_session(
            &self.sessions[slot],
            &self.session_h_last[slot],
            &mut self.kv_pool,
            &self.stream,
            copy_partial_tail,
        )
    }
    pub fn session_mtp_ready(&self, slot: usize) -> bool {
        self.weights.mtp.is_some() && self.sessions[slot].pos > 0 && self.sessions[slot].mtp_pos == self.sessions[slot].pos
    }

    pub fn alloc_session(&mut self) -> Option<usize> {
        for (i, s) in self.sessions.iter_mut().enumerate() {
            if !s.active {
                s.active = true;
                return Some(i);
            }
        }
        None
    }

    pub fn free_session(&mut self, slot: usize) -> Result<()> {
        self.sessions[slot].reset(&mut self.kv_pool, &self.stream)?;
        self.sessions[slot].active = false;
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn encode_image(&self, vit_h: usize, vit_w: usize, patches_bf16: &[u16]) -> Result<DeviceBuffer<u16>> {
        let Some(ref v) = self.vision else {
            return Err("vision encoder is not loaded".into());
        };
        v.encode(&self.stream, vit_h, vit_w, patches_bf16)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.sessions[0].reset(&mut self.kv_pool, &self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Decode (m <= 16) of up to four EXL3 matrices that read scratch.x (K = hidden): one
    /// exl3m_multi_dense call (3 launches instead of 2-3 a matrix), bit-identical to the exl3_dense
    /// calls it replaces: each matrix keeps exl3_decode_tiling's split-K (the per-column accumulation
    /// order), only the CTA mapping and launch count change. Ok(false): not taken, run exl3_dense.
    fn exl3_multi_decode(&self, mats: &[(&Exl3Linear, *mut c_void, usize)], m: usize) -> Result<bool> {
        let h = self.cfg.hidden_size;
        if m == 0 || m > EXL3_DECODE_MAX_M || mats.is_empty() || mats.len() > 4 {
            return Ok(false);
        }
        if !mats.iter().all(|(w, _, _)| w.k == h && w.cb == mats[0].0.cb) {
            return Ok(false);
        }
        let mut suh = [std::ptr::null::<c_void>(); 4];
        let mut xh = [std::ptr::null_mut::<c_void>(); 4];
        let mut tr = [std::ptr::null::<c_void>(); 4];
        let mut svh = [std::ptr::null::<c_void>(); 4];
        let mut out = [std::ptr::null_mut::<c_void>(); 4];
        let (mut n, mut sk, mut k2, mut ldy) = ([0i32; 4], [0i32; 4], [0i32; 4], [0i32; 4]);
        for (i, (w, o, l)) in mats.iter().enumerate() {
            suh[i] = w.suh.raw();
            xh[i] = self.scratch.gdp_xh4.ptr_at(i * EXL3_DECODE_MAX_M * h);
            tr[i] = w.trellis.raw();
            svh[i] = w.svh.raw();
            out[i] = *o;
            n[i] = w.n as i32;
            sk[i] = exl3_decode_tiling(w).0;
            k2[i] = w.k2;
            ldy[i] = *l as i32;
        }
        let rc = unsafe {
            exl3m_multi_dense(
                self.scratch.x.raw(), h as i32, 1, m as i32, h as i32, mats.len() as i32,
                suh.as_ptr(), xh.as_ptr(), tr.as_ptr(), svh.as_ptr(), out.as_ptr(),
                n.as_ptr(), sk.as_ptr(), k2.as_ptr(), ldy.as_ptr(),
                self.scratch.gdp_z.raw() as *mut f32, mats[0].0.cb, 1, self.stream.raw(),
            )
        };
        if rc != 0 {
            return Ok(false);
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_multi_decode")?;
        Ok(true)
    }

    /// GDP in-projections x -> [q | k | v] (gdp_qkv, row stride c) and the output gate (gdp_gate):
    /// decode fuses the four (TIDELM_GDP_FUSE=0: per-matrix launches; bit-identical either way).
    fn gdp_in_proj(&self, gdp: &GdpWeights, m: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.gdp_q_dim();
        let k_dim = self.cfg.gdp_k_dim();
        let c = self.cfg.gdp_conv_channels();
        let out_dim = self.cfg.gdp_out_dim();
        // heaviest CTAs (SK 1) first: wk, wv, then wq, wo_gate
        if self.scratch.gdp_fuse && self.exl3_multi_decode(&[
            (&gdp.wk, self.scratch.gdp_qkv.ptr_at(q_dim), c),
            (&gdp.wv, self.scratch.gdp_qkv.ptr_at(q_dim + k_dim), c),
            (&gdp.wq, self.scratch.gdp_qkv.ptr_at(0), c),
            (&gdp.wo_gate, self.scratch.gdp_gate.raw(), out_dim),
        ], m)? {
            return Ok(());
        }
        self.exl3_dense(&gdp.wq, self.scratch.x.raw(), h, self.scratch.gdp_qkv.ptr_at(0), c, m, true)?;
        self.exl3_dense(&gdp.wk, self.scratch.x.raw(), h, self.scratch.gdp_qkv.ptr_at(q_dim), c, m, true)?;
        self.exl3_dense(&gdp.wv, self.scratch.x.raw(), h, self.scratch.gdp_qkv.ptr_at(q_dim + k_dim), c, m, true)?;
        self.exl3_dense(&gdp.wo_gate, self.scratch.x.raw(), h, self.scratch.gdp_gate.raw(), out_dim, m, true)
    }

    /// Sparse-MQA in-projections x -> q, k, v: decode fuses the three (TIDELM_SMQA_FUSE=0: per-matrix
    /// launches; bit-identical either way).
    fn smqa_in_proj(&self, smqa: &SparseMqaWeights, m: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.head_dim;
        if self.scratch.smqa_fuse && self.exl3_multi_decode(&[
            (&smqa.wq, self.scratch.smqa_q.raw(), q_dim),
            (&smqa.wk, self.scratch.smqa_k.raw(), kv_dim),
            (&smqa.wv, self.scratch.smqa_v.raw(), kv_dim),
        ], m)? {
            return Ok(());
        }
        self.exl3_dense(&smqa.wq, self.scratch.x.raw(), h, self.scratch.smqa_q.raw(), q_dim, m, true)?;
        self.exl3_dense(&smqa.wk, self.scratch.x.raw(), h, self.scratch.smqa_k.raw(), kv_dim, m, true)?;
        self.exl3_dense(&smqa.wv, self.scratch.x.raw(), h, self.scratch.smqa_v.raw(), kv_dim, m, true)
    }

    fn exl3_dense(&self, w: &Exl3Linear, x: *const c_void, ldx: usize, out: *mut c_void, ldy: usize, rows: usize, out_bf16: bool) -> Result<()> {
        self.exl3_dense_on(self.stream.raw(), self.scratch.exl3_xh.raw() as *mut c_void, self.scratch.exl3_z.raw() as *mut c_void, w, x, ldx, out, ldy, rows, out_bf16)
    }

    /// 'exl3_dense' on stream 'st' with EXL3 scratch 'xh' (bf16) / 'z' (f32) - same kernels, same math.
    #[allow(clippy::too_many_arguments)]
    fn exl3_dense_on(&self, st: *mut c_void, xh: *mut c_void, z: *mut c_void, w: &Exl3Linear, x: *const c_void, ldx: usize, out: *mut c_void, ldy: usize, rows: usize, out_bf16: bool) -> Result<()> {
        unsafe {
            exl3m_dense_rot(x, ldx as i32, w.suh.raw(), xh, rows as i32, w.k as i32, 1, 1, st);
            if rows <= EXL3_DECODE_MAX_M {
                // Saturate all 48 GB10 SMs on small/medium-N dense projections:
                // - N<=256 (wk/wv/idx_wk): nt=4, SK=8 -> 16-32 CTAs
                // - N<=768 (moe.down_proj): nt=4, SK=4 -> 48 CTAs (1 full wave)
                // - N==3072 (gdp.out, moe.up/shared_w2, dense.w2): nt=8, SK=4 -> 96 CTAs (2 full waves)
                // - N==4096 (smqa.wq, moe.shared_w1): nt=8, SK=3 -> 96 CTAs (2 full waves)
                let (sk, nt) = exl3_decode_tiling(w);
                if sk == 1 && nt == 8 {
                    exl3m_grouped_out_strided(
                        xh, xh,
                        w.ptr_table.raw(), w.ptr_table.raw(),
                        w.k2_table.raw(), w.k2_table.raw(),
                        self.scratch.exl3_single_uid.raw(),
                        self.scratch.exl3_single_cnts.ptr_at(rows),
                        self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                        z,
                        w.k as i32, w.n as i32, rows as i32, 1, MAX_MEMBERS,
                        1, 1, 1, 8, 4, -2, 2, w.k2, w.cb, rows as i32,
                        w.svh.raw(), out, out_bf16 as i32, ldy as i32, st,
                    );
                } else {
                    exl3m_grouped_cap(
                        xh, xh,
                        w.ptr_table.raw(), w.ptr_table.raw(),
                        w.k2_table.raw(), w.k2_table.raw(),
                        self.scratch.exl3_single_uid.raw(),
                        self.scratch.exl3_single_cnts.ptr_at(rows),
                        self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                        z,
                        w.k as i32, w.n as i32, rows as i32, sk, MAX_MEMBERS,
                        1, 1, 1, nt, 4, -2, 2, w.k2, w.cb, rows as i32, st,
                    );
                    exl3m_dense_out(
                        z, w.svh.raw(), out,
                        rows as i32, w.n as i32, sk, 1, out_bf16 as i32, ldy as i32, st,
                    );
                }
            } else {
                exl3m_dense_prefill_fat(
                    xh, w.trellis.raw(), w.svh.raw(), out,
                    rows as i32, w.k as i32, w.n as i32, ldy as i32, w.k2, w.cb, out_bf16 as i32, st,
                );
            }
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_dense")
    }

    /// Bit-exact fused w1 -> clamped_relu2 -> w2 for decode (rows <= EXL3_DECODE_MAX_M),
    /// eliminating exl3m_dense_out + nc_clamped_relu2_bf16 + w2 exl3m_dense_rot.
    fn exl3_dense_relu2_dense(&self, w1: &Exl3Linear, w2: &Exl3Linear, x: *const c_void, ldx: usize, out: *mut c_void, ldy: usize, rows: usize) -> Result<()> {
        let st = self.stream.raw();
        if rows <= EXL3_DECODE_MAX_M && w1.n % 128 == 0 {
            let (sk1, nt1) = if w1.n <= 256 && w1.k % 512 == 0 {
                (8, 4)
            } else if w1.n <= 768 && w1.k % 256 == 0 {
                (4, 4)
            } else if w1.n <= 3072 && w1.k % 256 == 0 {
                (4, 8)
            } else if w1.n == 4096 && w1.k % 192 == 0 {
                (3, 8)
            } else {
                (1, 8)
            };
            let (sk2, nt2) = if w2.n <= 256 && w2.k % 512 == 0 {
                (8, 4)
            } else if w2.n <= 768 && w2.k % 256 == 0 {
                (4, 4)
            } else if w2.n <= 3072 && w2.k % 256 == 0 {
                (4, 8)
            } else if w2.n == 4096 && w2.k % 192 == 0 {
                (3, 8)
            } else {
                (1, 8)
            };
            unsafe {
                exl3m_dense_rot(x, ldx as i32, w1.suh.raw(), self.scratch.exl3_xh.raw(), rows as i32, w1.k as i32, 1, 1, st);
                exl3m_grouped_cap(
                    self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                    w1.ptr_table.raw(), w1.ptr_table.raw(),
                    w1.k2_table.raw(), w1.k2_table.raw(),
                    self.scratch.exl3_single_uid.raw(),
                    self.scratch.exl3_single_cnts.ptr_at(rows),
                    self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                    self.scratch.exl3_z.raw(),
                    w1.k as i32, w1.n as i32, rows as i32, sk1, MAX_MEMBERS,
                    1, 1, 1, nt1, 4, -2, 2, w1.k2, w1.cb, rows as i32, st,
                );
                ck(nc_exl3_dense_out_relu2_rot(
                    st, self.scratch.exl3_z.raw(), w1.svh.raw(), w2.suh.raw(),
                    self.scratch.exl3_xh.raw(), rows as i32, w1.n as i32, sk1,
                    self.cfg.activation_clamp_scale,
                ), "nc_exl3_dense_out_relu2_rot")?;
                if sk2 == 1 && nt2 == 8 {
                    exl3m_grouped_out_strided(
                        self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                        w2.ptr_table.raw(), w2.ptr_table.raw(),
                        w2.k2_table.raw(), w2.k2_table.raw(),
                        self.scratch.exl3_single_uid.raw(),
                        self.scratch.exl3_single_cnts.ptr_at(rows),
                        self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                        self.scratch.exl3_z.raw(),
                        w2.k as i32, w2.n as i32, rows as i32, 1, MAX_MEMBERS,
                        1, 1, 1, 8, 4, -2, 2, w2.k2, w2.cb, rows as i32,
                        w2.svh.raw(), out, 1, ldy as i32, st,
                    );
                } else {
                    exl3m_grouped_cap(
                        self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                        w2.ptr_table.raw(), w2.ptr_table.raw(),
                        w2.k2_table.raw(), w2.k2_table.raw(),
                        self.scratch.exl3_single_uid.raw(),
                        self.scratch.exl3_single_cnts.ptr_at(rows),
                        self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                        self.scratch.exl3_z.raw(),
                        w2.k as i32, w2.n as i32, rows as i32, sk2, MAX_MEMBERS,
                        1, 1, 1, nt2, 4, -2, 2, w2.k2, w2.cb, rows as i32, st,
                    );
                    exl3m_dense_out(
                        self.scratch.exl3_z.raw(), w2.svh.raw(), out,
                        rows as i32, w2.n as i32, sk2, 1, 1, ldy as i32, st,
                    );
                }
            }
            return ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_dense_relu2_dense");
        }
        self.exl3_dense(w1, x, ldx, self.scratch.mlp_h.raw(), w1.n, rows, true)?;
        ck(unsafe { nc_clamped_relu2_bf16(st, self.scratch.mlp_h.raw(), self.scratch.mlp_h.raw(), (rows * w1.n) as i64, self.cfg.activation_clamp_scale) }, "relu2")?;
        self.exl3_dense(w2, self.scratch.mlp_h.raw(), w1.n, out, ldy, rows, true)
    }

    /// Device 2D copy of `rows` rows of `width` BF16 columns (pitches in elements).
    fn copy2d(&self, dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize, rows: usize) -> Result<()> {
        ck(unsafe {
            tidelm_cuda::ffi::cudaMemcpy2DAsync(
                dst, dpitch * 2, src, spitch * 2, width * 2, rows,
                tidelm_cuda::ffi::MEMCPY_DEVICE_TO_DEVICE, self.stream.raw(),
            )
        }, "overlay split copy2d")
    }

    fn bf16_linear(&self, w: &Bf16Linear, x: *const c_void, rows: usize, y_bf16: *mut c_void, y_f32: *mut c_void) -> Result<()> {
        self.bf16_linear_on(self.stream.raw(), w, x, rows, y_bf16, y_f32)
    }

    fn bf16_linear_on(&self, st: *mut c_void, w: &Bf16Linear, x: *const c_void, rows: usize, y_bf16: *mut c_void, y_f32: *mut c_void) -> Result<()> {
        let rc = unsafe {
            if rows <= 16 {
                ds_linear_bf16(st, x, w.k as i64, w.w.raw(), rows as i32, w.n as i32, w.k as i32, 1, y_bf16, y_f32, w.n as i64, std::ptr::null_mut())
            } else {
                ds_mma_bf16(st, x, w.k as i64, w.w.raw(), rows as i32, w.n as i32, w.k as i32, 1, y_bf16, y_f32, w.n as i64, std::ptr::null_mut())
            }
        };
        ck(rc, "bf16_linear")
    }

    fn exl3_moe_experts(&self, bank: &Exl3Relu2Bank, rows: usize) -> Result<()> {
        self.exl3_moe_experts_on(self.stream.raw(), self.scratch.exl3_xh.raw() as *mut c_void, self.scratch.exl3_z.raw() as *mut c_void, bank, rows)
    }

    fn exl3_moe_experts_on(&self, st: *mut c_void, xh: *mut c_void, z: *mut c_void, bank: &Exl3Relu2Bank, rows: usize) -> Result<()> {
        let slots = self.cfg.moe_num_experts_per_tok as i32;
        let e = bank.num_experts as i32;
        let p = (rows as i32) * slots;
        unsafe {
            exl3m_rot_in(
                self.scratch.moe_z.raw(), bank.latent_dim as i32, self.scratch.moe_ids.raw(),
                bank.up_suh.raw(), bank.up_suh.raw(),
                xh, xh,
                rows as i32, bank.latent_dim as i32, slots, e, 1, st,
            );
            if p <= 64 {
                exl3m_group(
                    self.scratch.moe_ids.raw(), self.scratch.exl3_uids.raw(),
                    self.scratch.exl3_ucount.raw(), self.scratch.exl3_members.raw(),
                    rows as i32, slots, e, MAX_MEMBERS, st,
                );
                let nexp_cap = p.min(e);
                exl3m_grouped_cap(
                    xh, xh,
                    bank.up_ptrs.raw(), bank.up_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_uids.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), z,
                    bank.latent_dim as i32, bank.hidden_dim as i32, p, 1, MAX_MEMBERS,
                    slots, nexp_cap, 1, 8, 4, -2, 2, bank.k2, bank.cb, rows as i32, st,
                );
                ck(nc_moe_up_clamped_relu2_rot_in(
                    st, z, self.scratch.moe_ids.raw(),
                    bank.up_svh.raw(), bank.dn_suh.raw(), self.scratch.exl3_xd.raw(),
                    p, bank.hidden_dim as i32, 1, self.cfg.activation_clamp_scale,
                ), "nc_moe_up_clamped_relu2_rot_in")?;
                exl3m_grouped_cap(
                    self.scratch.exl3_xd.raw(), self.scratch.exl3_xd.raw(),
                    bank.dn_ptrs.raw(), bank.dn_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_uids.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), z,
                    bank.hidden_dim as i32, bank.latent_dim as i32, p, 1, MAX_MEMBERS,
                    slots, nexp_cap, 1, 8, 4, -2, 2, bank.k2, bank.cb, rows as i32, st,
                );
            } else {
                let nb = ds_route_blocks(p, e, 64);
                ck(ds_route_large(
                    st, self.scratch.moe_ids.raw(), p, slots, e,
                    self.scratch.exl3_route_work.raw(),
                    self.scratch.exl3_block_slot.raw(),
                    self.scratch.exl3_block_pair.raw(),
                    self.scratch.exl3_block_route.raw(),
                    64,
                ), "nc_moe_route_large")?;
                ck(glm_member_codes(
                    st, self.scratch.exl3_block_pair.raw(), nb * 64, slots,
                    self.scratch.exl3_members.raw(),
                ), "nc_moe_member_codes")?;
                ck(glm_count_live(
                    st, self.scratch.exl3_block_slot.raw(), nb,
                    self.scratch.exl3_ucount.raw(),
                ), "nc_moe_count_live")?;
                exl3m_prefill_fat(
                    xh, xh,
                    bank.up_ptrs.raw(), bank.up_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_block_slot.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), z,
                    bank.latent_dim as i32, bank.hidden_dim as i32, p, slots, nb, 1,
                    bank.cb, bank.k2, st,
                );
                ck(nc_moe_up_clamped_relu2_rot_in(
                    st, z, self.scratch.moe_ids.raw(),
                    bank.up_svh.raw(), bank.dn_suh.raw(), self.scratch.exl3_xd.raw(),
                    p, bank.hidden_dim as i32, 1, self.cfg.activation_clamp_scale,
                ), "nc_moe_up_clamped_relu2_rot_in")?;
                exl3m_prefill_fat(
                    self.scratch.exl3_xd.raw(), self.scratch.exl3_xd.raw(),
                    bank.dn_ptrs.raw(), bank.dn_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_block_slot.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), z,
                    bank.hidden_dim as i32, bank.latent_dim as i32, p, slots, nb, 1,
                    bank.cb, bank.k2, st,
                );
            }
            exl3m_down_combine_bf(
                z, self.scratch.moe_ids.raw(), bank.dn_svh.raw(),
                self.scratch.moe_wts.raw(), std::ptr::null(), self.scratch.moe_m.raw(),
                rows as i32, p, bank.latent_dim as i32, 1, slots, e, st,
            );
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_moe_experts")
    }

    /// Routed MoE of one block (gate -> sigmoid top-k -> latent down -> experts -> latent norm -> up)
    /// enqueued on 'st' with EXL3 scratch 'xh'/'z', output into 'y_out'. Reads only 'x_sc', which the
    /// block computes BEFORE its mixer (shortcut MoE), so it can run concurrently with the mixer and
    /// the shared expert. Same kernels and inputs as the serial path -> bit-exact.
    fn enqueue_moe_routed_on(&self, moe: &crate::weights::LatentMoeWeights, st: *mut c_void, xh: *mut c_void, z: *mut c_void, m: usize, y_out: *mut c_void) -> Result<()> {
        let h = self.cfg.hidden_size;
        let lat = self.cfg.moe_expert_latent_dim;
        let eps = self.cfg.rms_norm_eps;
        self.bf16_linear_on(st, &moe.gate, self.scratch.x_sc.raw(), m, std::ptr::null_mut(), self.scratch.moe_logits.raw())?;
        ck(unsafe { nc_route_sigmoid_bias_topk(st, self.scratch.moe_logits.raw(), 1, moe.router_bias.raw(), self.scratch.moe_ids.raw(), self.scratch.moe_wts.raw(), m as i32, self.cfg.moe_num_experts as i32, self.cfg.moe_num_experts_per_tok as i32, self.cfg.moe_routed_scale) }, "moe_route_fork")?;
        self.exl3_dense_on(st, xh, z, &moe.down_proj, self.scratch.x_sc.raw(), h, self.scratch.moe_z.raw(), lat, m, true)?;
        self.exl3_moe_experts_on(st, xh, z, &moe.bank, m)?;
        if self.cfg.moe_expert_latent_rms_norm {
            ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.moe_m.raw(), moe.latent_norm.raw(), self.scratch.moe_m_norm.raw(), m as i32, lat as i32, eps) }, "moe_latent_norm_fork")?;
            self.exl3_dense_on(st, xh, z, &moe.up_proj, self.scratch.moe_m_norm.raw(), lat, y_out, h, m, true)?;
        } else {
            self.exl3_dense_on(st, xh, z, &moe.up_proj, self.scratch.moe_m.raw(), lat, y_out, h, m, true)?;
        }
        Ok(())
    }

    /// Enqueue the 40-block target trunk + readout + lm_head + argmax.
    /// - `save_gdp_snaps`: save GDP-3 state after each token 0..m-2 for exact MTP rollback.
    /// - `all_rows_readout`: compute wide_readout + final_norm for ALL m rows into `h_tgt`.
    /// - `all_rows_lm_head`: run lm_head + argmax on ALL m rows into `verify_logits/ids/vals`.
    fn enqueue_forward_body(
        &self,
        slot: usize,
        m: usize,
        start_pos: usize,
        pos_dev: *const c_void,
        dsa_kv_cap: usize,
        save_gdp_snaps: bool,
        all_rows_readout: bool,
        all_rows_lm_head: bool,
        vision_overlays: &[(usize, *const c_void, usize)],
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<()> {
        let st = self.stream.raw();
        let h = self.cfg.hidden_size;
        let s = self.cfg.wide_residual_streams as i32;
        let eps = self.cfg.rms_norm_eps;
        let max_forget = self.cfg.wide_residual_max_forget;

        let timing = prof.is_some();
        let ev_a = if timing { Some(Event::timing()?) } else { None };
        let ev_b = if timing { Some(Event::timing()?) } else { None };
        let mark_start = |ev: &Option<Event>| -> Result<()> {
            if let Some(e) = ev { e.record(&self.stream)?; }
            Ok(())
        };
        let mark_end = |ev0: &Option<Event>, ev1: &Option<Event>| -> Result<f64> {
            if let (Some(e0), Some(e1)) = (ev0, ev1) {
                e1.record(&self.stream)?;
                e1.synchronize()?;
                return Ok(e1.elapsed_ms(e0)? as f64);
            }
            Ok(0.0)
        };

        mark_start(&ev_a)?;
        ck(unsafe { nc_embed_gather_bf16(st, self.weights.embed.raw(), self.scratch.tokens.raw(), self.scratch.embed.raw(), m as i32, h as i32) }, "embed")?;
        for &(row_off, src_ptr, count) in vision_overlays {
            unsafe {
                memcpy_async(
                    self.scratch.embed.ptr_at(row_off * h),
                    src_ptr,
                    count * h * std::mem::size_of::<u16>(),
                    MEMCPY_DEVICE_TO_DEVICE,
                    &self.stream,
                )?;
            }
        }
        ck(unsafe { nc_wide_begin_bf16(st, self.scratch.embed.raw(), self.scratch.r.raw(), m as i32, s, h as i32) }, "wide_begin")?;
        if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }

        for (bi, spec) in self.cfg.blocks.iter().enumerate() {
            let blk = &self.weights.blocks[bi];
            // Lossless MoE fork only for decode / verify shapes and never while profiling
            // (per-section timings need the serial order).
            let fork_moe = self.moe_fork && !timing && m <= EXL3_DECODE_MAX_M
                && blk.ffn_conn.is_some() && matches!(blk.ffn, FfnWeights::MoE(_));

            mark_start(&ev_a)?;
            if let FfnWeights::MoE(ref moe) = blk.ffn {
                ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), moe.sc_read_logit.raw(), moe.sc_norm.raw(), self.scratch.x_sc.raw(), m as i32, s, h as i32, eps) }, "wide_read_sc")?;
                if fork_moe {
                    // Fork: routed MoE on the side stream, overlapping mixer + shared expert.
                    self.moe_ev_fork.record(&self.stream)?;
                    self.moe_stream.wait_event(&self.moe_ev_fork)?;
                    self.enqueue_moe_routed_on(moe, self.moe_stream.raw(), self.scratch.exl3_xh_b.raw() as *mut c_void, self.scratch.exl3_z_b.raw() as *mut c_void, m, self.scratch.y_moe.raw() as *mut c_void)?;
                    self.moe_ev_join.record(&self.moe_stream)?;
                }
            }
            ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), blk.mixer_conn.read_logit.raw(), blk.mixer_conn.norm.raw(), self.scratch.x.raw(), m as i32, s, h as i32, eps) }, "wide_read_mixer")?;
            if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }

            match (&blk.mixer, spec.mixer) {
                (MixerWeights::Gdp(gdp), MixerKind::Gdp) => {
                    let q_dim = self.cfg.gdp_q_dim();
                    let k_dim = self.cfg.gdp_k_dim();
                    let c = self.cfg.gdp_conv_channels();
                    let out_dim = self.cfg.gdp_out_dim();

                    mark_start(&ev_a)?;
                    if let Some(fused) = gdp.qkvz_fused.as_ref() {
                        // Opt-in trunk overlay: one fused [wq|wk|wv|wo_gate] GEMM, then split rows.
                        let fn_ = fused.n;
                        self.exl3_dense(fused, self.scratch.x.raw(), h, self.scratch.ov_fused.raw(), fn_, m, true)?;
                        self.copy2d(self.scratch.gdp_qkv.raw(), c, self.scratch.ov_fused.raw(), fn_, c, m)?;
                        self.copy2d(self.scratch.gdp_gate.raw(), out_dim, self.scratch.ov_fused.ptr_at(c), fn_, out_dim, m)?;
                    } else {
                    self.gdp_in_proj(gdp, m)?;
                    }
                    self.bf16_linear(&gdp.decay_beta, self.scratch.x.raw(), m, self.scratch.gdp_db.raw(), std::ptr::null_mut())?;
                    if let Some(p) = prof.as_deref_mut() { p.gdp_proj_ms += mark_end(&ev_a, &ev_b)?; }

                    let gslot = spec.mixer_slot;
                    let sess = &self.sessions[slot];
                    let g_conv = sess.gdp_conv_ptr(gslot);
                    let g_s = sess.gdp_s_ptr(gslot);
                    mark_start(&ev_a)?;
                    if save_gdp_snaps && m > 1 {
                        ck(unsafe { nc_gdp_conv1d_silu_snap_bf16(st, self.scratch.gdp_qkv.raw(), c as i64, gdp.conv_weight.raw(), g_conv, self.scratch.gdp_y.raw(), self.mtp_snaps.gdp_conv_snap_base(gslot), self.mtp_snaps.gdp_conv_snap_stride(), m as i32, c as i32) }, "gdp_conv1d_snap")?;
                    } else {
                        ck(unsafe { nc_gdp_conv1d_silu_bf16(st, self.scratch.gdp_qkv.raw(), c as i64, gdp.conv_weight.raw(), g_conv, self.scratch.gdp_y.raw(), m as i32, c as i32) }, "gdp_conv1d")?;
                    }
                    let (has_lb, lb) = match self.cfg.gdp_decay_lower_bound { Some(v) => (1, v), None => (0, 0.0) };
                    ck(unsafe { nc_gdp_decay_beta_f32(st, self.scratch.gdp_db.raw(), 0, gdp.a_log.raw(), gdp.dt_bias.raw(), self.scratch.gdp_g.raw(), self.scratch.gdp_beta.raw(), m as i32, self.cfg.gdp_n_v_heads as i32, self.cfg.gdp_num_householder as i32, has_lb, lb) }, "gdp_decay_beta")?;
                    if let Some(p) = prof.as_deref_mut() { p.gdp_conv_db_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    if save_gdp_snaps && m > 1 {
                        ck(unsafe { nc_gdp_recurrence_snap_bf16(st, self.scratch.gdp_y.raw(), c as i64, self.scratch.gdp_g.raw(), self.scratch.gdp_beta.raw(), g_s, self.scratch.gdp_o.raw(), self.mtp_snaps.gdp_s_snap_base(gslot), self.mtp_snaps.gdp_s_snap_stride(), m as i32, self.cfg.gdp_n_v_heads as i32, self.cfg.gdp_v_head_dim as i32, self.cfg.gdp_num_householder as i32, q_dim as i32, k_dim as i32) }, "gdp_recurrence_snap")?;
                    } else {
                        ck(unsafe { nc_gdp_recurrence_bf16(st, self.scratch.gdp_y.raw(), c as i64, self.scratch.gdp_g.raw(), self.scratch.gdp_beta.raw(), g_s, self.scratch.gdp_o.raw(), m as i32, self.cfg.gdp_n_v_heads as i32, self.cfg.gdp_v_head_dim as i32, self.cfg.gdp_num_householder as i32, q_dim as i32, k_dim as i32) }, "gdp_recurrence")?;
                    }
                    if let Some(p) = prof.as_deref_mut() { p.gdp_rec_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    ck(unsafe { nc_gdp_gate_rmsnorm_bf16(st, self.scratch.gdp_o.raw(), self.scratch.gdp_gate.raw(), out_dim as i64, gdp.o_norm.raw(), self.scratch.gdp_o.raw(), m as i32, out_dim as i32, self.cfg.gdp_v_head_dim as i32, eps) }, "gdp_gate_rmsnorm")?;
                    if let Some(p) = prof.as_deref_mut() { p.gdp_gate_norm_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    self.exl3_dense(&gdp.wo, self.scratch.gdp_o.raw(), out_dim, self.scratch.y.raw(), h, m, true)?;
                    if let Some(p) = prof.as_deref_mut() { p.gdp_proj_ms += mark_end(&ev_a, &ev_b)?; }
                }
                (MixerWeights::SparseMqa(smqa), MixerKind::SparseMqa) => {
                    let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
                    let kv_dim = self.cfg.head_dim;

                    mark_start(&ev_a)?;
                    if let Some(fused) = smqa.qkv_fused.as_ref() {
                        // Opt-in trunk overlay: one fused [wq|wk|wv] GEMM, then split rows.
                        let fn_ = fused.n;
                        self.exl3_dense(fused, self.scratch.x.raw(), h, self.scratch.ov_fused.raw(), fn_, m, true)?;
                        self.copy2d(self.scratch.smqa_q.raw(), q_dim, self.scratch.ov_fused.raw(), fn_, q_dim, m)?;
                        self.copy2d(self.scratch.smqa_k.raw(), kv_dim, self.scratch.ov_fused.ptr_at(q_dim), fn_, kv_dim, m)?;
                        self.copy2d(self.scratch.smqa_v.raw(), kv_dim, self.scratch.ov_fused.ptr_at(q_dim + kv_dim), fn_, kv_dim, m)?;
                    } else {
                    self.smqa_in_proj(smqa, m)?;
                    }
                    if let Some(p) = prof.as_deref_mut() { p.smqa_proj_ms += mark_end(&ev_a, &ev_b)?; }

                    let sstate = &self.kv_pool.smqa[spec.mixer_slot];
                    let pt = self.sessions[slot].page_table_ptr();
                    mark_start(&ev_a)?;
                    self.bf16_linear(&smqa.idx_wk, self.scratch.x.raw(), m, self.scratch.dsa_k_raw.raw(), std::ptr::null_mut())?;
                    ck(unsafe { nc_layernorm_bf16(st, self.scratch.dsa_k_raw.raw(), smqa.idx_k_norm_w.raw(), smqa.idx_k_norm_b.raw(), self.scratch.dsa_k_norm.raw(), m as i32, self.cfg.dsa_head_dim as i32, self.cfg.dsa_norm_eps) }, "dsa_k_norm")?;
                    ck(unsafe { nc_dsa_write_k_fp8(st, self.scratch.dsa_k_norm.raw(), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, start_pos as i32, pos_dev, m as i32) }, "dsa_write_k")?;
                    ck(unsafe { nc_smqa_write_kv_fp8(st, self.scratch.smqa_k.raw(), self.scratch.smqa_v.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), pt, start_pos as i32, pos_dev, m as i32) }, "smqa_write_kv")?;

                    let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                    let topk_ptr = if dsa_kv_cap == 0 {
                        std::ptr::null()
                    } else {
                        ck(unsafe { nc_layernorm_bf16(st, self.scratch.x.raw(), smqa.idx_q_in_w.raw(), smqa.idx_q_in_b.raw(), self.scratch.dsa_q_in.raw(), m as i32, h as i32, self.cfg.dsa_norm_eps) }, "dsa_q_in_norm")?;
                        self.bf16_linear(&smqa.idx_wq_b, self.scratch.dsa_q_in.raw(), m, self.scratch.dsa_q.raw(), std::ptr::null_mut())?;
                        self.bf16_linear(&smqa.idx_weights_proj, self.scratch.x.raw(), m, self.scratch.dsa_w.raw(), std::ptr::null_mut())?;
                        let dsa_q_dim = self.cfg.dsa_n_heads * self.cfg.dsa_head_dim;
                        let dsa_w_dim = self.cfg.dsa_n_heads;
                        let mut off = 0usize;
                        while off < m {
                            let step = (m - off).min(DSA_SCORE_ROWS);
                            let sub_sp = if pos_dev.is_null() { (start_pos + off) as i32 } else { 0 };
                            ck(unsafe { nc_dsa_scores_f32(st, self.scratch.dsa_q.ptr_at(off * dsa_q_dim), self.scratch.dsa_w.ptr_at(off * dsa_w_dim), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, self.scratch.dsa_scores.raw(), step as i32, sub_sp, pos_dev, dsa_kv_cap as i32) }, "dsa_scores")?;
                            ck(unsafe { nc_dsa_topk_select_f32_ws(st, self.scratch.dsa_scores.raw(), dsa_kv_cap as i64, step as i32, sub_sp, pos_dev, self.cfg.dsa_topk as i32, self.scratch.dsa_topk_idx.ptr_at(off * self.cfg.dsa_topk), self.scratch.dsa_topk_ws.raw()) }, "dsa_topk_select")?;
                            off += step;
                        }
                        self.scratch.dsa_topk_idx.raw() as *const c_void
                    };
                    if let Some(p) = prof.as_deref_mut() { p.smqa_dsa_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    if m <= EXL3_DECODE_MAX_M && self.cfg.num_attention_heads == 16 {
                        ck(unsafe { nc_smqa_attn_splitkv_bf16(st, self.scratch.smqa_q.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), topk_ptr, pt, self.scratch.smqa_o.raw(), self.scratch.smqa_split_o.raw(), self.scratch.smqa_split_m.raw(), self.scratch.smqa_split_l.raw(), m as i32, start_pos as i32, pos_dev, self.cfg.dsa_topk as i32, SMQA_DECODE_SPLITS as i32, scale) }, "smqa_attn_splitkv")?;
                    } else {
                        ck(unsafe { nc_smqa_attn_bf16(st, self.scratch.smqa_q.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), topk_ptr, pt, self.scratch.smqa_o.raw(), m as i32, start_pos as i32, pos_dev, self.cfg.num_attention_heads as i32, self.cfg.dsa_topk as i32, 1, scale) }, "smqa_attn")?;
                    }
                    if let Some(p) = prof.as_deref_mut() { p.smqa_attn_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    self.exl3_dense(&smqa.wo, self.scratch.smqa_o.raw(), q_dim, self.scratch.y.raw(), h, m, true)?;
                    if let Some(p) = prof.as_deref_mut() { p.smqa_proj_ms += mark_end(&ev_a, &ev_b)?; }
                }
                _ => return Err("mixer weight/spec mismatch".into()),
            }

            mark_start(&ev_a)?;
            ck(unsafe { nc_wide_write_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), blk.mixer_conn.write_logit.raw(), blk.mixer_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "wide_write_mixer")?;
            if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }

            if let Some(ref ffn_conn) = blk.ffn_conn {
                mark_start(&ev_a)?;
                ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), ffn_conn.read_logit.raw(), ffn_conn.norm.raw(), self.scratch.x.raw(), m as i32, s, h as i32, eps) }, "wide_read_ffn")?;
                if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }

                match &blk.ffn {
                    FfnWeights::Dense(d) => {
                        mark_start(&ev_a)?;
                        self.exl3_dense_relu2_dense(&d.w1, &d.w2, self.scratch.x.raw(), h, self.scratch.y.raw(), h, m)?;
                        if let Some(p) = prof.as_deref_mut() { p.dense_mlp_ms += mark_end(&ev_a, &ev_b)?; }
                    }
                    FfnWeights::MoE(moe) => {
                        let lat = self.cfg.moe_expert_latent_dim;
                        if !fork_moe {
                        mark_start(&ev_a)?;
                        self.bf16_linear(&moe.gate, self.scratch.x_sc.raw(), m, std::ptr::null_mut(), self.scratch.moe_logits.raw())?;
                        ck(unsafe { nc_route_sigmoid_bias_topk(st, self.scratch.moe_logits.raw(), 1, moe.router_bias.raw(), self.scratch.moe_ids.raw(), self.scratch.moe_wts.raw(), m as i32, self.cfg.moe_num_experts as i32, self.cfg.moe_num_experts_per_tok as i32, self.cfg.moe_routed_scale) }, "moe_route")?;
                        self.exl3_dense(&moe.down_proj, self.scratch.x_sc.raw(), h, self.scratch.moe_z.raw(), lat, m, true)?;
                        if let Some(p) = prof.as_deref_mut() { p.moe_router_proj_ms += mark_end(&ev_a, &ev_b)?; }

                        mark_start(&ev_a)?;
                        self.exl3_moe_experts(&moe.bank, m)?;
                        if let Some(p) = prof.as_deref_mut() { p.moe_experts_ms += mark_end(&ev_a, &ev_b)?; }

                        mark_start(&ev_a)?;
                        if self.cfg.moe_expert_latent_rms_norm {
                            ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.moe_m.raw(), moe.latent_norm.raw(), self.scratch.moe_m_norm.raw(), m as i32, lat as i32, eps) }, "moe_latent_norm")?;
                            self.exl3_dense(&moe.up_proj, self.scratch.moe_m_norm.raw(), lat, self.scratch.y.raw(), h, m, true)?;
                        } else {
                            self.exl3_dense(&moe.up_proj, self.scratch.moe_m.raw(), lat, self.scratch.y.raw(), h, m, true)?;
                        }
                        if let Some(p) = prof.as_deref_mut() { p.moe_router_proj_ms += mark_end(&ev_a, &ev_b)?; }
                        }

                        mark_start(&ev_a)?;
                        self.exl3_dense_relu2_dense(&moe.shared_w1, &moe.shared_w2, self.scratch.x.raw(), h, self.scratch.y_sh.raw(), h, m)?;
                        if let Some(p) = prof.as_deref_mut() { p.moe_shared_ms += mark_end(&ev_a, &ev_b)?; }
                    }
                    FfnWeights::None => {}
                }

                mark_start(&ev_a)?;
                if fork_moe {
                    // Join the routed-MoE side stream, then the same residual write as the serial path.
                    self.stream.wait_event(&self.moe_ev_join)?;
                    ck(unsafe { nc_wide_write_add_bf16(st, self.scratch.r.raw(), self.scratch.y_moe.raw(), self.scratch.y_sh.raw(), ffn_conn.write_logit.raw(), ffn_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "wide_write_ffn_add_fork")?;
                } else if matches!(blk.ffn, FfnWeights::MoE(_)) {
                    ck(unsafe { nc_wide_write_add_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), self.scratch.y_sh.raw(), ffn_conn.write_logit.raw(), ffn_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "wide_write_ffn_add")?;
                } else {
                    ck(unsafe { nc_wide_write_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), ffn_conn.write_logit.raw(), ffn_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "wide_write_ffn")?;
                }
                if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }
            }
        }

        mark_start(&ev_a)?;
        if all_rows_readout {
            ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), self.weights.readout_logit.raw(), self.weights.final_norm.raw(), self.scratch.h_tgt.raw(), m as i32, s, h as i32, eps) }, "wide_readout_all")?;
            if all_rows_lm_head {
                self.exl3_dense(&self.weights.lm_head, self.scratch.h_tgt.raw(), h, self.scratch.verify_logits.raw(), self.cfg.vocab_size, m, false)?;
                ck(unsafe { nc_argmax_f32_batched(st, self.scratch.verify_logits.raw(), m as i32, self.cfg.vocab_size as i32, std::ptr::null(), self.scratch.verify_ids.raw(), self.scratch.verify_vals.raw()) }, "verify_argmax")?;
            } else {
                let last_h = self.scratch.h_tgt.ptr_at((m - 1) * h);
                self.exl3_dense(&self.weights.lm_head, last_h, h, self.scratch.logits_f32.raw(), self.cfg.vocab_size, 1, false)?;
                ck(unsafe { nc_argmax_f32(st, self.scratch.logits_f32.raw(), self.cfg.vocab_size as i32, self.scratch.argmax_id.raw(), self.scratch.argmax_val.raw()) }, "argmax")?;
            }
        } else {
            let last_r = self.scratch.r.ptr_at((m - 1) * (self.cfg.wide_residual_streams * h));
            ck(unsafe { nc_wide_read_rmsnorm_bf16(st, last_r, self.weights.readout_logit.raw(), self.weights.final_norm.raw(), self.scratch.x.raw(), 1, s, h as i32, eps) }, "wide_readout")?;
            self.exl3_dense(&self.weights.lm_head, self.scratch.x.raw(), h, self.scratch.logits_f32.raw(), self.cfg.vocab_size, 1, false)?;
            ck(unsafe { nc_argmax_f32(st, self.scratch.logits_f32.raw(), self.cfg.vocab_size as i32, self.scratch.argmax_id.raw(), self.scratch.argmax_val.raw()) }, "argmax")?;
        }
        if let Some(p) = prof.as_deref_mut() {
            p.lm_head_ms += mark_end(&ev_a, &ev_b)?;
            p.total_ms = p.embed_wide_ms + p.gdp_proj_ms + p.gdp_conv_db_ms + p.gdp_rec_ms
                + p.gdp_gate_norm_ms + p.smqa_proj_ms + p.smqa_dsa_ms + p.smqa_attn_ms
                + p.moe_router_proj_ms + p.moe_experts_ms + p.moe_shared_ms
                + p.dense_mlp_ms + p.lm_head_ms;
        }
        Ok(())
    }

    // ==========================================================================
    // Native MTP Speculative Decoding (prime KV, single-step draft, batched verify)
    // ==========================================================================

    /// Prime MTP KV + DSA K caches at `mtp_start_pos` for `m` pairs `(h_ptr[0..m], mtp_tok[0..m])`.
    fn enqueue_mtp_prime_inner(&self, slot: usize, mtp: &MtpWeights, tok_ptr: *const c_void, h_ptr: *const c_void, m: usize, mtp_start_pos: usize, pos_dev: *const c_void) -> Result<()> {
        let st = self.stream.raw();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        ck(unsafe { nc_mtp_concat_norm_bf16(st, self.weights.embed.raw(), tok_ptr, h_ptr, mtp.norm_e.raw(), mtp.norm_h.raw(), self.scratch.mtp_cat.raw(), m as i32, h as i32, eps) }, "mtp_concat_prime")?;
        self.bf16_linear(&mtp.linear, self.scratch.mtp_cat.raw(), m, self.scratch.mtp_h0.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.mtp_h0.raw(), mtp.attn_norm.raw(), self.scratch.x.raw(), m as i32, h as i32, eps) }, "mtp_attn_norm_prime")?;
        self.bf16_linear(&mtp.wk, self.scratch.x.raw(), m, self.scratch.smqa_k.raw(), std::ptr::null_mut())?;
        self.bf16_linear(&mtp.wv, self.scratch.x.raw(), m, self.scratch.smqa_v.raw(), std::ptr::null_mut())?;
        self.bf16_linear(&mtp.idx_wk, self.scratch.x.raw(), m, self.scratch.dsa_k_raw.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_layernorm_bf16(st, self.scratch.dsa_k_raw.raw(), mtp.idx_k_norm_w.raw(), mtp.idx_k_norm_b.raw(), self.scratch.dsa_k_norm.raw(), m as i32, self.cfg.dsa_head_dim as i32, self.cfg.dsa_norm_eps) }, "mtp_dsa_knorm_prime")?;
        let sstate = &self.kv_pool.mtp_smqa;
        let pt = self.sessions[slot].page_table_ptr();
        ck(unsafe { nc_dsa_write_k_fp8(st, self.scratch.dsa_k_norm.raw(), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, mtp_start_pos as i32, pos_dev, m as i32) }, "mtp_dsa_wk_prime")?;
        ck(unsafe { nc_smqa_write_kv_fp8(st, self.scratch.smqa_k.raw(), self.scratch.smqa_v.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), pt, mtp_start_pos as i32, pos_dev, m as i32) }, "mtp_kv_prime")?;
        Ok(())
    }

    fn enqueue_mtp_prime(&self, slot: usize, mtp: &MtpWeights, h_ptr: *const c_void, m: usize, mtp_start_pos: usize) -> Result<()> {
        self.enqueue_mtp_prime_inner(slot, mtp, self.scratch.mtp_tok.raw(), h_ptr, m, mtp_start_pos, std::ptr::null())
    }

    /// Enqueue 1 MTP draft step (CUDA-graph capturable using `mtp_pos_dev`, `mtp_tok[0]`, `mtp_h_in`).
    /// Produces `mtp_h_out` (post-`mtp_norm`) and `draft_id[0]` (mapped full-vocab token ID).
    fn enqueue_mtp_draft_step(&self, slot: usize, mtp: &MtpWeights, pos_dev: *const c_void, dsa_kv_cap: usize) -> Result<()> {
        let st = self.stream.raw();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let m = 1usize;

        ck(unsafe { nc_mtp_concat_norm_bf16(st, self.weights.embed.raw(), self.scratch.mtp_tok.raw(), self.scratch.mtp_h_in.raw(), mtp.norm_e.raw(), mtp.norm_h.raw(), self.scratch.mtp_cat.raw(), 1, h as i32, eps) }, "mtp_concat")?;
        self.bf16_linear(&mtp.linear, self.scratch.mtp_cat.raw(), 1, self.scratch.mtp_h0.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.mtp_h0.raw(), mtp.attn_norm.raw(), self.scratch.x.raw(), 1, h as i32, eps) }, "mtp_attn_norm")?;

        // Sparse MQA + DSA on mtp_smqa
        self.bf16_linear(&mtp.wq, self.scratch.x.raw(), 1, self.scratch.smqa_q.raw(), std::ptr::null_mut())?;
        self.bf16_linear(&mtp.wk, self.scratch.x.raw(), 1, self.scratch.smqa_k.raw(), std::ptr::null_mut())?;
        self.bf16_linear(&mtp.wv, self.scratch.x.raw(), 1, self.scratch.smqa_v.raw(), std::ptr::null_mut())?;
        let sstate = &self.kv_pool.mtp_smqa;
        let pt = self.sessions[slot].page_table_ptr();
        self.bf16_linear(&mtp.idx_wk, self.scratch.x.raw(), 1, self.scratch.dsa_k_raw.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_layernorm_bf16(st, self.scratch.dsa_k_raw.raw(), mtp.idx_k_norm_w.raw(), mtp.idx_k_norm_b.raw(), self.scratch.dsa_k_norm.raw(), 1, self.cfg.dsa_head_dim as i32, self.cfg.dsa_norm_eps) }, "mtp_dsa_knorm")?;
        ck(unsafe { nc_dsa_write_k_fp8(st, self.scratch.dsa_k_norm.raw(), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, 0, pos_dev, 1) }, "mtp_dsa_wk")?;
        ck(unsafe { nc_smqa_write_kv_fp8(st, self.scratch.smqa_k.raw(), self.scratch.smqa_v.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), pt, 0, pos_dev, 1) }, "mtp_kv_write")?;

        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let topk_ptr = if dsa_kv_cap == 0 {
            std::ptr::null()
        } else {
            ck(unsafe { nc_layernorm_bf16(st, self.scratch.x.raw(), mtp.idx_q_in_w.raw(), mtp.idx_q_in_b.raw(), self.scratch.dsa_q_in.raw(), 1, h as i32, self.cfg.dsa_norm_eps) }, "mtp_dsa_qnorm")?;
            self.bf16_linear(&mtp.idx_wq_b, self.scratch.dsa_q_in.raw(), 1, self.scratch.dsa_q.raw(), std::ptr::null_mut())?;
            self.bf16_linear(&mtp.idx_weights_proj, self.scratch.x.raw(), 1, self.scratch.dsa_w.raw(), std::ptr::null_mut())?;
            ck(unsafe { nc_dsa_scores_f32(st, self.scratch.dsa_q.raw(), self.scratch.dsa_w.raw(), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, self.scratch.dsa_scores.raw(), 1, 0, pos_dev, dsa_kv_cap as i32) }, "mtp_dsa_scores")?;
            ck(unsafe { nc_dsa_topk_select_f32_ws(st, self.scratch.dsa_scores.raw(), dsa_kv_cap as i64, 1, 0, pos_dev, self.cfg.dsa_topk as i32, self.scratch.dsa_topk_idx.raw(), self.scratch.dsa_topk_ws.raw()) }, "mtp_dsa_topk")?;
            self.scratch.dsa_topk_idx.raw() as *const c_void
        };
        ck(unsafe { nc_smqa_attn_splitkv_bf16(st, self.scratch.smqa_q.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), topk_ptr, pt, self.scratch.smqa_o.raw(), self.scratch.smqa_split_o.raw(), self.scratch.smqa_split_m.raw(), self.scratch.smqa_split_l.raw(), 1, 0, pos_dev, self.cfg.dsa_topk as i32, SMQA_DECODE_SPLITS as i32, scale) }, "mtp_smqa_attn")?;
        self.bf16_linear(&mtp.wo, self.scratch.smqa_o.raw(), 1, self.scratch.y.raw(), std::ptr::null_mut())?;

        // Shortcut reads pre-attention h0; FFN residual h1 = h0 + y_att
        ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.mtp_h0.raw(), mtp.sc_norm.raw(), self.scratch.x_sc.raw(), 1, h as i32, eps) }, "mtp_sc_norm")?;
        ck(unsafe { nc_add_bf16(st, self.scratch.mtp_h0.raw(), self.scratch.y.raw(), self.scratch.mtp_h1.raw(), h as i64) }, "mtp_res1")?;
        ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.mtp_h1.raw(), mtp.ffn_norm.raw(), self.scratch.x.raw(), 1, h as i32, eps) }, "mtp_ffn_norm")?;

        // Routed MXFP4 LatentMoE
        let lat = self.cfg.moe_expert_latent_dim;
        self.bf16_linear(&mtp.gate, self.scratch.x_sc.raw(), 1, std::ptr::null_mut(), self.scratch.moe_logits.raw())?;
        ck(unsafe { nc_route_sigmoid_bias_topk(st, self.scratch.moe_logits.raw(), 1, mtp.router_bias.raw(), self.scratch.moe_ids.raw(), self.scratch.moe_wts.raw(), 1, self.cfg.moe_num_experts as i32, self.cfg.moe_num_experts_per_tok as i32, self.cfg.moe_routed_scale) }, "mtp_route")?;
        self.bf16_linear(&mtp.down_proj, self.scratch.x_sc.raw(), 1, self.scratch.moe_z.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_mxfp4_moe_w1_relu2_bf16(st, self.scratch.moe_z.raw(), mtp.w1_all.raw(), mtp.s1_all.raw(), self.scratch.moe_ids.raw(), self.scratch.mtp_moe_h.raw(), 1, self.cfg.moe_num_experts_per_tok as i32, self.cfg.activation_clamp_scale) }, "mtp_mxfp4_w1")?;
        ck(unsafe { nc_mxfp4_moe_w2_combine_bf16(st, self.scratch.mtp_moe_h.raw(), mtp.w2_all.raw(), mtp.s2_all.raw(), self.scratch.moe_ids.raw(), self.scratch.moe_wts.raw(), self.scratch.moe_m.raw(), 1, self.cfg.moe_num_experts_per_tok as i32) }, "mtp_mxfp4_w2")?;
        if self.cfg.moe_expert_latent_rms_norm {
            ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.moe_m.raw(), mtp.latent_norm.raw(), self.scratch.moe_m_norm.raw(), 1, lat as i32, eps) }, "mtp_lat_norm")?;
            self.bf16_linear(&mtp.up_proj, self.scratch.moe_m_norm.raw(), 1, self.scratch.y.raw(), std::ptr::null_mut())?;
        } else {
            self.bf16_linear(&mtp.up_proj, self.scratch.moe_m.raw(), 1, self.scratch.y.raw(), std::ptr::null_mut())?;
        }

        // Shared expert
        let sh_inter = self.cfg.moe_expert_hidden_dim;
        self.bf16_linear(&mtp.shared_w1, self.scratch.x.raw(), 1, self.scratch.mlp_h.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_clamped_relu2_bf16(st, self.scratch.mlp_h.raw(), self.scratch.mlp_h.raw(), sh_inter as i64, self.cfg.activation_clamp_scale) }, "mtp_sh_relu2")?;
        self.bf16_linear(&mtp.shared_w2, self.scratch.mlp_h.raw(), 1, self.scratch.y_sh.raw(), std::ptr::null_mut())?;
        ck(unsafe { nc_add_bf16(st, self.scratch.y.raw(), self.scratch.y_sh.raw(), self.scratch.y.raw(), h as i64) }, "mtp_moe_sh")?;
        ck(unsafe { nc_add_bf16(st, self.scratch.mtp_h1.raw(), self.scratch.y.raw(), self.scratch.mtp_h1.raw(), h as i64) }, "mtp_res2")?;
        ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.mtp_h1.raw(), mtp.final_norm.raw(), self.scratch.mtp_h_out.raw(), 1, h as i32, eps) }, "mtp_final_norm")?;

        // Draft head (NVFP4 48k vocab if present, else target EXL3 5-bit lm_head)
        if let Some(ref dh) = mtp.draft_head {
            ck(unsafe { nc_nvfp4_gemv_f32(st, self.scratch.mtp_h_out.raw(), dh.weight.raw(), dh.scale.raw(), dh.scale2, self.scratch.draft_logits.raw(), 1, dh.vocab as i32, dh.hidden as i32) }, "mtp_draft_head")?;
            ck(unsafe { nc_argmax_f32_batched(st, self.scratch.draft_logits.raw(), 1, dh.vocab as i32, dh.index.raw(), self.scratch.draft_id.raw(), self.scratch.draft_val.raw()) }, "mtp_draft_argmax")?;
        } else {
            self.exl3_dense(&self.weights.lm_head, self.scratch.mtp_h_out.raw(), h, self.scratch.draft_logits.raw(), self.cfg.vocab_size, m, false)?;
            ck(unsafe { nc_argmax_f32_batched(st, self.scratch.draft_logits.raw(), 1, self.cfg.vocab_size as i32, std::ptr::null(), self.scratch.draft_id.raw(), self.scratch.draft_val.raw()) }, "mtp_draft_argmax_full")?;
        }
        Ok(())
    }

    /// Enqueue a complete fused MTP round (init + k chained draft steps + verify(1+k))
    /// for session `slot` using only GPU-resident pointers so the entire round can be CUDA-graph captured.
    fn enqueue_mtp_round_fused(&self, slot: usize, mtp: &MtpWeights, k: usize, dsa_bucket: usize) -> Result<()> {
        let st = self.stream.raw();
        let h = self.cfg.hidden_size as i32;
        let mtp_pos_ptr = self.scratch.mtp_pos_dev.raw() as *const c_void;
        let pos_ptr = self.scratch.pos_dev.raw() as *const c_void;

        ck(unsafe {
            nc_mtp_init_step0(
                st,
                self.session_h_last[slot].raw(),
                self.scratch.mtp_h_in.raw(),
                self.scratch.mtp_tok.raw(),
                self.scratch.tokens.raw(),
                h,
            )
        }, "mtp_init_step0")?;

        for step in 0..k {
            self.enqueue_mtp_draft_step(slot, mtp, mtp_pos_ptr, dsa_bucket)?;
            let copy_h = if step + 1 < k { 1 } else { 0 };
            ck(unsafe {
                nc_mtp_chain_step(
                    st,
                    self.scratch.draft_id.raw(),
                    self.scratch.mtp_tok.raw(),
                    self.scratch.tokens.raw(),
                    self.scratch.mtp_pos_dev.raw(),
                    self.scratch.mtp_h_out.raw(),
                    self.scratch.mtp_h_in.raw(),
                    step as i32,
                    copy_h,
                    h,
                )
            }, "mtp_chain_step")?;
        }

        self.enqueue_forward_body(slot, 1 + k, 0, pos_ptr, dsa_bucket, true, true, true, &[], None)?;
        ck(unsafe {
            nc_mtp_pack_round_out(
                st,
                self.scratch.tokens.raw(),
                self.scratch.verify_ids.raw(),
                self.scratch.verify_vals.raw(),
                self.scratch.mtp_pack_out.raw(),
                (1 + k) as i32,
            )
        }, "mtp_pack_round_out")?;
        Ok(())
    }

    /// Prefill prompt in chunks for session `slot` with optional vision embedding overlays and
    /// optional MTP KV priming. Returns full last-token FP32 logits `[vocab_size]`.
    pub fn prefill_session_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vision_spans: &[VisionSpan<'_>],
        prime_mtp: bool,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        if n == 0 {
            return Err("prefill_session: empty prompt".into());
        }
        if !vision_spans.is_empty() {
            self.sessions[slot].has_vision = true;
        }
        let start_total = self.sessions[slot].pos;
        self.ensure_session_pages(slot, start_total + n)?;

        let chunk = self.scratch.max_m;
        let h = self.cfg.hidden_size;
        let mut offset = 0usize;
        let do_mtp = prime_mtp && self.weights.mtp.is_some() && (start_total == 0 || self.sessions[slot].mtp_pos == start_total);
        let mut has_prev_h = start_total > 0 && do_mtp;

        while offset < n {
            let end = (offset + chunk).min(n);
            let slice = &tokens[offset..end];
            let m = slice.len();
            let start_pos = self.sessions[slot].pos;
            let kv_len = start_pos + m;
            let dsa_kv_cap = if kv_len <= self.cfg.dsa_topk { 0 } else { kv_len };

            let mut overlays: Vec<(usize, *const c_void, usize)> = Vec::new();
            for vs in vision_spans {
                let s0 = vs.token_offset;
                let s1 = vs.token_offset + vs.count;
                let o0 = s0.max(offset);
                let o1 = s1.min(end);
                if o0 < o1 {
                    let row_in_chunk = o0 - offset;
                    let emb_row = vs.embed_offset + (o0 - s0);
                    overlays.push((row_in_chunk, vs.embeds.ptr_at(emb_row * h) as *const c_void, o1 - o0));
                }
            }

            let tok_i32: Vec<i32> = slice.iter().map(|&t| t as i32).collect();
            self.scratch.tokens.upload_async(0, &tok_i32, &self.stream)?;
            self.enqueue_forward_body(slot, m, start_pos, std::ptr::null(), dsa_kv_cap, false, do_mtp, false, &overlays, None)?;
            self.sessions[slot].pos += m;
            self.sessions[slot].fed_tokens.extend_from_slice(slice);

            if do_mtp {
                if let Some(ref mtp) = self.weights.mtp {
                    if has_prev_h {
                        self.scratch.mtp_tok.upload_async(0, &[slice[0] as i32], &self.stream)?;
                        self.enqueue_mtp_prime(slot, mtp, self.session_h_last[slot].raw(), 1, start_pos - 1)?;
                    }
                    if m > 1 {
                        let next_i32: Vec<i32> = slice[1..].iter().map(|&t| t as i32).collect();
                        self.scratch.mtp_tok.upload_async(0, &next_i32, &self.stream)?;
                        self.enqueue_mtp_prime(slot, mtp, self.scratch.h_tgt.raw(), m - 1, start_pos)?;
                    }
                }
                unsafe {
                    memcpy_async(
                        self.session_h_last[slot].raw(),
                        self.scratch.h_tgt.ptr_at((m - 1) * h),
                        h * 2,
                        MEMCPY_DEVICE_TO_DEVICE,
                        &self.stream,
                    )
                }?;
                has_prev_h = true;
            }
            offset = end;
        }
        if do_mtp {
            self.sessions[slot].mtp_pos = self.sessions[slot].pos;
        } else {
            self.sessions[slot].mtp_pos = 0;
        }
        self.stream.synchronize()?;
        Ok(self.scratch.logits_f32.download()?)
    }

    /// Run a single prefill chunk (`1 <= tokens.len() <= chunk_size`) for session `slot` so the
    /// scheduler can interleave active decode steps between prefill chunks of long prompts.
    /// `chunk_offset_in_prompt` is the token offset of `tokens[0]` relative to the full prompt
    /// (used to align `vision_spans`). Returns `Some(logits_f32)` only when `is_last_chunk` is true.
    pub fn prefill_session_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        chunk_offset_in_prompt: usize,
        vision_spans: &[VisionSpan<'_>],
        prime_mtp: bool,
        is_last_chunk: bool,
    ) -> Result<Option<Vec<f32>>> {
        let m = tokens.len();
        if m == 0 || m > self.scratch.max_m {
            return Err(format!("prefill_session_chunk: m={m} out of range 1..={}", self.scratch.max_m).into());
        }
        if !vision_spans.is_empty() {
            self.sessions[slot].has_vision = true;
        }
        let start_pos = self.sessions[slot].pos;
        let kv_len = start_pos + m;
        self.ensure_session_pages(slot, kv_len)?;

        let h = self.cfg.hidden_size;
        let do_mtp = prime_mtp && self.weights.mtp.is_some() && (start_pos == 0 || self.sessions[slot].mtp_pos == start_pos);
        let has_prev_h = start_pos > 0 && do_mtp;
        let dsa_kv_cap = if kv_len <= self.cfg.dsa_topk { 0 } else { kv_len };

        let mut overlays: Vec<(usize, *const c_void, usize)> = Vec::new();
        let end = chunk_offset_in_prompt + m;
        for vs in vision_spans {
            let s0 = vs.token_offset;
            let s1 = vs.token_offset + vs.count;
            let o0 = s0.max(chunk_offset_in_prompt);
            let o1 = s1.min(end);
            if o0 < o1 {
                let row_in_chunk = o0 - chunk_offset_in_prompt;
                let emb_row = vs.embed_offset + (o0 - s0);
                overlays.push((row_in_chunk, vs.embeds.ptr_at(emb_row * h) as *const c_void, o1 - o0));
            }
        }

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.scratch.tokens.upload_async(0, &tok_i32, &self.stream)?;
        self.enqueue_forward_body(slot, m, start_pos, std::ptr::null(), dsa_kv_cap, false, do_mtp, false, &overlays, None)?;
        self.sessions[slot].pos += m;
        self.sessions[slot].fed_tokens.extend_from_slice(tokens);

        if do_mtp {
            if let Some(ref mtp) = self.weights.mtp {
                if has_prev_h {
                    self.scratch.mtp_tok.upload_async(0, &[tokens[0] as i32], &self.stream)?;
                    self.enqueue_mtp_prime(slot, mtp, self.session_h_last[slot].raw(), 1, start_pos - 1)?;
                }
                if m > 1 {
                    let next_i32: Vec<i32> = tokens[1..].iter().map(|&t| t as i32).collect();
                    self.scratch.mtp_tok.upload_async(0, &next_i32, &self.stream)?;
                    self.enqueue_mtp_prime(slot, mtp, self.scratch.h_tgt.raw(), m - 1, start_pos)?;
                }
            }
            unsafe {
                memcpy_async(
                    self.session_h_last[slot].raw(),
                    self.scratch.h_tgt.ptr_at((m - 1) * h),
                    h * 2,
                    MEMCPY_DEVICE_TO_DEVICE,
                    &self.stream,
                )
            }?;
            self.sessions[slot].mtp_pos = self.sessions[slot].pos;
        } else if is_last_chunk {
            self.sessions[slot].mtp_pos = 0;
        }

        if is_last_chunk {
            self.stream.synchronize()?;
            Ok(Some(self.scratch.logits_f32.download()?))
        } else {
            Ok(None)
        }
    }

        /// Prefill prompt in chunks AND prime MTP KV cache on session 0 (CLI/bench compatibility).
    pub fn prefill_for_mtp(&mut self, tokens: &[u32]) -> Result<(usize, f32)> {
        let _ = self.prefill_session_logits(0, tokens, &[], true)?;
        let id = self.scratch.argmax_id.download()?[0] as usize;
        let val = self.scratch.argmax_val.download()?[0];
        Ok((id, val))
    }

    /// Run one native MTP speculative round with `draft_k` (1..=4) draft tokens on session `slot`.
    /// Fuses all `k` draft steps + batched target verify (1 + k rows) into ONE CUDA Graph launch!
    pub fn decode_session_mtp(&mut self, slot: usize, x0: u32, draft_k: usize) -> Result<(Vec<(usize, f32)>, usize)> {
        let k = draft_k.clamp(1, MAX_MTP_SNAPS);
        let verify_m = 1 + k;
        let old_pos = self.sessions[slot].pos;
        self.ensure_session_pages(slot, old_pos + verify_m)?;

        self.scratch.mtp_tok.upload_async(0, &[x0 as i32], &self.stream)?;
        self.scratch.mtp_pos_dev.upload_async(0, &[(old_pos - 1) as i32], &self.stream)?;
        self.scratch.pos_dev.upload_async(0, &[old_pos as i32], &self.stream)?;

        let kv_len = old_pos + verify_m;
        let dsa_bucket = if kv_len <= self.cfg.dsa_topk {
            0usize
        } else {
            ((kv_len + DSA_GRAPH_BUCKET - 1) / DSA_GRAPH_BUCKET) * DSA_GRAPH_BUCKET
        };

        if self.use_cuda_graph {
            if dsa_bucket == 0 {
                if !self.mtp_step_graphs_full.contains_key(&(slot, k)) {
                    let mtp = self.weights.mtp.as_ref().ok_or("MTP weights not loaded")?;
                    self.stream.begin_capture()?;
                    let res = self.enqueue_mtp_round_fused(slot, mtp, k, 0);
                    let g = self.stream.end_capture()?;
                    res?;
                    self.mtp_step_graphs_full.insert((slot, k), g);
                }
                self.mtp_step_graphs_full.get(&(slot, k)).unwrap().launch(&self.stream)?;
            } else {
                if !self.mtp_step_graphs_dsa.contains_key(&(slot, k, dsa_bucket)) {
                    if self.mtp_step_graphs_dsa.len() >= 16 {
                        self.mtp_step_graphs_dsa.clear();
                    }
                    let mtp = self.weights.mtp.as_ref().ok_or("MTP weights not loaded")?;
                    self.stream.begin_capture()?;
                    let res = self.enqueue_mtp_round_fused(slot, mtp, k, dsa_bucket);
                    let g = self.stream.end_capture()?;
                    res?;
                    self.mtp_step_graphs_dsa.insert((slot, k, dsa_bucket), g);
                }
                self.mtp_step_graphs_dsa.get(&(slot, k, dsa_bucket)).unwrap().launch(&self.stream)?;
            }
        } else {
            let mtp = self.weights.mtp.as_ref().ok_or("MTP weights not loaded")?;
            self.enqueue_mtp_round_fused(slot, mtp, k, dsa_bucket)?;
        }

        self.stream.synchronize()?;
        let packed = self.scratch.mtp_pack_out.download()?;
        let verify_toks = &packed[0..verify_m];
        let v_ids = &packed[5..5 + verify_m];
        let mut v_vals = [0.0f32; 5];
        for j in 0..verify_m {
            v_vals[j] = f32::from_bits(packed[10 + j] as u32);
        }

        let mut accepted = 0usize;
        let mut committed = Vec::with_capacity(verify_m);
        for j in 0..k {
            let target_tok = v_ids[j] as usize;
            let target_val = v_vals[j];
            committed.push((target_tok, target_val));
            if target_tok == verify_toks[j + 1] as usize {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == k {
            committed.push((v_ids[k] as usize, v_vals[k]));
        }

        let num_committed = accepted + 1;
        if accepted < k {
            self.sessions[slot].restore_gdp_snap(&self.mtp_snaps, accepted, &self.stream)?;
        }
        self.sessions[slot].pos = old_pos + num_committed;
        self.sessions[slot].mtp_pos = self.sessions[slot].pos;
        self.sessions[slot].fed_tokens.push(x0);
        for j in 0..accepted {
            self.sessions[slot].fed_tokens.push(committed[j].0 as u32);
        }

        let h = self.cfg.hidden_size;
        unsafe {
            memcpy_async(
                self.session_h_last[slot].raw(),
                self.scratch.h_tgt.ptr_at((num_committed - 1) * h),
                h * 2,
                MEMCPY_DEVICE_TO_DEVICE,
                &self.stream,
            )
        }?;

        if accepted > 0 && self.weights.mtp.is_some() {
            if self.use_cuda_graph {
                if !self.mtp_prime_graphs.contains_key(&(slot, accepted)) {
                    let mtp = self.weights.mtp.as_ref().unwrap();
                    self.stream.begin_capture()?;
                    let res = self.enqueue_mtp_prime_inner(
                        slot, mtp, self.scratch.verify_ids.raw(), self.scratch.h_tgt.raw(),
                        accepted, 0, self.scratch.pos_dev.raw(),
                    );
                    let g = self.stream.end_capture()?;
                    res?;
                    self.mtp_prime_graphs.insert((slot, accepted), g);
                }
                self.mtp_prime_graphs.get(&(slot, accepted)).unwrap().launch(&self.stream)?;
            } else {
                let mtp = self.weights.mtp.as_ref().unwrap();
                self.enqueue_mtp_prime_inner(
                    slot, mtp, self.scratch.verify_ids.raw(), self.scratch.h_tgt.raw(),
                    accepted, 0, self.scratch.pos_dev.raw(),
                )?;
            }
        }
        Ok((committed, accepted))
    }

    /// CLI/bench compatibility wrapper on session 0.
    pub fn decode_mtp_round(&mut self, x0: u32, draft_k: usize) -> Result<(Vec<(usize, f32)>, usize)> {
        self.decode_session_mtp(0, x0, draft_k)
    }

    /// Multi-session batched decode step: runs ALL 40 blocks' EXL3 projections, MoE experts,
    /// Dense MLPs, RMSNorms, Wide Residuals, and `lm_head` ONCE for `m = slots.len()` concurrent
    /// sessions (1 token per session), while executing each session's isolated GDP-3 recurrence
    /// and paged SMQA/DSA attention on its own `SessionState`.
    /// Returns per-session FP32 logits `[slots.len()][vocab_size]`.
    fn enqueue_decode_batch(&self, slots: &[usize], dsa_buckets: &[usize], do_argmax: bool) -> Result<()> {
        let m = slots.len();
        let st = self.stream.raw();
        let h = self.cfg.hidden_size;
        let s = self.cfg.wide_residual_streams as i32;
        let eps = self.cfg.rms_norm_eps;
        let max_forget = self.cfg.wide_residual_max_forget;

        ck(unsafe { nc_embed_gather_bf16(st, self.weights.embed.raw(), self.scratch.tokens.raw(), self.scratch.embed.raw(), m as i32, h as i32) }, "batch_embed")?;
        ck(unsafe { nc_wide_begin_bf16(st, self.scratch.embed.raw(), self.scratch.r.raw(), m as i32, s, h as i32) }, "batch_wide_begin")?;

        for (bi, spec) in self.cfg.blocks.iter().enumerate() {
            let blk = &self.weights.blocks[bi];

            if let FfnWeights::MoE(ref moe) = blk.ffn {
                ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), moe.sc_read_logit.raw(), moe.sc_norm.raw(), self.scratch.x_sc.raw(), m as i32, s, h as i32, eps) }, "batch_wide_read_sc")?;
            }
            ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), blk.mixer_conn.read_logit.raw(), blk.mixer_conn.norm.raw(), self.scratch.x.raw(), m as i32, s, h as i32, eps) }, "batch_wide_read_mixer")?;

            match (&blk.mixer, spec.mixer) {
                (MixerWeights::Gdp(gdp), MixerKind::Gdp) => {
                    let q_dim = self.cfg.gdp_q_dim();
                    let k_dim = self.cfg.gdp_k_dim();
                    let c = self.cfg.gdp_conv_channels();
                    let out_dim = self.cfg.gdp_out_dim();
                    let g_stride = self.cfg.gdp_n_v_heads;
                    let b_stride = self.cfg.gdp_n_v_heads * self.cfg.gdp_num_householder;

                    if let Some(fused) = gdp.qkvz_fused.as_ref() {
                        // Opt-in trunk overlay: one fused [wq|wk|wv|wo_gate] GEMM, then split rows.
                        let fn_ = fused.n;
                        self.exl3_dense(fused, self.scratch.x.raw(), h, self.scratch.ov_fused.raw(), fn_, m, true)?;
                        self.copy2d(self.scratch.gdp_qkv.raw(), c, self.scratch.ov_fused.raw(), fn_, c, m)?;
                        self.copy2d(self.scratch.gdp_gate.raw(), out_dim, self.scratch.ov_fused.ptr_at(c), fn_, out_dim, m)?;
                    } else {
                    self.gdp_in_proj(gdp, m)?;
                    }
                    self.bf16_linear(&gdp.decay_beta, self.scratch.x.raw(), m, self.scratch.gdp_db.raw(), std::ptr::null_mut())?;

                    let (has_lb, lb) = match self.cfg.gdp_decay_lower_bound { Some(v) => (1, v), None => (0, 0.0) };
                    ck(unsafe { nc_gdp_decay_beta_f32(st, self.scratch.gdp_db.raw(), 0, gdp.a_log.raw(), gdp.dt_bias.raw(), self.scratch.gdp_g.raw(), self.scratch.gdp_beta.raw(), m as i32, self.cfg.gdp_n_v_heads as i32, self.cfg.gdp_num_householder as i32, has_lb, lb) }, "batch_gdp_db")?;

                    let gslot = spec.mixer_slot;
                    for (ri, &slot) in slots.iter().enumerate() {
                        let sess = &self.sessions[slot];
                        ck(unsafe {
                            nc_gdp_conv1d_silu_bf16(
                                st,
                                self.scratch.gdp_qkv.ptr_at(ri * c),
                                c as i64,
                                gdp.conv_weight.raw(),
                                sess.gdp_conv_ptr(gslot),
                                self.scratch.gdp_y.ptr_at(ri * c),
                                1,
                                c as i32,
                            )
                        }, "batch_gdp_conv1d")?;
                        ck(unsafe {
                            nc_gdp_recurrence_bf16(
                                st,
                                self.scratch.gdp_y.ptr_at(ri * c),
                                c as i64,
                                self.scratch.gdp_g.ptr_at(ri * g_stride),
                                self.scratch.gdp_beta.ptr_at(ri * b_stride),
                                sess.gdp_s_ptr(gslot),
                                self.scratch.gdp_o.ptr_at(ri * out_dim),
                                1,
                                self.cfg.gdp_n_v_heads as i32,
                                self.cfg.gdp_v_head_dim as i32,
                                self.cfg.gdp_num_householder as i32,
                                q_dim as i32,
                                k_dim as i32,
                            )
                        }, "batch_gdp_rec")?;
                    }

                    ck(unsafe { nc_gdp_gate_rmsnorm_bf16(st, self.scratch.gdp_o.raw(), self.scratch.gdp_gate.raw(), out_dim as i64, gdp.o_norm.raw(), self.scratch.gdp_o.raw(), m as i32, out_dim as i32, self.cfg.gdp_v_head_dim as i32, eps) }, "batch_gdp_gate_norm")?;
                    self.exl3_dense(&gdp.wo, self.scratch.gdp_o.raw(), out_dim, self.scratch.y.raw(), h, m, true)?;
                }
                (MixerWeights::SparseMqa(smqa), MixerKind::SparseMqa) => {
                    let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
                    let kv_dim = self.cfg.head_dim;
                    let dsa_q_dim = self.cfg.dsa_n_heads * self.cfg.dsa_head_dim;
                    let dsa_w_dim = self.cfg.dsa_n_heads;
                    let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

                    if let Some(fused) = smqa.qkv_fused.as_ref() {
                        // Opt-in trunk overlay: one fused [wq|wk|wv] GEMM, then split rows.
                        let fn_ = fused.n;
                        self.exl3_dense(fused, self.scratch.x.raw(), h, self.scratch.ov_fused.raw(), fn_, m, true)?;
                        self.copy2d(self.scratch.smqa_q.raw(), q_dim, self.scratch.ov_fused.raw(), fn_, q_dim, m)?;
                        self.copy2d(self.scratch.smqa_k.raw(), kv_dim, self.scratch.ov_fused.ptr_at(q_dim), fn_, kv_dim, m)?;
                        self.copy2d(self.scratch.smqa_v.raw(), kv_dim, self.scratch.ov_fused.ptr_at(q_dim + kv_dim), fn_, kv_dim, m)?;
                    } else {
                    self.smqa_in_proj(smqa, m)?;
                    }
                    self.bf16_linear(&smqa.idx_wk, self.scratch.x.raw(), m, self.scratch.dsa_k_raw.raw(), std::ptr::null_mut())?;
                    ck(unsafe { nc_layernorm_bf16(st, self.scratch.dsa_k_raw.raw(), smqa.idx_k_norm_w.raw(), smqa.idx_k_norm_b.raw(), self.scratch.dsa_k_norm.raw(), m as i32, self.cfg.dsa_head_dim as i32, self.cfg.dsa_norm_eps) }, "batch_dsa_knorm")?;

                    let any_dsa = dsa_buckets.iter().any(|&b| b > 0);
                    if any_dsa {
                        ck(unsafe { nc_layernorm_bf16(st, self.scratch.x.raw(), smqa.idx_q_in_w.raw(), smqa.idx_q_in_b.raw(), self.scratch.dsa_q_in.raw(), m as i32, h as i32, self.cfg.dsa_norm_eps) }, "batch_dsa_qin")?;
                        self.bf16_linear(&smqa.idx_wq_b, self.scratch.dsa_q_in.raw(), m, self.scratch.dsa_q.raw(), std::ptr::null_mut())?;
                        self.bf16_linear(&smqa.idx_weights_proj, self.scratch.x.raw(), m, self.scratch.dsa_w.raw(), std::ptr::null_mut())?;
                    }

                    let sstate = &self.kv_pool.smqa[spec.mixer_slot];
                    for (ri, &slot) in slots.iter().enumerate() {
                        let sess = &self.sessions[slot];
                        let pt = sess.page_table_ptr();
                        let pos_ptr = self.scratch.pos_dev.ptr_at(ri) as *const c_void;
                        let cap = dsa_buckets[ri];
                        ck(unsafe { nc_dsa_write_k_fp8(st, self.scratch.dsa_k_norm.ptr_at(ri * self.cfg.dsa_head_dim), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, 0, pos_ptr, 1) }, "batch_dsa_wk")?;
                        ck(unsafe { nc_smqa_write_kv_fp8(st, self.scratch.smqa_k.ptr_at(ri * kv_dim), self.scratch.smqa_v.ptr_at(ri * kv_dim), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), pt, 0, pos_ptr, 1) }, "batch_smqa_wkv")?;

                        let topk_ptr = if cap == 0 {
                            std::ptr::null()
                        } else {
                            ck(unsafe { nc_dsa_scores_f32(st, self.scratch.dsa_q.ptr_at(ri * dsa_q_dim), self.scratch.dsa_w.ptr_at(ri * dsa_w_dim), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), pt, self.scratch.dsa_scores.raw(), 1, 0, pos_ptr, cap as i32) }, "batch_dsa_scores")?;
                            ck(unsafe { nc_dsa_topk_select_f32_ws(st, self.scratch.dsa_scores.raw(), cap as i64, 1, 0, pos_ptr, self.cfg.dsa_topk as i32, self.scratch.dsa_topk_idx.raw(), self.scratch.dsa_topk_ws.raw()) }, "batch_dsa_topk")?;
                            self.scratch.dsa_topk_idx.raw() as *const c_void
                        };

                        ck(unsafe {
                            nc_smqa_attn_splitkv_bf16(
                                st,
                                self.scratch.smqa_q.ptr_at(ri * q_dim),
                                sstate.k_cache_fp8.raw(),
                                sstate.v_cache_fp8.raw(),
                                sstate.ks_cache.raw(),
                                sstate.vs_cache.raw(),
                                topk_ptr,
                                pt,
                                self.scratch.smqa_o.ptr_at(ri * q_dim),
                                self.scratch.smqa_split_o.raw(),
                                self.scratch.smqa_split_m.raw(),
                                self.scratch.smqa_split_l.raw(),
                                1,
                                0,
                                pos_ptr,
                                self.cfg.dsa_topk as i32,
                                SMQA_DECODE_SPLITS as i32,
                                scale,
                            )
                        }, "batch_smqa_attn")?;
                    }

                    self.exl3_dense(&smqa.wo, self.scratch.smqa_o.raw(), q_dim, self.scratch.y.raw(), h, m, true)?;
                }
                _ => return Err("mixer weight/spec mismatch".into()),
            }

            ck(unsafe { nc_wide_write_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), blk.mixer_conn.write_logit.raw(), blk.mixer_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "batch_wide_write_mixer")?;

            if let Some(ffn_conn) = &blk.ffn_conn {
                ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), ffn_conn.read_logit.raw(), ffn_conn.norm.raw(), self.scratch.x.raw(), m as i32, s, h as i32, eps) }, "batch_wide_read_ffn")?;
                match &blk.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense(mlp) => {
                        self.exl3_dense_relu2_dense(&mlp.w1, &mlp.w2, self.scratch.x.raw(), h, self.scratch.y.raw(), h, m)?;
                    }
                    FfnWeights::MoE(moe) => {
                        let lat = self.cfg.moe_expert_latent_dim;
                        // NOTE: x_sc was computed BEFORE the mixer (parallel shortcut read), matching enqueue_forward_body!
                        self.bf16_linear(&moe.gate, self.scratch.x_sc.raw(), m, std::ptr::null_mut(), self.scratch.moe_logits.raw())?;
                        ck(unsafe { nc_route_sigmoid_bias_topk(st, self.scratch.moe_logits.raw(), 1, moe.router_bias.raw(), self.scratch.moe_ids.raw(), self.scratch.moe_wts.raw(), m as i32, self.cfg.moe_num_experts as i32, self.cfg.moe_num_experts_per_tok as i32, self.cfg.moe_routed_scale) }, "batch_moe_route")?;
                        self.exl3_dense(&moe.down_proj, self.scratch.x_sc.raw(), h, self.scratch.moe_z.raw(), lat, m, true)?;
                        self.exl3_moe_experts(&moe.bank, m)?;
                        if self.cfg.moe_expert_latent_rms_norm {
                            ck(unsafe { nc_rmsnorm_bf16(st, self.scratch.moe_m.raw(), moe.latent_norm.raw(), self.scratch.moe_m_norm.raw(), m as i32, lat as i32, eps) }, "batch_moe_lat_norm")?;
                            self.exl3_dense(&moe.up_proj, self.scratch.moe_m_norm.raw(), lat, self.scratch.y.raw(), h, m, true)?;
                        } else {
                            self.exl3_dense(&moe.up_proj, self.scratch.moe_m.raw(), lat, self.scratch.y.raw(), h, m, true)?;
                        }
                        self.exl3_dense_relu2_dense(&moe.shared_w1, &moe.shared_w2, self.scratch.x.raw(), h, self.scratch.y_sh.raw(), h, m)?;
                    }
                }
                if matches!(blk.ffn, FfnWeights::MoE(_)) {
                    ck(unsafe { nc_wide_write_add_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), self.scratch.y_sh.raw(), ffn_conn.write_logit.raw(), ffn_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "batch_wide_write_ffn_add")?;
                } else {
                    ck(unsafe { nc_wide_write_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), ffn_conn.write_logit.raw(), ffn_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "batch_wide_write_ffn")?;
                }
            }
        }

        ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), self.weights.readout_logit.raw(), self.weights.final_norm.raw(), self.scratch.h_tgt.raw(), m as i32, s, h as i32, eps) }, "batch_wide_readout")?;
        self.exl3_dense(&self.weights.lm_head, self.scratch.h_tgt.raw(), h, self.scratch.verify_logits.raw(), self.cfg.vocab_size, m, false)?;
        if do_argmax {
            ck(unsafe {
                nc_argmax_f32_batched(
                    st,
                    self.scratch.verify_logits.raw(),
                    m as i32,
                    self.cfg.vocab_size as i32,
                    std::ptr::null(),
                    self.scratch.verify_ids.raw(),
                    self.scratch.verify_vals.raw(),
                )
            }, "batch_argmax")?;
        }
        Ok(())
    }

    fn run_decode_batch_inner(&mut self, slots: &[usize], tokens: &[u32], do_argmax: bool) -> Result<()> {
        let m = slots.len();
        if m == 0 || m != tokens.len() {
            return Err("decode_batch: empty or mismatched slots/tokens".into());
        }
        let mut pos_i32 = Vec::with_capacity(m);
        let mut dsa_buckets = Vec::with_capacity(m);
        for &slot in slots {
            let sp = self.sessions[slot].pos;
            let kv_len = sp + 1;
            self.ensure_session_pages(slot, kv_len)?;
            pos_i32.push(sp as i32);
            let bucket = if kv_len <= self.cfg.dsa_topk {
                0
            } else {
                ((kv_len + DSA_GRAPH_BUCKET - 1) / DSA_GRAPH_BUCKET) * DSA_GRAPH_BUCKET
            };
            dsa_buckets.push(bucket);
        }

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.scratch.tokens.upload_async(0, &tok_i32, &self.stream)?;
        self.scratch.pos_dev.upload_async(0, &pos_i32, &self.stream)?;

        if self.use_cuda_graph {
            let key = (slots.to_vec(), dsa_buckets.clone(), do_argmax);
            if !self.batch_graphs.contains_key(&key) {
                if self.batch_graphs.len() >= 32 {
                    self.batch_graphs.clear();
                }
                self.stream.begin_capture()?;
                let res = self.enqueue_decode_batch(slots, &dsa_buckets, do_argmax);
                let graph = self.stream.end_capture()?;
                res?;
                self.batch_graphs.insert(key.clone(), graph);
            }
            self.batch_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            self.enqueue_decode_batch(slots, &dsa_buckets, do_argmax)?;
        }

        for (ri, &slot) in slots.iter().enumerate() {
            self.sessions[slot].pos += 1;
            self.sessions[slot].fed_tokens.push(tokens[ri]);
            self.sessions[slot].mtp_pos = 0;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn decode_batch_argmax(&mut self, slots: &[usize], tokens: &[u32]) -> Result<Vec<u32>> {
        self.run_decode_batch_inner(slots, tokens, true)?;
        let ids = self.scratch.verify_ids.download()?;
        Ok(ids[..slots.len()].iter().map(|&id| id as u32).collect())
    }

    pub fn decode_batch(&mut self, slots: &[usize], tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.run_decode_batch_inner(slots, tokens, false)?;
        let all_logits = self.scratch.verify_logits.download()?;
        let v = self.cfg.vocab_size;
        let mut out = Vec::with_capacity(slots.len());
        for ri in 0..slots.len() {
            out.push(all_logits[ri * v..(ri + 1) * v].to_vec());
        }
        Ok(out)
    }

    /// GPU-sampled batched decode (temperature + top-p nucleus sampling on GPU, 0 CPU logits download).
    pub fn decode_batch_sample(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
    ) -> Result<Vec<u32>> {
        self.run_decode_batch_inner(slots, tokens, false)?;
        let m = slots.len();
        self.scratch.sample_temps.upload_async(0, temps, &self.stream)?;
        self.scratch.sample_top_ps.upload_async(0, top_ps, &self.stream)?;
        self.scratch.sample_seeds.upload_async(0, seeds, &self.stream)?;
        ck(unsafe {
            nc_sample_topp_f32_batched(
                self.stream.raw(),
                self.scratch.verify_logits.raw(),
                m as i32,
                self.cfg.vocab_size as i32,
                self.scratch.sample_temps.raw(),
                self.scratch.sample_top_ps.raw(),
                self.scratch.sample_seeds.raw(),
                self.scratch.verify_ids.raw(),
            )
        }, "batch_sample_topp")?;
        self.stream.synchronize()?;
        let ids = self.scratch.verify_ids.download()?;
        Ok(ids[..m].iter().map(|&id| id as u32).collect())
    }

    /// Run one chunk (`1 <= tokens.len() <= max_m`) on session 0 and return `(argmax_id, argmax_val)`.
    pub fn forward_chunk_argmax(&mut self, tokens: &[u32], prof: Option<&mut ProfileStats>) -> Result<(usize, f32)> {
        let m = tokens.len();
        if m == 0 || m > self.scratch.max_m {
            return Err(format!("chunk size {m} out of range 1..={}", self.scratch.max_m).into());
        }
        let start_pos = self.sessions[0].pos;
        let kv_len = start_pos + m;
        self.sessions[0].ensure_pages(&mut self.kv_pool, kv_len, &self.stream)?;
        let dsa_kv_cap = if kv_len <= self.cfg.dsa_topk { 0 } else { kv_len };

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.scratch.tokens.upload_async(0, &tok_i32, &self.stream)?;
        self.enqueue_forward_body(0, m, start_pos, std::ptr::null(), dsa_kv_cap, false, false, false, &[], prof)?;
        self.sessions[0].pos += m;
        self.sessions[0].fed_tokens.extend_from_slice(tokens);
        self.stream.synchronize()?;

        let id = self.scratch.argmax_id.download()?[0] as usize;
        let val = self.scratch.argmax_val.download()?[0];
        Ok((id, val))
    }

    /// Prefill a prompt of arbitrary length in `self.chunk_size` chunks on session 0.
    pub fn prefill_tokens(&mut self, tokens: &[u32], mut prof: Option<&mut ProfileStats>) -> Result<(usize, f32)> {
        let mut out = (0usize, f32::NEG_INFINITY);
        let chunk = self.scratch.max_m;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + chunk).min(tokens.len());
            out = self.forward_chunk_argmax(&tokens[offset..end], prof.as_deref_mut())?;
            offset = end;
        }
        Ok(out)
    }

    /// Decode one token on session 0 using a captured CUDA Graph when `use_cuda_graph && prof.is_none()`.
    pub fn decode_step(&mut self, token: u32, prof: Option<&mut ProfileStats>) -> Result<(usize, f32)> {
        let start_pos = self.sessions[0].pos;
        let kv_len = start_pos + 1;
        self.sessions[0].ensure_pages(&mut self.kv_pool, kv_len, &self.stream)?;
        if !self.use_cuda_graph || prof.is_some() {
            return self.forward_chunk_argmax(&[token], prof);
        }

        self.scratch.tokens.upload_async(0, &[token as i32], &self.stream)?;
        self.scratch.pos_dev.upload_async(0, &[start_pos as i32], &self.stream)?;

        if kv_len <= self.cfg.dsa_topk {
            if !self.decode_graph_full.contains_key(&0) {
                let pos_ptr = self.scratch.pos_dev.raw() as *const c_void;
                self.stream.begin_capture()?;
                let res = self.enqueue_forward_body(0, 1, 0, pos_ptr, 0, false, false, false, &[], None);
                let graph = self.stream.end_capture()?;
                res?;
                self.decode_graph_full.insert(0, graph);
            }
            self.decode_graph_full.get(&0).unwrap().launch(&self.stream)?;
        } else {
            let bucket = ((kv_len + DSA_GRAPH_BUCKET - 1) / DSA_GRAPH_BUCKET) * DSA_GRAPH_BUCKET;
            if !self.decode_graphs_dsa.contains_key(&(0, bucket)) {
                if self.decode_graphs_dsa.len() >= 16 {
                    self.decode_graphs_dsa.clear();
                }
                let pos_ptr = self.scratch.pos_dev.raw() as *const c_void;
                self.stream.begin_capture()?;
                let res = self.enqueue_forward_body(0, 1, 0, pos_ptr, bucket, false, false, false, &[], None);
                let graph = self.stream.end_capture()?;
                res?;
                self.decode_graphs_dsa.insert((0, bucket), graph);
            }
            self.decode_graphs_dsa.get(&(0, bucket)).unwrap().launch(&self.stream)?;
        }

        self.sessions[0].pos += 1;
        self.sessions[0].fed_tokens.push(token);
        self.stream.synchronize()?;
        let id = self.scratch.argmax_id.download()?[0] as usize;
        let val = self.scratch.argmax_val.download()?[0];
        Ok((id, val))
    }
}
