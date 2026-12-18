//! Full 40-block prefill + decode forward pass for NemoChonk-Nano-95B-A7B on CUDA.

use std::collections::HashMap;
use std::os::raw::c_void;
use tidelm_cuda::{DeviceBuffer, Event, GraphExec, Stream};
use tidelm_kernels::ds41::{ds_linear_bf16, ds_mma_bf16, ds_route_blocks, ds_route_large};
use tidelm_kernels::exl3::{
    exl3m_dense_out, exl3m_dense_prefill_fat, exl3m_dense_rot, exl3m_down_combine_bf,
    exl3m_group, exl3m_grouped, exl3m_grouped_cap, exl3m_prefill_fat, exl3m_rot_in, exl3m_set_evict_first, exl3m_set_pdl, MAX_MEMBERS,
};
use tidelm_kernels::glm::{glm_count_live, glm_member_codes};
use tidelm_kernels::nemochonk::*;

use crate::config::{MixerKind, NemoChonkConfig};
use crate::state::NemoChonkState;
use crate::weights::{Bf16Linear, Exl3Linear, Exl3Relu2Bank, FfnWeights, MixerWeights, NemoChonkWeights};
use crate::{ck, Result};

const EXL3_DECODE_MAX_M: usize = 16;
const DSA_GRAPH_BUCKET: usize = 2048;
const SMQA_DECODE_SPLITS: usize = 16;

pub fn configure_kernels(pdl: bool, evict_first: bool) {
    unsafe {
        exl3m_set_pdl(pdl as i32);
        exl3m_set_evict_first(evict_first as i32);
        nc_set_pdl(0); // nemochonk.cu kernels do not call cudaGridDependencySynchronize()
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
    logits_f32: DeviceBuffer<f32>,
    argmax_id: DeviceBuffer<i32>,
    argmax_val: DeviceBuffer<f32>,
}

impl Scratch {
    fn new(cfg: &NemoChonkConfig, max_m: usize, max_seq: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let c = cfg.gdp_conv_channels();
        let gdp_out = cfg.gdp_out_dim();
        let topk = cfg.moe_num_experts_per_tok;
        let max_p = max_m * topk;
        let max_blocks = unsafe { ds_route_blocks(max_p as i32, cfg.moe_num_experts as i32, 64) } as usize;
        let mem_len = (cfg.moe_num_experts * MAX_MEMBERS as usize).max(max_blocks * 64);
        let single_mem: Vec<i32> = (0..EXL3_DECODE_MAX_M as i32).map(|r| r * 32).collect();
        let single_cnts: Vec<i32> = (0..=EXL3_DECODE_MAX_M as i32).collect();
        let dsa_scores_cap = ((max_seq.max(cfg.dsa_topk) + DSA_GRAPH_BUCKET - 1) / DSA_GRAPH_BUCKET) * DSA_GRAPH_BUCKET;
        Ok(Self {
            max_m,
            tokens: DeviceBuffer::zeroed(max_m)?,
            pos_dev: DeviceBuffer::zeroed(1)?,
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
            dsa_scores: DeviceBuffer::zeroed(max_m * dsa_scores_cap)?,
            dsa_topk_idx: DeviceBuffer::zeroed(max_m * cfg.dsa_topk)?,
            moe_logits: DeviceBuffer::zeroed(max_m * cfg.moe_num_experts)?,
            moe_ids: DeviceBuffer::zeroed(max_p)?,
            moe_wts: DeviceBuffer::zeroed(max_p)?,
            moe_z: DeviceBuffer::zeroed(max_m * cfg.moe_expert_latent_dim)?,
            moe_m: DeviceBuffer::zeroed(max_m * cfg.moe_expert_latent_dim)?,
            moe_m_norm: DeviceBuffer::zeroed(max_m * cfg.moe_expert_latent_dim)?,
            exl3_xh: DeviceBuffer::zeroed((max_m * cfg.intermediate_size).max(max_p * cfg.moe_expert_latent_dim))?,
            exl3_xd: DeviceBuffer::zeroed(max_p * cfg.moe_expert_hidden_dim)?,
            exl3_z: DeviceBuffer::zeroed(max_p * cfg.moe_expert_hidden_dim.max(cfg.vocab_size / 64))?,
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
            logits_f32: DeviceBuffer::zeroed(cfg.vocab_size)?,
            argmax_id: DeviceBuffer::zeroed(1)?,
            argmax_val: DeviceBuffer::zeroed(1)?,
        })
    }
}

pub struct NemoChonkEngine {
    pub cfg: NemoChonkConfig,
    pub weights: NemoChonkWeights,
    pub state: NemoChonkState,
    pub stream: Stream,
    pub use_cuda_graph: bool,
    scratch: Scratch,
    decode_graph_full: Option<GraphExec>,
    decode_graphs_dsa: HashMap<usize, GraphExec>,
}

impl NemoChonkEngine {
    pub fn new(cfg: NemoChonkConfig, weights: NemoChonkWeights, max_seq: usize, chunk_size: usize) -> Result<Self> {
        let stream = Stream::new()?;
        let state = NemoChonkState::new(&cfg, max_seq)?;
        let scratch = Scratch::new(&cfg, chunk_size.max(16), max_seq)?;
        Ok(Self {
            cfg,
            weights,
            state,
            stream,
            use_cuda_graph: true,
            scratch,
            decode_graph_full: None,
            decode_graphs_dsa: HashMap::new(),
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.state.reset(&self.stream)
    }

    fn exl3_dense(&self, w: &Exl3Linear, x: *const c_void, ldx: usize, out: *mut c_void, ldy: usize, rows: usize, out_bf16: bool) -> Result<()> {
        let st = self.stream.raw();
        unsafe {
            exl3m_dense_rot(x, ldx as i32, w.suh.raw(), self.scratch.exl3_xh.raw(), rows as i32, w.k as i32, 1, 1, st);
            if rows <= EXL3_DECODE_MAX_M {
                exl3m_grouped_cap(
                    self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                    w.ptr_table.raw(), w.ptr_table.raw(),
                    w.k2_table.raw(), w.k2_table.raw(),
                    self.scratch.exl3_single_uid.raw(),
                    self.scratch.exl3_single_cnts.ptr_at(rows),
                    self.scratch.exl3_single_mem.raw(),
                    self.scratch.exl3_z.raw(),
                    w.k as i32, w.n as i32, rows as i32, 1, MAX_MEMBERS,
                    1, 1, 1, 8, 4, -2, 2, w.k2, w.cb, rows as i32, st,
                );
                exl3m_dense_out(
                    self.scratch.exl3_z.raw(), w.svh.raw(), out,
                    rows as i32, w.n as i32, 1, 1, out_bf16 as i32, ldy as i32, st,
                );
            } else {
                exl3m_dense_prefill_fat(
                    self.scratch.exl3_xh.raw(), w.trellis.raw(), w.svh.raw(), out,
                    rows as i32, w.k as i32, w.n as i32, ldy as i32, w.k2, w.cb, out_bf16 as i32, st,
                );
            }
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_dense")
    }

    fn bf16_linear(&self, w: &Bf16Linear, x: *const c_void, rows: usize, y_bf16: *mut c_void, y_f32: *mut c_void) -> Result<()> {
        let st = self.stream.raw();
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
        let st = self.stream.raw();
        let slots = self.cfg.moe_num_experts_per_tok as i32;
        let e = bank.num_experts as i32;
        let p = (rows as i32) * slots;
        unsafe {
            exl3m_rot_in(
                self.scratch.moe_z.raw(), bank.latent_dim as i32, self.scratch.moe_ids.raw(),
                bank.up_suh.raw(), bank.up_suh.raw(),
                self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                rows as i32, bank.latent_dim as i32, slots, e, 1, st,
            );
            if p <= 64 {
                exl3m_group(
                    self.scratch.moe_ids.raw(), self.scratch.exl3_uids.raw(),
                    self.scratch.exl3_ucount.raw(), self.scratch.exl3_members.raw(),
                    rows as i32, slots, e, MAX_MEMBERS, st,
                );
                exl3m_grouped(
                    self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                    bank.up_ptrs.raw(), bank.up_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_uids.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), self.scratch.exl3_z.raw(),
                    bank.latent_dim as i32, bank.hidden_dim as i32, p, 1, MAX_MEMBERS,
                    slots, e, 1, 8, 4, -2, 2, bank.k2, bank.cb, st,
                );
                ck(nc_moe_up_clamped_relu2_rot_in(
                    st, self.scratch.exl3_z.raw(), self.scratch.moe_ids.raw(),
                    bank.up_svh.raw(), bank.dn_suh.raw(), self.scratch.exl3_xd.raw(),
                    p, bank.hidden_dim as i32, 1, self.cfg.activation_clamp_scale,
                ), "nc_moe_up_clamped_relu2_rot_in")?;
                exl3m_grouped(
                    self.scratch.exl3_xd.raw(), self.scratch.exl3_xd.raw(),
                    bank.dn_ptrs.raw(), bank.dn_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_uids.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), self.scratch.exl3_z.raw(),
                    bank.hidden_dim as i32, bank.latent_dim as i32, p, 1, MAX_MEMBERS,
                    slots, e, 1, 8, 4, -2, 2, bank.k2, bank.cb, st,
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
                    self.scratch.exl3_xh.raw(), self.scratch.exl3_xh.raw(),
                    bank.up_ptrs.raw(), bank.up_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_block_slot.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), self.scratch.exl3_z.raw(),
                    bank.latent_dim as i32, bank.hidden_dim as i32, p, slots, nb, 1,
                    bank.cb, bank.k2, st,
                );
                ck(nc_moe_up_clamped_relu2_rot_in(
                    st, self.scratch.exl3_z.raw(), self.scratch.moe_ids.raw(),
                    bank.up_svh.raw(), bank.dn_suh.raw(), self.scratch.exl3_xd.raw(),
                    p, bank.hidden_dim as i32, 1, self.cfg.activation_clamp_scale,
                ), "nc_moe_up_clamped_relu2_rot_in")?;
                exl3m_prefill_fat(
                    self.scratch.exl3_xd.raw(), self.scratch.exl3_xd.raw(),
                    bank.dn_ptrs.raw(), bank.dn_ptrs.raw(),
                    bank.k2_table.raw(), bank.k2_table.raw(),
                    self.scratch.exl3_block_slot.raw(), self.scratch.exl3_ucount.raw(),
                    self.scratch.exl3_members.raw(), self.scratch.exl3_z.raw(),
                    bank.hidden_dim as i32, bank.latent_dim as i32, p, slots, nb, 1,
                    bank.cb, bank.k2, st,
                );
            }
            exl3m_down_combine_bf(
                self.scratch.exl3_z.raw(), self.scratch.moe_ids.raw(), bank.dn_svh.raw(),
                self.scratch.moe_wts.raw(), std::ptr::null(), self.scratch.moe_m.raw(),
                rows as i32, p, bank.latent_dim as i32, 1, slots, e, st,
            );
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_moe_experts")
    }

    fn enqueue_forward_body(
        &self,
        m: usize,
        start_pos: usize,
        pos_dev: *const c_void,
        dsa_kv_cap: usize,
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
        ck(unsafe { nc_wide_begin_bf16(st, self.scratch.embed.raw(), self.scratch.r.raw(), m as i32, s, h as i32) }, "wide_begin")?;
        if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }

        for (bi, spec) in self.cfg.blocks.iter().enumerate() {
            let blk = &self.weights.blocks[bi];

            mark_start(&ev_a)?;
            if let FfnWeights::MoE(ref moe) = blk.ffn {
                ck(unsafe { nc_wide_read_rmsnorm_bf16(st, self.scratch.r.raw(), moe.sc_read_logit.raw(), moe.sc_norm.raw(), self.scratch.x_sc.raw(), m as i32, s, h as i32, eps) }, "wide_read_sc")?;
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
                    self.exl3_dense(&gdp.wq, self.scratch.x.raw(), h, self.scratch.gdp_qkv.ptr_at(0), c, m, true)?;
                    self.exl3_dense(&gdp.wk, self.scratch.x.raw(), h, self.scratch.gdp_qkv.ptr_at(q_dim), c, m, true)?;
                    self.exl3_dense(&gdp.wv, self.scratch.x.raw(), h, self.scratch.gdp_qkv.ptr_at(q_dim + k_dim), c, m, true)?;
                    self.exl3_dense(&gdp.wo_gate, self.scratch.x.raw(), h, self.scratch.gdp_gate.raw(), out_dim, m, true)?;
                    self.bf16_linear(&gdp.decay_beta, self.scratch.x.raw(), m, self.scratch.gdp_db.raw(), std::ptr::null_mut())?;
                    if let Some(p) = prof.as_deref_mut() { p.gdp_proj_ms += mark_end(&ev_a, &ev_b)?; }

                    let gstate = &self.state.gdp[spec.mixer_slot];
                    mark_start(&ev_a)?;
                    ck(unsafe { nc_gdp_conv1d_silu_bf16(st, self.scratch.gdp_qkv.raw(), c as i64, gdp.conv_weight.raw(), gstate.conv.raw(), self.scratch.gdp_y.raw(), m as i32, c as i32) }, "gdp_conv1d")?;
                    let (has_lb, lb) = match self.cfg.gdp_decay_lower_bound { Some(v) => (1, v), None => (0, 0.0) };
                    ck(unsafe { nc_gdp_decay_beta_f32(st, self.scratch.gdp_db.raw(), 0, gdp.a_log.raw(), gdp.dt_bias.raw(), self.scratch.gdp_g.raw(), self.scratch.gdp_beta.raw(), m as i32, self.cfg.gdp_n_v_heads as i32, self.cfg.gdp_num_householder as i32, has_lb, lb) }, "gdp_decay_beta")?;
                    if let Some(p) = prof.as_deref_mut() { p.gdp_conv_db_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    ck(unsafe { nc_gdp_recurrence_bf16(st, self.scratch.gdp_y.raw(), c as i64, self.scratch.gdp_g.raw(), self.scratch.gdp_beta.raw(), gstate.s.raw(), self.scratch.gdp_o.raw(), m as i32, self.cfg.gdp_n_v_heads as i32, self.cfg.gdp_v_head_dim as i32, self.cfg.gdp_num_householder as i32, q_dim as i32, k_dim as i32) }, "gdp_recurrence")?;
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
                    self.exl3_dense(&smqa.wq, self.scratch.x.raw(), h, self.scratch.smqa_q.raw(), q_dim, m, true)?;
                    self.exl3_dense(&smqa.wk, self.scratch.x.raw(), h, self.scratch.smqa_k.raw(), kv_dim, m, true)?;
                    self.exl3_dense(&smqa.wv, self.scratch.x.raw(), h, self.scratch.smqa_v.raw(), kv_dim, m, true)?;
                    if let Some(p) = prof.as_deref_mut() { p.smqa_proj_ms += mark_end(&ev_a, &ev_b)?; }

                    let sstate = &self.state.smqa[spec.mixer_slot];
                    mark_start(&ev_a)?;
                    self.bf16_linear(&smqa.idx_wk, self.scratch.x.raw(), m, self.scratch.dsa_k_raw.raw(), std::ptr::null_mut())?;
                    ck(unsafe { nc_layernorm_bf16(st, self.scratch.dsa_k_raw.raw(), smqa.idx_k_norm_w.raw(), smqa.idx_k_norm_b.raw(), self.scratch.dsa_k_norm.raw(), m as i32, self.cfg.dsa_head_dim as i32, self.cfg.dsa_norm_eps) }, "dsa_k_norm")?;
                    ck(unsafe { nc_dsa_write_k_fp8(st, self.scratch.dsa_k_norm.raw(), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), start_pos as i32, pos_dev, m as i32) }, "dsa_write_k")?;
                    ck(unsafe { nc_smqa_write_kv_fp8(st, self.scratch.smqa_k.raw(), self.scratch.smqa_v.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), start_pos as i32, pos_dev, m as i32) }, "smqa_write_kv")?;

                    let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                    let topk_ptr = if dsa_kv_cap == 0 {
                        std::ptr::null()
                    } else {
                        ck(unsafe { nc_layernorm_bf16(st, self.scratch.x.raw(), smqa.idx_q_in_w.raw(), smqa.idx_q_in_b.raw(), self.scratch.dsa_q_in.raw(), m as i32, h as i32, self.cfg.dsa_norm_eps) }, "dsa_q_in_norm")?;
                        self.bf16_linear(&smqa.idx_wq_b, self.scratch.dsa_q_in.raw(), m, self.scratch.dsa_q.raw(), std::ptr::null_mut())?;
                        self.bf16_linear(&smqa.idx_weights_proj, self.scratch.x.raw(), m, self.scratch.dsa_w.raw(), std::ptr::null_mut())?;
                        ck(unsafe { nc_dsa_scores_f32(st, self.scratch.dsa_q.raw(), self.scratch.dsa_w.raw(), sstate.dsa_k_cache.raw(), sstate.dsa_ks_cache.raw(), self.scratch.dsa_scores.raw(), m as i32, start_pos as i32, pos_dev, dsa_kv_cap as i32) }, "dsa_scores")?;
                        ck(unsafe { nc_dsa_topk_select_f32(st, self.scratch.dsa_scores.raw(), dsa_kv_cap as i64, m as i32, start_pos as i32, pos_dev, self.cfg.dsa_topk as i32, self.scratch.dsa_topk_idx.raw()) }, "dsa_topk_select")?;
                        self.scratch.dsa_topk_idx.raw() as *const c_void
                    };
                    if let Some(p) = prof.as_deref_mut() { p.smqa_dsa_ms += mark_end(&ev_a, &ev_b)?; }

                    mark_start(&ev_a)?;
                    if m <= EXL3_DECODE_MAX_M && self.cfg.num_attention_heads == 16 {
                        ck(unsafe { nc_smqa_attn_splitkv_bf16(st, self.scratch.smqa_q.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), topk_ptr, self.scratch.smqa_o.raw(), self.scratch.smqa_split_o.raw(), self.scratch.smqa_split_m.raw(), self.scratch.smqa_split_l.raw(), m as i32, start_pos as i32, pos_dev, self.cfg.dsa_topk as i32, SMQA_DECODE_SPLITS as i32, scale) }, "smqa_attn_splitkv")?;
                    } else {
                        ck(unsafe { nc_smqa_attn_bf16(st, self.scratch.smqa_q.raw(), sstate.k_cache_fp8.raw(), sstate.v_cache_fp8.raw(), sstate.ks_cache.raw(), sstate.vs_cache.raw(), topk_ptr, self.scratch.smqa_o.raw(), m as i32, start_pos as i32, pos_dev, self.cfg.num_attention_heads as i32, self.cfg.dsa_topk as i32, 1, scale) }, "smqa_attn")?;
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
                        let inter = self.cfg.intermediate_size;
                        self.exl3_dense(&d.w1, self.scratch.x.raw(), h, self.scratch.mlp_h.raw(), inter, m, true)?;
                        ck(unsafe { nc_clamped_relu2_bf16(st, self.scratch.mlp_h.raw(), self.scratch.mlp_h.raw(), (m * inter) as i64, self.cfg.activation_clamp_scale) }, "dense_relu2")?;
                        self.exl3_dense(&d.w2, self.scratch.mlp_h.raw(), inter, self.scratch.y.raw(), h, m, true)?;
                        if let Some(p) = prof.as_deref_mut() { p.dense_mlp_ms += mark_end(&ev_a, &ev_b)?; }
                    }
                    FfnWeights::MoE(moe) => {
                        let lat = self.cfg.moe_expert_latent_dim;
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

                        mark_start(&ev_a)?;
                        let sh_inter = self.cfg.moe_expert_hidden_dim;
                        self.exl3_dense(&moe.shared_w1, self.scratch.x.raw(), h, self.scratch.mlp_h.raw(), sh_inter, m, true)?;
                        ck(unsafe { nc_clamped_relu2_bf16(st, self.scratch.mlp_h.raw(), self.scratch.mlp_h.raw(), (m * sh_inter) as i64, self.cfg.activation_clamp_scale) }, "shared_relu2")?;
                        self.exl3_dense(&moe.shared_w2, self.scratch.mlp_h.raw(), sh_inter, self.scratch.y_sh.raw(), h, m, true)?;
                        ck(unsafe { nc_add_bf16(st, self.scratch.y.raw(), self.scratch.y_sh.raw(), self.scratch.y.raw(), (m * h) as i64) }, "moe_add_shared")?;
                        if let Some(p) = prof.as_deref_mut() { p.moe_shared_ms += mark_end(&ev_a, &ev_b)?; }
                    }
                    FfnWeights::None => {}
                }

                mark_start(&ev_a)?;
                ck(unsafe { nc_wide_write_bf16(st, self.scratch.r.raw(), self.scratch.y.raw(), ffn_conn.write_logit.raw(), ffn_conn.ret_logit.raw(), m as i32, s, h as i32, max_forget) }, "wide_write_ffn")?;
                if let Some(p) = prof.as_deref_mut() { p.embed_wide_ms += mark_end(&ev_a, &ev_b)?; }
            }
        }

        mark_start(&ev_a)?;
        let last_r = self.scratch.r.ptr_at((m - 1) * (self.cfg.wide_residual_streams * h));
        ck(unsafe { nc_wide_read_rmsnorm_bf16(st, last_r, self.weights.readout_logit.raw(), self.weights.final_norm.raw(), self.scratch.x.raw(), 1, s, h as i32, eps) }, "wide_readout")?;
        self.exl3_dense(&self.weights.lm_head, self.scratch.x.raw(), h, self.scratch.logits_f32.raw(), self.cfg.vocab_size, 1, false)?;
        ck(unsafe { nc_argmax_f32(st, self.scratch.logits_f32.raw(), self.cfg.vocab_size as i32, self.scratch.argmax_id.raw(), self.scratch.argmax_val.raw()) }, "argmax")?;
        if let Some(p) = prof.as_deref_mut() {
            p.lm_head_ms += mark_end(&ev_a, &ev_b)?;
            p.total_ms = p.embed_wide_ms + p.gdp_proj_ms + p.gdp_conv_db_ms + p.gdp_rec_ms
                + p.gdp_gate_norm_ms + p.smqa_proj_ms + p.smqa_dsa_ms + p.smqa_attn_ms
                + p.moe_router_proj_ms + p.moe_experts_ms + p.moe_shared_ms
                + p.dense_mlp_ms + p.lm_head_ms;
        }
        Ok(())
    }

    fn run_chunk_internal(&mut self, tokens: &[u32], prof: Option<&mut ProfileStats>) -> Result<()> {
        let m = tokens.len();
        if m == 0 || m > self.scratch.max_m {
            return Err(format!("invalid chunk size {m} (max {})", self.scratch.max_m).into());
        }
        if self.state.pos + m > self.state.cap {
            return Err(format!("sequence overflow: {} + {m} > cap {}", self.state.pos, self.state.cap).into());
        }
        let start_pos = self.state.pos;
        let kv_len = start_pos + m;
        let dsa_kv_cap = if kv_len <= self.cfg.dsa_topk { 0 } else { kv_len };

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.scratch.tokens.upload_async(0, &tok_i32, &self.stream)?;
        self.enqueue_forward_body(m, start_pos, std::ptr::null(), dsa_kv_cap, prof)?;
        self.state.pos += m;
        Ok(())
    }

    pub fn forward_chunk(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run_chunk_internal(tokens, None)?;
        self.stream.synchronize()?;
        Ok(self.scratch.logits_f32.download()?)
    }

    pub fn forward_chunk_argmax(&mut self, tokens: &[u32], prof: Option<&mut ProfileStats>) -> Result<(usize, f32)> {
        self.run_chunk_internal(tokens, prof)?;
        self.stream.synchronize()?;
        let id = self.scratch.argmax_id.download()?[0] as usize;
        let val = self.scratch.argmax_val.download()?[0];
        Ok((id, val))
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let chunk = self.scratch.max_m;
        let mut logits = Vec::new();
        for slice in tokens.chunks(chunk) {
            logits = self.forward_chunk(slice)?;
        }
        Ok(logits)
    }

    pub fn prefill_argmax(&mut self, tokens: &[u32], mut prof: Option<&mut ProfileStats>) -> Result<(usize, f32)> {
        let chunk = self.scratch.max_m;
        let mut out = (0usize, f32::NEG_INFINITY);
        for slice in tokens.chunks(chunk) {
            out = self.forward_chunk_argmax(slice, prof.as_deref_mut())?;
        }
        Ok(out)
    }

    pub fn decode_step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward_chunk(&[token])
    }

    pub fn decode_step_argmax(&mut self, token: u32, prof: Option<&mut ProfileStats>) -> Result<(usize, f32)> {
        if self.state.pos + 1 > self.state.cap {
            return Err(format!("sequence overflow: {} + 1 > cap {}", self.state.pos, self.state.cap).into());
        }
        if !self.use_cuda_graph || prof.is_some() {
            return self.forward_chunk_argmax(&[token], prof);
        }

        let start_pos = self.state.pos;
        let kv_len = start_pos + 1;
        self.scratch.tokens.upload_async(0, &[token as i32], &self.stream)?;
        self.scratch.pos_dev.upload_async(0, &[start_pos as i32], &self.stream)?;

        if kv_len <= self.cfg.dsa_topk {
            if self.decode_graph_full.is_none() {
                let pos_ptr = self.scratch.pos_dev.raw() as *const c_void;
                self.stream.begin_capture()?;
                let res = self.enqueue_forward_body(1, 0, pos_ptr, 0, None);
                let graph = self.stream.end_capture()?;
                res?;
                self.decode_graph_full = Some(graph);
            }
            self.decode_graph_full.as_ref().unwrap().launch(&self.stream)?;
        } else {
            let bucket = ((kv_len + DSA_GRAPH_BUCKET - 1) / DSA_GRAPH_BUCKET) * DSA_GRAPH_BUCKET;
            if !self.decode_graphs_dsa.contains_key(&bucket) {
                let pos_ptr = self.scratch.pos_dev.raw() as *const c_void;
                self.stream.begin_capture()?;
                let res = self.enqueue_forward_body(1, 0, pos_ptr, bucket, None);
                let graph = self.stream.end_capture()?;
                res?;
                self.decode_graphs_dsa.insert(bucket, graph);
            }
            self.decode_graphs_dsa.get(&bucket).unwrap().launch(&self.stream)?;
        }

        self.state.pos += 1;
        self.stream.synchronize()?;
        let id = self.scratch.argmax_id.download()?[0] as usize;
        let val = self.scratch.argmax_val.download()?[0];
        Ok((id, val))
    }
}
