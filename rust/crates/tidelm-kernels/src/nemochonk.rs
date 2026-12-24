//! FFI to cuda/nemochonk.cu -- NemoChonk (Mistral 5 hybrid: 3-stream wide residual, GDP-3
//! linear attention, DSA lightning indexer + Sparse MQA, clamped-ReLU^2 Shortcut LatentMoE).
//!
//! Every launcher takes stream first, returns cudaGetLastError() as c_int, and is CUDA-graph
//! capturable.

use crate::CudaStream;
use std::os::raw::{c_int, c_void};

extern "C" {
    pub fn nc_set_pdl(on: c_int) -> c_int;
    pub fn nc_embed_gather_bf16(stream: CudaStream, table: *const c_void, tokens: *const c_void, out: *mut c_void, m: c_int, h: c_int) -> c_int;
    pub fn nc_wide_begin_bf16(stream: CudaStream, embed: *const c_void, r: *mut c_void, m: c_int, s: c_int, h: c_int) -> c_int;
    pub fn nc_wide_read_rmsnorm_bf16(stream: CudaStream, r: *const c_void, read_logit: *const c_void, norm_w: *const c_void, out: *mut c_void, m: c_int, s: c_int, h: c_int, eps: f32) -> c_int;
    pub fn nc_wide_write_bf16(stream: CudaStream, r: *mut c_void, update: *const c_void, write_logit: *const c_void, ret_logit: *const c_void, m: c_int, s: c_int, h: c_int, max_forget: f32) -> c_int;
    pub fn nc_wide_write_add_bf16(stream: CudaStream, r: *mut c_void, update: *const c_void, update2: *const c_void, write_logit: *const c_void, ret_logit: *const c_void, m: c_int, s: c_int, h: c_int, max_forget: f32) -> c_int;
    pub fn nc_gdp_conv1d_silu_bf16(stream: CudaStream, x: *const c_void, ldx: i64, w: *const c_void, state: *mut c_void, y: *mut c_void, t: c_int, c: c_int) -> c_int;
    pub fn nc_gdp_decay_beta_f32(stream: CudaStream, db: *const c_void, db_is_f32: c_int, a_log: *const c_void, dt_bias: *const c_void, g_out: *mut c_void, b_out: *mut c_void, m: c_int, h: c_int, k_h: c_int, has_lb: c_int, lower_bound: f32) -> c_int;
    pub fn nc_gdp_recurrence_bf16(stream: CudaStream, y: *const c_void, ldy: i64, g: *const c_void, beta: *const c_void, s: *mut c_void, out: *mut c_void, t: c_int, h: c_int, dv: c_int, k_h: c_int, q_dim: c_int, k_dim: c_int) -> c_int;
    pub fn nc_gdp_gate_rmsnorm_bf16(stream: CudaStream, o: *const c_void, z: *const c_void, ldz: i64, w: *const c_void, out: *mut c_void, m: c_int, d: c_int, g: c_int, eps: f32) -> c_int;
    pub fn nc_layernorm_bf16(stream: CudaStream, x: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void, m: c_int, d: c_int, eps: f32) -> c_int;
    pub fn nc_dsa_write_k_fp8(stream: CudaStream, k_in: *const c_void, k_cache: *mut c_void, ks_cache: *mut c_void, page_table: *const c_void, start_pos: c_int, pos_dev: *const c_void, m: c_int) -> c_int;
    pub fn nc_dsa_scores_f32(stream: CudaStream, q: *const c_void, w: *const c_void, k_cache: *const c_void, ks_cache: *const c_void, page_table: *const c_void, scores_out: *mut c_void, m: c_int, start_pos: c_int, pos_dev: *const c_void, max_kv: c_int) -> c_int;
    pub fn nc_dsa_topk_select_f32(stream: CudaStream, scores: *const c_void, ld_scores: i64, m: c_int, start_pos: c_int, pos_dev: *const c_void, k: c_int, out_idx: *mut c_void) -> c_int;
    pub fn nc_dsa_topk_select_f32_ws(stream: CudaStream, scores: *const c_void, ld_scores: i64, m: c_int, start_pos: c_int, pos_dev: *const c_void, k: c_int, out_idx: *mut c_void, ws: *mut c_void) -> c_int;
    pub fn nc_smqa_write_kv_bf16(stream: CudaStream, k: *const c_void, v: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: c_int, m: c_int) -> c_int;
    pub fn nc_smqa_write_kv_fp8(stream: CudaStream, k: *const c_void, v: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, ks_cache: *mut c_void, vs_cache: *mut c_void, page_table: *const c_void, start_pos: c_int, pos_dev: *const c_void, m: c_int) -> c_int;
    pub fn nc_smqa_attn_bf16(stream: CudaStream, q: *const c_void, k_cache: *const c_void, v_cache: *const c_void, ks_cache: *const c_void, vs_cache: *const c_void, topk_idx: *const c_void, page_table: *const c_void, out: *mut c_void, m: c_int, start_pos: c_int, pos_dev: *const c_void, h: c_int, topk: c_int, fp8: c_int, scale: f32) -> c_int;
    pub fn nc_smqa_attn_splitkv_bf16(stream: CudaStream, q: *const c_void, k_cache: *const c_void, v_cache: *const c_void, ks_cache: *const c_void, vs_cache: *const c_void, topk_idx: *const c_void, page_table: *const c_void, out: *mut c_void, split_o: *mut c_void, split_m: *mut c_void, split_l: *mut c_void, m: c_int, start_pos: c_int, pos_dev: *const c_void, topk: c_int, num_splits: c_int, scale: f32) -> c_int;
    pub fn nc_gdp_conv1d_silu_snap_bf16(stream: CudaStream, x: *const c_void, ldx: i64, w: *const c_void, state: *mut c_void, y: *mut c_void, state_snaps: *mut c_void, snap_stride: i64, t: c_int, c: c_int) -> c_int;
    pub fn nc_gdp_recurrence_snap_bf16(stream: CudaStream, y: *const c_void, ldy: i64, g: *const c_void, beta: *const c_void, s: *mut c_void, out: *mut c_void, s_snaps: *mut c_void, snap_stride: i64, t: c_int, h: c_int, dv: c_int, k_h: c_int, q_dim: c_int, k_dim: c_int) -> c_int;
    pub fn nc_mtp_concat_norm_bf16(stream: CudaStream, embed_table: *const c_void, token_ids: *const c_void, h_in: *const c_void, norm_e: *const c_void, norm_h: *const c_void, out_2h: *mut c_void, m: c_int, h: c_int, eps: f32) -> c_int;
    pub fn nc_mxfp4_moe_w1_relu2_bf16(stream: CudaStream, x_768: *const c_void, w1_all: *const c_void, s1_all: *const c_void, ids: *const c_void, out_4096: *mut c_void, m: c_int, slots: c_int, clamp_scale: f32) -> c_int;
    pub fn nc_mxfp4_moe_w2_combine_bf16(stream: CudaStream, h_4096: *const c_void, w2_all: *const c_void, s2_all: *const c_void, ids: *const c_void, wts: *const c_void, out_768: *mut c_void, m: c_int, slots: c_int) -> c_int;
    pub fn nc_nvfp4_gemv_f32(stream: CudaStream, x: *const c_void, w_u8: *const c_void, scale_fp8: *const c_void, scale2: f32, out_f32: *mut c_void, m: c_int, n: c_int, k: c_int) -> c_int;
    pub fn nc_argmax_f32_batched(stream: CudaStream, logits_f32: *const c_void, m: c_int, v: c_int, idx_map: *const c_void, out_idx: *mut c_void, out_val: *mut c_void) -> c_int;
    pub fn nc_argmax_f32(stream: CudaStream, logits_f32: *const c_void, v: c_int, out_idx: *mut c_void, out_val: *mut c_void) -> c_int;
    pub fn nc_clamped_relu2_bf16(stream: CudaStream, input: *const c_void, out: *mut c_void, n: i64, clamp_scale: f32) -> c_int;
    pub fn nc_route_sigmoid_bias_topk(stream: CudaStream, logits: *const c_void, logits_is_f32: c_int, bias: *const c_void, ids_out: *mut c_void, wts_out: *mut c_void, m: c_int, e: c_int, k: c_int, routed_scale: f32) -> c_int;
    pub fn nc_moe_up_clamped_relu2_rot_in(stream: CudaStream, z: *const c_void, pick: *const c_void, up_svh: *const c_void, dn_suh: *const c_void, xd: *mut c_void, p: c_int, n: c_int, sk: c_int, clamp_scale: f32) -> c_int;
    pub fn nc_exl3_dense_out_relu2_rot(stream: CudaStream, z: *const c_void, w1_svh: *const c_void, w2_suh: *const c_void, out_xh: *mut c_void, rows: c_int, n: c_int, sk: c_int, clamp_scale: f32) -> c_int;
    pub fn nc_rmsnorm_bf16(stream: CudaStream, x: *const c_void, w: *const c_void, out: *mut c_void, m: c_int, d: c_int, eps: f32) -> c_int;
    pub fn nc_add_bf16(stream: CudaStream, a: *const c_void, b: *const c_void, out: *mut c_void, n: i64) -> c_int;

    pub fn nc_mtp_init_step0(
        stream: *mut c_void,
        h_last: *const c_void,
        mtp_h_in: *mut c_void,
        mtp_tok: *const c_void,
        verify_tokens: *mut c_void,
        H: c_int,
    ) -> c_int;

    pub fn nc_mtp_chain_step(
        stream: *mut c_void,
        draft_id: *const c_void,
        mtp_tok: *mut c_void,
        verify_tokens: *mut c_void,
        mtp_pos_dev: *mut c_void,
        mtp_h_out: *const c_void,
        mtp_h_in: *mut c_void,
        step_idx: c_int,
        copy_h: c_int,
        H: c_int,
    ) -> c_int;
    pub fn nc_vision_rope2d_bf16(stream: CudaStream, q: *mut c_void, k: *mut c_void, h_grid: c_int, w_grid: c_int, num_heads: c_int, head_dim: c_int, rope_theta: f32) -> c_int;
    pub fn nc_vision_attn_bf16(stream: CudaStream, q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, n: c_int, h: c_int, scale: f32) -> c_int;
    pub fn nc_vision_swiglu_bf16(stream: CudaStream, gate: *const c_void, up: *const c_void, out: *mut c_void, n: i64) -> c_int;
    pub fn nc_vision_patch_merge_bf16(stream: CudaStream, inp: *const c_void, out: *mut c_void, h_grid: c_int, w_grid: c_int, d: c_int) -> c_int;
    pub fn nc_vision_gelu_tanh_bf16(stream: CudaStream, x: *mut c_void, n: i64) -> c_int;
    pub fn nc_add_residual_bf16(stream: CudaStream, dst: *mut c_void, src: *const c_void, n: i64) -> c_int;
    pub fn nc_mtp_pack_round_out(stream: CudaStream, tokens: *const c_void, verify_ids: *const c_void, verify_vals: *const c_void, pack_out: *mut c_void, verify_m: c_int) -> c_int;
    pub fn nc_sample_topp_f32_batched(stream: CudaStream, logits: *const c_void, m: c_int, v: c_int, temps: *const c_void, top_ps: *const c_void, seeds: *const c_void, out_ids: *mut c_void) -> c_int;
    /// Canonical sampler (one law: temperature, top_k, top_p, min_p; no implicit cap), one row a block.
    pub fn nc_canon_sample_rows(stream: CudaStream, logits: *const c_void, rows: c_int, v: c_int, temps: *const c_void, top_ps: *const c_void, top_ks: *const c_void, min_ps: *const c_void, seeds: *const c_void, out_ids: *mut c_void) -> c_int;
    /// Speculative acceptance on the GPU (greedy prefix match or lossless rejection sampling under the
    /// canonical law); packs [acc, token, logit_bits, draft[steps], draft_logit_bits[steps]] into `out`.
    pub fn nc_spec_accept(stream: CudaStream, logits: *const c_void, v: c_int, steps: c_int, draft: *const c_void, cand_ids: *const c_void, q_probs: *const c_void, k: c_int, stats: *mut c_void, t: f32, top_k: c_int, top_p: f32, min_p: f32, seed: u64, greedy: c_int, argmax_ids: *const c_void, argmax_vals: *const c_void, out: *mut c_void) -> c_int;
    pub fn nc_wide_readout_tap_bf16(stream: CudaStream, r: *const c_void, read_logit: *const c_void, out_taps: *mut c_void, m: c_int, s: c_int, h: c_int, num_taps: c_int, tap_slot: c_int, mode: c_int) -> c_int;
    pub fn nc_wide_read_rmsnorm_tap_bf16(stream: CudaStream, r: *const c_void, read_logit: *const c_void, norm_w: *const c_void, out_taps: *mut c_void, m: c_int, s: c_int, h: c_int, eps: f32, num_taps: c_int, tap_slot: c_int) -> c_int;
}
