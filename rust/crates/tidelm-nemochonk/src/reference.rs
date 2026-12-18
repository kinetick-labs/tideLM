//! Exact CPU reference implementations of NemoChonk ops + comprehensive host unit tests.
//!
//! Every equation matches TandemEngine v0.23.0 (`residual_wide.py`, `k_gdp.py`, `k_gdp/gdp.cu`,
//! `exl3_relu2.py`, `route_topk.py`, `index_dsa.py`, `attn_sparse_mqa.py`) down to BF16 rounding
//! boundaries.

/// Round an `f32` to IEEE bfloat16 (round-to-nearest-even) and back to `f32`.
#[inline]
pub fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        return x; // inf / nan
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Exact wide-residual read + RMSNorm for one token (`r` has shape `[S][H]`).
pub fn wide_read_rmsnorm(r: &[Vec<f32>], read_logit: &[f32], norm_w: &[f32], eps: f32) -> Vec<f32> {
    let s_count = r.len();
    let h_dim = norm_w.len();
    let factors: Vec<f32> = read_logit.iter().map(|&l| bf16_round(sigmoid(l))).collect();
    let mut x = vec![0.0f32; h_dim];
    let mut sq = 0.0f32;
    for h in 0..h_dim {
        let mut mix = 0.0f32;
        for s in 0..s_count {
            mix += factors[s] * bf16_round(r[s][h]);
        }
        let xb = bf16_round(mix);
        x[h] = xb;
        sq += xb * xb;
    }
    let inv_rms = 1.0 / (sq / (h_dim as f32) + eps).sqrt();
    (0..h_dim).map(|h| bf16_round(x[h] * inv_rms * bf16_round(norm_w[h]))).collect()
}

/// Exact wide-residual write + retention for one token (`r` has shape `[S][H]`, updated in-place).
pub fn wide_write(r: &mut [Vec<f32>], update: &[f32], write_logit: &[f32], ret_logit: &[f32], max_forget: f32) {
    for s in 0..r.len() {
        let w = 2.0 * sigmoid(write_logit[s]);
        let a = 1.0 - max_forget * sigmoid(-ret_logit[s]);
        for h in 0..update.len() {
            r[s][h] = bf16_round(bf16_round(r[s][h]) * a + bf16_round(update[h]) * w);
        }
    }
}

/// Exact clamped-ReLU^2 activation (`clamp_scale = 16.0`).
#[inline]
pub fn clamped_relu2(u: f32, clamp_scale: f32) -> f32 {
    if u <= 0.0 {
        return 0.0;
    }
    let clamped = bf16_round(clamp_scale * (u / clamp_scale).tanh());
    bf16_round(clamped * clamped)
}

/// Exact sigmoid + router_biases top-K router (`E = 512, K = 10, scale = 3.16`).
pub fn route_sigmoid_bias_topk(logits: &[f32], bias: &[f32], k: usize, routed_scale: f32) -> (Vec<usize>, Vec<f32>) {
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        let ka = scores[a] + bias[a];
        let kb = scores[b] + bias[b];
        kb.total_cmp(&ka).then_with(|| a.cmp(&b))
    });
    let ids: Vec<usize> = order.into_iter().take(k).collect();
    let sum: f32 = ids.iter().map(|&e| scores[e]).sum();
    let inv = if sum > 0.0 { routed_scale / sum } else { 0.0 };
    let wts: Vec<f32> = ids.iter().map(|&e| scores[e] * inv).collect();
    (ids, wts)
}

/// Exact GDP-3 decay & beta computation for one token.
pub fn gdp_decay_beta(decay_raw: &[f32], beta_raw: &[f32], a_log: &[f32], dt_bias: &[f32], lower_bound: Option<f32>) -> (Vec<f32>, Vec<f32>) {
    let g: Vec<f32> = (0..decay_raw.len()).map(|h| {
        let x = decay_raw[h] + dt_bias[h];
        let sp = if x > 20.0 { x } else { x.min(20.0).exp().ln_1p() };
        let mut val = -a_log[h].exp() * sp;
        if let Some(lb) = lower_bound {
            if val < lb { val = lb; }
        }
        val
    }).collect();
    let beta: Vec<f32> = beta_raw.iter().map(|&b| sigmoid(b)).collect();
    (g, beta)
}

/// Exact single-head K_h-step Householder GDP recurrence for one token.
/// `state`: `[dv][dk]` FP32 updated in-place.
pub fn gdp_recurrence_head_step(
    q_raw: &[f32],       // [dk]
    k_raw: &[&[f32]],    // [k_h][dk]
    v_raw: &[&[f32]],    // [k_h][dv]
    g: f32,
    beta: &[f32],        // [k_h]
    state: &mut [Vec<f32>], // [dv][dk]
) -> Vec<f32> {
    let dv = state.len();
    let dk = q_raw.len();
    let eg = g.exp();
    for v in 0..dv {
        for k in 0..dk {
            state[v][k] *= eg;
        }
    }
    for kh in 0..k_raw.len() {
        let sq: f32 = k_raw[kh].iter().map(|&x| x * x).sum();
        let inv = 1.0 / (sq + 1e-6).sqrt();
        let kn: Vec<f32> = k_raw[kh].iter().map(|&x| x * inv).collect();
        for v in 0..dv {
            let dot: f32 = (0..dk).map(|k| state[v][k] * kn[k]).sum();
            let delta = (v_raw[kh][v] - dot) * beta[kh];
            for k in 0..dk {
                state[v][k] += delta * kn[k];
            }
        }
    }
    let qsq: f32 = q_raw.iter().map(|&x| x * x).sum();
    let qinv = (1.0 / (qsq + 1e-6).sqrt()) / (dk as f32).sqrt();
    let qn: Vec<f32> = q_raw.iter().map(|&x| x * qinv).collect();
    (0..dv).map(|v| bf16_round((0..dk).map(|k| state[v][k] * qn[k]).sum())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{detect_nemochonk, parse_config_value, parse_hybrid_layer_pattern, FfnKind, MixerKind};
    use crate::pack::{k2_from_trellis_width, parse_experts_pack_json, verify_mul1_bytes, MUL1_EXPECTED};
    use std::path::Path;

    const NEMOCHONK_PATTERN: &str =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    #[test]
    fn hybrid_pattern_parses_40_blocks_with_megatron_indices() {
        let blocks = parse_hybrid_layer_pattern(NEMOCHONK_PATTERN, true).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(), 32);
        assert_eq!(blocks.iter().filter(|b| b.mixer == MixerKind::SparseMqa).count(), 8);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::MoE).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 8);

        // Block 0: M- -> mixer_sublayer=0, ffn_sublayer=Some(1)
        assert_eq!(blocks[0].mixer_sublayer, 0);
        assert_eq!(blocks[0].ffn_sublayer, Some(1));
        // Block 2: M (no FFN) -> mixer_sublayer=4, ffn_sublayer=None
        assert_eq!(blocks[2].mixer_sublayer, 4);
        assert_eq!(blocks[2].ffn_sublayer, None);
        // Block 3: *E (shortcut MoE) -> mixer_sublayer=5, ffn_sublayer=Some(5)
        assert_eq!(blocks[3].mixer, MixerKind::SparseMqa);
        assert_eq!(blocks[3].ffn, FfnKind::MoE);
        assert_eq!(blocks[3].mixer_sublayer, 5);
        assert_eq!(blocks[3].ffn_sublayer, Some(5));
        // Block 39: M- -> mixer_sublayer=70, ffn_sublayer=Some(71)
        assert_eq!(blocks[39].mixer_sublayer, 70);
        assert_eq!(blocks[39].ffn_sublayer, Some(71));
    }

    #[test]
    fn exl3_mul1_and_k2_validation() {
        // Valid I32 and I64 markers for 0x83dcd12d
        assert_eq!(verify_mul1_bytes("t.mul1", &MUL1_EXPECTED.to_le_bytes()).unwrap(), MUL1_EXPECTED);
        assert_eq!(verify_mul1_bytes("mul1", &(MUL1_EXPECTED as u64).to_le_bytes()).unwrap(), MUL1_EXPECTED);
        // Mismatched pack.json marker 0x94d049bb MUST be rejected if ever seen in a tensor
        assert!(verify_mul1_bytes("bad.mul1", &0x94d049bbu32.to_le_bytes()).is_err());

        // Trellis widths: 3.0b -> 48 (K2=6), 3.5b -> 56 (K2=7), 4.0b -> 64 (K2=8), 5.0b -> 80 (K2=10), 6.0b -> 96 (K2=12)
        assert_eq!(k2_from_trellis_width(48).unwrap(), 6);
        assert_eq!(k2_from_trellis_width(56).unwrap(), 7);
        assert_eq!(k2_from_trellis_width(64).unwrap(), 8);
        assert_eq!(k2_from_trellis_width(80).unwrap(), 10);
        assert_eq!(k2_from_trellis_width(96).unwrap(), 12);
        assert!(k2_from_trellis_width(50).is_err());
    }

    #[test]
    fn wide_residual_math_exact() {
        let mut r = vec![vec![1.0, -2.0, 0.5, 4.0]; 3];
        let read_l = [0.0f32, 0.0, 0.0]; // sigmoid(0) = 0.5
        let norm_w = [1.0f32; 4];
        let out = wide_read_rmsnorm(&r, &read_l, &norm_w, 1e-5);
        // mix = 1.5 * [1, -2, 0.5, 4], RMS = 1.5 * sqrt((1 + 4 + 0.25 + 16)/4) = 1.5 * sqrt(5.3125)
        let expected_rms = (1.5f32 * 1.5 * 5.3125 + 1e-5).sqrt();
        assert!((out[0] - 1.5 / expected_rms).abs() < 1e-2);
        assert!((out[1] + 3.0 / expected_rms).abs() < 1e-2);

        let update = [0.5f32, -0.5, 1.0, 0.0];
        let write_l = [0.0f32, 0.0, 0.0]; // w = 2 * 0.5 = 1.0
        let ret_l = [0.0f32, 0.0, 0.0];   // a = 1 - 0.1 * 0.5 = 0.95
        wide_write(&mut r, &update, &write_l, &ret_l, 0.1);
        assert!((r[0][0] - (1.0 * 0.95 + 0.5)).abs() < 1e-2);
        assert!((r[2][2] - (0.5 * 0.95 + 1.0)).abs() < 1e-2);
    }

    #[test]
    fn clamped_relu2_and_router_math() {
        assert_eq!(clamped_relu2(-3.0, 16.0), 0.0);
        assert_eq!(clamped_relu2(0.0, 16.0), 0.0);
        // Small positive x: tanh(x/16)*16 ~ x -> x^2
        assert!((clamped_relu2(1.0, 16.0) - 1.0).abs() < 0.02);
        // Large positive x: clamped to 16^2 = 256
        assert!((clamped_relu2(1000.0, 16.0) - 256.0).abs() < 1.0);

        let mut logits = vec![-2.0f32; 512];
        let mut bias = vec![0.0f32; 512];
        for i in 0..10 {
            logits[i * 17] = 1.0 + (i as f32) * 0.1;
        }
        // Bias can promote expert 500 even if its logit is slightly lower
        bias[500] = 0.95;
        let (ids, wts) = route_sigmoid_bias_topk(&logits, &bias, 10, 3.16);
        assert_eq!(ids.len(), 10);
        assert!(ids.contains(&500));
        let sum: f32 = wts.iter().sum();
        assert!((sum - 3.16).abs() < 1e-4, "routed weight sum should equal routed_scale=3.16, got {sum}");
    }

    #[test]
    fn gdp3_householder_recurrence_matches_analytical() {
        // 3 orthogonal unit keys with beta = 1.0, decay g = 0 -> state stores exact outer products sum_j v_j k_j^T
        let dk = 128;
        let dv = 64;
        let mut state = vec![vec![0.0f32; dk]; dv];
        let mut k0 = vec![0.0f32; dk]; k0[0] = 1.0;
        let mut k1 = vec![0.0f32; dk]; k1[1] = 1.0;
        let mut k2 = vec![0.0f32; dk]; k2[2] = 1.0;
        let v0 = vec![1.0f32; dv];
        let v1 = vec![2.0f32; dv];
        let v2 = vec![3.0f32; dv];
        let mut q = vec![0.0f32; dk]; q[1] = 1.0;
        let out = gdp_recurrence_head_step(&q, &[&k0, &k1, &k2], &[&v0, &v1, &v2], 0.0, &[1.0, 1.0, 1.0], &mut state);
        // Expected output = (v1 / sqrt(128))
        let expected = 2.0 / (dk as f32).sqrt();
        assert!((out[0] - expected).abs() < 1e-2, "got {}, expected {expected}", out[0]);

        // Decay check: negative g shrinks state
        let (g, b) = gdp_decay_beta(&[0.0], &[0.0, 1.0, -1.0], &[0.0], &[0.0], None);
        assert!(g[0] < 0.0);
        assert!((b[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn real_nemochonk_config_and_pack_fixtures_if_present() {
        let cfg_path = Path::new("/workspace/nemochonk-port/config.json");
        if cfg_path.is_file() {
            let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(cfg_path).unwrap()).unwrap();
            assert!(detect_nemochonk(&raw));
            let cfg = parse_config_value(&raw).unwrap();
            assert_eq!(cfg.num_blocks(), 40);
            assert_eq!(cfg.hidden_size, 3072);
            assert_eq!(cfg.vocab_size, 262144);
            assert_eq!(cfg.num_gdp_layers, 32);
            assert_eq!(cfg.num_smqa_layers, 8);
            assert_eq!(cfg.num_moe_layers, 28);
            assert_eq!(cfg.num_dense_layers, 4);
            assert_eq!(cfg.gdp_conv_channels(), 16896);
            assert_eq!(cfg.gdp_out_dim(), 1536);
        }
        let pack_path = Path::new("/workspace/nemochonk-port/experts_exl3_pack.json");
        if pack_path.is_file() {
            let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(pack_path).unwrap()).unwrap();
            let shards = parse_experts_pack_json(&raw, Path::new("/tmp/experts_exl3")).unwrap();
            assert_eq!(shards.len(), 28);
            assert_eq!(shards[&3].rate_bpw, 3.5);
            assert_eq!(shards[&8].rate_bpw, 3.0);
        }
    }
}
