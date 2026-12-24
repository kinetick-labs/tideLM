//! Apply an opt-in `--trunk-overlay` to loaded NemoChonk weights, with shape validation and
//! an active-bytes-per-token report before / after. Never called when the flag is absent.

use std::collections::BTreeMap;
use std::path::Path;
use tidelm_cuda::DeviceBuffer;
use tidelm_model::safetensors::Shard;

use crate::config::{FfnKind, MixerKind, NemoChonkConfig};
use crate::overlay::{open_overlay, NativeAttn, OverlayFormat, OverlayMatrix, OverlayTarget, TrunkOverlay};
use crate::weights::{Exl3Linear, FfnWeights, MixerWeights, NemoChonkWeights};
use crate::Result;

fn up(m: &OverlayMatrix) -> Result<Exl3Linear> {
    Exl3Linear::from_host(m.k, m.n, m.k2, &m.trellis, &m.suh, &m.svh)
}

fn free() -> Result<Exl3Linear> {
    // Placeholder replacing a projection the fused overlay supersedes (releases its memory).
    Ok(Exl3Linear {
        k: 0, n: 0, k2: 0, cb: 0,
        trellis: DeviceBuffer::from_slice(&[0u16])?,
        suh: DeviceBuffer::from_slice(&[0u16])?,
        svh: DeviceBuffer::from_slice(&[0u16])?,
        ptr_table: DeviceBuffer::from_slice(&[0i64])?,
        k2_table: DeviceBuffer::from_slice(&[0i32])?,
    })
}

fn expect_shape(name: &str, m: &OverlayMatrix, k: usize, n: usize) -> Result<()> {
    if m.k != k || m.n != n {
        return Err(format!("trunk overlay {name} ({}): shape K={} N={} does not match the model K={k} N={n}", m.name, m.k, m.n).into());
    }
    Ok(())
}

/// Replace `dst` by the overlay matrix after checking the shape against `dst`.
fn replace(dst: &mut Exl3Linear, m: &OverlayMatrix, log: &mut Vec<String>, label: &str) -> Result<()> {
    expect_shape(label, m, dst.k, dst.n)?;
    let before = (dst.device_bytes(), dst.k2);
    *dst = up(m)?;
    log.push(format!("  {label}: K={} N={} K2 {} -> {} ({:.1} -> {:.1} MiB)", m.k, m.n, before.1, m.k2,
        before.0 as f64 / 1048576.0, dst.device_bytes() as f64 / 1048576.0));
    Ok(())
}

/// Active bytes read per decoded token (weights only), split by category.
#[derive(Debug, Default, Clone)]
pub struct ActiveBytes {
    pub gdp_attn: usize,
    pub smqa_attn: usize,
    pub dense_mlp: usize,
    pub shared_experts: usize,
    pub latent_proj: usize,
    pub routed_experts: usize,
    pub trunk_bf16: usize,
    pub lm_head: usize,
}

impl ActiveBytes {
    pub fn total(&self) -> usize {
        self.gdp_attn + self.smqa_attn + self.dense_mlp + self.shared_experts + self.latent_proj
            + self.routed_experts + self.trunk_bf16 + self.lm_head
    }
}

fn bf16_bytes(w: &crate::weights::Bf16Linear) -> usize { 2 * w.w.len() }

pub fn active_bytes(w: &NemoChonkWeights, cfg: &NemoChonkConfig, trunk: &Shard) -> ActiveBytes {
    let mut a = ActiveBytes::default();
    for blk in &w.blocks {
        match &blk.mixer {
            MixerWeights::Gdp(g) => {
                a.gdp_attn += match &g.qkvz_fused {
                    Some(f) => f.device_bytes(),
                    None => g.wq.device_bytes() + g.wk.device_bytes() + g.wv.device_bytes() + g.wo_gate.device_bytes(),
                } + g.wo.device_bytes();
                a.trunk_bf16 += 2 * (g.conv_weight.len() + g.decay_beta.w.len() + g.a_log.len() + g.dt_bias.len() + g.o_norm.len());
            }
            MixerWeights::SparseMqa(s) => {
                a.smqa_attn += match &s.qkv_fused {
                    Some(f) => f.device_bytes(),
                    None => s.wq.device_bytes() + s.wk.device_bytes() + s.wv.device_bytes(),
                } + s.wo.device_bytes();
                a.trunk_bf16 += 2 * (s.idx_q_in_w.len() + s.idx_q_in_b.len() + s.idx_k_norm_w.len() + s.idx_k_norm_b.len())
                    + bf16_bytes(&s.idx_wq_b) + bf16_bytes(&s.idx_wk) + bf16_bytes(&s.idx_weights_proj);
            }
        }
        for c in std::iter::once(&blk.mixer_conn).chain(blk.ffn_conn.iter()) {
            a.trunk_bf16 += 2 * (c.read_logit.len() + c.write_logit.len() + c.ret_logit.len() + c.norm.len());
        }
        match &blk.ffn {
            FfnWeights::Dense(d) => a.dense_mlp += d.w1.device_bytes() + d.w2.device_bytes(),
            FfnWeights::MoE(m) => {
                a.shared_experts += m.shared_w1.device_bytes() + m.shared_w2.device_bytes();
                a.latent_proj += m.down_proj.device_bytes() + m.up_proj.device_bytes();
                let e = m.bank.num_experts.max(1);
                let per_expert = 2 * (m.bank.up_trellis.len() + m.bank.up_suh.len() + m.bank.up_svh.len()
                    + m.bank.dn_trellis.len() + m.bank.dn_suh.len() + m.bank.dn_svh.len()) / e;
                a.routed_experts += per_expert * cfg.moe_num_experts_per_tok;
                a.trunk_bf16 += bf16_bytes(&m.gate) + 4 * m.router_bias.len()
                    + 2 * (m.sc_read_logit.len() + m.sc_norm.len() + m.latent_norm.len());
            }
            FfnWeights::None => {}
        }
    }
    a.trunk_bf16 += 2 * (w.readout_logit.len() + w.final_norm.len());
    a.lm_head = w.lm_head.device_bytes();
    let _ = trunk;
    a
}

fn gb(x: usize) -> f64 { x as f64 / 1e9 }

pub fn report(label: &str, a: &ActiveBytes) {
    let t = a.total();
    eprintln!("[trunk-overlay] active weight bytes / token ({label}): total {:.3} GB ({:.3} GiB)", gb(t), t as f64 / 1073741824.0);
    for (n, v) in [
        ("GDP attention (32)", a.gdp_attn), ("Sparse-MQA attention (8)", a.smqa_attn),
        ("dense MLP (4)", a.dense_mlp), ("shared experts (28)", a.shared_experts),
        ("latent down/up proj (28)", a.latent_proj), ("routed experts (top-k)", a.routed_experts),
        ("BF16 trunk (decay/beta, conv, indexer, routers, norms)", a.trunk_bf16), ("lm_head", a.lm_head),
    ] {
        eprintln!("[trunk-overlay]   {n:<54} {:.3} GB  {:5.1}%", gb(v), 100.0 * v as f64 / t as f64);
    }
}

pub fn apply_trunk_overlay(w: &mut NemoChonkWeights, cfg: &NemoChonkConfig, trunk: &Shard, path: &Path) -> Result<()> {
    let mut mixer_map = BTreeMap::new();
    let mut ffn_map = BTreeMap::new();
    for s in &cfg.blocks {
        mixer_map.insert(s.mixer_sublayer, s.block_idx);
        if let Some(f) = s.ffn_sublayer {
            ffn_map.insert(f, s.block_idx);
        }
    }
    let ov: TrunkOverlay = open_overlay(path, &(mixer_map, ffn_map))?;
    let before = active_bytes(w, cfg, trunk);
    eprintln!("[trunk-overlay] OPT-IN overlay {} ({:?}, {} tensors) - default lossless weights are replaced only for the tensors it holds",
        ov.path.display(), ov.format, ov.entries.len());
    if let Some(m) = ov.meta.as_object() {
        eprintln!("[trunk-overlay] metadata: {}", serde_json::to_string(m).unwrap_or_default());
    }
    report("before", &before);

    let h = cfg.hidden_size;
    let mut log = Vec::new();
    let mut used: Vec<OverlayTarget> = Vec::new();
    let mut skipped_mtp = 0usize;
    let mut native_used: Vec<String> = Vec::new();
    let native = ov.format == OverlayFormat::NativeSafetensors;

    for (bi, spec) in cfg.blocks.iter().enumerate() {
        let blk = &mut w.blocks[bi];
        match (&mut blk.mixer, spec.mixer) {
            (MixerWeights::Gdp(g), MixerKind::Gdp) => {
                if native {
                    for (which, dst) in [("wq", &mut g.wq), ("wk", &mut g.wk), ("wv", &mut g.wv), ("wo_gate", &mut g.wo_gate)] {
                        if let Some(m) = NativeAttn::lookup(&ov, bi, which) {
                            replace(dst, m, &mut log, &format!("blk.{bi}.gdp.{which}"))?;
                            native_used.push(format!("attn:{bi}:{which}"));
                        }
                    }
                } else if let Some(m) = ov.entries.get(&OverlayTarget::GdpQkvz(bi)) {
                    let c = cfg.gdp_conv_channels();
                    let parts = g.wq.n + g.wk.n + g.wv.n;
                    if parts != c {
                        return Err(format!("blk.{bi}: GDP q|k|v widths {parts} != conv channels {c}").into());
                    }
                    expect_shape(&format!("blk.{bi}.gdp_qkvz"), m, h, c + g.wo_gate.n)?;
                    let old = g.wq.device_bytes() + g.wk.device_bytes() + g.wv.device_bytes() + g.wo_gate.device_bytes();
                    g.qkvz_fused = Some(up(m)?);
                    g.wq = free()?; g.wk = free()?; g.wv = free()?; g.wo_gate = free()?;
                    used.push(OverlayTarget::GdpQkvz(bi));
                    log.push(format!("  blk.{bi}.gdp_qkvz (wq|wk|wv|wo_gate fused): K={} N={} K2 {} ({:.1} -> {:.1} MiB)",
                        m.k, m.n, m.k2, old as f64 / 1048576.0, m.device_bytes() as f64 / 1048576.0));
                }
                let wo_key_native = NativeAttn::lookup(&ov, bi, "wo");
                let m = if native { wo_key_native } else { ov.entries.get(&OverlayTarget::GdpO(bi)) };
                if let Some(m) = m {
                    replace(&mut g.wo, m, &mut log, &format!("blk.{bi}.gdp_o"))?;
                    used.push(OverlayTarget::GdpO(bi));
                    native_used.push(format!("attn:{bi}:wo"));
                }
            }
            (MixerWeights::SparseMqa(s), MixerKind::SparseMqa) => {
                if native {
                    for (which, dst) in [("wq", &mut s.wq), ("wk", &mut s.wk), ("wv", &mut s.wv)] {
                        if let Some(m) = NativeAttn::lookup(&ov, bi, which) {
                            replace(dst, m, &mut log, &format!("blk.{bi}.smqa.{which}"))?;
                            native_used.push(format!("attn:{bi}:{which}"));
                        }
                    }
                } else if let Some(m) = ov.entries.get(&OverlayTarget::SmqaQkv(bi)) {
                    let q = cfg.num_attention_heads * cfg.head_dim;
                    expect_shape(&format!("blk.{bi}.attn_qkv"), m, h, q + 2 * cfg.head_dim)?;
                    if s.wq.n != q || s.wk.n != cfg.head_dim || s.wv.n != cfg.head_dim {
                        return Err(format!("blk.{bi}: Sparse-MQA q/k/v widths unexpected").into());
                    }
                    let old = s.wq.device_bytes() + s.wk.device_bytes() + s.wv.device_bytes();
                    s.qkv_fused = Some(up(m)?);
                    s.wq = free()?; s.wk = free()?; s.wv = free()?;
                    used.push(OverlayTarget::SmqaQkv(bi));
                    log.push(format!("  blk.{bi}.attn_qkv (wq|wk|wv fused): K={} N={} K2 {} ({:.1} -> {:.1} MiB)",
                        m.k, m.n, m.k2, old as f64 / 1048576.0, m.device_bytes() as f64 / 1048576.0));
                }
                let m = if native { NativeAttn::lookup(&ov, bi, "wo") } else { ov.entries.get(&OverlayTarget::SmqaO(bi)) };
                if let Some(m) = m {
                    replace(&mut s.wo, m, &mut log, &format!("blk.{bi}.attn_output"))?;
                    used.push(OverlayTarget::SmqaO(bi));
                    native_used.push(format!("attn:{bi}:wo"));
                }
            }
            _ => return Err(format!("mixer weight/spec mismatch at block {bi}").into()),
        }
        match (&mut blk.ffn, spec.ffn) {
            (FfnWeights::Dense(d), FfnKind::Dense) => {
                if let Some(m) = ov.entries.get(&OverlayTarget::DenseW1(bi)) { replace(&mut d.w1, m, &mut log, &format!("blk.{bi}.ffn_w1"))?; used.push(OverlayTarget::DenseW1(bi)); }
                if let Some(m) = ov.entries.get(&OverlayTarget::DenseW2(bi)) { replace(&mut d.w2, m, &mut log, &format!("blk.{bi}.ffn_w2"))?; used.push(OverlayTarget::DenseW2(bi)); }
            }
            (FfnWeights::MoE(mo), FfnKind::MoE) => {
                if let Some(m) = ov.entries.get(&OverlayTarget::SharedW1(bi)) { replace(&mut mo.shared_w1, m, &mut log, &format!("blk.{bi}.ffn_w1_shexp"))?; used.push(OverlayTarget::SharedW1(bi)); }
                if let Some(m) = ov.entries.get(&OverlayTarget::SharedW2(bi)) { replace(&mut mo.shared_w2, m, &mut log, &format!("blk.{bi}.ffn_w2_shexp"))?; used.push(OverlayTarget::SharedW2(bi)); }
                if let Some(m) = ov.entries.get(&OverlayTarget::RoutedDown(bi)) { replace(&mut mo.down_proj, m, &mut log, &format!("blk.{bi}.ffn_routed_down"))?; used.push(OverlayTarget::RoutedDown(bi)); }
                if let Some(m) = ov.entries.get(&OverlayTarget::RoutedUp(bi)) { replace(&mut mo.up_proj, m, &mut log, &format!("blk.{bi}.ffn_routed_up"))?; used.push(OverlayTarget::RoutedUp(bi)); }
            }
            (FfnWeights::None, FfnKind::None) => {}
            _ => return Err(format!("ffn weight/spec mismatch at block {bi}").into()),
        }
    }
    if let Some(m) = ov.entries.get(&OverlayTarget::LmHead) {
        replace(&mut w.lm_head, m, &mut log, "lm_head")?;
        used.push(OverlayTarget::LmHead);
    }

    let mut unapplied = Vec::new();
    for (t, m) in &ov.entries {
        match t {
            OverlayTarget::Mtp(s) if s.starts_with("attn:") => {
                if !native_used.contains(s) { unapplied.push(m.name.clone()); }
            }
            OverlayTarget::Mtp(_) => skipped_mtp += 1,
            t => if !used.contains(t) { unapplied.push(m.name.clone()); }
        }
    }
    if !unapplied.is_empty() {
        return Err(format!("trunk overlay: {} tensor(s) match no block of this model: {:?}", unapplied.len(), unapplied).into());
    }
    for l in &log { eprintln!("[trunk-overlay]{l}"); }
    if skipped_mtp > 0 {
        eprintln!("[trunk-overlay] {skipped_mtp} MTP tensor(s) in the overlay not applied (tideLM runs the MTP draft layer in BF16)");
    }
    let after = active_bytes(w, cfg, trunk);
    report("after", &after);
    let (b, a) = (before.total() as f64, after.total() as f64);
    eprintln!("[trunk-overlay] active weight traffic {:.3} -> {:.3} GB/tok ({:+.1}%); {} tensors replaced",
        b / 1e9, a / 1e9, 100.0 * (a / b - 1.0), log.len());
    Ok(())
}
