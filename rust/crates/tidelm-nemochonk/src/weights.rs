//! GPU weight structures and safetensors/EXL3 loader for NemoChonk-Nano-95B-A7B.
//!
//! Every EXL3 dense matrix (`exl3_h2_full.safetensors`, `lm_head_5b.safetensors`) and every
//! EXL3 routed expert shard (`experts_exl3/shards_{30,35}/experts_LXX_bXX.safetensors`)
//! validates its actual `.mul1` / `mul1` tensor marker against `MUL1_EXPECTED` (`0x83dcd12d`).

use std::path::Path;
use tidelm_cuda::DeviceBuffer;
use tidelm_kernels::exl3::CB_MUL1;
use tidelm_model::safetensors::Shard;

use crate::config::{FfnKind, MixerKind, NemoChonkConfig};
use crate::pack::{k2_from_trellis_width, verify_mul1_bytes, PackLayout};
use crate::Result;

/// Read raw bytes of a tensor from a safetensors `Shard` via buffered pread.
fn read_tensor_bytes(shard: &Shard, name: &str) -> Result<Vec<u8>> {
    let (lo, hi) = shard.span(name)?;
    let n = (hi - lo) as usize;
    let mut buf = vec![0u8; n];
    shard.file.pread_buffered(&mut buf, lo)?;
    Ok(buf)
}

pub(crate) fn upload_bf16(shard: &Shard, name: &str) -> Result<DeviceBuffer<u16>> {
    let bytes = read_tensor_bytes(shard, name)?;
    if bytes.len() % 2 != 0 {
        return Err(format!("{name}: odd byte length {}", bytes.len()).into());
    }
    let vals: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    Ok(DeviceBuffer::from_slice(&vals)?)
}

fn upload_f16(shard: &Shard, name: &str) -> Result<DeviceBuffer<u16>> {
    upload_bf16(shard, name)
}

fn upload_f32(shard: &Shard, name: &str) -> Result<DeviceBuffer<f32>> {
    let bytes = read_tensor_bytes(shard, name)?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{name}: non-f32 byte length {}", bytes.len()).into());
    }
    let vals: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(DeviceBuffer::from_slice(&vals)?)
}

/// One EXL3 dense linear projection (`y = x @ W`, `K` input cols, `N` output cols).
pub struct Exl3Linear {
    pub k: usize,
    pub n: usize,
    pub k2: i32,
    pub cb: i32,
    pub trellis: DeviceBuffer<u16>,
    pub suh: DeviceBuffer<u16>,
    pub svh: DeviceBuffer<u16>,
    /// Single-element device pointer table `[trellis.raw() as i64]` for `exl3m_grouped*`.
    pub ptr_table: DeviceBuffer<i64>,
    /// Single-element device K2 table `[k2]` for `exl3m_grouped*`.
    pub k2_table: DeviceBuffer<i32>,
}

impl Exl3Linear {
    /// Build from host arrays (trellis in `[K/16, N/16, tw]` order), for `--trunk-overlay`.
    pub fn from_host(k: usize, n: usize, k2: i32, trellis: &[u16], suh: &[u16], svh: &[u16]) -> Result<Self> {
        let trellis = DeviceBuffer::from_slice(trellis)?;
        let suh = DeviceBuffer::from_slice(suh)?;
        let svh = DeviceBuffer::from_slice(svh)?;
        let ptr_table = DeviceBuffer::from_slice(&[trellis.raw() as i64])?;
        let k2_table = DeviceBuffer::from_slice(&[k2])?;
        Ok(Self { k, n, k2, cb: CB_MUL1, trellis, suh, svh, ptr_table, k2_table })
    }

    /// Device bytes read per use (trellis + suh + svh).
    pub fn device_bytes(&self) -> usize {
        2 * (self.trellis.len() + self.suh.len() + self.svh.len())
    }

    pub fn load(shard: &Shard, prefix: &str) -> Result<Self> {
        let mul_name = format!("{prefix}.mul1");
        let mul_bytes = read_tensor_bytes(shard, &mul_name)?;
        let _ = verify_mul1_bytes(&mul_name, &mul_bytes)?;

        let tr_name = format!("{prefix}.trellis");
        let tr_meta = shard.meta(&tr_name)?;
        if tr_meta.shape.len() != 3 {
            return Err(format!("{tr_name}: expected 3D trellis [K/16, N/16, tw], got {:?}", tr_meta.shape).into());
        }
        let k = tr_meta.shape[0] * 16;
        let n = tr_meta.shape[1] * 16;
        let tw = tr_meta.shape[2];
        let k2 = k2_from_trellis_width(tw)?;

        let trellis = upload_f16(shard, &tr_name)?;
        let suh = upload_f16(shard, &format!("{prefix}.suh"))?;
        let svh = upload_f16(shard, &format!("{prefix}.svh"))?;
        let ptr_table = DeviceBuffer::from_slice(&[trellis.raw() as i64])?;
        let k2_table = DeviceBuffer::from_slice(&[k2])?;
        Ok(Self { k, n, k2, cb: CB_MUL1, trellis, suh, svh, ptr_table, k2_table })
    }
}

/// One BF16 dense linear projection (`w` stored row-major `[n, k]`).
pub struct Bf16Linear {
    pub n: usize,
    pub k: usize,
    pub w: DeviceBuffer<u16>,
}

impl Bf16Linear {
    pub fn load(shard: &Shard, name: &str) -> Result<Self> {
        let meta = shard.meta(name)?;
        if meta.shape.len() != 2 {
            return Err(format!("{name}: expected 2D BF16 weight [n, k], got {:?}", meta.shape).into());
        }
        let w = upload_bf16(shard, name)?;
        Ok(Self { n: meta.shape[0], k: meta.shape[1], w })
    }
}

/// 512 non-gated clamped-ReLU^2 EXL3 routed experts for one MoE block (`up` [768->4096], `dn` [4096->768]).
pub struct Exl3Relu2Bank {
    pub num_experts: usize,
    pub latent_dim: usize,
    pub hidden_dim: usize,
    pub k2: i32,
    pub cb: i32,
    pub up_trellis: DeviceBuffer<u16>,
    pub up_suh: DeviceBuffer<u16>,
    pub up_svh: DeviceBuffer<u16>,
    pub dn_trellis: DeviceBuffer<u16>,
    pub dn_suh: DeviceBuffer<u16>,
    pub dn_svh: DeviceBuffer<u16>,
    pub up_ptrs: DeviceBuffer<i64>,
    pub dn_ptrs: DeviceBuffer<i64>,
    pub k2_table: DeviceBuffer<i32>,
}

impl Exl3Relu2Bank {
    pub fn load(path: &Path) -> Result<Self> {
        let shard = Shard::open(path)?;
        let mul_bytes = read_tensor_bytes(&shard, "mul1")?;
        let _ = verify_mul1_bytes(&format!("{}:mul1", path.display()), &mul_bytes)?;

        let up_meta = shard.meta("up.trellis")?;
        if up_meta.shape.len() != 4 {
            return Err(format!("up.trellis: expected 4D [E, K/16, N/16, tw], got {:?}", up_meta.shape).into());
        }
        let num_experts = up_meta.shape[0];
        let latent_dim = up_meta.shape[1] * 16;
        let hidden_dim = up_meta.shape[2] * 16;
        let tw = up_meta.shape[3];
        let k2 = k2_from_trellis_width(tw)?;

        let up_trellis = upload_f16(&shard, "up.trellis")?;
        let up_suh = upload_f16(&shard, "up.suh")?;
        let up_svh = upload_f16(&shard, "up.svh")?;
        let dn_trellis = upload_f16(&shard, "dn.trellis")?;
        let dn_suh = upload_f16(&shard, "dn.suh")?;
        let dn_svh = upload_f16(&shard, "dn.svh")?;

        let up_stride_elems = (latent_dim / 16) * (hidden_dim / 16) * tw;
        let dn_stride_elems = (hidden_dim / 16) * (latent_dim / 16) * tw;
        let up_ptrs_host: Vec<i64> = (0..num_experts)
            .map(|e| up_trellis.ptr_at(e * up_stride_elems) as i64)
            .collect();
        let dn_ptrs_host: Vec<i64> = (0..num_experts)
            .map(|e| dn_trellis.ptr_at(e * dn_stride_elems) as i64)
            .collect();
        let k2_host = vec![k2; num_experts];

        Ok(Self {
            num_experts,
            latent_dim,
            hidden_dim,
            k2,
            cb: CB_MUL1,
            up_trellis,
            up_suh,
            up_svh,
            dn_trellis,
            dn_suh,
            dn_svh,
            up_ptrs: DeviceBuffer::from_slice(&up_ptrs_host)?,
            dn_ptrs: DeviceBuffer::from_slice(&dn_ptrs_host)?,
            k2_table: DeviceBuffer::from_slice(&k2_host)?,
        })
    }
}

pub struct WideConnWeights {
    pub read_logit: DeviceBuffer<u16>,
    pub write_logit: DeviceBuffer<u16>,
    pub ret_logit: DeviceBuffer<u16>,
    pub norm: DeviceBuffer<u16>,
}

pub struct GdpWeights {
    pub wq: Exl3Linear,
    pub wk: Exl3Linear,
    pub wv: Exl3Linear,
    pub wo_gate: Exl3Linear,
    pub wo: Exl3Linear,
    /// Concatenated `[q_conv1d; k_conv1d; v_conv1d]` of shape `[16896, 4]` BF16.
    pub conv_weight: DeviceBuffer<u16>,
    /// Concatenated `[w_decay; w_beta]` of shape `[24 + 72, 3072]` BF16.
    pub decay_beta: Bf16Linear,
    pub a_log: DeviceBuffer<u16>,
    pub dt_bias: DeviceBuffer<u16>,
    pub o_norm: DeviceBuffer<u16>,
    /// Opt-in trunk overlay: `wq | wk | wv | wo_gate` fused along N (Basalt `.ncto`).
    /// `None` on the default path.
    pub qkvz_fused: Option<Exl3Linear>,
}

pub struct SparseMqaWeights {
    pub wq: Exl3Linear,
    pub wk: Exl3Linear,
    pub wv: Exl3Linear,
    pub wo: Exl3Linear,
    // DSA lightning indexer
    pub idx_q_in_w: DeviceBuffer<u16>,
    pub idx_q_in_b: DeviceBuffer<u16>,
    pub idx_wq_b: Bf16Linear,
    pub idx_wk: Bf16Linear,
    pub idx_weights_proj: Bf16Linear,
    pub idx_k_norm_w: DeviceBuffer<u16>,
    pub idx_k_norm_b: DeviceBuffer<u16>,
    /// Opt-in trunk overlay: `wq | wk | wv` fused along N (Basalt `.ncto`). `None` by default.
    pub qkv_fused: Option<Exl3Linear>,
}

pub enum MixerWeights {
    Gdp(GdpWeights),
    SparseMqa(SparseMqaWeights),
}

pub struct DenseMlpWeights {
    pub w1: Exl3Linear,
    pub w2: Exl3Linear,
}

pub struct LatentMoeWeights {
    pub sc_read_logit: DeviceBuffer<u16>,
    pub sc_norm: DeviceBuffer<u16>,
    pub gate: Bf16Linear,
    pub router_bias: DeviceBuffer<f32>,
    pub down_proj: Exl3Linear,
    pub up_proj: Exl3Linear,
    pub latent_norm: DeviceBuffer<u16>,
    pub bank: Exl3Relu2Bank,
    pub shared_w1: Exl3Linear,
    pub shared_w2: Exl3Linear,
}

pub enum FfnWeights {
    None,
    Dense(DenseMlpWeights),
    MoE(LatentMoeWeights),
}

pub struct BlockWeights {
    pub mixer_conn: WideConnWeights,
    pub mixer: MixerWeights,
    pub ffn_conn: Option<WideConnWeights>,
    pub ffn: FfnWeights,
}


pub struct DraftHeadNvfp4 {
    pub vocab: usize,
    pub hidden: usize,
    pub index: DeviceBuffer<i32>,
    pub weight: DeviceBuffer<u8>,
    pub scale: DeviceBuffer<u8>,
    pub scale2: f32,
}

pub struct MtpWeights {
    pub norm_e: DeviceBuffer<u16>,
    pub norm_h: DeviceBuffer<u16>,
    pub linear: Bf16Linear,
    pub attn_norm: DeviceBuffer<u16>,
    pub wq: Bf16Linear,
    pub wk: Bf16Linear,
    pub wv: Bf16Linear,
    pub wo: Bf16Linear,
    pub idx_q_in_w: DeviceBuffer<u16>,
    pub idx_q_in_b: DeviceBuffer<u16>,
    pub idx_wq_b: Bf16Linear,
    pub idx_wk: Bf16Linear,
    pub idx_weights_proj: Bf16Linear,
    pub idx_k_norm_w: DeviceBuffer<u16>,
    pub idx_k_norm_b: DeviceBuffer<u16>,
    pub sc_norm: DeviceBuffer<u16>,
    pub ffn_norm: DeviceBuffer<u16>,
    pub gate: Bf16Linear,
    pub router_bias: DeviceBuffer<f32>,
    pub down_proj: Bf16Linear,
    pub up_proj: Bf16Linear,
    pub latent_norm: DeviceBuffer<u16>,
    /// Contiguous MXFP4 experts: w1 [512, 4096, 384], s1 [512, 4096, 24], w2 [512, 768, 2048], s2 [512, 768, 128].
    pub w1_all: DeviceBuffer<u8>,
    pub s1_all: DeviceBuffer<u8>,
    pub w2_all: DeviceBuffer<u8>,
    pub s2_all: DeviceBuffer<u8>,
    pub shared_w1: Bf16Linear,
    pub shared_w2: Bf16Linear,
    pub final_norm: DeviceBuffer<u16>,
    pub draft_head: Option<DraftHeadNvfp4>,
}

impl MtpWeights {
    pub fn load_opt(cfg: &NemoChonkConfig, trunk: &Shard, draft_head_path: Option<&Path>) -> Result<Option<Self>> {
        if trunk.meta("mtp_linear.weight").is_err() {
            return Ok(None);
        }
        let p = "mtp_layers.0";
        let num_e = cfg.moe_num_experts;
        let mut w1_host = Vec::with_capacity(num_e * 4096 * 384);
        let mut s1_host = Vec::with_capacity(num_e * 4096 * 24);
        let mut w2_host = Vec::with_capacity(num_e * 768 * 2048);
        let mut s2_host = Vec::with_capacity(num_e * 768 * 128);
        for e in 0..num_e {
            w1_host.extend_from_slice(&read_tensor_bytes(trunk, &format!("{p}.experts.{e}.w1.weight"))?);
            s1_host.extend_from_slice(&read_tensor_bytes(trunk, &format!("{p}.experts.{e}.w1.weight_scale"))?);
            w2_host.extend_from_slice(&read_tensor_bytes(trunk, &format!("{p}.experts.{e}.w2.weight"))?);
            s2_host.extend_from_slice(&read_tensor_bytes(trunk, &format!("{p}.experts.{e}.w2.weight_scale"))?);
        }
        let draft_head = if let Some(dp) = draft_head_path {
            let ds = Shard::open(dp)?;
            let w_meta = ds.meta("draft_head.weight")?;
            let idx_bytes = read_tensor_bytes(&ds, "draft_head.index")?;
            let idx_vals: Vec<i32> = idx_bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let s2_bytes = read_tensor_bytes(&ds, "draft_head.weight_scale_2")?;
            let scale2 = f32::from_le_bytes([s2_bytes[0], s2_bytes[1], s2_bytes[2], s2_bytes[3]]);
            Some(DraftHeadNvfp4 {
                vocab: w_meta.shape[0],
                hidden: w_meta.shape[1] * 2,
                index: DeviceBuffer::from_slice(&idx_vals)?,
                weight: DeviceBuffer::from_slice(&read_tensor_bytes(&ds, "draft_head.weight")?)?,
                scale: DeviceBuffer::from_slice(&read_tensor_bytes(&ds, "draft_head.weight_scale")?)?,
                scale2,
            })
        } else {
            None
        };
        Ok(Some(Self {
            norm_e: upload_bf16(trunk, "mtp_norm_e.weight")?,
            norm_h: upload_bf16(trunk, "mtp_norm_h.weight")?,
            linear: Bf16Linear::load(trunk, "mtp_linear.weight")?,
            attn_norm: upload_bf16(trunk, &format!("{p}.attention_norm.weight"))?,
            wq: Bf16Linear::load(trunk, &format!("{p}.attention.wq.weight"))?,
            wk: Bf16Linear::load(trunk, &format!("{p}.attention.wk.weight"))?,
            wv: Bf16Linear::load(trunk, &format!("{p}.attention.wv.weight"))?,
            wo: Bf16Linear::load(trunk, &format!("{p}.attention.wo.weight"))?,
            idx_q_in_w: upload_bf16(trunk, &format!("{p}.attention.indexer.q_input_norm.weight"))?,
            idx_q_in_b: upload_bf16(trunk, &format!("{p}.attention.indexer.q_input_norm.bias"))?,
            idx_wq_b: Bf16Linear::load(trunk, &format!("{p}.attention.indexer.wq_b.weight"))?,
            idx_wk: Bf16Linear::load(trunk, &format!("{p}.attention.indexer.wk.weight"))?,
            idx_weights_proj: Bf16Linear::load(trunk, &format!("{p}.attention.indexer.weights_proj.weight"))?,
            idx_k_norm_w: upload_bf16(trunk, &format!("{p}.attention.indexer.k_norm.weight"))?,
            idx_k_norm_b: upload_bf16(trunk, &format!("{p}.attention.indexer.k_norm.bias"))?,
            sc_norm: upload_bf16(trunk, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
            ffn_norm: upload_bf16(trunk, &format!("{p}.ffn_norm.weight"))?,
            gate: Bf16Linear::load(trunk, &format!("{p}.gate.weight"))?,
            router_bias: upload_f32(trunk, &format!("{p}.router_biases"))?,
            down_proj: Bf16Linear::load(trunk, &format!("{p}.routed_expert_down_proj.weight"))?,
            up_proj: Bf16Linear::load(trunk, &format!("{p}.routed_expert_up_proj.weight"))?,
            latent_norm: upload_bf16(trunk, &format!("{p}.routed_expert_norm.weight"))?,
            w1_all: DeviceBuffer::from_slice(&w1_host)?,
            s1_all: DeviceBuffer::from_slice(&s1_host)?,
            w2_all: DeviceBuffer::from_slice(&w2_host)?,
            s2_all: DeviceBuffer::from_slice(&s2_host)?,
            shared_w1: Bf16Linear::load(trunk, &format!("{p}.shared_experts.w1.weight"))?,
            shared_w2: Bf16Linear::load(trunk, &format!("{p}.shared_experts.w2.weight"))?,
            final_norm: upload_bf16(trunk, "mtp_norm.weight")?,
            draft_head,
        }))
    }
}

pub struct NemoChonkWeights {
    pub embed: DeviceBuffer<u16>,
    pub blocks: Vec<BlockWeights>,
    pub readout_logit: DeviceBuffer<u16>,
    pub final_norm: DeviceBuffer<u16>,
    pub lm_head: Exl3Linear,
    pub mtp: Option<MtpWeights>,
}

fn load_conn(shard: &Shard, layer: usize, kind: &str) -> Result<WideConnWeights> {
    let p = format!("layers.{layer}.{kind}_connection");
    Ok(WideConnWeights {
        read_logit: upload_bf16(shard, &format!("{p}.reader.read_logit"))?,
        write_logit: upload_bf16(shard, &format!("{p}.writer.write_logit"))?,
        ret_logit: upload_bf16(shard, &format!("{p}.writer.discount.retention_logit"))?,
        norm: upload_bf16(shard, &format!("layers.{layer}.{kind}_norm.weight"))?,
    })
}

impl NemoChonkWeights {
    pub fn load(cfg: &NemoChonkConfig, pack: &PackLayout) -> Result<Self> {
        Self::load_with_overlay(cfg, pack, None)
    }

    /// Default load, then (only when `overlay` is `Some`) apply the opt-in trunk overlay.
    pub fn load_with_overlay(cfg: &NemoChonkConfig, pack: &PackLayout, overlay: Option<&Path>) -> Result<Self> {
        let trunk = Shard::open(&pack.trunk_shard)?;
        let exl3 = Shard::open(&pack.exl3_trunk)?;

        let embed = upload_bf16(&trunk, "tok_embeddings.weight")?;
        let readout_logit = upload_bf16(&trunk, "wide_residual_readout.read_logit")?;
        let final_norm = upload_bf16(&trunk, "norm.weight")?;

        let lm_head = if let Some(ref lh_path) = pack.lm_head {
            let lh_shard = Shard::open(lh_path)?;
            Exl3Linear::load(&lh_shard, "output")?
        } else {
            Exl3Linear::load(&exl3, "output")?
        };

        let mut blocks = Vec::with_capacity(cfg.num_blocks());
        for spec in &cfg.blocks {
            let ml = spec.mixer_sublayer;
            let mixer_conn = load_conn(&trunk, ml, "attention")?;
            let mixer = match spec.mixer {
                MixerKind::Gdp => {
                    // Concatenate q_conv1d [3072, 4], k_conv1d [9216, 4], v_conv1d [4608, 4]
                    let mut conv_bytes = read_tensor_bytes(&trunk, &format!("layers.{ml}.attention.q_conv1d.weight"))?;
                    conv_bytes.extend_from_slice(&read_tensor_bytes(&trunk, &format!("layers.{ml}.attention.k_conv1d.weight"))?);
                    conv_bytes.extend_from_slice(&read_tensor_bytes(&trunk, &format!("layers.{ml}.attention.v_conv1d.weight"))?);
                    let conv_u16: Vec<u16> = conv_bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();

                    // Concatenate w_decay [24, 3072] and w_beta [72, 3072] into one [96, 3072] BF16 linear
                    let mut db_bytes = read_tensor_bytes(&trunk, &format!("layers.{ml}.attention.w_decay.weight"))?;
                    db_bytes.extend_from_slice(&read_tensor_bytes(&trunk, &format!("layers.{ml}.attention.w_beta.weight"))?);
                    let db_u16: Vec<u16> = db_bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    let db_n = cfg.gdp_n_v_heads * (1 + cfg.gdp_num_householder);

                    MixerWeights::Gdp(GdpWeights {
                        wq: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wq"))?,
                        wk: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wk"))?,
                        wv: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wv"))?,
                        wo_gate: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wo_gate"))?,
                        wo: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wo"))?,
                        conv_weight: DeviceBuffer::from_slice(&conv_u16)?,
                        decay_beta: Bf16Linear { n: db_n, k: cfg.hidden_size, w: DeviceBuffer::from_slice(&db_u16)? },
                        a_log: upload_bf16(&trunk, &format!("layers.{ml}.attention.decay.A_log"))?,
                        dt_bias: upload_bf16(&trunk, &format!("layers.{ml}.attention.decay.dt_bias"))?,
                        o_norm: upload_bf16(&trunk, &format!("layers.{ml}.attention.o_norm.weight"))?,
                        qkvz_fused: None,
                    })
                }
                MixerKind::SparseMqa => MixerWeights::SparseMqa(SparseMqaWeights {
                    wq: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wq"))?,
                    wk: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wk"))?,
                    wv: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wv"))?,
                    wo: Exl3Linear::load(&exl3, &format!("layers.{ml}.attention.wo"))?,
                    idx_q_in_w: upload_bf16(&trunk, &format!("layers.{ml}.attention.indexer.q_input_norm.weight"))?,
                    idx_q_in_b: upload_bf16(&trunk, &format!("layers.{ml}.attention.indexer.q_input_norm.bias"))?,
                    idx_wq_b: Bf16Linear::load(&trunk, &format!("layers.{ml}.attention.indexer.wq_b.weight"))?,
                    idx_wk: Bf16Linear::load(&trunk, &format!("layers.{ml}.attention.indexer.wk.weight"))?,
                    idx_weights_proj: Bf16Linear::load(&trunk, &format!("layers.{ml}.attention.indexer.weights_proj.weight"))?,
                    idx_k_norm_w: upload_bf16(&trunk, &format!("layers.{ml}.attention.indexer.k_norm.weight"))?,
                    idx_k_norm_b: upload_bf16(&trunk, &format!("layers.{ml}.attention.indexer.k_norm.bias"))?,
                    qkv_fused: None,
                }),
            };

            let (ffn_conn, ffn) = match (spec.ffn, spec.ffn_sublayer) {
                (FfnKind::None, _) => (None, FfnWeights::None),
                (FfnKind::Dense, Some(fl)) => (
                    Some(load_conn(&trunk, fl, "ffn")?),
                    FfnWeights::Dense(DenseMlpWeights {
                        w1: Exl3Linear::load(&exl3, &format!("layers.{fl}.ffn.ffn.w1"))?,
                        w2: Exl3Linear::load(&exl3, &format!("layers.{fl}.ffn.ffn.w2"))?,
                    }),
                ),
                (FfnKind::MoE, Some(fl)) => {
                    let shard_spec = pack.expert_shards.get(&spec.block_idx).ok_or_else(|| {
                        format!("missing expert shard for MoE block {}", spec.block_idx)
                    })?;
                    (
                        Some(load_conn(&trunk, fl, "ffn")?),
                        FfnWeights::MoE(LatentMoeWeights {
                            sc_read_logit: upload_bf16(&trunk, &format!("layers.{fl}.shortcut_moe_reader.read_logit"))?,
                            sc_norm: upload_bf16(&trunk, &format!("layers.{fl}.shortcut_moe_pre_norm.weight"))?,
                            gate: Bf16Linear::load(&trunk, &format!("layers.{fl}.gate.weight"))?,
                            router_bias: upload_f32(&trunk, &format!("layers.{fl}.router_biases"))?,
                            down_proj: Exl3Linear::load(&exl3, &format!("layers.{fl}.routed_expert_down_proj"))?,
                            up_proj: Exl3Linear::load(&exl3, &format!("layers.{fl}.routed_expert_up_proj"))?,
                            latent_norm: upload_bf16(&trunk, &format!("layers.{fl}.routed_expert_norm.weight"))?,
                            bank: Exl3Relu2Bank::load(&shard_spec.path)?,
                            shared_w1: Exl3Linear::load(&exl3, &format!("layers.{fl}.shared_experts.w1"))?,
                            shared_w2: Exl3Linear::load(&exl3, &format!("layers.{fl}.shared_experts.w2"))?,
                        }),
                    )
                }
                _ => return Err(format!("inconsistent FFN spec for block {}", spec.block_idx).into()),
            };

            blocks.push(BlockWeights { mixer_conn, mixer, ffn_conn, ffn });
        }

        let mtp = MtpWeights::load_opt(cfg, &trunk, pack.draft_head.as_deref())?;
        let mut w = Self { embed, blocks, readout_logit, final_norm, lm_head, mtp };
        if let Some(path) = overlay {
            crate::overlay_apply::apply_trunk_overlay(&mut w, cfg, &trunk, path)?;
        }
        Ok(w)
    }
}
