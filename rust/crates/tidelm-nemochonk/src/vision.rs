//! Pixtral Vision Encoder + Mistral3PatchMerger + Vision-Language Adapter for NemoChonk.
//!
//! Loads BF16 vision weights from `model-00002-of-00002.safetensors` (or whichever base shard
//! holds `vision_encoder.*`) and executes the 30-layer ViT + RMSNorm + 2x2 spatial patch merger
//! + GELU-tanh MLP projector on GPU via cuBLAS BF16 GEMM and `nemochonk.cu` vision kernels.

use std::os::raw::c_void;
use tidelm_cuda::{DeviceBuffer, Stream};
use tidelm_kernels::ds41::{ds_linear_bf16, ds_mma_bf16};
use tidelm_kernels::nemochonk::{
    nc_add_residual_bf16, nc_rmsnorm_bf16, nc_vision_attn_bf16, nc_vision_gelu_tanh_bf16,
    nc_vision_patch_merge_bf16, nc_vision_rope2d_bf16, nc_vision_swiglu_bf16,
};
use tidelm_model::safetensors::Shard;

use crate::config::{NemoChonkConfig, PixtralVisionConfig};
use crate::pack::PackLayout;
use crate::weights::{upload_bf16, Bf16Linear};
use crate::{ck, Result};

pub struct PixtralLayerWeights {
    pub attn_norm: DeviceBuffer<u16>,
    pub wq: Bf16Linear,
    pub wk: Bf16Linear,
    pub wv: Bf16Linear,
    pub wo: Bf16Linear,
    pub ffn_norm: DeviceBuffer<u16>,
    pub w1: Bf16Linear,
    pub w2: Bf16Linear,
    pub w3: Bf16Linear,
}

pub struct PixtralVisionWeights {
    pub cfg: PixtralVisionConfig,
    pub llm_hidden: usize,
    /// Flattened `[hidden_size, 3 * patch_size * patch_size]` BF16
    pub patch_conv: Bf16Linear,
    pub ln_pre: DeviceBuffer<u16>,
    pub layers: Vec<PixtralLayerWeights>,
    pub pre_mm_norm: DeviceBuffer<u16>,
    pub patch_merger: Bf16Linear,
    pub adapter_in: Bf16Linear,
    pub adapter_out: Bf16Linear,
}

impl PixtralVisionWeights {
    pub fn load(cfg: &NemoChonkConfig, pack: &PackLayout) -> Result<Option<Self>> {
        let Some(ref vcfg) = cfg.vision else {
            return Ok(None);
        };
        // Find the base shard containing vision_encoder.patch_conv.weight
        let mut vshard: Option<Shard> = None;
        if let Ok(rd) = std::fs::read_dir(&pack.model_dir) {
            let mut candidates: Vec<std::path::PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.starts_with("model-") && n.ends_with(".safetensors"))
                        .unwrap_or(false)
                })
                .collect();
            candidates.sort();
            for p in candidates {
                if let Ok(s) = Shard::open(&p) {
                    if s.meta("vision_encoder.patch_conv.weight").is_ok() {
                        vshard = Some(s);
                        break;
                    }
                }
            }
        }
        let Some(shard) = vshard else {
            return Ok(None);
        };

        let pc_meta = shard.meta("vision_encoder.patch_conv.weight")?;
        if pc_meta.shape.len() != 4 {
            return Err(format!("patch_conv: expected 4D, got {:?}", pc_meta.shape).into());
        }
        let pc_n = pc_meta.shape[0];
        let pc_k = pc_meta.shape[1] * pc_meta.shape[2] * pc_meta.shape[3];
        let pc_k_pad = (pc_k + 63) / 64 * 64;
        let pc_w = if pc_k_pad == pc_k {
            upload_bf16(&shard, "vision_encoder.patch_conv.weight")?
        } else {
            let (lo, hi) = shard.span("vision_encoder.patch_conv.weight")?;
            let mut raw = vec![0u8; (hi - lo) as usize];
            shard.file.pread_buffered(&mut raw, lo)?;
            let mut padded = vec![0u16; pc_n * pc_k_pad];
            for row in 0..pc_n {
                for col in 0..pc_k {
                    let off = (row * pc_k + col) * 2;
                    padded[row * pc_k_pad + col] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                }
            }
            DeviceBuffer::from_slice(&padded)?
        };
        let patch_conv = Bf16Linear {
            n: pc_n,
            k: pc_k_pad,
            w: pc_w,
        };
        let ln_pre = upload_bf16(&shard, "vision_encoder.ln_pre.weight")?;

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            layers.push(PixtralLayerWeights {
                attn_norm: upload_bf16(&shard, &format!("{p}.attention_norm.weight"))?,
                wq: Bf16Linear::load(&shard, &format!("{p}.attention.wq.weight"))?,
                wk: Bf16Linear::load(&shard, &format!("{p}.attention.wk.weight"))?,
                wv: Bf16Linear::load(&shard, &format!("{p}.attention.wv.weight"))?,
                wo: Bf16Linear::load(&shard, &format!("{p}.attention.wo.weight"))?,
                ffn_norm: upload_bf16(&shard, &format!("{p}.ffn_norm.weight"))?,
                w1: Bf16Linear::load(&shard, &format!("{p}.feed_forward.w1.weight"))?,
                w2: Bf16Linear::load(&shard, &format!("{p}.feed_forward.w2.weight"))?,
                w3: Bf16Linear::load(&shard, &format!("{p}.feed_forward.w3.weight"))?,
            });
        }

        let pre_mm_norm = upload_bf16(&shard, "pre_mm_projector_norm.weight")?;
        let patch_merger = Bf16Linear::load(&shard, "patch_merger.merging_layer.weight")?;
        let adapter_in = Bf16Linear::load(&shard, "vision_language_adapter.w_in.weight")?;
        let adapter_out = Bf16Linear::load(&shard, "vision_language_adapter.w_out.weight")?;

        Ok(Some(Self {
            cfg: vcfg.clone(),
            llm_hidden: cfg.hidden_size,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_norm,
            patch_merger,
            adapter_in,
            adapter_out,
        }))
    }

    fn bf16_gemm(&self, stream: &Stream, w: &Bf16Linear, x: *const c_void, m: usize, y: *mut c_void) -> Result<()> {
        let st = stream.raw();
        let rc = unsafe {
            if m <= 16 || (w.k % 16) != 0 || (w.n % 16) != 0 {
                ds_linear_bf16(st, x, w.k as i64, w.w.raw(), m as i32, w.n as i32, w.k as i32, 1, y, std::ptr::null_mut(), w.n as i64, std::ptr::null_mut())
            } else {
                ds_mma_bf16(st, x, w.k as i64, w.w.raw(), m as i32, w.n as i32, w.k as i32, 1, y, std::ptr::null_mut(), w.n as i64, std::ptr::null_mut())
            }
        };
        ck(rc, "vis_bf16_gemm")
    }

    /// Encode one preprocessed image (`patches_bf16` of shape `[vit_h * vit_w, 3 * patch * patch]`)
    /// into `[(vit_h/2) * (vit_w/2), llm_hidden]` BF16 embeddings on GPU.
    pub fn encode(
        &self,
        stream: &Stream,
        vit_h: usize,
        vit_w: usize,
        patches_bf16: &[u16],
    ) -> Result<DeviceBuffer<u16>> {
        let st = stream.raw();
        let n = vit_h * vit_w;
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let heads = self.cfg.num_attention_heads;
        let head_dim = d / heads;
        let eps = 1e-5f32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let pc_k_raw = patches_bf16.len() / n.max(1);
        let patches_dev = if pc_k_raw == self.patch_conv.k {
            DeviceBuffer::from_slice(patches_bf16)?
        } else {
            let k_pad = self.patch_conv.k;
            let mut padded = vec![0u16; n * k_pad];
            for row in 0..n {
                padded[row * k_pad..row * k_pad + pc_k_raw]
                    .copy_from_slice(&patches_bf16[row * pc_k_raw..(row + 1) * pc_k_raw]);
            }
            DeviceBuffer::from_slice(&padded)?
        };
        let mut x = DeviceBuffer::<u16>::zeroed(n * d)?;
        let x_norm = DeviceBuffer::<u16>::zeroed(n * d)?;
        let q = DeviceBuffer::<u16>::zeroed(n * d)?;
        let k = DeviceBuffer::<u16>::zeroed(n * d)?;
        let v = DeviceBuffer::<u16>::zeroed(n * d)?;
        let attn_out = DeviceBuffer::<u16>::zeroed(n * d)?;
        let proj = DeviceBuffer::<u16>::zeroed(n * d)?;
        let gate = DeviceBuffer::<u16>::zeroed(n * inter)?;
        let up = DeviceBuffer::<u16>::zeroed(n * inter)?;
        let ffn_mid = DeviceBuffer::<u16>::zeroed(n * inter)?;

        // 1. patch_conv + ln_pre
        self.bf16_gemm(stream, &self.patch_conv, patches_dev.raw(), n, x_norm.raw())?;
        ck(unsafe { nc_rmsnorm_bf16(st, x_norm.raw(), self.ln_pre.raw(), x.raw(), n as i32, d as i32, eps) }, "vis_ln_pre")?;

        // 2. 30 Pixtral ViT transformer layers
        for layer in &self.layers {
            ck(unsafe { nc_rmsnorm_bf16(st, x.raw(), layer.attn_norm.raw(), x_norm.raw(), n as i32, d as i32, eps) }, "vis_anorm")?;
            self.bf16_gemm(stream, &layer.wq, x_norm.raw(), n, q.raw())?;
            self.bf16_gemm(stream, &layer.wk, x_norm.raw(), n, k.raw())?;
            self.bf16_gemm(stream, &layer.wv, x_norm.raw(), n, v.raw())?;
            ck(unsafe { nc_vision_rope2d_bf16(st, q.raw(), k.raw(), vit_h as i32, vit_w as i32, heads as i32, head_dim as i32, self.cfg.rope_theta) }, "vis_rope2d")?;
            ck(unsafe { nc_vision_attn_bf16(st, q.raw(), k.raw(), v.raw(), attn_out.raw(), n as i32, heads as i32, scale) }, "vis_attn")?;
            self.bf16_gemm(stream, &layer.wo, attn_out.raw(), n, proj.raw())?;
            ck(unsafe { nc_add_residual_bf16(st, x.raw(), proj.raw(), (n * d) as i64) }, "vis_res1")?;

            ck(unsafe { nc_rmsnorm_bf16(st, x.raw(), layer.ffn_norm.raw(), x_norm.raw(), n as i32, d as i32, eps) }, "vis_fnorm")?;
            self.bf16_gemm(stream, &layer.w1, x_norm.raw(), n, gate.raw())?;
            self.bf16_gemm(stream, &layer.w3, x_norm.raw(), n, up.raw())?;
            ck(unsafe { nc_vision_swiglu_bf16(st, gate.raw(), up.raw(), ffn_mid.raw(), (n * inter) as i64) }, "vis_swiglu")?;
            self.bf16_gemm(stream, &layer.w2, ffn_mid.raw(), n, proj.raw())?;
            ck(unsafe { nc_add_residual_bf16(st, x.raw(), proj.raw(), (n * d) as i64) }, "vis_res2")?;
        }

        // 3. Mistral3MultiModalProjector: pre_mm_norm -> 2x2 patch_merger -> w_in -> gelu_tanh -> w_out
        ck(unsafe { nc_rmsnorm_bf16(st, x.raw(), self.pre_mm_norm.raw(), x_norm.raw(), n as i32, d as i32, eps) }, "vis_pre_mm_norm")?;
        let n_merged = (vit_h / 2) * (vit_w / 2);
        let unfolded = DeviceBuffer::<u16>::zeroed(n_merged * d * 4)?;
        ck(unsafe { nc_vision_patch_merge_bf16(st, x_norm.raw(), unfolded.raw(), vit_h as i32, vit_w as i32, d as i32) }, "vis_patch_merge")?;

        let merged = DeviceBuffer::<u16>::zeroed(n_merged * d)?;
        self.bf16_gemm(stream, &self.patch_merger, unfolded.raw(), n_merged, merged.raw())?;

        let h_mid = DeviceBuffer::<u16>::zeroed(n_merged * self.llm_hidden)?;
        self.bf16_gemm(stream, &self.adapter_in, merged.raw(), n_merged, h_mid.raw())?;
        ck(unsafe { nc_vision_gelu_tanh_bf16(st, h_mid.raw(), (n_merged * self.llm_hidden) as i64) }, "vis_gelu")?;

        let out = DeviceBuffer::<u16>::zeroed(n_merged * self.llm_hidden)?;
        self.bf16_gemm(stream, &self.adapter_out, h_mid.raw(), n_merged, out.raw())?;
        stream.synchronize()?;
        let _ = &mut x;
        Ok(out)
    }
}
