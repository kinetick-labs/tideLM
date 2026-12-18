//! Pixtral / Mistral-3 / NemoChonk image preprocessing:
//! - Decode PNG/JPEG/GIF/WebP to RGB via `decode_rgb`
//! - Aspect-preserving downscale so `max(h, w) <= max_edge`, then align to
//!   multiples of `patch_size * spatial_merge_size` (28 for patch=14, merge=2)
//! - Pillow bicubic resize (`resize_bicubic`)
//! - CLIP normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`,
//!   `std = [0.26862954, 0.26130258, 0.27577711]`)
//! - Pack into `[vit_h * vit_w, 3 * patch * patch]` BF16 bits in `[c, py, px]` order
//!   matching `vision_encoder.patch_conv.weight` `[hidden, 3, patch, patch]`.

use crate::{decode_rgb, resize_bicubic};

pub const PIXTRAL_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const PIXTRAL_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Clone, Debug)]
pub struct PixtralPrepared {
    pub vit_h: usize,
    pub vit_w: usize,
    pub llm_h: usize,
    pub llm_w: usize,
    /// BF16 bits, shape `[vit_h * vit_w, 3 * patch_size * patch_size]` in `[c, py, px]` order.
    pub patches_bf16: Vec<u16>,
}

impl PixtralPrepared {
    /// Number of merged image embeddings produced by the vision projector (`llm_h * llm_w`).
    pub fn num_embeds(&self) -> usize {
        self.llm_h * self.llm_w
    }

    /// Build the Mistral v15 / Pixtral token span for one image:
    /// `llm_h` rows of `llm_w` `[IMG]` tokens separated by `[IMG_BREAK]` and ending with `[IMG_END]`.
    pub fn token_span(&self, img_id: u32, break_id: u32, end_id: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.llm_h * (self.llm_w + 1));
        for r in 0..self.llm_h {
            out.extend(std::iter::repeat_n(img_id, self.llm_w));
            if r + 1 < self.llm_h {
                out.push(break_id);
            } else {
                out.push(end_id);
            }
        }
        out
    }
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

pub fn prepare_pixtral(
    bytes: &[u8],
    max_edge: usize,
    patch_size: usize,
    merge_size: usize,
) -> Result<PixtralPrepared, String> {
    let rgb = decode_rgb(bytes)?;
    if rgb.w == 0 || rgb.h == 0 {
        return Err("empty image".into());
    }
    let unit = patch_size * merge_size;
    let max_aligned = (max_edge / unit).max(1) * unit;

    let mut h = rgb.h;
    let mut w = rgb.w;
    let ratio = (h as f64 / max_aligned as f64).max(w as f64 / max_aligned as f64);
    if ratio > 1.0 {
        h = ((h as f64 / ratio).floor() as usize).max(1);
        w = ((w as f64 / ratio).floor() as usize).max(1);
    }
    let oh = (h.div_ceil(unit).max(1) * unit).min(max_aligned);
    let ow = (w.div_ceil(unit).max(1) * unit).min(max_aligned);

    let resized = resize_bicubic(&rgb, ow, oh);
    let vit_h = oh / patch_size;
    let vit_w = ow / patch_size;
    let llm_h = vit_h / merge_size;
    let llm_w = vit_w / merge_size;
    let patch_dim = 3 * patch_size * patch_size;
    let mut patches = vec![0u16; vit_h * vit_w * patch_dim];

    for pr in 0..vit_h {
        for pc in 0..vit_w {
            let base = (pr * vit_w + pc) * patch_dim;
            for c in 0..3 {
                let mean = PIXTRAL_MEAN[c];
                let inv_std = 1.0 / PIXTRAL_STD[c];
                let c_off = base + c * patch_size * patch_size;
                for py in 0..patch_size {
                    let y = pr * patch_size + py;
                    let row_off = c_off + py * patch_size;
                    for px in 0..patch_size {
                        let x = pc * patch_size + px;
                        let val = resized.px[(y * ow + x) * 3 + c] as f32 * (1.0 / 255.0);
                        patches[row_off + px] = f32_to_bf16((val - mean) * inv_std);
                    }
                }
            }
        }
    }

    Ok(PixtralPrepared { vit_h, vit_w, llm_h, llm_w, patches_bf16: patches })
}
