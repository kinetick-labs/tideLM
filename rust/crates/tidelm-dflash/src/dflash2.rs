//! Generic config-driven DFlash2 drafter supporting both EXL3 (e.g. 8 bpw mul1) and BF16
//! checkpoints, 4-tap grouped dynamic causal convolution, hybrid sliding-window + full-attention
//! NoPE layers, CandidateSelector top-K walk, and 100% lossless greedy + stochastic rejection
//! sampling.

use std::fs;
use std::path::Path;

use serde_json::Value;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

/// Expected little-endian u32 marker for EXL3 mul1 codebook.
pub const MUL1_EXPECTED: u32 = 0x83dcd12d;

/// Parsed configuration for a DFlash2DraftModel checkpoint (config.json).
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub is_causal: bool,
    pub layer_types: Vec<String>,
    pub no_rope_layers: Vec<usize>,
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub tap_mode: String,
    pub target_layer_ids: Vec<usize>,
    pub is_exl3: bool,
    pub exl3_codebook: Option<String>,
}

impl DFlash2Config {
    pub fn load_dir(dir: &Path) -> Result<Self> {
        let raw = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("dflash2: read config.json in {}: {e}", dir.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        let dc = v.get("dflash_config").unwrap_or(&Value::Null);

        let get_usize = |key: &str, default: Option<usize>| -> Result<usize> {
            if let Some(x) = dc.get(key).and_then(|x| x.as_u64()) {
                return Ok(x as usize);
            }
            if let Some(x) = v.get(key).and_then(|x| x.as_u64()) {
                return Ok(x as usize);
            }
            default.ok_or_else(|| format!("dflash2 config missing integer key '{key}'").into())
        };

        let hidden_size = get_usize("hidden_size", None)?;
        let intermediate_size = get_usize("intermediate_size", None)?;
        let num_hidden_layers = get_usize("num_hidden_layers", None)?;
        let num_attention_heads = get_usize("num_attention_heads", None)?;
        let num_key_value_heads = get_usize("num_key_value_heads", Some(num_attention_heads))?;
        let head_dim = get_usize("head_dim", Some(hidden_size / num_attention_heads))?;
        let vocab_size = get_usize("vocab_size", None)?;
        let rms_norm_eps = v.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let rope_theta = v
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| v.get("rope_theta").and_then(|x| x.as_f64()))
            .unwrap_or(10000.0) as f32;
        let sliding_window = get_usize("sliding_window", Some(4096))?;
        let is_causal = dc
            .get("is_causal")
            .and_then(|x| x.as_bool())
            .or_else(|| v.get("is_causal").and_then(|x| x.as_bool()))
            .unwrap_or(false);

        let layer_types: Vec<String> = match v.get("layer_types").and_then(|x| x.as_array()) {
            Some(arr) => arr
                .iter()
                .map(|s| s.as_str().unwrap_or("sliding_attention").to_string())
                .collect(),
            None => vec!["sliding_attention".to_string(); num_hidden_layers],
        };
        if layer_types.len() != num_hidden_layers {
            return Err(format!(
                "dflash2 config layer_types len {} != num_hidden_layers {}",
                layer_types.len(),
                num_hidden_layers
            )
            .into());
        }

        let no_rope_layers: Vec<usize> = v
            .get("no_rope_layers")
            .and_then(|x| x.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();

        let block_size = get_usize("block_size", Some(16))?;
        let conv_group_size = get_usize("conv_group_size", Some(16))?;
        let conv_kernel_size = get_usize("conv_kernel_size", Some(4))?;
        let mask_token_id = get_usize("mask_token_id", None)? as u32;
        let selector_rank = get_usize("selector_rank", Some(256))?;
        let selector_top_k = get_usize("selector_top_k", Some(32))?;
        let tap_mode = dc
            .get("tap_mode")
            .and_then(|x| x.as_str())
            .or_else(|| v.get("tap_mode").and_then(|x| x.as_str()))
            .unwrap_or("block_readout")
            .to_string();

        let target_layer_ids: Vec<usize> = dc
            .get("target_layer_ids")
            .or_else(|| v.get("target_layer_ids"))
            .and_then(|x| x.as_array())
            .ok_or("dflash2 config missing target_layer_ids")?
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as usize))
            .collect();
        if target_layer_ids.is_empty() {
            return Err("dflash2 config target_layer_ids is empty".into());
        }

        let qcfg = v.get("quantization_config");
        let is_exl3 = qcfg
            .and_then(|q| q.get("quant_method"))
            .and_then(|x| x.as_str())
            == Some("exl3");
        let exl3_codebook = qcfg
            .and_then(|q| q.get("codebook"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());

        if head_dim != 128 {
            return Err(format!("dflash2: only head_dim == 128 is supported, got {head_dim}").into());
        }
        if conv_group_size == 0 || hidden_size % conv_group_size != 0 {
            return Err(format!(
                "dflash2: hidden_size {hidden_size} not divisible by conv_group_size {conv_group_size}"
            )
            .into());
        }
        if selector_top_k == 0 || selector_top_k > 64 {
            return Err(format!("dflash2: selector_top_k {selector_top_k} out of supported range 1..=64").into());
        }
        if selector_rank == 0 || selector_rank > 512 {
            return Err(format!("dflash2: selector_rank {selector_rank} out of supported range 1..=512").into());
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            sliding_window,
            is_causal,
            layer_types,
            no_rope_layers,
            block_size,
            conv_group_size,
            conv_kernel_size,
            mask_token_id,
            selector_rank,
            selector_top_k,
            tap_mode,
            target_layer_ids,
            is_exl3,
            exl3_codebook,
        })
    }

    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .map(|s| s == "sliding_attention")
            .unwrap_or(false)
    }

    pub fn uses_rope(&self, layer: usize) -> bool {
        !self.no_rope_layers.contains(&layer)
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    pub fn conv_proj_dim(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_groups()
    }

    pub fn tap_mode_code(&self) -> i32 {
        if let Ok(ov) = std::env::var("TIDELM_DFLASH_TAP_MODE") {
            match ov.as_str() {
                "mean" => return 1,
                "stream0" => return 2,
                // legacy (pre-fix) un-normalised head-readout taps, kept only for A/B diagnostics
                "raw_readout" | "readout" => return 0,
                "block_readout" | "normed" => return 3,
                _ => {}
            }
        }
        match self.tap_mode.as_str() {
            "mean" => 1,
            "stream0" => 2,
            "wide_residual_readout" => 0,
            // "block_readout" (TensorFold contract): next block's normed mixer input / final-normed h
            _ => 3,
        }
    }
}

/// Convert IEEE 754 binary16 (F16) bits to F32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert F32 to BF16 using IEEE 754 round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Convert IEEE 754 binary16 (F16) bits to BF16 bits (round-to-nearest-even).
#[inline]
pub fn f16_to_bf16(bits: u16) -> u16 {
    f32_to_bf16(f16_to_f32(bits))
}

/// Convert a little-endian F16 byte slice to BF16 u16 elements.
pub fn f16_bytes_to_bf16_u16(bytes: &[u8]) -> Result<Vec<u16>> {
    if bytes.len() % 2 != 0 {
        return Err(format!("f16_bytes_to_bf16_u16: odd byte count {}", bytes.len()).into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f16_to_bf16(bits));
    }
    Ok(out)
}

/// Sampling parameters for DFlash2 speculative verification.
#[derive(Debug, Clone, Copy)]
pub struct DFlashSampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
}

impl DFlashSampleParams {
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0 }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

/// Compute exact normalized target sampling probabilities from raw logits under
/// (temperature, top_k, top_p, min_p).
pub fn target_sampling_probs(logits: &[f32], p: &DFlashSampleParams) -> Vec<f32> {
    let v = logits.len();
    let mut probs = vec![0.0f32; v];
    if v == 0 {
        return probs;
    }
    if p.is_greedy() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        probs[best_i] = 1.0;
        return probs;
    }

    let inv_t = 1.0 / p.temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for (i, &x) in logits.iter().enumerate() {
        let e = ((x - max_l) * inv_t).exp();
        probs[i] = e;
        sum += e as f64;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        probs.fill(0.0);
        probs[best_i] = 1.0;
        return probs;
    }
    let inv_sum = (1.0 / sum) as f32;
    for pr in &mut probs {
        *pr *= inv_sum;
    }

    let need_filter = (p.top_k > 0 && p.top_k < v) || p.top_p < 1.0 || p.min_p > 0.0;
    if !need_filter {
        return probs;
    }

    let max_p = probs.iter().copied().fold(0.0f32, f32::max);
    let min_thresh = if p.min_p > 0.0 { p.min_p * max_p } else { 0.0 };

    let mut idx: Vec<usize> = (0..v).filter(|&i| probs[i] >= min_thresh && probs[i] > 0.0).collect();
    if idx.is_empty() {
        let mut best_i = 0usize;
        for i in 1..v {
            if probs[i] > probs[best_i] {
                best_i = i;
            }
        }
        probs.fill(0.0);
        probs[best_i] = 1.0;
        return probs;
    }

    idx.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    if p.top_k > 0 && idx.len() > p.top_k {
        idx.truncate(p.top_k);
    }
    if p.top_p < 1.0 {
        let mut cdf = 0.0f32;
        let mut keep = 0usize;
        for &i in &idx {
            cdf += probs[i];
            keep += 1;
            if cdf >= p.top_p {
                break;
            }
        }
        idx.truncate(keep.max(1));
    }

    let mut filtered = vec![0.0f32; v];
    let mut fsum = 0.0f64;
    for &i in &idx {
        filtered[i] = probs[i];
        fsum += probs[i] as f64;
    }
    let inv_fsum = (1.0 / fsum.max(1e-30)) as f32;
    for &i in &idx {
        filtered[i] *= inv_fsum;
    }
    filtered
}

#[inline]
fn xorshift64star(state: &mut u64) -> f32 {
    if *state == 0 {
        *state = 0x9e3779b97f4a7c15;
    }
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let rv = x.wrapping_mul(0x2545F4914F6CDD1D);
    ((rv >> 40) as f32) * (1.0 / 16777216.0)
}

fn sample_categorical(probs: &[f32], rng: &mut u64) -> u32 {
    let u = xorshift64star(rng);
    let mut cdf = 0.0f32;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            cdf += p;
            if u < cdf {
                return i as u32;
            }
        }
    }
    last_nz as u32
}

/// 100% bit-exact greedy verification for a DFlash2 draft block.
/// - draft_tokens: [gamma] proposed tokens (d_1 .. d_gamma)
/// - target_argmax: [gamma + 1] target argmax tokens at positions 0 ..= gamma
/// Returns (accepted, bonus_token).
pub fn rejection_sample_greedy(draft_tokens: &[u32], target_argmax: &[u32]) -> (usize, u32) {
    let gamma = draft_tokens.len();
    debug_assert!(target_argmax.len() >= gamma + 1);
    let mut accepted = 0usize;
    while accepted < gamma && target_argmax[accepted] == draft_tokens[accepted] {
        accepted += 1;
    }
    (accepted, target_argmax[accepted])
}

/// 100% lossless speculative rejection sampling matching z-lab/dflash/model.py::_rejection_sample.
/// Returns (accepted, bonus_token).
pub fn rejection_sample_stochastic(
    draft_tokens: &[u32],
    target_probs: &[Vec<f32>],
    draft_cand_ids: &[i32],
    draft_q_probs: &[f32],
    top_k: usize,
    rng_seed: u64,
) -> (usize, u32) {
    let gamma = draft_tokens.len();
    debug_assert!(target_probs.len() >= gamma + 1);
    let mut rng = if rng_seed == 0 { 0x9e3779b97f4a7c15 } else { rng_seed };

    let mut accepted = 0usize;
    for j in 0..gamma {
        let tok = draft_tokens[j] as usize;
        let p = target_probs[j].get(tok).copied().unwrap_or(0.0);
        let cids = &draft_cand_ids[j * top_k..(j + 1) * top_k];
        let qps = &draft_q_probs[j * top_k..(j + 1) * top_k];
        let mut q = 0.0f32;
        for k in 0..top_k {
            if cids[k] as usize == tok {
                q += qps[k];
            }
        }
        let u = xorshift64star(&mut rng);
        if u * q < p {
            accepted += 1;
        } else {
            break;
        }
    }

    if accepted == gamma {
        let bonus = sample_categorical(&target_probs[gamma], &mut rng);
        return (accepted, bonus);
    }

    let mut residual = target_probs[accepted].clone();
    let cids = &draft_cand_ids[accepted * top_k..(accepted + 1) * top_k];
    let qps = &draft_q_probs[accepted * top_k..(accepted + 1) * top_k];
    for k in 0..top_k {
        let id = cids[k] as usize;
        if id < residual.len() {
            residual[id] -= qps[k];
        }
    }
    let mut total = 0.0f64;
    for r in &mut residual {
        if *r < 0.0 {
            *r = 0.0;
        }
        total += *r as f64;
    }
    let bonus = if total > 0.0 {
        let inv = (1.0 / total) as f32;
        for r in &mut residual {
            *r *= inv;
        }
        sample_categorical(&residual, &mut rng)
    } else {
        sample_categorical(&target_probs[accepted], &mut rng)
    };
    (accepted, bonus)
}

// ============================================================================
// CUDA driver (weights, EXL3 + BF16 linear dispatch, session KV, forward pass)
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use std::os::raw::c_void;
    use tidelm_cuda::{DeviceBuffer, Event, Stream};
    use tidelm_kernels::blas::{Blas, Mat, R_16BF};
    use tidelm_kernels::dflash::{
        df2_launch_attn, df2_launch_attn_split, df2_launch_block_qkv, df2_launch_ctx_kv_write, df2_launch_dyn_conv,
        df2_launch_rmsnorm, df2_launch_selector_walk, df2_launch_swiglu_sep, df2_launch_topk_f32,
    };
    use tidelm_kernels::exl3::{
        exl3m_dense_out, exl3m_dense_prefill_fat, exl3m_dense_rot, exl3m_grouped_cap,
        exl3m_grouped_out_strided, CB_MUL1, MAX_MEMBERS,
    };
    use tidelm_kernels::nemochonk::nc_embed_gather_bf16;
    use tidelm_model::safetensors::Shard;

    const EXL3_DECODE_MAX_M: usize = 16;
    const TOPK_CHUNKS: usize = 64;
    const INGEST_CHUNK: usize = 256;
    /// Key splits of the split-K block attention (64 context splits + the block's own keys).
    const ATTN_MAX_SPLITS: usize = 65;

    /// Phases of a DFlash2 speculative round, for the opt-in per-phase profiler.
    pub const PH_VERIFY: usize = 0;
    pub const PH_DRAFT_LAYERS: usize = 1;
    pub const PH_DRAFT_ATTN: usize = 2;
    pub const PH_DRAFT_LM_HEAD: usize = 3;
    pub const PH_DRAFT_SELECT: usize = 4;
    pub const PH_INGEST: usize = 5;
    pub const PH_ACCEPT: usize = 6;
    pub const PH_MISC: usize = 7;
    pub const NUM_PHASES: usize = 8;
    pub const PHASE_NAMES: [&str; NUM_PHASES] =
        ["verify", "draft_layers", "draft_attn", "draft_lm_head", "draft_topk_select", "ingest", "accept_sample", "misc_gpu"];

    /// Opt-in GPU phase profiler (TIDELM_DFLASH_PROFILE=1): CUDA events recorded on the stream at
    /// phase boundaries; the time from one mark to the next is charged to the phase named by the
    /// later mark. Nothing is recorded (no overhead) when the engine does not create one.
    pub struct PhaseProf {
        evs: Vec<Event>,
        tags: Vec<usize>,
        used: usize,
        pub ms: [f64; NUM_PHASES],
        pub rounds: usize,
        pub wall_ms: f64,
    }

    impl PhaseProf {
        pub fn new() -> Result<Self> {
            Ok(Self { evs: Vec::new(), tags: Vec::new(), used: 0, ms: [0.0; NUM_PHASES], rounds: 0, wall_ms: 0.0 })
        }
        /// Start a round (records the reference event).
        pub fn begin(&mut self, stream: &Stream) -> Result<()> {
            self.used = 0;
            self.mark(stream, PH_MISC)
        }
        /// Charge the GPU time since the previous mark to `phase`.
        pub fn mark(&mut self, stream: &Stream, phase: usize) -> Result<()> {
            if self.used == self.evs.len() {
                self.evs.push(Event::timing()?);
                self.tags.push(0);
            }
            self.evs[self.used].record(stream)?;
            self.tags[self.used] = phase;
            self.used += 1;
            Ok(())
        }
        /// After the stream reached the last mark: accumulate the phase times of this round.
        pub fn finish(&mut self) -> Result<()> {
            if self.used == 0 {
                return Ok(());
            }
            self.evs[self.used - 1].synchronize()?;
            for i in 1..self.used {
                let dt = self.evs[i].elapsed_ms(&self.evs[i - 1])? as f64;
                self.ms[self.tags[i]] += dt;
            }
            self.used = 0;
            self.rounds += 1;
            Ok(())
        }
        pub fn reset(&mut self) {
            self.ms = [0.0; NUM_PHASES];
            self.rounds = 0;
            self.wall_ms = 0.0;
        }
    }

    fn buf_bytes<T: Copy>(b: &DeviceBuffer<T>) -> usize { b.len() * std::mem::size_of::<T>() }

    // ---- P0 debug dump (TIDELM_DFLASH_DUMP=<dir>, TIDELM_DFLASH_DUMP_N=<drafts>, default 4) ----
    static DUMP_DRAFTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn dump_dir() -> Option<String> {
        std::env::var("TIDELM_DFLASH_DUMP").ok().filter(|s| !s.is_empty())
    }
    fn dump_limit() -> usize {
        std::env::var("TIDELM_DFLASH_DUMP_N").ok().and_then(|s| s.parse().ok()).unwrap_or(4)
    }
    fn dump_active_draft() -> Option<(String, usize)> {
        let dir = dump_dir()?;
        let n = DUMP_DRAFTS.load(std::sync::atomic::Ordering::Relaxed);
        if n < dump_limit() { Some((dir, n)) } else { None }
    }
    fn dump_bytes<T: Copy>(path: &str, v: &[T], append: bool) {
        use std::io::Write;
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let f = if append {
            std::fs::OpenOptions::new().create(true).append(true).open(path)
        } else {
            std::fs::File::create(path)
        };
        if let Ok(mut f) = f { let _ = f.write_all(bytes); }
    }
    fn dump_dev<T: Copy + Default>(stream: &Stream, path: &str, buf: &DeviceBuffer<T>, elems: usize) -> Result<()> {
        stream.synchronize()?;
        let all = buf.download()?;
        dump_bytes(path, &all[..elems.min(all.len())], false);
        Ok(())
    }

    fn ck(rc: i32, what: &str) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("dflash2 {what}: CUDA error {rc}").into())
        }
    }

    fn read_bytes(shard: &Shard, name: &str) -> Result<Vec<u8>> {
        let meta = shard.meta(name)?;
        let mut buf = vec![0u8; meta.nbytes()];
        shard.file.pread_buffered(&mut buf, meta.lo)?;
        Ok(buf)
    }

    fn upload_u16_raw(shard: &Shard, name: &str) -> Result<DeviceBuffer<u16>> {
        let bytes = read_bytes(shard, name)?;
        if bytes.len() % 2 != 0 {
            return Err(format!("{name}: odd byte length {}", bytes.len()).into());
        }
        let vals: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(DeviceBuffer::from_slice(&vals)?)
    }

    /// Upload a tensor as BF16 on GPU, automatically converting F16 -> BF16 on host if needed.
    fn upload_as_bf16(shard: &Shard, name: &str) -> Result<DeviceBuffer<u16>> {
        let meta = shard.meta(name)?;
        let bytes = read_bytes(shard, name)?;
        let vals = match meta.dtype.as_str() {
            "BF16" => bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            "F16" => f16_bytes_to_bf16_u16(&bytes)?,
            other => return Err(format!("{name}: expected BF16 or F16, got {other}").into()),
        };
        Ok(DeviceBuffer::from_slice(&vals)?)
    }

    /// A linear layer that can be either EXL3 quantized (mul1) or unquantized BF16 (with F16->BF16 support).
    pub enum DFlashLinear {
        Bf16 {
            k: usize,
            n: usize,
            w: DeviceBuffer<u16>,
        },
        Exl3 {
            k: usize,
            n: usize,
            k2: i32,
            cb: i32,
            trellis: DeviceBuffer<u16>,
            suh: DeviceBuffer<u16>,
            svh: DeviceBuffer<u16>,
            ptr_table: DeviceBuffer<i64>,
            k2_table: DeviceBuffer<i32>,
        },
    }

    impl DFlashLinear {
        pub fn load(shard: &Shard, prefix: &str) -> Result<Self> {
            let tr_name = format!("{prefix}.trellis");
            if let Ok(tr_meta) = shard.meta(&tr_name) {
                let mul_name = format!("{prefix}.mul1");
                let mul_bytes = read_bytes(shard, &mul_name)?;
                if mul_bytes.len() != 4 {
                    return Err(format!("{mul_name}: expected 4 bytes, got {}", mul_bytes.len()).into());
                }
                let got = u32::from_le_bytes([mul_bytes[0], mul_bytes[1], mul_bytes[2], mul_bytes[3]]);
                if got != MUL1_EXPECTED {
                    return Err(format!(
                        "{mul_name}: expected mul1 0x{MUL1_EXPECTED:08x}, got 0x{got:08x}"
                    )
                    .into());
                }
                if tr_meta.shape.len() != 3 {
                    return Err(format!("{tr_name}: expected 3D trellis, got {:?}", tr_meta.shape).into());
                }
                let k = tr_meta.shape[0] * 16;
                let n = tr_meta.shape[1] * 16;
                let tw = tr_meta.shape[2];
                if tw == 0 || tw % 8 != 0 {
                    return Err(format!("{tr_name}: invalid trellis width {tw}").into());
                }
                let k2 = (tw / 8) as i32;
                let trellis = upload_u16_raw(shard, &tr_name)?;
                let suh = upload_u16_raw(shard, &format!("{prefix}.suh"))?;
                let svh = upload_u16_raw(shard, &format!("{prefix}.svh"))?;
                let ptr_table = DeviceBuffer::from_slice(&[trellis.raw() as i64])?;
                let k2_table = DeviceBuffer::from_slice(&[k2])?;
                Ok(Self::Exl3 {
                    k,
                    n,
                    k2,
                    cb: CB_MUL1,
                    trellis,
                    suh,
                    svh,
                    ptr_table,
                    k2_table,
                })
            } else {
                let w_name = format!("{prefix}.weight");
                let meta = shard.meta(&w_name)?;
                if meta.shape.len() != 2 {
                    return Err(format!("{w_name}: expected 2D weight, got {:?}", meta.shape).into());
                }
                let n = meta.shape[0];
                let k = meta.shape[1];
                let w = upload_as_bf16(shard, &w_name)?;
                Ok(Self::Bf16 { k, n, w })
            }
        }

        pub fn bytes(&self) -> usize {
            match self {
                Self::Bf16 { w, .. } => buf_bytes(&w),
                Self::Exl3 { trellis, suh, svh, .. } => buf_bytes(&trellis) + buf_bytes(&suh) + buf_bytes(&svh),
            }
        }
    }

    struct DFlash2Layer {
        input_layernorm: DeviceBuffer<u16>,
        post_attention_layernorm: DeviceBuffer<u16>,
        attn_conv_base: DeviceBuffer<u16>,
        attn_conv_proj: DFlashLinear,
        mlp_conv_base: DeviceBuffer<u16>,
        mlp_conv_proj: DFlashLinear,
        q_norm: DeviceBuffer<u16>,
        k_norm: DeviceBuffer<u16>,
        q_proj: DFlashLinear,
        k_proj: DFlashLinear,
        v_proj: DFlashLinear,
        o_proj: DFlashLinear,
        gate_proj: DFlashLinear,
        up_proj: DFlashLinear,
        down_proj: DFlashLinear,
        is_sliding: bool,
        use_rope: bool,
    }

    impl DFlash2Layer {
        fn bytes(&self) -> usize {
            buf_bytes(&self.input_layernorm)
                + buf_bytes(&self.post_attention_layernorm)
                + buf_bytes(&self.attn_conv_base)
                + self.attn_conv_proj.bytes()
                + buf_bytes(&self.mlp_conv_base)
                + self.mlp_conv_proj.bytes()
                + buf_bytes(&self.q_norm)
                + buf_bytes(&self.k_norm)
                + self.q_proj.bytes()
                + self.k_proj.bytes()
                + self.v_proj.bytes()
                + self.o_proj.bytes()
                + self.gate_proj.bytes()
                + self.up_proj.bytes()
                + self.down_proj.bytes()
        }
    }

    struct DFlash2Selector {
        hidden_projection: DFlashLinear,
        predecessor_codebook: DeviceBuffer<u16>,
        successor_codebook: DeviceBuffer<u16>,
    }

    impl DFlash2Selector {
        fn bytes(&self) -> usize {
            self.hidden_projection.bytes()
                + buf_bytes(&self.predecessor_codebook)
                + buf_bytes(&self.successor_codebook)
        }
    }

    struct LayerKv {
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
        cap: usize,
        is_ring: bool,
    }

    /// Per-session KV cache for the DFlash2 drafter (sliding-window rings for layers 0..3,
    /// linear full-attention cache for layer 4).
    pub struct DFlash2SessionKv {
        layers: Vec<LayerKv>,
        pub ctx_len: usize,
    }

    impl DFlash2SessionKv {
        pub fn new(cfg: &DFlash2Config, max_seq: usize) -> Result<Self> {
            let kvw = cfg.num_key_value_heads * cfg.head_dim;
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                let is_ring = cfg.is_sliding(l);
                let cap = if is_ring { cfg.sliding_window } else { max_seq };
                layers.push(LayerKv {
                    k: DeviceBuffer::zeroed(cap * kvw)?,
                    v: DeviceBuffer::zeroed(cap * kvw)?,
                    cap,
                    is_ring,
                });
            }
            Ok(Self { layers, ctx_len: 0 })
        }

        pub fn reset(&mut self) {
            self.ctx_len = 0;
        }

        pub fn rewind(&mut self, new_ctx_len: usize) {
            self.ctx_len = new_ctx_len;
        }

        pub fn bytes(&self) -> usize {
            self.layers.iter().map(|l| buf_bytes(&l.k) + buf_bytes(&l.v)).sum()
        }
    }

    /// Output of one DFlash2 draft block proposal.
    #[derive(Debug, Clone)]
    pub struct DFlash2Proposal {
        /// Proposed draft tokens [block_size - 1] (positions 1..block_size).
        pub tokens: Vec<u32>,
        /// Candidate token IDs [(block_size - 1) * top_k] when stochastic.
        pub cand_ids: Vec<i32>,
        /// Proposal probabilities [(block_size - 1) * top_k] when stochastic (temperature > 0).
        pub q_probs: Option<Vec<f32>>,
    }

    struct Scratch {
        exl3_xh: DeviceBuffer<u16>,
        exl3_z: DeviceBuffer<f32>,
        exl3_single_uid: DeviceBuffer<i32>,
        exl3_single_cnts: DeviceBuffer<i32>,
        exl3_single_mem: DeviceBuffer<i32>,
        block_tokens: DeviceBuffer<i32>,
        ctx_proj: DeviceBuffer<u16>,
        ctx_k: DeviceBuffer<u16>,
        ctx_v: DeviceBuffer<u16>,
        h: DeviceBuffer<u16>,
        h_norm: DeviceBuffer<u16>,
        conv_dyn: DeviceBuffer<u16>,
        conv_out: DeviceBuffer<u16>,
        q_raw: DeviceBuffer<u16>,
        k_raw: DeviceBuffer<u16>,
        v_raw: DeviceBuffer<u16>,
        q: DeviceBuffer<u16>,
        kb: DeviceBuffer<u16>,
        vb: DeviceBuffer<u16>,
        attn_out: DeviceBuffer<u16>,
        o_out: DeviceBuffer<u16>,
        gate: DeviceBuffer<u16>,
        up: DeviceBuffer<u16>,
        sw: DeviceBuffer<u16>,
        down: DeviceBuffer<u16>,
        logits_f32: DeviceBuffer<f32>,
        sel_z: DeviceBuffer<u16>,
        topk_part_v: DeviceBuffer<f32>,
        topk_part_i: DeviceBuffer<i32>,
        cand_vals: DeviceBuffer<f32>,
        cand_ids: DeviceBuffer<i32>,
        draft_tokens: DeviceBuffer<i32>,
        draft_probs: DeviceBuffer<f32>,
        attn_ml: DeviceBuffer<f32>,
        attn_acc: DeviceBuffer<f32>,
        attn_ref: DeviceBuffer<u16>,
    }

    /// Loaded DFlash2 drafter (EXL3 8bpw or BF16) + reusable workspace.
    pub struct DFlash2Drafter {
        pub cfg: DFlash2Config,
        pub max_block_size: usize,
        fc: DFlashLinear,
        hidden_norm: DeviceBuffer<u16>,
        layers: Vec<DFlash2Layer>,
        norm: DeviceBuffer<u16>,
        selector: DFlash2Selector,
        scratch: Scratch,
    }

    impl DFlash2Drafter {
        pub fn load(dir: &Path, block_size_override: Option<usize>) -> Result<Self> {
            let cfg = DFlash2Config::load_dir(dir)?;
            let max_block_size = block_size_override
                .unwrap_or(cfg.block_size)
                .clamp(2, cfg.block_size);
            let shard = Shard::open(&dir.join("model.safetensors"))?;

            let fc = DFlashLinear::load(&shard, "fc")?;
            let hidden_norm = upload_as_bf16(&shard, "hidden_norm.weight")?;
            let norm = upload_as_bf16(&shard, "norm.weight")?;

            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                let p = format!("layers.{l}");
                layers.push(DFlash2Layer {
                    input_layernorm: upload_as_bf16(&shard, &format!("{p}.input_layernorm.weight"))?,
                    post_attention_layernorm: upload_as_bf16(
                        &shard,
                        &format!("{p}.post_attention_layernorm.weight"),
                    )?,
                    attn_conv_base: upload_as_bf16(&shard, &format!("{p}.attention_conv.base_kernel"))?,
                    attn_conv_proj: DFlashLinear::load(
                        &shard,
                        &format!("{p}.attention_conv.kernel_projection"),
                    )?,
                    mlp_conv_base: upload_as_bf16(&shard, &format!("{p}.mlp_conv.base_kernel"))?,
                    mlp_conv_proj: DFlashLinear::load(
                        &shard,
                        &format!("{p}.mlp_conv.kernel_projection"),
                    )?,
                    q_norm: upload_as_bf16(&shard, &format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: upload_as_bf16(&shard, &format!("{p}.self_attn.k_norm.weight"))?,
                    q_proj: DFlashLinear::load(&shard, &format!("{p}.self_attn.q_proj"))?,
                    k_proj: DFlashLinear::load(&shard, &format!("{p}.self_attn.k_proj"))?,
                    v_proj: DFlashLinear::load(&shard, &format!("{p}.self_attn.v_proj"))?,
                    o_proj: DFlashLinear::load(&shard, &format!("{p}.self_attn.o_proj"))?,
                    gate_proj: DFlashLinear::load(&shard, &format!("{p}.mlp.gate_proj"))?,
                    up_proj: DFlashLinear::load(&shard, &format!("{p}.mlp.up_proj"))?,
                    down_proj: DFlashLinear::load(&shard, &format!("{p}.mlp.down_proj"))?,
                    is_sliding: cfg.is_sliding(l),
                    use_rope: cfg.uses_rope(l),
                });
            }

            let hidden_projection = DFlashLinear::load(&shard, "candidate_selector.hidden_projection")?;
            let predecessor_codebook = upload_as_bf16(&shard, "candidate_selector.predecessor_codebook")
                .or_else(|_| upload_as_bf16(&shard, "candidate_selector.predecessor_codebook.weight"))?;
            let successor_codebook = upload_as_bf16(&shard, "candidate_selector.successor_codebook")
                .or_else(|_| upload_as_bf16(&shard, "candidate_selector.successor_codebook.weight"))?;
            let selector = DFlash2Selector {
                hidden_projection,
                predecessor_codebook,
                successor_codebook,
            };

            let d = cfg.hidden_size;
            let inter = cfg.intermediate_size;
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kvw = cfg.num_key_value_heads * cfg.head_dim;
            let tap_in = cfg.target_layer_ids.len() * d;
            let max_k = tap_in.max(inter).max(d);
            let max_n = inter.max(q_dim).max(d);
            let max_rows = INGEST_CHUNK.max(cfg.block_size);

            let single_uid = DeviceBuffer::from_slice(&[0i32])?;
            // Per-rows member table: for rows=r (1..=16), entries 0..r are j*32 and r..16 are -1 sentinel.
            // Without -1 sentinels, exl3m_grouped_cap/out writes RMAX rows (4/8/16) onto row 0!
            // ucount must always be 1 (single dense matrix = 1 active expert).
            let single_cnts: Vec<i32> = vec![1i32; EXL3_DECODE_MAX_M + 1];
            let mut single_mem = vec![-1i32; (EXL3_DECODE_MAX_M + 1) * (MAX_MEMBERS as usize)];
            for r in 1..=EXL3_DECODE_MAX_M {
                for j in 0..r {
                    single_mem[r * (MAX_MEMBERS as usize) + j] = (j as i32) * 32;
                }
            }

            // The drafter always runs its native block (cfg.block_size rows: anchor + masks, the training
            // shape); max_block_size only caps how many proposals a round verifies.
            let nb = cfg.block_size.max(2);
            let steps = nb - 1;
            let scratch = Scratch {
                exl3_xh: DeviceBuffer::zeroed(max_rows * max_k)?,
                exl3_z: DeviceBuffer::zeroed(EXL3_DECODE_MAX_M * max_n * 8)?,
                exl3_single_uid: single_uid,
                exl3_single_cnts: DeviceBuffer::from_slice(&single_cnts)?,
                exl3_single_mem: DeviceBuffer::from_slice(&single_mem)?,
                block_tokens: DeviceBuffer::zeroed(nb)?,
                ctx_proj: DeviceBuffer::zeroed(INGEST_CHUNK * d)?,
                ctx_k: DeviceBuffer::zeroed(INGEST_CHUNK * kvw)?,
                ctx_v: DeviceBuffer::zeroed(INGEST_CHUNK * kvw)?,
                h: DeviceBuffer::zeroed(nb * d)?,
                h_norm: DeviceBuffer::zeroed(nb * d)?,
                conv_dyn: DeviceBuffer::zeroed(nb * cfg.conv_proj_dim())?,
                conv_out: DeviceBuffer::zeroed(nb * d)?,
                q_raw: DeviceBuffer::zeroed(nb * q_dim)?,
                k_raw: DeviceBuffer::zeroed(nb * kvw)?,
                v_raw: DeviceBuffer::zeroed(nb * kvw)?,
                q: DeviceBuffer::zeroed(nb * q_dim)?,
                kb: DeviceBuffer::zeroed(nb * kvw)?,
                vb: DeviceBuffer::zeroed(nb * kvw)?,
                attn_out: DeviceBuffer::zeroed(nb * q_dim)?,
                o_out: DeviceBuffer::zeroed(nb * d)?,
                gate: DeviceBuffer::zeroed(nb * inter)?,
                up: DeviceBuffer::zeroed(nb * inter)?,
                sw: DeviceBuffer::zeroed(nb * inter)?,
                down: DeviceBuffer::zeroed(nb * d)?,
                logits_f32: DeviceBuffer::zeroed(steps * cfg.vocab_size)?,
                sel_z: DeviceBuffer::zeroed(steps * cfg.selector_rank)?,
                topk_part_v: DeviceBuffer::zeroed(steps * TOPK_CHUNKS * cfg.selector_top_k)?,
                topk_part_i: DeviceBuffer::zeroed(steps * TOPK_CHUNKS * cfg.selector_top_k)?,
                cand_vals: DeviceBuffer::zeroed(steps * cfg.selector_top_k)?,
                cand_ids: DeviceBuffer::zeroed(steps * cfg.selector_top_k)?,
                draft_tokens: DeviceBuffer::zeroed(steps)?,
                draft_probs: DeviceBuffer::zeroed(steps * cfg.selector_top_k)?,
                attn_ml: DeviceBuffer::zeroed(ATTN_MAX_SPLITS * nb * cfg.num_attention_heads * 2)?,
                attn_acc: DeviceBuffer::zeroed(ATTN_MAX_SPLITS * nb * cfg.num_attention_heads * cfg.head_dim)?,
                attn_ref: DeviceBuffer::zeroed(nb * q_dim)?,
            };

            Ok(Self {
                cfg,
                max_block_size,
                fc,
                hidden_norm,
                layers,
                norm,
                selector,
                scratch,
            })
        }

        pub fn weight_bytes(&self) -> usize {
            self.fc.bytes()
                + buf_bytes(&self.hidden_norm)
                + buf_bytes(&self.norm)
                + self.layers.iter().map(|l| l.bytes()).sum::<usize>()
                + self.selector.bytes()
        }

        fn run_linear(
            &self,
            stream: &Stream,
            blas: &Blas,
            lin: &DFlashLinear,
            x: *const c_void,
            out: *mut c_void,
            rows: usize,
        ) -> Result<()> {
            let st = stream.raw();
            match lin {
                DFlashLinear::Bf16 { k, n, w } => {
                    blas.gemm_rm(
                        rows,
                        *n,
                        *k,
                        Mat { ptr: x, ty: R_16BF, ld: *k as i64 },
                        Mat { ptr: w.raw(), ty: R_16BF, ld: *k as i64 },
                        true,
                        out,
                        R_16BF,
                        *n as i64,
                    )
                    .map_err(|e| format!("dflash2 gemm_rm: {e}"))?;
                    Ok(())
                }
                DFlashLinear::Exl3 {
                    k,
                    n,
                    k2,
                    cb,
                    trellis,
                    suh,
                    svh,
                    ptr_table,
                    k2_table,
                } => {
                    // rows > 16 (ingest chunks of up to 256 tap rows) take the fat prefill tile at every
                    // width, 8bpw (k2 = 16) included: dense_prefill_fat_kernel<CB, 16> matches the 16-row
                    // grouped path to 1 bf16 ulp (tools/dpf_k2_test.cu). Its CUDA 715 was a ptxas misencoding
                    // of the L2 evict-first cp.async at K2 = 16 (misaligned desc[UR1], --evict-first 1 only);
                    // the hint is now off for that instantiation (exl3_moe_cuda.cu), so no 16-row chunking.
                    unsafe {
                        exl3m_dense_rot(
                            x,
                            *k as i32,
                            suh.raw(),
                            self.scratch.exl3_xh.raw(),
                            rows as i32,
                            *k as i32,
                            1,
                            1,
                            st,
                        );
                        if rows <= EXL3_DECODE_MAX_M {
                            let (sk, nt) = if *n <= 1536 && *k % 256 == 0 {
                                (4, 4)
                            } else if *n <= 3072 && *k % 256 == 0 {
                                (4, 8)
                            } else {
                                (1, 8)
                            };
                            if sk == 1 && nt == 8 {
                                exl3m_grouped_out_strided(
                                    self.scratch.exl3_xh.raw(),
                                    self.scratch.exl3_xh.raw(),
                                    ptr_table.raw(),
                                    ptr_table.raw(),
                                    k2_table.raw(),
                                    k2_table.raw(),
                                    self.scratch.exl3_single_uid.raw(),
                                    self.scratch.exl3_single_cnts.ptr_at(rows),
                                    self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                                    self.scratch.exl3_z.raw(),
                                    *k as i32,
                                    *n as i32,
                                    rows as i32,
                                    1,
                                    MAX_MEMBERS,
                                    1,
                                    1,
                                    1,
                                    8,
                                    4,
                                    -2,
                                    2,
                                    *k2,
                                    *cb,
                                    rows as i32,
                                    svh.raw(),
                                    out,
                                    1,
                                    *n as i32,
                                    st,
                                );
                            } else {
                                exl3m_grouped_cap(
                                    self.scratch.exl3_xh.raw(),
                                    self.scratch.exl3_xh.raw(),
                                    ptr_table.raw(),
                                    ptr_table.raw(),
                                    k2_table.raw(),
                                    k2_table.raw(),
                                    self.scratch.exl3_single_uid.raw(),
                                    self.scratch.exl3_single_cnts.ptr_at(rows),
                                    self.scratch.exl3_single_mem.ptr_at(rows * (MAX_MEMBERS as usize)),
                                    self.scratch.exl3_z.raw(),
                                    *k as i32,
                                    *n as i32,
                                    rows as i32,
                                    sk,
                                    MAX_MEMBERS,
                                    1,
                                    1,
                                    1,
                                    nt,
                                    4,
                                    -2,
                                    2,
                                    *k2,
                                    *cb,
                                    rows as i32,
                                    st,
                                );
                                exl3m_dense_out(
                                    self.scratch.exl3_z.raw(),
                                    svh.raw(),
                                    out,
                                    rows as i32,
                                    *n as i32,
                                    sk,
                                    1,
                                    1,
                                    *n as i32,
                                    st,
                                );
                            }
                        } else {
                            exl3m_dense_prefill_fat(
                                self.scratch.exl3_xh.raw(),
                                trellis.raw(),
                                svh.raw(),
                                out,
                                rows as i32,
                                *k as i32,
                                *n as i32,
                                *n as i32,
                                *k2,
                                *cb,
                                1,
                                st,
                            );
                        }
                    }
                    ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3_linear")
                }
            }
        }

        /// Ingest num_tokens target tap rows ([num_tokens, num_taps, hidden_size] BF16)
        /// into the drafter's per-session KV cache, advancing kv.ctx_len by num_tokens.
        pub fn ingest_taps(
            &self,
            stream: &Stream,
            blas: &Blas,
            kv: &mut DFlash2SessionKv,
            taps_dev: *const c_void,
            num_tokens: usize,
        ) -> Result<()> {
            if num_tokens == 0 {
                return Ok(());
            }
            let st = stream.raw();
            let d = self.cfg.hidden_size;
            let tap_in = self.cfg.target_layer_ids.len() * d;
            let kvh = self.cfg.num_key_value_heads as i32;
            let eps = self.cfg.rms_norm_eps;
            let theta = self.cfg.rope_theta;

            if let Some(dir) = dump_dir() {
                if DUMP_DRAFTS.load(std::sync::atomic::Ordering::Relaxed) < dump_limit() {
                    stream.synchronize()?;
                    let mut host = vec![0u16; num_tokens * tap_in];
                    tidelm_cuda::check(unsafe { tidelm_cuda::ffi::cudaMemcpy(host.as_mut_ptr() as *mut c_void, taps_dev, host.len() * 2, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_HOST) }, "dump taps")?;
                    dump_bytes(&format!("{dir}/taps.bin"), &host, true);
                    dump_bytes(&format!("{dir}/taps_log.txt"), format!("{} {}\n", kv.ctx_len, num_tokens).as_bytes(), true);
                }
            }

            let mut off = 0usize;
            while off < num_tokens {
                let rows = (num_tokens - off).min(INGEST_CHUNK);
                let src = unsafe { (taps_dev as *const u16).add(off * tap_in) as *const c_void };
                self.run_linear(stream, blas, &self.fc, src, self.scratch.ctx_proj.raw(), rows)?;
                ck(
                    unsafe {
                        df2_launch_rmsnorm(
                            st,
                            self.scratch.ctx_proj.raw(),
                            self.hidden_norm.raw(),
                            self.scratch.ctx_proj.raw(),
                            rows as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "hidden_norm",
                )?;
                let pos_start = kv.ctx_len as i64;
                for (l, layer) in self.layers.iter().enumerate() {
                    self.run_linear(
                        stream,
                        blas,
                        &layer.k_proj,
                        self.scratch.ctx_proj.raw(),
                        self.scratch.ctx_k.raw(),
                        rows,
                    )?;
                    self.run_linear(
                        stream,
                        blas,
                        &layer.v_proj,
                        self.scratch.ctx_proj.raw(),
                        self.scratch.ctx_v.raw(),
                        rows,
                    )?;
                    let lkv = &kv.layers[l];
                    ck(
                        unsafe {
                            df2_launch_ctx_kv_write(
                                st,
                                self.scratch.ctx_k.raw(),
                                self.scratch.ctx_v.raw(),
                                layer.k_norm.raw(),
                                pos_start,
                                rows as i32,
                                kvh,
                                eps,
                                theta,
                                layer.use_rope as i32,
                                lkv.cap as i64,
                                lkv.is_ring as i32,
                                lkv.k.raw(),
                                lkv.v.raw(),
                            )
                        },
                        "ctx_kv_write",
                    )?;
                }
                kv.ctx_len += rows;
                off += rows;
            }
            Ok(())
        }

        /// Run one DFlash2 block-diffusion draft pass of length block_size (2..=max_block_size)
        /// starting from anchor_token, reusing the target's embed_dev and lm_head closure.
        pub fn draft_block<F>(
            &self,
            stream: &Stream,
            blas: &Blas,
            kv: &DFlash2SessionKv,
            embed_dev: *const c_void,
            anchor_token: u32,
            block_size: usize,
            temperature: f32,
            seed: u64,
            run_lm_head: F,
        ) -> Result<DFlash2Proposal>
        where
            F: FnMut(*const c_void, usize, *mut c_void) -> Result<()>,
        {
            let steps = self.draft_block_dev(
                stream, blas, kv, embed_dev, anchor_token, block_size, temperature, seed, run_lm_head, None,
            )?;
            stream.synchronize()?;
            let raw_toks = self.scratch.draft_tokens.download()?;
            let tokens: Vec<u32> = raw_toks[..steps].iter().map(|&x| x as u32).collect();
            let (cand_ids, q_probs) = if temperature > 0.0 {
                let n = steps * self.cfg.selector_top_k;
                let cids = self.scratch.cand_ids.download()?[..n].to_vec();
                let qp = self.scratch.draft_probs.download()?[..n].to_vec();
                (cids, Some(qp))
            } else {
                (Vec::new(), None)
            };
            Ok(DFlash2Proposal { tokens, cand_ids, q_probs })
        }

        /// Device pointers of the last draft_block_dev: tokens [steps] i32, candidate ids and proposal
        /// probabilities [steps][selector_top_k] (probabilities only written when temperature > 0).
        pub fn draft_tokens_ptr(&self) -> *const c_void { self.scratch.draft_tokens.raw() }
        pub fn cand_ids_ptr(&self) -> *const c_void { self.scratch.cand_ids.raw() }
        pub fn draft_probs_ptr(&self) -> *const c_void { self.scratch.draft_probs.raw() }

        /// Block attention: split-K GQA kernel (default) or attn_k (TIDELM_DFLASH_ATTN=old, or a shape
        /// the split kernel does not cover). TIDELM_DFLASH_ATTN_CHECK=N runs both on the first N calls and
        /// prints the max |difference| (validation only: it synchronizes).
        #[allow(clippy::too_many_arguments)]
        fn run_attn(
            &self, stream: &Stream, lkv: &LayerKv, ctx_len: usize, sw: i32, is_causal: i32, rows: usize,
            qh: i32, kvh: i32, scale: f32,
        ) -> Result<()> {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::OnceLock;
            static MODE_OLD: OnceLock<bool> = OnceLock::new();
            static CHECK_LEFT: OnceLock<AtomicUsize> = OnceLock::new();
            let old = *MODE_OLD.get_or_init(|| std::env::var("TIDELM_DFLASH_ATTN").map(|v| v == "old").unwrap_or(false));
            let check_left = CHECK_LEFT.get_or_init(|| {
                AtomicUsize::new(std::env::var("TIDELM_DFLASH_ATTN_CHECK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
            });
            let st = stream.raw();
            let launch_old = |out: *mut c_void| -> Result<()> {
                ck(
                    unsafe {
                        df2_launch_attn(
                            st, self.scratch.q.raw(), self.scratch.kb.raw(), self.scratch.vb.raw(),
                            lkv.k.raw(), lkv.v.raw(), ctx_len as i64, lkv.cap as i64, lkv.is_ring as i32, sw,
                            is_causal, rows as i32, qh, kvh, scale, out,
                        )
                    },
                    "attn",
                )
            };
            if old {
                return launch_old(self.scratch.attn_out.raw());
            }
            let rc = unsafe {
                df2_launch_attn_split(
                    st, self.scratch.q.raw(), self.scratch.kb.raw(), self.scratch.vb.raw(),
                    lkv.k.raw(), lkv.v.raw(), ctx_len as i64, lkv.cap as i64, lkv.is_ring as i32, sw,
                    is_causal, rows as i32, qh, kvh, scale, self.scratch.attn_ml.raw(),
                    self.scratch.attn_acc.raw(), ATTN_MAX_SPLITS as i32, self.scratch.attn_out.raw(),
                )
            };
            if rc == -1 {
                return launch_old(self.scratch.attn_out.raw());
            }
            ck(rc, "attn_split")?;
            if check_left.load(Ordering::Relaxed) > 0 {
                check_left.fetch_sub(1, Ordering::Relaxed);
                launch_old(self.scratch.attn_ref.raw())?;
                stream.synchronize()?;
                let n = rows * qh as usize * self.cfg.head_dim;
                let a = self.scratch.attn_out.download()?;
                let b = self.scratch.attn_ref.download()?;
                let bf = |x: u16| f32::from_bits((x as u32) << 16);
                let (mut maxd, mut maxv) = (0f32, 0f32);
                for i in 0..n {
                    maxd = maxd.max((bf(a[i]) - bf(b[i])).abs());
                    maxv = maxv.max(bf(b[i]).abs());
                }
                eprintln!(
                    "[dflash2-attn-check] ctx_len={ctx_len} sw={sw} rows={rows} split-vs-attn_k max|d|={maxd:.3e} max|ref|={maxv:.3e}"
                );
            }
            Ok(())
        }

        /// One DFlash2 draft pass, enqueued only (no host sync): always the native block
        /// (cfg.block_size rows), proposals for the first `block_size - 1` positions (lm_head, top-k and
        /// the selector walk only on those rows). Returns the number of proposals (steps).
        #[allow(clippy::too_many_arguments)]
        pub fn draft_block_dev<F>(
            &self,
            stream: &Stream,
            blas: &Blas,
            kv: &DFlash2SessionKv,
            embed_dev: *const c_void,
            anchor_token: u32,
            block_size: usize,
            temperature: f32,
            seed: u64,
            mut run_lm_head: F,
            mut prof: Option<&mut PhaseProf>,
        ) -> Result<usize>
        where
            F: FnMut(*const c_void, usize, *mut c_void) -> Result<()>,
        {
            let b = self.cfg.block_size.max(2);
            let steps = block_size.clamp(2, self.max_block_size.min(b)) - 1;
            macro_rules! mark {
                ($ph:expr) => {
                    if let Some(p) = prof.as_deref_mut() {
                        p.mark(stream, $ph)?;
                    }
                };
            }
            let st = stream.raw();
            let d = self.cfg.hidden_size;
            let qh = self.cfg.num_attention_heads as i32;
            let kvh = self.cfg.num_key_value_heads as i32;
            let eps = self.cfg.rms_norm_eps;
            let theta = self.cfg.rope_theta;
            let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
            let conv_k = self.cfg.conv_kernel_size as i32;
            let conv_g = self.cfg.conv_group_size as i32;
            let is_causal = self.cfg.is_causal as i32;

            let mut toks = vec![self.cfg.mask_token_id as i32; b];
            toks[0] = anchor_token as i32;
            self.scratch.block_tokens.upload_async(0, &toks, stream)?;
            ck(
                unsafe {
                    nc_embed_gather_bf16(
                        st,
                        embed_dev,
                        self.scratch.block_tokens.raw(),
                        self.scratch.h.raw(),
                        b as i32,
                        d as i32,
                    )
                },
                "draft_embed",
            )?;
            if let Some((dir, n)) = dump_active_draft() {
                dump_dev(stream, &format!("{dir}/d{n}_emb.bin"), &self.scratch.h, b * d)?;
            }

            mark!(PH_MISC);
            let pos_start = kv.ctx_len as i64;
            for (l, layer) in self.layers.iter().enumerate() {
                ck(
                    unsafe {
                        df2_launch_rmsnorm(
                            st,
                            self.scratch.h.raw(),
                            layer.input_layernorm.raw(),
                            self.scratch.h_norm.raw(),
                            b as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "input_layernorm",
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.attn_conv_proj,
                    self.scratch.h_norm.raw(),
                    self.scratch.conv_dyn.raw(),
                    b,
                )?;
                ck(
                    unsafe {
                        df2_launch_dyn_conv(
                            st,
                            self.scratch.h_norm.raw(),
                            self.scratch.conv_dyn.raw(),
                            layer.attn_conv_base.raw(),
                            std::ptr::null(),
                            self.scratch.conv_out.raw(),
                            b as i32,
                            d as i32,
                            b as i32,
                            conv_k,
                            conv_g,
                            0,
                            0,
                        )
                    },
                    "attn_conv_prepare",
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.q_proj,
                    self.scratch.conv_out.raw(),
                    self.scratch.q_raw.raw(),
                    b,
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.k_proj,
                    self.scratch.conv_out.raw(),
                    self.scratch.k_raw.raw(),
                    b,
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.v_proj,
                    self.scratch.conv_out.raw(),
                    self.scratch.v_raw.raw(),
                    b,
                )?;
                ck(
                    unsafe {
                        df2_launch_block_qkv(
                            st,
                            self.scratch.q_raw.raw(),
                            self.scratch.k_raw.raw(),
                            self.scratch.v_raw.raw(),
                            layer.q_norm.raw(),
                            layer.k_norm.raw(),
                            pos_start,
                            b as i32,
                            qh,
                            kvh,
                            eps,
                            theta,
                            layer.use_rope as i32,
                            self.scratch.q.raw(),
                            self.scratch.kb.raw(),
                            self.scratch.vb.raw(),
                        )
                    },
                    "block_qkv",
                )?;
                let lkv = &kv.layers[l];
                let sw = if layer.is_sliding {
                    self.cfg.sliding_window as i32
                } else {
                    0
                };
                mark!(PH_DRAFT_LAYERS);
                self.run_attn(stream, lkv, kv.ctx_len, sw, is_causal, b, qh, kvh, scale)?;
                mark!(PH_DRAFT_ATTN);
                self.run_linear(
                    stream,
                    blas,
                    &layer.o_proj,
                    self.scratch.attn_out.raw(),
                    self.scratch.o_out.raw(),
                    b,
                )?;
                ck(
                    unsafe {
                        df2_launch_dyn_conv(
                            st,
                            self.scratch.o_out.raw(),
                            self.scratch.conv_dyn.raw(),
                            layer.attn_conv_base.raw(),
                            self.scratch.h.raw(),
                            self.scratch.h.raw(),
                            b as i32,
                            d as i32,
                            b as i32,
                            conv_k,
                            conv_g,
                            1,
                            1,
                        )
                    },
                    "attn_conv_finish",
                )?;

                ck(
                    unsafe {
                        df2_launch_rmsnorm(
                            st,
                            self.scratch.h.raw(),
                            layer.post_attention_layernorm.raw(),
                            self.scratch.h_norm.raw(),
                            b as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "post_attn_layernorm",
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.mlp_conv_proj,
                    self.scratch.h_norm.raw(),
                    self.scratch.conv_dyn.raw(),
                    b,
                )?;
                ck(
                    unsafe {
                        df2_launch_dyn_conv(
                            st,
                            self.scratch.h_norm.raw(),
                            self.scratch.conv_dyn.raw(),
                            layer.mlp_conv_base.raw(),
                            std::ptr::null(),
                            self.scratch.conv_out.raw(),
                            b as i32,
                            d as i32,
                            b as i32,
                            conv_k,
                            conv_g,
                            0,
                            0,
                        )
                    },
                    "mlp_conv_prepare",
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.gate_proj,
                    self.scratch.conv_out.raw(),
                    self.scratch.gate.raw(),
                    b,
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.up_proj,
                    self.scratch.conv_out.raw(),
                    self.scratch.up.raw(),
                    b,
                )?;
                ck(
                    unsafe {
                        df2_launch_swiglu_sep(
                            st,
                            self.scratch.gate.raw(),
                            self.scratch.up.raw(),
                            self.scratch.sw.raw(),
                            b as i32,
                            self.cfg.intermediate_size as i32,
                        )
                    },
                    "swiglu",
                )?;
                self.run_linear(
                    stream,
                    blas,
                    &layer.down_proj,
                    self.scratch.sw.raw(),
                    self.scratch.down.raw(),
                    b,
                )?;
                ck(
                    unsafe {
                        df2_launch_dyn_conv(
                            st,
                            self.scratch.down.raw(),
                            self.scratch.conv_dyn.raw(),
                            layer.mlp_conv_base.raw(),
                            self.scratch.h.raw(),
                            self.scratch.h.raw(),
                            b as i32,
                            d as i32,
                            b as i32,
                            conv_k,
                            conv_g,
                            1,
                            1,
                        )
                    },
                    "mlp_conv_finish",
                )?;
                if let Some((dir, n)) = dump_active_draft() {
                    dump_dev(stream, &format!("{dir}/d{n}_h{l}.bin"), &self.scratch.h, b * d)?;
                }
            }

            let draft_h = self.scratch.h.ptr_at(d);
            ck(
                unsafe {
                    df2_launch_rmsnorm(
                        st,
                        draft_h,
                        self.norm.raw(),
                        self.scratch.h_norm.raw(),
                        steps as i32,
                        d as i32,
                        eps,
                    )
                },
                "final_norm",
            )?;

            mark!(PH_DRAFT_LAYERS);
            run_lm_head(self.scratch.h_norm.raw(), steps, self.scratch.logits_f32.raw())?;
            mark!(PH_DRAFT_LM_HEAD);

            ck(
                unsafe {
                    df2_launch_topk_f32(
                        st,
                        self.scratch.logits_f32.raw(),
                        steps as i32,
                        self.cfg.vocab_size as i32,
                        TOPK_CHUNKS as i32,
                        self.cfg.selector_top_k as i32,
                        self.scratch.topk_part_v.raw(),
                        self.scratch.topk_part_i.raw(),
                        self.scratch.cand_vals.raw(),
                        self.scratch.cand_ids.raw(),
                    )
                },
                "topk_f32",
            )?;
            self.run_linear(
                stream,
                blas,
                &self.selector.hidden_projection,
                self.scratch.h_norm.raw(),
                self.scratch.sel_z.raw(),
                steps,
            )?;
            let probs_ptr = if temperature > 0.0 {
                self.scratch.draft_probs.raw()
            } else {
                std::ptr::null_mut()
            };
            ck(
                unsafe {
                    df2_launch_selector_walk(
                        st,
                        self.selector.predecessor_codebook.raw(),
                        self.selector.successor_codebook.raw(),
                        self.scratch.sel_z.raw(),
                        self.scratch.cand_vals.raw(),
                        self.scratch.cand_ids.raw(),
                        anchor_token as i32,
                        steps as i32,
                        self.cfg.selector_top_k as i32,
                        self.cfg.selector_rank as i32,
                        temperature,
                        seed,
                        self.scratch.draft_tokens.raw(),
                        probs_ptr,
                    )
                },
                "selector_walk",
            )?;
            mark!(PH_DRAFT_SELECT);
            if let Some((dir, n)) = dump_active_draft() {
                let k = self.cfg.selector_top_k;
                dump_dev(stream, &format!("{dir}/d{n}_hnorm.bin"), &self.scratch.h_norm, steps * d)?;
                dump_dev(stream, &format!("{dir}/d{n}_cand_vals.bin"), &self.scratch.cand_vals, steps * k)?;
                dump_dev(stream, &format!("{dir}/d{n}_cand_ids.bin"), &self.scratch.cand_ids, steps * k)?;
                dump_dev(stream, &format!("{dir}/d{n}_selz.bin"), &self.scratch.sel_z, steps * self.cfg.selector_rank)?;
                dump_dev(stream, &format!("{dir}/d{n}_draft.bin"), &self.scratch.draft_tokens, steps)?;
                dump_bytes(&format!("{dir}/d{n}_meta.txt"), format!("ctx_len={} anchor={} steps={} b={}\n", kv.ctx_len, anchor_token, steps, b).as_bytes(), false);
                DUMP_DRAFTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(steps)
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    DFlash2Drafter, DFlash2Proposal, DFlash2SessionKv, DFlashLinear, PhaseProf, NUM_PHASES, PHASE_NAMES, PH_ACCEPT,
    PH_DRAFT_ATTN, PH_DRAFT_LAYERS, PH_DRAFT_LM_HEAD, PH_DRAFT_SELECT, PH_INGEST, PH_MISC, PH_VERIFY,
};

#[cfg(test)]
mod tests {
    use super::*;

    const EXL3_8BPW_CONFIG_JSON: &str = r#"{
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 4,
            "mask_token_id": 999,
            "selector_rank": 256,
            "selector_top_k": 32,
            "tap_mode": "block_readout",
            "target_layer_ids": [0, 10, 19, 29, 39]
        },
        "draft_vocab_size": 262144,
        "dtype": "bfloat16",
        "eos_token_id": 2,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "is_causal": false,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ],
        "no_rope_layers": [4],
        "num_attention_heads": 24,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 40,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 4096,
        "vocab_size": 262144,
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.7.5",
            "bits": 8,
            "bpw": 8.0,
            "codebook": "mul1"
        }
    }"#;

    #[test]
    fn parse_nemochonk_exl3_8bpw_config() {
        let cfg = DFlash2Config::from_json_str(EXL3_8BPW_CONFIG_JSON).expect("parse config");
        assert_eq!(cfg.hidden_size, 3072);
        assert_eq!(cfg.intermediate_size, 12288);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab_size, 262144);
        assert_eq!(cfg.sliding_window, 4096);
        assert!(!cfg.is_causal);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.conv_kernel_size, 4);
        assert_eq!(cfg.conv_groups(), 192);
        assert_eq!(cfg.conv_proj_dim(), 1536);
        assert_eq!(cfg.mask_token_id, 999);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 32);
        assert_eq!(cfg.tap_mode, "block_readout");
        assert_eq!(cfg.target_layer_ids, vec![0, 10, 19, 29, 39]);
        assert!(cfg.is_exl3);
        assert_eq!(cfg.exl3_codebook.as_deref(), Some("mul1"));

        for l in 0..4 {
            assert!(cfg.is_sliding(l));
            assert!(cfg.uses_rope(l));
        }
        assert!(!cfg.is_sliding(4));
        assert!(!cfg.uses_rope(4));
    }

    #[test]
    fn f16_to_bf16_conversion_exact() {
        assert_eq!(f16_to_bf16(0x0000), 0x0000);
        assert_eq!(f16_to_bf16(0x8000), 0x8000);
        assert_eq!(f16_to_bf16(0x3c00), 0x3f80);
        assert_eq!(f16_to_bf16(0xc100), 0xc020);
        assert_eq!(f16_to_bf16(0x7c00), 0x7f80);
        assert_eq!(f16_to_bf16(0xfc00), 0xff80);
        assert_eq!(f16_to_bf16(0x0001), f32_to_bf16(2.0f32.powi(-24)));
        let nan_bf = f16_to_bf16(0x7e00);
        assert_eq!(nan_bf & 0x7f80, 0x7f80);
        assert_ne!(nan_bf & 0x007f, 0);

        let bytes: Vec<u8> = [0x3c00u16, 0xc100u16]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(f16_bytes_to_bf16_u16(&bytes).unwrap(), vec![0x3f80, 0xc020]);
    }

    #[test]
    fn greedy_rejection_sampling_cases() {
        assert_eq!(rejection_sample_greedy(&[10, 20, 30], &[10, 20, 30, 40]), (3, 40));
        assert_eq!(rejection_sample_greedy(&[10, 20, 30], &[10, 99, 30, 40]), (1, 99));
        assert_eq!(rejection_sample_greedy(&[10, 20, 30], &[77, 20, 30, 40]), (0, 77));
    }

    #[test]
    fn stochastic_rejection_sampling_is_lossless() {
        let p = vec![0.10f32, 0.35, 0.45, 0.10];
        let q = vec![0.50f32, 0.25, 0.20, 0.05];
        let cids = vec![0i32, 1, 2, 3];
        let target_probs = vec![p.clone(), p.clone()];

        let n = 80_000usize;
        let mut counts = [0usize; 4];
        let mut rng_q = 0x1234_5678_9abc_def0u64;
        for i in 0..n {
            let d = sample_categorical(&q, &mut rng_q);
            let (acc, bonus) = rejection_sample_stochastic(
                &[d],
                &target_probs,
                &cids,
                &q,
                4,
                0xdead_beef_0000_0001u64.wrapping_add(i as u64 * 0x9e37_79b9),
            );
            let emitted0 = if acc == 1 { d } else { bonus };
            counts[emitted0 as usize] += 1;
        }
        for tok in 0..4 {
            let emp = counts[tok] as f64 / n as f64;
            let err = (emp - p[tok] as f64).abs();
            assert!(
                err < 0.008,
                "token {tok}: empirical {emp:.4} vs target {:.4} (err {err:.4})",
                p[tok]
            );
        }

        let (acc_all, _) = rejection_sample_stochastic(&[2], &target_probs, &cids, &p, 4, 42);
        assert_eq!(acc_all, 1);

        let p_zero = vec![0.0f32, 0.5, 0.5, 0.0];
        let tp_zero = vec![p_zero.clone(), p_zero];
        for seed in 1..200u64 {
            let (acc, bonus) = rejection_sample_stochastic(&[0], &tp_zero, &cids, &q, 4, seed);
            assert_eq!(acc, 0);
            assert!(bonus == 1 || bonus == 2);
        }
    }
}
