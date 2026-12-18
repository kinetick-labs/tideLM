//! EXL3 / SAGE-REXL3 linear and routed-expert support for DeepSeek V4.1-Flash.
//!
//! Supports standard ExLlamaV3 trellis weights with CB_MUL1 (REXL3) and CB_MCG codebooks,
//! including half-bit widths K2 = 2..=16 (1.0..8.0 bpw in 0.5-bit steps: K2 = 2 * bpw,
//! trellis shape [k/16, n/16, 8 * K2] in int16).

use std::ffi::c_void;
use std::sync::OnceLock;

use tidelm_cuda::{memcpy_async, DeviceBuffer, PinnedBuffer, Stream, MEMCPY_HOST_TO_DEVICE};
use tidelm_kernels::blas::Blas;
use tidelm_kernels::ds41::{ds_quant_fp8_block32, ds_route_blocks, ds_route_large};
use tidelm_kernels::exl3::{
    exl3m_dense_out, exl3m_dense_prefill_fat, exl3m_dense_rot, exl3m_down_combine,
    exl3m_down_combine_bf, exl3m_down_combine_prerot, exl3m_down_combine_prerot_bf, exl3m_gateup,
    exl3m_group, exl3m_grouped_cap, exl3m_grouped_gateup, exl3m_grouped_out, exl3m_prefill_fat,
    exl3m_prefill_fat_down, exl3m_prefill_fat_gateup, exl3m_prefill_fat_gateup8,
    exl3m_prefill_fat_gateup_rot, exl3m_rot_in, exl3m_rot_in8, CB_MCG, CB_MUL1, MAX_MEMBERS,
};
use tidelm_kernels::glm::{glm_count_live, glm_member_codes};
use tidelm_model::Checkpoint;

use crate::weights::{Fp8, Loader, Tp};
use crate::Result;

/// Maximum decode rows handled by the dense EXL3 grouped GEMV fast path.
pub const MAX_DECODE_ROWS: usize = 8;

/// Default EXL3 decode prefetch depth (-2 = 2-stage 16-byte cp.async through smem with L2 evict_first, bit-exact).
const DECODE_PF_DENSE_DEFAULT: i32 = -2;
const DECODE_PF_ROUTED_DEFAULT: i32 = -2;

fn decode_pf_dense() -> i32 {
    static PF: OnceLock<i32> = OnceLock::new();
    *PF.get_or_init(|| {
        std::env::var("TIDELM_EXL3_DECODE_PF")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|&v| matches!(v, -3 | -2 | 1 | 2))
            .unwrap_or(DECODE_PF_DENSE_DEFAULT)
    })
}

fn decode_pf_routed() -> i32 {
    static PF: OnceLock<i32> = OnceLock::new();
    *PF.get_or_init(|| {
        std::env::var("TIDELM_EXL3_ROUTED_PF")
            .or_else(|_| std::env::var("TIDELM_EXL3_DECODE_PF"))
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|&v| matches!(v, -3 | -2 | 1 | 2))
            .unwrap_or(DECODE_PF_ROUTED_DEFAULT)
    })
}

/// Opt-in FP8 E4M3 gate/up prefill (TIDELM_FP8_GU=1; changes numerics, default OFF).
pub fn fp8_gu_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TIDELM_FP8_GU").as_deref() == Ok("1"))
}

/// Fused decode w1+w3+SwiGLU+rot_in at SK=1 (default ON; TIDELM_EXL3_FUSE_W13=0 disables).
fn fuse_w13_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TIDELM_EXL3_FUSE_W13").as_deref() == Ok("1"))
}

/// Adaptive split-K for routed EXL3 decode:
/// - For p >= 12 (multi-token verify, e.g. 5 tokens x top-6 = 30 pairs, ~22 distinct experts),
///   SK=1 already launches ~792 CTAs (gate+up) / ~880 CTAs (down), saturating GB10's 48 SMs
///   without writing/reading 4x FP32 split-K partials.
/// - For p < 12 (1-token decode, 6 experts), SK=(4, 2) keeps SMs full while halving down partials.
/// Override with TIDELM_EXL3_SK=<n> (e.g. "4" for baseline 4,4 or "1" for always 1,1).
fn routed_decode_splits(p: usize) -> (i32, i32) {
    static OVERRIDE: OnceLock<Option<i32>> = OnceLock::new();
    if let Some(sk) = *OVERRIDE.get_or_init(|| {
        std::env::var("TIDELM_EXL3_SK")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|&v| matches!(v, 1 | 2 | 4))
    }) {
        return (sk, sk);
    }
    if p >= 12 {
        (1, 1)
    } else {
        (4, 2)
    }
}

/// Expected scalar value of a REXL3 mul1 codebook marker tensor.
pub const MUL1_MAGIC: u32 = 0x83DC_D12D;

fn ck(rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{what}: cuda error {rc}").into())
    }
}

/// Parse EXL3 half-bit width K2 (2..=16, i.e. 1.0..=8.0 bpw in 0.5-bit steps) from a trellis
/// tensor's shape [k/16, n/16, 8 * K2] (I16).
pub fn parse_trellis_k2(shape: &[usize], k: usize, n: usize) -> Result<i32> {
    if k % 16 != 0 || n % 16 != 0 {
        return Err(format!("EXL3 shape ({k}, {n}) not multiples of 16").into());
    }
    if shape.len() != 3 || shape[0] != k / 16 || shape[1] != n / 16 {
        return Err(format!("EXL3 trellis shape {shape:?} != [{}, {}, 8*K2]", k / 16, n / 16).into());
    }
    let d2 = shape[2];
    if d2 % 8 != 0 {
        return Err(format!("EXL3 trellis d2={d2} is not a multiple of 8 (half-bit step)").into());
    }
    let k2 = (d2 / 8) as i32;
    if !(2..=16).contains(&k2) {
        return Err(format!("EXL3 trellis K2={k2} outside supported range 2..=16").into());
    }
    Ok(k2)
}

/// Exact byte length of an EXL3 trellis tensor of shape [k/16, n/16, 8 * K2] (I16).
pub const fn trellis_bytes(k: usize, n: usize, k2: i32) -> usize {
    (k / 16) * (n / 16) * (8 * k2 as usize) * 2
}

/// Round n up to a multiple of align (power of two).
pub const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

/// True when the checkpoint stores linear prefix as EXL3 trellis ({prefix}.trellis).
pub fn has_exl3_linear(ckpt: &Checkpoint, prefix: &str) -> bool {
    ckpt.has(&format!("{prefix}.trellis"))
}

/// True when the checkpoint stores routed experts in EXL3 format (layers.0.ffn.experts.0.w1.trellis).
pub fn checkpoint_has_exl3_experts(ckpt: &Checkpoint) -> bool {
    ckpt.has("layers.0.ffn.experts.0.w1.trellis")
}

/// Detect the EXL3 codebook (CB_MUL1 or CB_MCG) from {prefix}.mul1 / {prefix}.mcg.
pub fn read_codebook(ckpt: &Checkpoint, prefix: &str) -> Result<i32> {
    let mul1 = format!("{prefix}.mul1");
    if ckpt.has(&mul1) {
        let (bytes, meta) = ckpt.read_tensor_vec(&mul1)?;
        if bytes.len() == 4 {
            let v = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if v != MUL1_MAGIC && v != 1 {
                return Err(format!("{mul1}: unexpected mul1 value 0x{v:08x} ({:?})", meta.dtype).into());
            }
        }
        return Ok(CB_MUL1);
    }
    let mcg = format!("{prefix}.mcg");
    if ckpt.has(&mcg) {
        return Ok(CB_MCG);
    }
    Err(format!("{prefix}: neither .mul1 nor .mcg codebook marker found").into())
}

/// Constant grouping tables for dense EXL3 decode calls (G = 1 or 2, rows = 1..=16).
pub struct Members {
    table: DeviceBuffer<i32>,
    uids: DeviceBuffer<i32>,
    counts: DeviceBuffer<i32>,
}

impl Members {
    pub fn new() -> Result<Self> {
        let mut t = vec![-1i32; 2 * MAX_DECODE_ROWS * 32];
        for g in 1..=2 {
            for rows in 1..=MAX_DECODE_ROWS {
                let base = ((g - 1) * MAX_DECODE_ROWS + rows - 1) * 32;
                for grp in 0..g {
                    for r in 0..rows {
                        t[base + grp * 16 + r] = (r * 32 + grp) as i32;
                    }
                }
            }
        }
        Ok(Members {
            table: DeviceBuffer::from_slice(&t)?,
            uids: DeviceBuffer::from_slice(&[0, 1])?,
            counts: DeviceBuffer::from_slice(&[1, 2])?,
        })
    }

    pub fn get(&self, g: usize, rows: usize) -> (*mut c_void, *mut c_void, *mut c_void) {
        (
            self.uids.raw(),
            self.counts.ptr_at(g - 1),
            self.table.ptr_at(((g - 1) * MAX_DECODE_ROWS + rows - 1) * 32),
        )
    }
}

/// Shared device scratch for dense EXL3 linear calls (decode & prefill).
pub struct Exl3Scratch {
    /// rotated input fp16 [rows, max_k]
    pub xh: DeviceBuffer<u16>,
    /// decode split-K partials fp32 (prefill uses direct-dequant fused epilogue and never touches z or wq)
    pub z: DeviceBuffer<f32>,
}

impl Exl3Scratch {
    pub fn new(rows: usize, max_k: usize, max_zn: usize) -> Result<Self> {
        Ok(Exl3Scratch {
            xh: DeviceBuffer::new(rows * max_k)?,
            z: DeviceBuffer::new(max_zn)?,
        })
    }
}

/// One rank's dense EXL3 matrix, or g same-shape matrices sharing one input (g = 2 for
/// stacked sh_w1 || sh_w3). Stores output-row slice [r0, r0 + rows) of each matrix.
pub struct Exl3Mat {
    pub k: usize,
    pub n: usize,
    pub g: usize,
    pub k2: Vec<i32>,
    pub split: usize,
    pub pf: i32,
    pub nt: usize,
    pub cb: i32,
    pub hi: i32,
    tr: DeviceBuffer<u8>,
    tr_bytes: usize,
    suh: DeviceBuffer<u16>,
    svh: DeviceBuffer<u16>,
    ptr: DeviceBuffer<i64>,
    k2_dev: DeviceBuffer<i32>,
}

impl Exl3Mat {
    /// Load prefixes.len() EXL3 matrices (g = 1 or 2), slicing output rows [r0, r0 + rows)
    /// from each full matrix of shape (n_full, k) (trellis [k/16, n_full/16, 8*K2]).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ld: &mut Loader,
        prefixes: &[&str],
        n_full: usize,
        k: usize,
        r0: usize,
        rows: usize,
        split: usize,
    ) -> Result<Self> {
        let g = prefixes.len();
        if g == 0 || g > 2 {
            return Err(format!("Exl3Mat: unsupported group count {g}").into());
        }
        if r0 % 16 != 0 || rows % 16 != 0 || r0 + rows > n_full {
            return Err(format!("Exl3Mat: slice [{r0}..+{rows}) of {n_full} not 16-aligned").into());
        }
        let mut k2_list = Vec::with_capacity(g);
        let mut cb = 0i32;
        for &p in prefixes {
            let meta = ld.ckpt.meta(&format!("{p}.trellis"))?;
            if meta.dtype != "I16" {
                return Err(format!("{p}.trellis: dtype {} != I16", meta.dtype).into());
            }
            let k2 = parse_trellis_k2(&meta.shape, k, n_full)?;
            let c = read_codebook(ld.ckpt, p)?;
            if cb == 0 {
                cb = c;
            } else if cb != c {
                return Err(format!("{p}: mixed codebooks {cb} vs {c} in group").into());
            }
            k2_list.push(k2);
        }
        let max_k2 = *k2_list.iter().max().unwrap();
        let tr_bytes = align_up(trellis_bytes(k, rows, max_k2), 16);
        let tr = DeviceBuffer::<u8>::new(g * tr_bytes)?;
        let mut suh_all = Vec::with_capacity(g * k);
        let mut svh_all = Vec::with_capacity(g * rows);
        let mut ptrs = Vec::with_capacity(g);
        let mut host_tr = Vec::new();
        for (gi, &p) in prefixes.iter().enumerate() {
            let k2 = k2_list[gi];
            let d2_bytes = (8 * k2 as usize) * 2;
            let row_tiles = rows / 16;
            let full_n_tiles = n_full / 16;
            let k_tiles = k / 16;
            let dst = unsafe { (tr.raw() as *mut u8).add(gi * tr_bytes) };
            ptrs.push(dst as i64);

            if r0 == 0 && rows == n_full {
                let nbytes = trellis_bytes(k, n_full, k2);
                ld.read_into(&format!("{p}.trellis"), 0, nbytes, dst as *mut c_void)?;
            } else {
                let (full_bytes, _) = ld.host_bytes(&format!("{p}.trellis"))?;
                host_tr.clear();
                host_tr.reserve(k_tiles * row_tiles * d2_bytes);
                let col_off = (r0 / 16) * d2_bytes;
                let col_len = row_tiles * d2_bytes;
                let row_stride = full_n_tiles * d2_bytes;
                for kt in 0..k_tiles {
                    let s = kt * row_stride + col_off;
                    host_tr.extend_from_slice(&full_bytes[s..s + col_len]);
                }
                let mut tmp = PinnedBuffer::<u8>::uninit(host_tr.len())?;
                (&mut *tmp).copy_from_slice(&host_tr);
                unsafe {
                    memcpy_async(
                        dst as *mut c_void,
                        tmp.as_ptr() as *const c_void,
                        host_tr.len(),
                        MEMCPY_HOST_TO_DEVICE,
                        ld.stream,
                    )?;
                }
                ld.stream.synchronize()?;
            }

            let (suh_b, suh_m) = ld.host_bytes(&format!("{p}.suh"))?;
            if suh_m.dtype != "F16" || suh_m.shape != [k] {
                return Err(format!("{p}.suh: {:?} {:?}, expected F16 [{k}]", suh_m.dtype, suh_m.shape).into());
            }
            suh_all.extend(suh_b.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));

            let (svh_b, svh_m) = ld.host_bytes(&format!("{p}.svh"))?;
            if svh_m.dtype != "F16" || svh_m.shape != [n_full] {
                return Err(format!("{p}.svh: {:?} {:?}, expected F16 [{n_full}]", svh_m.dtype, svh_m.shape).into());
            }
            let svh_slice = &svh_b[2 * r0..2 * (r0 + rows)];
            svh_all.extend(svh_slice.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
        }

        let hi = if max_k2 <= 10 { 10 } else { 16 };
        Ok(Exl3Mat {
            k,
            n: rows,
            g,
            k2: k2_list.clone(),
            split,
            pf: decode_pf_dense(),
            nt: 8,
            cb,
            hi,
            tr,
            tr_bytes,
            suh: DeviceBuffer::from_slice(&suh_all)?,
            svh: DeviceBuffer::from_slice(&svh_all)?,
            ptr: DeviceBuffer::from_slice(&ptrs)?,
            k2_dev: DeviceBuffer::from_slice(&k2_list)?,
        })
    }

    pub fn out_dim(&self) -> usize {
        self.g * self.n
    }

    pub fn bytes(&self) -> usize {
        self.tr.len() + 2 * (self.suh.len() + self.svh.len())
    }

    /// Decode fast path (rows <= 16): rotate in, grouped split-K GEMV, rotate out.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        st: &Stream,
        m: &Members,
        s: &Exl3Scratch,
        x: *const c_void,
        ldx: usize,
        rows: usize,
        out: *mut c_void,
        ldy: usize,
        out_bf16: bool,
    ) -> Result<()> {
        if rows == 0 || rows > MAX_DECODE_ROWS {
            return Err(format!("Exl3Mat::decode called with {rows} rows").into());
        }
        let (k, n, g) = (self.k, self.n, self.g);
        let r = rows * g;
        let xs = if g > 1 { -(ldx as i32) } else { ldx as i32 };
        unsafe {
            exl3m_dense_rot(x, xs, self.suh.raw(), s.xh.raw(), r as i32, k as i32, g as i32, 1, st.raw());
            let (uids, count, members) = m.get(g, rows);
            if self.split == 1 && self.nt == 8 && (ldy == 0 || ldy == n * g) {
                exl3m_grouped_out(
                    s.xh.raw(), s.xh.raw(), self.ptr.raw(), self.ptr.raw(), self.k2_dev.raw(), self.k2_dev.raw(),
                    uids, count, members, s.z.raw(), k as i32, n as i32, r as i32, 1, MAX_MEMBERS,
                    g as i32, g as i32, 1, 8, 4, self.pf, 2, self.hi, self.cb, rows as i32,
                    self.svh.raw(), out, out_bf16 as i32, st.raw(),
                );
            } else {
                exl3m_grouped_cap(
                    s.xh.raw(), s.xh.raw(), self.ptr.raw(), self.ptr.raw(), self.k2_dev.raw(), self.k2_dev.raw(),
                    uids, count, members, s.z.raw(), k as i32, n as i32, r as i32, self.split as i32, MAX_MEMBERS,
                    g as i32, g as i32, 1, self.nt as i32, 4, self.pf, 2, self.hi, self.cb, rows as i32, st.raw(),
                );
                let dense_ld = if ldy == 0 || ldy == n * g {
                    0
                } else if g == 1 {
                    ldy
                } else {
                    return Err(format!("Exl3Mat::decode: g={g} requires tight ldy (got {ldy}, expected {})", n * g).into());
                };
                exl3m_dense_out(
                    s.z.raw(), self.svh.raw(), out, r as i32, n as i32, self.split as i32, g as i32,
                    out_bf16 as i32, dense_ld as i32, st.raw(),
                );
            }
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3 decode")
    }

    /// Prefill path (any row count): direct-dequant EXL3 dense GEMM with fused fwht128 * svh epilogue
    /// (zero FP16 weight unpack DRAM traffic, supports all K2 including half-bit widths).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        st: &Stream,
        _blas: &Blas,
        s: &Exl3Scratch,
        x: *const c_void,
        ldx: usize,
        rows: usize,
        out: *mut c_void,
        ldy: usize,
        out_bf16: bool,
    ) -> Result<()> {
        let (k, n) = (self.k, self.n);
        if rows * k > s.xh.len() {
            return Err(format!("Exl3Mat::prefill {rows}x{k}x{n}: xh scratch too small").into());
        }
        let out_ld = if ldy == 0 { self.g * n } else { ldy };
        let elem_bytes = if out_bf16 { 2 } else { 4 };
        for grp in 0..self.g {
            unsafe {
                exl3m_dense_rot(
                    x, ldx as i32, self.suh.ptr_at(grp * k), s.xh.raw(), rows as i32, k as i32, 1, 1, st.raw(),
                );
            }
            let tr = unsafe { (self.tr.raw() as *const u8).add(grp * self.tr_bytes) } as *const c_void;
            let dst = unsafe { (out as *mut u8).add(grp * n * elem_bytes) } as *mut c_void;
            unsafe {
                exl3m_dense_prefill_fat(
                    s.xh.raw(), tr, self.svh.ptr_at(grp * n), dst, rows as i32, k as i32, n as i32,
                    out_ld as i32, self.k2[grp], self.cb, out_bf16 as i32, st.raw(),
                );
            }
            ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3 dense prefill")?;
        }
        Ok(())
    }

    /// Run either decode (rows <= MAX_DECODE_ROWS) or prefill (rows > MAX_DECODE_ROWS).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        st: &Stream,
        blas: &Blas,
        m: &Members,
        s: &Exl3Scratch,
        x: *const c_void,
        ldx: usize,
        rows: usize,
        out: *mut c_void,
        ldy: usize,
        out_bf16: bool,
    ) -> Result<()> {
        if rows <= MAX_DECODE_ROWS {
            self.decode(st, m, s, x, ldx, rows, out, ldy, out_bf16)
        } else {
            self.prefill(st, blas, s, x, ldx, rows, out, ldy, out_bf16)
        }
    }

    /// Boot-time helper: dequantize a g = 1 EXL3 matrix into a dense BF16 [n, k] device buffer
    /// by evaluating I_k @ W in chunks of 512 identity rows.
    pub fn dequant_bf16(&self, st: &Stream, blas: &Blas, s: &Exl3Scratch) -> Result<DeviceBuffer<u16>> {
        if self.g != 1 {
            return Err("Exl3Mat::dequant_bf16 requires g == 1".into());
        }
        let (k, n) = (self.k, self.n);
        let chunk = 512usize.min(k);
        let mut eye_host = vec![0u16; chunk * k];
        let eye_dev = DeviceBuffer::<u16>::new(chunk * k)?;
        let y_dev = DeviceBuffer::<u16>::new(chunk * n)?;
        let mut w_host = vec![0u16; n * k];
        let mut y_host = vec![0u16; chunk * n];

        let mut c0 = 0usize;
        while c0 < k {
            let m_rows = (k - c0).min(chunk);
            eye_host.fill(0);
            for i in 0..m_rows {
                eye_host[i * k + (c0 + i)] = 0x3F80; // bf16 1.0
            }
            eye_dev.upload_async(0, &eye_host[..m_rows * k], st)?;
            self.prefill(st, blas, s, eye_dev.raw(), k, m_rows, y_dev.raw(), n, true)?;
            st.synchronize()?;
            y_dev.download_async(0, &mut y_host[..m_rows * n], st)?;
            st.synchronize()?;
            for i in 0..m_rows {
                let row = &y_host[i * n..(i + 1) * n];
                let col = c0 + i;
                for r in 0..n {
                    w_host[r * k + col] = row[r];
                }
            }
            c0 += m_rows;
        }
        Ok(DeviceBuffer::from_slice(&w_host)?)
    }

    /// Boot-time helper for head: dequantize a g = 1 EXL3 matrix into an FP8 32x32 block-scaled
    /// Fp8 weight (331 MB for DSV4.1's 129,280 x 5,120 head vs 496 MB at K=6, and ~2x faster
    /// verify GEMV).
    pub fn to_fp8_block32(&self, st: &Stream, blas: &Blas, s: &Exl3Scratch) -> Result<Fp8> {
        let (k, n) = (self.k, self.n);
        if k % 32 != 0 || n % 32 != 0 {
            return Err(format!("Exl3Mat::to_fp8_block32: ({n}, {k}) not multiples of 32").into());
        }
        let w_bf16 = self.dequant_bf16(st, blas, s)?;
        let w_fp8 = DeviceBuffer::<u8>::new(n * k)?;
        let sc = DeviceBuffer::<u8>::new((n / 32) * (k / 32))?;
        ck(
            unsafe { ds_quant_fp8_block32(st.raw(), w_bf16.raw(), n as i32, k as i32, w_fp8.raw(), sc.raw()) },
            "exl3 head -> fp8",
        )?;
        st.synchronize()?;
        Ok(Fp8 { w: w_fp8, s: sc, n, k })
    }
}

/// A dense projection that may be stored either as native FP8 E4M3 + UE8M0 or as EXL3 trellis.
pub enum Lin {
    Fp8(Fp8),
    Exl3(Exl3Mat),
}

impl Lin {
    pub fn n(&self) -> usize {
        match self {
            Lin::Fp8(w) => w.n,
            Lin::Exl3(w) => w.out_dim(),
        }
    }

    pub fn k(&self) -> usize {
        match self {
            Lin::Fp8(w) => w.k,
            Lin::Exl3(w) => w.k,
        }
    }

    pub fn is_exl3(&self) -> bool {
        matches!(self, Lin::Exl3(_))
    }

    pub fn as_fp8(&self) -> Option<&Fp8> {
        match self {
            Lin::Fp8(w) => Some(w),
            Lin::Exl3(_) => None,
        }
    }

    /// Auto-detect FP8 vs EXL3 for a single projection prefix, loading rows [r0, r0 + rows).
    pub fn load_rows(
        ld: &mut Loader,
        prefix: &str,
        n_full: usize,
        k: usize,
        r0: usize,
        rows: usize,
        split: usize,
    ) -> Result<Self> {
        if has_exl3_linear(ld.ckpt, prefix) {
            Ok(Lin::Exl3(Exl3Mat::load(ld, &[prefix], n_full, k, r0, rows, split)?))
        } else {
            Ok(Lin::Fp8(ld.fp8_rows(prefix, n_full, k, r0, rows)?))
        }
    }

    /// Auto-detect FP8 vs EXL3 for a stacked pair pa || pb (e.g. shared_experts.w1 || w3).
    #[allow(clippy::too_many_arguments)]
    pub fn load_rows_stack(
        ld: &mut Loader,
        pa: &str,
        pb: &str,
        n_full: usize,
        r0: usize,
        rows: usize,
        k: usize,
        split: usize,
    ) -> Result<Self> {
        let a_exl3 = has_exl3_linear(ld.ckpt, pa);
        let b_exl3 = has_exl3_linear(ld.ckpt, pb);
        if a_exl3 != b_exl3 {
            return Err(format!("mixed FP8/EXL3 stack: {pa} ({a_exl3}) vs {pb} ({b_exl3})").into());
        }
        if a_exl3 {
            Ok(Lin::Exl3(Exl3Mat::load(ld, &[pa, pb], n_full, k, r0, rows, split)?))
        } else {
            Ok(Lin::Fp8(ld.fp8_rows_stack(pa, n_full, r0, rows, pb, n_full, r0, rows, k)?))
        }
    }
}

// ============================================================================
// Variable-K2 EXL3 Expert Arena (trunk 40x384 and DSpark MTP 3x128)
// ============================================================================

/// Exact trellis dimensions of one routed expert (w1, w3, w2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSpec {
    /// Half-bit widths K2 for [w1, w3, w2], each in 2..=8 (1.0..4.0 bpw).
    pub k2: [i32; 3],
    /// Exact byte lengths of [w1, w3, w2] trellis tensors for this rank's share.
    pub trellis_bytes: [usize; 3],
}

impl ExpertSpec {
    pub fn from_k2(k2: [i32; 3], dim: usize, inter: usize) -> Self {
        let tb = [
            trellis_bytes(dim, inter, k2[0]),
            trellis_bytes(dim, inter, k2[1]),
            trellis_bytes(inter, dim, k2[2]),
        ];
        ExpertSpec { k2, trellis_bytes: tb }
    }

    pub fn inspect(ckpt: &Checkpoint, prefix: &str, dim: usize, inter_full: usize, inter_local: usize) -> Result<Self> {
        let mut k2 = [0i32; 3];
        let dims = [(dim, inter_full), (dim, inter_full), (inter_full, dim)];
        for (i, (suf, &(k, n))) in ["w1", "w3", "w2"].iter().zip(dims.iter()).enumerate() {
            let name = format!("{prefix}.{suf}.trellis");
            let meta = ckpt.meta(&name)?;
            if meta.dtype != "I16" {
                return Err(format!("{name}: dtype {} != I16", meta.dtype).into());
            }
            k2[i] = parse_trellis_k2(&meta.shape, k, n)?;
        }
        Ok(Self::from_k2(k2, dim, inter_local))
    }

    pub fn aligned_bytes(&self) -> usize {
        self.trellis_bytes.iter().map(|&b| align_up(b, 16)).sum()
    }
}

/// Pure-CPU layout plan for a packed variable-K2 trellis slab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabPlan {
    pub total_bytes: usize,
    /// Per-slot byte offset in the slab for [w1, w3, w2].
    pub offsets: Vec<[usize; 3]>,
    /// Per-slot byte capacity for [w1, w3, w2].
    pub caps: Vec<[usize; 3]>,
    pub max_k2: i32,
}

impl SlabPlan {
    /// Plan a contiguous 16-byte-aligned trellis slab for resident experts (exact K2 sizing)
    /// plus spare_slots dynamic slots (hot ring / prefill-load scratch, sized for spare_k2).
    pub fn build(resident: &[ExpertSpec], spare_slots: usize, spare_k2: i32, dim: usize, inter: usize) -> Self {
        let mut off = 0usize;
        let mut offsets = Vec::with_capacity(resident.len() + spare_slots);
        let mut caps = Vec::with_capacity(resident.len() + spare_slots);
        let mut max_k2 = spare_k2;
        for sp in resident {
            for &k in &sp.k2 {
                max_k2 = max_k2.max(k);
            }
            let mut o = [0usize; 3];
            let mut c = [0usize; 3];
            for i in 0..3 {
                let sz = align_up(sp.trellis_bytes[i], 16);
                o[i] = off;
                c[i] = sz;
                off += sz;
            }
            offsets.push(o);
            caps.push(c);
        }
        let spare_spec = ExpertSpec::from_k2([spare_k2; 3], dim, inter);
        for _ in 0..spare_slots {
            let mut o = [0usize; 3];
            let mut c = [0usize; 3];
            for i in 0..3 {
                let sz = align_up(spare_spec.trellis_bytes[i], 16);
                o[i] = off;
                c[i] = sz;
                off += sz;
            }
            offsets.push(o);
            caps.push(c);
        }
        SlabPlan { total_bytes: off.max(16), offsets, caps, max_k2 }
    }
}

/// Device-resident variable-K2 EXL3 expert arena for DeepSeek V4.1-Flash MoE layers.
pub struct Exl3Arena {
    pub slots: usize,
    pub dim: usize,
    pub inter: usize,
    pub cb: i32,
    pub max_k2: i32,
    pub plan: SlabPlan,
    pub slab: DeviceBuffer<u8>,
    pub tp1: DeviceBuffer<i64>,
    pub tp3: DeviceBuffer<i64>,
    pub tp2: DeviceBuffer<i64>,
    pub k2_1: DeviceBuffer<i32>,
    pub k2_3: DeviceBuffer<i32>,
    pub k2_2: DeviceBuffer<i32>,
    pub suh1: DeviceBuffer<u16>,
    pub suh3: DeviceBuffer<u16>,
    pub svh1: DeviceBuffer<u16>,
    pub svh3: DeviceBuffer<u16>,
    pub suh2: DeviceBuffer<u16>,
    pub svh2: DeviceBuffer<u16>,
    h_tp: [Vec<i64>; 3],
    h_k2: [Vec<i32>; 3],
}

impl Exl3Arena {
    pub fn new(plan: SlabPlan, dim: usize, inter: usize, cb: i32) -> Result<Self> {
        let slots = plan.offsets.len();
        let slab = DeviceBuffer::<u8>::new(plan.total_bytes)?;
        let base = slab.raw() as usize as i64;
        let mut h_tp = [vec![0i64; slots], vec![0i64; slots], vec![0i64; slots]];
        let h_k2 = [vec![4i32; slots], vec![4i32; slots], vec![4i32; slots]];
        for s in 0..slots {
            for m in 0..3 {
                h_tp[m][s] = base + plan.offsets[s][m] as i64;
            }
        }
        let n_alloc = slots.max(1);
        Ok(Exl3Arena {
            slots,
            dim,
            inter,
            cb,
            max_k2: plan.max_k2.max(6),
            plan,
            slab,
            tp1: DeviceBuffer::from_slice(&h_tp[0])?,
            tp3: DeviceBuffer::from_slice(&h_tp[1])?,
            tp2: DeviceBuffer::from_slice(&h_tp[2])?,
            k2_1: DeviceBuffer::from_slice(&h_k2[0])?,
            k2_3: DeviceBuffer::from_slice(&h_k2[1])?,
            k2_2: DeviceBuffer::from_slice(&h_k2[2])?,
            suh1: DeviceBuffer::new(n_alloc * dim)?,
            suh3: DeviceBuffer::new(n_alloc * dim)?,
            svh1: DeviceBuffer::new(n_alloc * inter)?,
            svh3: DeviceBuffer::new(n_alloc * inter)?,
            suh2: DeviceBuffer::new(n_alloc * inter)?,
            svh2: DeviceBuffer::new(n_alloc * dim)?,
            h_tp,
            h_k2,
        })
    }

    /// Total GPU memory occupied by this arena in bytes.
    pub fn nbytes(&self) -> usize {
        self.slab.len()
            + 2 * (self.suh1.len() + self.suh3.len() + self.svh1.len() + self.svh3.len() + self.suh2.len() + self.svh2.len())
            + 8 * 3 * self.slots
            + 4 * 3 * self.slots
    }

    /// Load one expert ({prefix}.w{1,3,2}.{trellis,suh,svh}) into slot (world == 1).
    pub fn load_expert(&mut self, ld: &mut Loader, slot: usize, prefix: &str, tp: Option<Tp>) -> Result<()> {
        if let Some(t) = tp {
            if t.world != 1 {
                return Err("Exl3Arena: TP world > 1 not yet implemented for EXL3 experts".into());
            }
        }
        let dims = [(self.dim, self.inter), (self.dim, self.inter), (self.inter, self.dim)];
        for (m, (suf, &(k, n))) in ["w1", "w3", "w2"].iter().zip(dims.iter()).enumerate() {
            let p = format!("{prefix}.{suf}");
            let meta = ld.ckpt.meta(&format!("{p}.trellis"))?;
            let k2 = parse_trellis_k2(&meta.shape, k, n)?;
            let nb = trellis_bytes(k, n, k2);
            let cap = self.plan.caps[slot][m];
            if nb > cap {
                return Err(format!("{p}.trellis: {nb} B exceeds slot {slot} capacity {cap} B").into());
            }
            let dst = unsafe { (self.slab.raw() as *mut u8).add(self.plan.offsets[slot][m]) };
            ld.read_into(&format!("{p}.trellis"), 0, nb, dst as *mut c_void)?;
            self.h_tp[m][slot] = dst as i64;
            self.h_k2[m][slot] = k2;

            let suh_dst = match m {
                0 => self.suh1.ptr_at(slot * self.dim),
                1 => self.suh3.ptr_at(slot * self.dim),
                _ => self.suh2.ptr_at(slot * self.inter),
            };
            ld.read_into(&format!("{p}.suh"), 0, 2 * k, suh_dst)?;

            let svh_dst = match m {
                0 => self.svh1.ptr_at(slot * self.inter),
                1 => self.svh3.ptr_at(slot * self.inter),
                _ => self.svh2.ptr_at(slot * self.dim),
            };
            ld.read_into(&format!("{p}.svh"), 0, 2 * n, svh_dst)?;
        }
        Ok(())
    }

    /// Push host tp* and k2* tables to device after loading experts.
    pub fn sync_tables(&self, st: &Stream) -> Result<()> {
        self.tp1.upload(&self.h_tp[0])?;
        self.tp3.upload(&self.h_tp[1])?;
        self.tp2.upload(&self.h_tp[2])?;
        self.k2_1.upload(&self.h_k2[0])?;
        self.k2_3.upload(&self.h_k2[1])?;
        self.k2_2.upload(&self.h_k2[2])?;
        st.synchronize()?;
        Ok(())
    }

    /// Update a single slot's k2 metadata on device (for dynamic hot-reads / swaps).
    pub fn sync_slot_k2(&self, slot: usize, st: &Stream) -> Result<()> {
        let upload = |dst: *mut c_void, val: i32| -> Result<()> {
            let mut tmp = PinnedBuffer::<i32>::zeroed(1)?;
            (&mut *tmp)[0] = val;
            unsafe { memcpy_async(dst, tmp.as_ptr() as *const c_void, 4, MEMCPY_HOST_TO_DEVICE, st)? };
            st.synchronize()?;
            Ok(())
        };
        upload(self.k2_1.ptr_at(slot), self.h_k2[0][slot])?;
        upload(self.k2_3.ptr_at(slot), self.h_k2[1][slot])?;
        upload(self.k2_2.ptr_at(slot), self.h_k2[2][slot])?;
        Ok(())
    }
}

/// Device scratch buffers for EXL3 routed-expert MoE forward (decode & prefill).
pub struct Exl3MoeScratch {
    pub uids: DeviceBuffer<i32>,
    pub ucount: DeviceBuffer<i32>,
    pub members: DeviceBuffer<i32>,
    pub xh0: DeviceBuffer<u16>,
    pub xh1: DeviceBuffer<u16>,
    pub xh2: DeviceBuffer<u16>,
    pub zup: DeviceBuffer<f32>,
    pub zdn: DeviceBuffer<f32>,
    pub block_slot: DeviceBuffer<i32>,
    pub block_pair: DeviceBuffer<i32>,
    pub block_route: DeviceBuffer<i32>,
    pub route_work: DeviceBuffer<i32>,
    pub sh_f32: DeviceBuffer<f32>,
}

impl Exl3MoeScratch {
    pub fn new(max_rows: usize, topk: usize, dim: usize, inter: usize, max_slots: usize) -> Result<Self> {
        let max_p = max_rows * topk;
        let max_blocks = unsafe { ds_route_blocks(max_p as i32, max_slots.max(1) as i32, 64) } as usize;
        let sk_up = 4usize;
        let sk_dn = 4usize;
        let mem_len = (max_p * MAX_MEMBERS as usize).max(max_blocks * 64);
        let decode_p = 64usize.min(max_p);
        // Prefill uses exl3m_prefill_fat_gateup_rot (writes directly to xh2, never touches xh0/xh1/zup)
        // or opt-in TIDELM_FP8_GU=1 (exl3m_rot_in8 writes max_p*(dim + 4) bytes into xh0/xh1, still never touches zup).
        let xh_len = if fp8_gu_enabled() {
            (max_p * (dim + 4)).div_ceil(2).max(decode_p * dim)
        } else {
            decode_p * dim
        };
        let zup_len = 2 * sk_up * decode_p * inter;
        // Prefill w2 uses exl3m_prefill_fat_down (fused fwht128 * svh2 -> bf16), halving prefill zdn RAM (-40 MiB).
        let zdn_len = (sk_dn * decode_p * dim).max((max_p * dim).div_ceil(2));
        Ok(Exl3MoeScratch {
            uids: DeviceBuffer::new(max_p.max(max_blocks).max(1))?,
            ucount: DeviceBuffer::new(1)?,
            members: DeviceBuffer::new(mem_len.max(1))?,
            xh0: DeviceBuffer::new(xh_len.max(1))?,
            xh1: DeviceBuffer::new(xh_len.max(1))?,
            xh2: DeviceBuffer::new(max_p * inter)?,
            zup: DeviceBuffer::new(zup_len.max(1))?,
            zdn: DeviceBuffer::new(zdn_len)?,
            block_slot: DeviceBuffer::new(max_blocks.max(1))?,
            block_pair: DeviceBuffer::new(max_blocks.max(1) * 64)?,
            block_route: DeviceBuffer::new(max_blocks.max(1) * 64)?,
            route_work: DeviceBuffer::new(3 * max_slots.max(1))?,
            sh_f32: DeviceBuffer::new(max_rows.max(1) * dim)?,
        })
    }
}

/// Execute routed EXL3 MoE (decode or prefill) and combine with shared expert sh into out (bf16).
#[allow(clippy::too_many_arguments)]
pub fn run_exl3_moe(
    st: &Stream,
    arena: &Exl3Arena,
    sc: &Exl3MoeScratch,
    x: *const c_void,
    pick: *const c_void,
    wts: *const c_void,
    sh: *const c_void,
    out: *mut c_void,
    t: usize,
    k: usize,
    swiglu_limit: f32,
) -> Result<()> {
    let sr = st.raw();
    let (d, inter, slots) = (arena.dim, arena.inter, arena.slots as i32);
    let p = t * k;
    let hi = if arena.max_k2 <= 6 { 6 } else { 8 };
    let decode = p <= 64;

    if decode {
        let (sk_up, sk_dn) = routed_decode_splits(p);
        let pf = decode_pf_routed();
        unsafe {
            exl3m_group(pick, sc.uids.raw(), sc.ucount.raw(), sc.members.raw(), t as i32, k as i32, slots, MAX_MEMBERS, sr);
            exl3m_rot_in(
                x, d as i32, pick, arena.suh1.raw(), arena.suh3.raw(), sc.xh0.raw(), sc.xh1.raw(),
                t as i32, d as i32, k as i32, slots, 1, sr,
            );
            if sk_up == 1 && fuse_w13_enabled() && hi <= 8 && (arena.cb == CB_MUL1 || arena.cb == CB_MCG) {
                exl3m_grouped_gateup(
                    sc.xh0.raw(), sc.xh1.raw(), arena.tp1.raw(), arena.tp3.raw(), arena.k2_1.raw(), arena.k2_3.raw(),
                    sc.uids.raw(), sc.ucount.raw(), sc.members.raw(),
                    d as i32, inter as i32, MAX_MEMBERS, k as i32, p as i32, pf, hi, arena.cb, t as i32,
                    arena.svh1.raw(), arena.svh3.raw(), arena.suh2.raw(), inter as i32, swiglu_limit, sc.xh2.raw(), sr,
                );
            } else {
                exl3m_grouped_cap(
                    sc.xh0.raw(), sc.xh1.raw(), arena.tp1.raw(), arena.tp3.raw(), arena.k2_1.raw(), arena.k2_3.raw(),
                    sc.uids.raw(), sc.ucount.raw(), sc.members.raw(), sc.zup.raw(),
                    d as i32, inter as i32, p as i32, sk_up, MAX_MEMBERS, k as i32, p as i32,
                    2, 8, 4, pf, 2, hi, arena.cb, t as i32, sr,
                );
                exl3m_gateup(
                    sc.zup.raw(), pick, arena.svh1.raw(), arena.svh3.raw(), arena.suh2.raw(), sc.xh2.raw(),
                    t as i32, p as i32, inter as i32, sk_up, k as i32, slots, inter as i32, swiglu_limit, 0, sr,
                );
            }
            exl3m_grouped_cap(
                sc.xh2.raw(), sc.xh2.raw(), arena.tp2.raw(), arena.tp2.raw(), arena.k2_2.raw(), arena.k2_2.raw(),
                sc.uids.raw(), sc.ucount.raw(), sc.members.raw(), sc.zdn.raw(),
                inter as i32, d as i32, p as i32, sk_dn, MAX_MEMBERS, k as i32, p as i32,
                1, 8, 4, pf, 2, hi, arena.cb, t as i32, sr,
            );
            if sh.is_null() {
                exl3m_down_combine(
                    sc.zdn.raw(), pick, arena.svh2.raw(), wts, out,
                    t as i32, p as i32, d as i32, sk_dn, k as i32, slots, sr,
                );
            } else {
                exl3m_down_combine_bf(
                    sc.zdn.raw(), pick, arena.svh2.raw(), wts, sh, out,
                    t as i32, p as i32, d as i32, sk_dn, k as i32, slots, sr,
                );
            }
        }
        return ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3 moe decode");
    }

    let nb = unsafe { ds_route_blocks(p as i32, slots, 64) };
    ck(
        unsafe {
            ds_route_large(
                sr, pick, p as i32, k as i32, slots, sc.route_work.raw(),
                sc.block_slot.raw(), sc.block_pair.raw(), sc.block_route.raw(), 64,
            )
        },
        "exl3 moe route_large",
    )?;
    ck(
        unsafe { glm_member_codes(sr, sc.block_pair.raw(), nb * 64, k as i32, sc.members.raw()) },
        "exl3 moe member codes",
    )?;
    ck(
        unsafe { glm_count_live(sr, sc.block_slot.raw(), nb, sc.ucount.raw()) },
        "exl3 moe live blocks",
    )?;
    let reach = arena.slots.min(385);
    let nexp = unsafe { ds_route_blocks(p as i32, reach as i32, 64) }.min(nb);
    let use_fp8_gu = fp8_gu_enabled() && d % 128 == 0 && d <= 8192;
    unsafe {
        if use_fp8_gu {
            exl3m_rot_in8(
                x, d as i32, pick, arena.suh1.raw(), arena.suh3.raw(), sc.xh0.raw(), sc.xh1.raw(),
                t as i32, d as i32, k as i32, 1, sr,
            );
            exl3m_prefill_fat_gateup8(
                sc.xh0.raw(), sc.xh1.raw(), arena.tp1.raw(), arena.tp3.raw(), arena.k2_1.raw(), arena.k2_3.raw(),
                sc.block_slot.raw(), sc.ucount.raw(), sc.members.raw(),
                d as i32, inter as i32, p as i32, k as i32, nexp, arena.cb, hi,
                arena.svh1.raw(), arena.svh3.raw(), arena.suh2.raw(), inter as i32, swiglu_limit, sc.xh2.raw(), sr,
            );
        } else {
            let folded = exl3m_prefill_fat_gateup_rot(
                x, d as i32, arena.suh1.raw(), arena.suh3.raw(), arena.tp1.raw(), arena.tp3.raw(),
                arena.k2_1.raw(), arena.k2_3.raw(), sc.block_slot.raw(), sc.ucount.raw(), sc.members.raw(),
                d as i32, inter as i32, p as i32, k as i32, nexp, arena.cb, hi,
                arena.svh1.raw(), arena.svh3.raw(), arena.suh2.raw(), inter as i32, swiglu_limit, sc.xh2.raw(), sr,
            ) != 0;
            if !folded {
                if sc.xh0.len() < p * d || sc.xh1.len() < p * d {
                    return Err(format!("exl3 moe prefill: folded gateup_rot unavailable and xh0/xh1 trimmed (need {}, have {})", p * d, sc.xh0.len()).into());
                }
                exl3m_rot_in(
                    x, d as i32, pick, arena.suh1.raw(), arena.suh3.raw(), sc.xh0.raw(), sc.xh1.raw(),
                    t as i32, d as i32, k as i32, slots, 1, sr,
                );
                exl3m_prefill_fat_gateup(
                    sc.xh0.raw(), sc.xh1.raw(), arena.tp1.raw(), arena.tp3.raw(), arena.k2_1.raw(), arena.k2_3.raw(),
                    sc.block_slot.raw(), sc.ucount.raw(), sc.members.raw(),
                    d as i32, inter as i32, p as i32, k as i32, nexp, arena.cb, hi,
                    arena.svh1.raw(), arena.svh3.raw(), arena.suh2.raw(), inter as i32, swiglu_limit, sc.xh2.raw(), sr,
                );
            }
        }
        if (arena.cb == CB_MUL1 || arena.cb == CB_MCG) && hi <= 8 && d % 256 == 0 {
            exl3m_prefill_fat_down(
                sc.xh2.raw(), arena.tp2.raw(), arena.k2_2.raw(),
                sc.block_slot.raw(), sc.ucount.raw(), sc.members.raw(),
                inter as i32, d as i32, p as i32, k as i32, nexp, arena.cb, hi,
                arena.svh2.raw(), sc.zdn.raw(), sr,
            );
            if sh.is_null() {
                exl3m_down_combine_prerot(sc.zdn.raw(), pick, wts, out, t as i32, d as i32, k as i32, sr);
            } else {
                exl3m_down_combine_prerot_bf(sc.zdn.raw(), pick, wts, sh, out, t as i32, d as i32, k as i32, sr);
            }
        } else {
            exl3m_prefill_fat(
                sc.xh2.raw(), sc.xh2.raw(), arena.tp2.raw(), arena.tp2.raw(), arena.k2_2.raw(), arena.k2_2.raw(),
                sc.block_slot.raw(), sc.ucount.raw(), sc.members.raw(), sc.zdn.raw(),
                inter as i32, d as i32, p as i32, k as i32, nexp, 1, arena.cb, hi, sr,
            );
            if sh.is_null() {
                exl3m_down_combine(
                    sc.zdn.raw(), pick, arena.svh2.raw(), wts, out,
                    t as i32, p as i32, d as i32, 1, k as i32, slots, sr,
                );
            } else {
                exl3m_down_combine_bf(
                    sc.zdn.raw(), pick, arena.svh2.raw(), wts, sh, out,
                    t as i32, p as i32, d as i32, 1, k as i32, slots, sr,
                );
            }
        }
    }
    ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "exl3 moe prefill")
}


/// Device-resident EXL3 routed experts + per-(layer, expert) slot LUT (-1 for absent experts).
pub struct Exl3ExpertSet {
    pub arena: Exl3Arena,
    pub lut: DeviceBuffer<i32>,
    pub owner: Vec<Option<(usize, usize)>>,
    pub spare: Vec<usize>,
    pub n_layers: usize,
    pub n_experts: usize,
}

impl Exl3ExpertSet {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ckpt: &Checkpoint,
        base: &str,
        n_layers: usize,
        n_experts: usize,
        keep: Option<&[Vec<bool>]>,
        tp: Option<Tp>,
        dim: usize,
        inter: usize,
        spare_slots: usize,
    ) -> Result<Self> {
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for l in 0..n_layers {
            for x in 0..n_experts {
                let on = keep.map(|m| m[l][x]).unwrap_or(true);
                if on {
                    kept.push((l, x));
                }
            }
        }
        let cb = if let Some(&(l0, x0)) = kept.first() {
            read_codebook(ckpt, &format!("{base}{l0}.ffn.experts.{x0}.w1"))?
        } else {
            CB_MUL1
        };
        let mut specs = Vec::with_capacity(kept.len());
        for &(l, x) in &kept {
            specs.push(ExpertSpec::inspect(ckpt, &format!("{base}{l}.ffn.experts.{x}"), dim, inter, inter)?);
        }
        let plan = SlabPlan::build(&specs, spare_slots, 8, dim, inter);
        let mut arena = Exl3Arena::new(plan, dim, inter, cb)?;
        let st = Stream::new()?;
        let mut ld = Loader::new(ckpt, &st)?;
        let mut lut_h = vec![-1i32; n_layers * (n_experts + 1)];
        let mut owner = vec![None; kept.len() + spare_slots];
        for (slot, &(l, x)) in kept.iter().enumerate() {
            arena.load_expert(&mut ld, slot, &format!("{base}{l}.ffn.experts.{x}"), tp)?;
            lut_h[l * (n_experts + 1) + x] = slot as i32;
            owner[slot] = Some((l, x));
        }
        arena.sync_tables(&st)?;
        let spare = (kept.len()..kept.len() + spare_slots).collect();
        eprintln!(
            "exl3 experts ({base}): {} resident + {} spare slots, {:.2} GiB (cb={}, max_k2={})",
            kept.len(),
            spare_slots,
            arena.nbytes() as f64 / (1u64 << 30) as f64,
            arena.cb,
            arena.max_k2,
        );
        Ok(Exl3ExpertSet {
            arena,
            lut: DeviceBuffer::from_slice(&lut_h)?,
            owner,
            spare,
            n_layers,
            n_experts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_k2_all_dsv41_half_bit_widths() {
        let cases = [
            ([320, 144, 16], 5120, 2304, 2),     // 1.0 bpw
            ([320, 144, 24], 5120, 2304, 3),     // 1.5 bpw
            ([320, 144, 32], 5120, 2304, 4),     // 2.0 bpw
            ([320, 144, 40], 5120, 2304, 5),     // 2.5 bpw
            ([320, 144, 48], 5120, 2304, 6),     // 3.0 bpw
            ([320, 144, 56], 5120, 2304, 7),     // 3.5 bpw
            ([320, 144, 64], 5120, 2304, 8),     // 4.0 bpw
            ([320, 144, 80], 5120, 2304, 10),    // 5.0 bpw (shared w1/w3)
            ([144, 320, 96], 2304, 5120, 12),    // 6.0 bpw (shared w2)
            ([80, 2048, 96], 1280, 32768, 12),   // 6.0 bpw (wq_b)
            ([512, 320, 96], 8192, 5120, 12),    // 6.0 bpw (wo_b)
            ([320, 8080, 96], 5120, 129280, 12), // 6.0 bpw (head)
        ];
        for (shape, k, n, want) in cases {
            assert_eq!(parse_trellis_k2(&shape, k, n).unwrap(), want);
        }
        assert!(parse_trellis_k2(&[320, 144, 20], 5120, 2304).is_err());
        assert!(parse_trellis_k2(&[320, 144, 8], 5120, 2304).is_err());
        assert!(parse_trellis_k2(&[320, 144, 136], 5120, 2304).is_err());
    }

    #[test]
    fn trellis_bytes_matches_hf_checkpoint() {
        assert_eq!(trellis_bytes(5120, 129280, 12), 496_435_200);
        assert_eq!(trellis_bytes(5120, 2304, 2), 1_474_560);
        assert_eq!(trellis_bytes(5120, 2304, 3), 2_211_840);
        assert_eq!(trellis_bytes(2304, 5120, 3), 2_211_840);
    }

    #[test]
    fn slab_plan_packs_mixed_k2_without_overlap() {
        let specs = vec![
            ExpertSpec::from_k2([2, 2, 3], 5120, 2304),
            ExpertSpec::from_k2([3, 3, 4], 5120, 2304),
            ExpertSpec::from_k2([5, 5, 8], 5120, 2304),
        ];
        let plan = SlabPlan::build(&specs, 2, 8, 5120, 2304);
        assert_eq!(plan.max_k2, 8);
        assert_eq!(plan.offsets.len(), 5);
        let mut cursor = 0usize;
        for s in 0..5 {
            for m in 0..3 {
                assert_eq!(plan.offsets[s][m], cursor);
                assert_eq!(plan.offsets[s][m] % 16, 0);
                cursor += plan.caps[s][m];
            }
        }
        assert_eq!(plan.total_bytes, cursor);
        assert_eq!(plan.caps[0].iter().sum::<usize>(), 5_160_960);
        assert_eq!(plan.caps[3].iter().sum::<usize>(), 17_694_720);
    }

    #[test]
    fn mock_safetensors_exl3_detection_and_codebook() {
        use std::collections::BTreeMap;
        let dir = std::env::temp_dir().join(format!("tidelm_exl3_mock_cb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mul1_bytes = MUL1_MAGIC.to_le_bytes();
        let tr_len = trellis_bytes(16, 16, 3);
        let tr_bytes = vec![0u8; tr_len];
        let mut hdr = BTreeMap::new();
        hdr.insert(
            "layers.0.ffn.experts.0.w1.mul1".to_string(),
            serde_json::json!({"dtype": "I32", "shape": [], "data_offsets": [0, 4]}),
        );
        hdr.insert(
            "layers.0.ffn.experts.0.w1.trellis".to_string(),
            serde_json::json!({"dtype": "I16", "shape": [1, 1, 24], "data_offsets": [4, 4 + tr_len]}),
        );
        let hdr_json = serde_json::to_vec(&hdr).unwrap();
        let mut st_file = Vec::new();
        st_file.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_json);
        st_file.extend_from_slice(&mul1_bytes);
        st_file.extend_from_slice(&tr_bytes);
        std::fs::write(dir.join("model.safetensors"), &st_file).unwrap();

        let ckpt = Checkpoint::open(&dir).unwrap();
        assert!(checkpoint_has_exl3_experts(&ckpt));
        assert!(has_exl3_linear(&ckpt, "layers.0.ffn.experts.0.w1"));
        assert!(!has_exl3_linear(&ckpt, "layers.0.attn.wq_a"));
        assert_eq!(read_codebook(&ckpt, "layers.0.ffn.experts.0.w1").unwrap(), CB_MUL1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_mock_safetensors(dir: &std::path::Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            data.extend_from_slice(bytes);
            offset = end;
        }
        let hbytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hbytes.len() + data.len());
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), out).unwrap();
    }

    #[test]
    fn mock_checkpoint_exl3_detection_and_codebook() {
        let tmp = std::env::temp_dir().join(format!("tidelm_exl3_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mul1_bytes = MUL1_MAGIC.to_le_bytes();
        let trellis_k2_3 = vec![0u8; trellis_bytes(5120, 2304, 3)];
        let trellis_k2_10 = vec![0u8; trellis_bytes(1536, 8192, 10)];
        write_mock_safetensors(
            &tmp,
            &[
                ("layers.0.attn.wq_b.trellis", "I16", &[1536 / 16, 8192 / 16, 10 * 8], &trellis_k2_10),
                ("layers.0.attn.wq_b.mul1", "I32", &[], &mul1_bytes),
                ("layers.0.attn.wq_a.weight", "F8_E4M3", &[1536, 5120], &vec![0u8; 16]),
                ("layers.0.ffn.experts.0.w1.trellis", "I16", &[5120 / 16, 2304 / 16, 3 * 8], &trellis_k2_3),
                ("layers.0.ffn.experts.0.w1.mul1", "I32", &[], &mul1_bytes),
            ],
        );

        let ckpt = Checkpoint::open(&tmp).unwrap();
        assert!(has_exl3_linear(&ckpt, "layers.0.attn.wq_b"));
        assert!(!has_exl3_linear(&ckpt, "layers.0.attn.wq_a"));
        assert!(checkpoint_has_exl3_experts(&ckpt));
        assert_eq!(read_codebook(&ckpt, "layers.0.attn.wq_b").unwrap(), CB_MUL1);
        assert_eq!(
            parse_trellis_k2(&ckpt.meta("layers.0.attn.wq_b.trellis").unwrap().shape, 1536, 8192).unwrap(),
            10
        );
        assert_eq!(
            parse_trellis_k2(&ckpt.meta("layers.0.ffn.experts.0.w1.trellis").unwrap().shape, 5120, 2304).unwrap(),
            3
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mock_checkpoint_mxfp4_off_path_is_untouched() {
        let tmp = std::env::temp_dir().join(format!("tidelm_mxfp4_offpath_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        write_mock_safetensors(
            &tmp,
            &[
                ("layers.0.attn.wq_b.weight", "F8_E4M3", &[8192, 1536], &vec![0u8; 16]),
                ("layers.0.ffn.experts.0.w1.weight_packed", "U8", &[2304, 2560], &vec![0u8; 16]),
            ],
        );

        let ckpt = Checkpoint::open(&tmp).unwrap();
        assert!(!has_exl3_linear(&ckpt, "layers.0.attn.wq_b"));
        assert!(!checkpoint_has_exl3_experts(&ckpt));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dsv41_full_slab_plan_variable_k2_range() {
        // Exact DSV4.1 dimensions (H=5120, inter=2304), mixed K2 = 2..=8
        let specs: Vec<ExpertSpec> = (2..=8i32)
            .map(|k2| {
                let k2_w2 = k2.max(3);
                ExpertSpec {
                    k2: [k2, k2, k2_w2],
                    trellis_bytes: [
                        trellis_bytes(5120, 2304, k2),
                        trellis_bytes(5120, 2304, k2),
                        trellis_bytes(2304, 5120, k2_w2),
                    ],
                }
            })
            .collect();
        let plan = SlabPlan::build(&specs, 0, 8, 5120, 2304);
        assert_eq!(plan.offsets.len(), 7);
        for s in 0..7 {
            for p in 0..3 {
                assert_eq!(plan.offsets[s][p] % 16, 0, "16-byte alignment violated");
            }
        }
        let last = plan.offsets[6][2] + trellis_bytes(2304, 5120, 8);
        assert!(plan.total_bytes >= last && plan.total_bytes < last + 16);
    }
}
