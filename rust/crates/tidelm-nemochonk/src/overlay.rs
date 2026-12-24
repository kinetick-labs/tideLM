//! Opt-in quantized trunk / LM-head overlay for NemoChonk (`--trunk-overlay <path>`).
//!
//! Two container formats are read, both holding EXL3 `mul1` trellis weights:
//!
//! - **Basalt `.ncto` v1** (`aktor-lab/NemoChonk-Nano-95B-A7B-Basalt`): 64-byte header
//!   (`NCTO0001`, version, flags, n_tensors, reserved, meta_off, meta_bytes, table_off,
//!   payload_off, total_bytes), JSON metadata, 128-byte table entries (name[64], type=160+k2,
//!   k2, n_in, n_out, trellis_off, trellis_bytes, suh_off, svh_off, pad) and 64-byte aligned
//!   payloads. Its trellis is **output-major** `[N/16, K/16, 16*bpw]`; tideLM's EXL3 dense
//!   kernels read the checkpoint layout `[K/16, N/16, tw]`, so tiles are transposed on load.
//!   Basalt fuses GDP `wq|wk|wv|wo_gate` into `blk.B.gdp_qkvz` and Sparse-MQA `wq|wk|wv`
//!   into `blk.B.attn_qkv` (concatenation along the output rows, in that order).
//! - **Native safetensors** in the `exl3_h2_full.safetensors` / `lm_head_5b.safetensors`
//!   naming (`<prefix>.trellis/.suh/.svh/.mul1`), e.g. a re-quantized H2 trunk.
//!
//! Without the flag nothing here runs and the default load path is untouched.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use serde_json::Value;
use crate::pack::{k2_from_trellis_width, verify_mul1_bytes};
use crate::Result;

pub const NCTO_MAGIC: &[u8; 8] = b"NCTO0001";

/// What an overlay tensor stands for, resolved against tideLM's weight names.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum OverlayTarget {
    /// `blk.B.gdp_qkvz`: GDP `wq | wk | wv | wo_gate` fused along N.
    GdpQkvz(usize),
    /// `blk.B.gdp_o` = GDP `wo`.
    GdpO(usize),
    /// `blk.B.attn_qkv`: Sparse MQA `wq | wk | wv` fused along N.
    SmqaQkv(usize),
    /// `blk.B.attn_output` = Sparse MQA `wo`.
    SmqaO(usize),
    DenseW1(usize),
    DenseW2(usize),
    SharedW1(usize),
    SharedW2(usize),
    RoutedDown(usize),
    RoutedUp(usize),
    LmHead,
    /// MTP projections: parsed and reported, not applied (tideLM runs the MTP layer in BF16).
    Mtp(String),
}

impl OverlayTarget {
    pub fn block(&self) -> Option<usize> {
        match *self {
            OverlayTarget::GdpQkvz(b) | OverlayTarget::GdpO(b) | OverlayTarget::SmqaQkv(b)
            | OverlayTarget::SmqaO(b) | OverlayTarget::DenseW1(b) | OverlayTarget::DenseW2(b)
            | OverlayTarget::SharedW1(b) | OverlayTarget::SharedW2(b) | OverlayTarget::RoutedDown(b)
            | OverlayTarget::RoutedUp(b) => Some(b),
            _ => None,
        }
    }
}

/// One EXL3 matrix held on the host, trellis already in tideLM order `[K/16, N/16, tw]`.
#[derive(Debug, Clone)]
pub struct OverlayMatrix {
    pub name: String,
    pub k: usize,
    pub n: usize,
    pub k2: i32,
    pub trellis: Vec<u16>,
    pub suh: Vec<u16>,
    pub svh: Vec<u16>,
}

impl OverlayMatrix {
    /// Bytes this matrix occupies on the device (trellis + suh + svh).
    pub fn device_bytes(&self) -> usize {
        2 * (self.trellis.len() + self.suh.len() + self.svh.len())
    }
    pub fn bpw(&self) -> f64 {
        self.k2 as f64 / 2.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayFormat {
    NctoV1,
    NativeSafetensors,
}

pub struct TrunkOverlay {
    pub path: PathBuf,
    pub format: OverlayFormat,
    pub meta: Value,
    pub entries: BTreeMap<OverlayTarget, OverlayMatrix>,
}

fn pread(f: &File, off: u64, n: usize, what: &str) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; n];
    f.read_exact_at(&mut buf, off).map_err(|e| format!("{what}: read {n} bytes at {off}: {e}"))?;
    Ok(buf)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn u64le(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }
fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn i32le(b: &[u8], o: usize) -> i32 { i32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }

/// Output-major `[N/16, K/16, tw]` -> input-major `[K/16, N/16, tw]`.
pub fn transpose_tiles(src: &[u16], k: usize, n: usize, tw: usize) -> Vec<u16> {
    let kt = k / 16;
    let nt = n / 16;
    let mut dst = vec![0u16; src.len()];
    for ni in 0..nt {
        for ki in 0..kt {
            let s = (ni * kt + ki) * tw;
            let d = (ki * nt + ni) * tw;
            dst[d..d + tw].copy_from_slice(&src[s..s + tw]);
        }
    }
    dst
}

/// Map a Basalt `.ncto` tensor name to its target.
pub fn ncto_target(name: &str) -> Result<OverlayTarget> {
    if name == "output.weight" {
        return Ok(OverlayTarget::LmHead);
    }
    if let Some(rest) = name.strip_prefix("mtp.") {
        return Ok(OverlayTarget::Mtp(rest.to_string()));
    }
    let rest = name.strip_prefix("blk.").ok_or_else(|| format!("overlay tensor {name:?}: unknown name"))?;
    let (b, tail) = rest.split_once('.').ok_or_else(|| format!("overlay tensor {name:?}: missing block"))?;
    let b: usize = b.parse().map_err(|_| format!("overlay tensor {name:?}: bad block index"))?;
    Ok(match tail {
        "gdp_qkvz.weight" => OverlayTarget::GdpQkvz(b),
        "gdp_o.weight" => OverlayTarget::GdpO(b),
        "attn_qkv.weight" => OverlayTarget::SmqaQkv(b),
        "attn_output.weight" => OverlayTarget::SmqaO(b),
        "ffn_w1.weight" => OverlayTarget::DenseW1(b),
        "ffn_w2.weight" => OverlayTarget::DenseW2(b),
        "ffn_w1_shexp.weight" => OverlayTarget::SharedW1(b),
        "ffn_w2_shexp.weight" => OverlayTarget::SharedW2(b),
        "ffn_routed_down.weight" => OverlayTarget::RoutedDown(b),
        "ffn_routed_up.weight" => OverlayTarget::RoutedUp(b),
        other => return Err(format!("overlay tensor {name:?}: unsupported projection {other:?}").into()),
    })
}

/// Map a native tideLM / TandemLLM EXL3 prefix (`layers.<L>.attention.wq`, `output`) to its
/// target, given `layer -> block` maps for mixer and FFN sublayers.
pub fn native_target(
    prefix: &str,
    mixer_layer_to_block: &BTreeMap<usize, usize>,
    ffn_layer_to_block: &BTreeMap<usize, usize>,
) -> Result<Option<OverlayTarget>> {
    if prefix == "output" {
        return Ok(Some(OverlayTarget::LmHead));
    }
    let rest = match prefix.strip_prefix("layers.") {
        Some(r) => r,
        None => return Ok(None),
    };
    let (l, tail) = rest.split_once('.').ok_or_else(|| format!("overlay tensor {prefix:?}: bad name"))?;
    let l: usize = l.parse().map_err(|_| format!("overlay tensor {prefix:?}: bad layer index"))?;
    let mixer = |t: OverlayTarget| Ok(Some(t));
    if mixer_layer_to_block.contains_key(&l) {
        match tail {
            // Native overlays keep the projections separate: fused targets are never produced here.
            "attention.wq" | "attention.wk" | "attention.wv" | "attention.wo_gate" | "attention.wo" => {
                return mixer(OverlayTarget::Mtp(format!("native:{prefix}")));
            }
            _ => {}
        }
    }
    if let Some(&b) = ffn_layer_to_block.get(&l) {
        match tail {
            "ffn.ffn.w1" => return Ok(Some(OverlayTarget::DenseW1(b))),
            "ffn.ffn.w2" => return Ok(Some(OverlayTarget::DenseW2(b))),
            "shared_experts.w1" => return Ok(Some(OverlayTarget::SharedW1(b))),
            "shared_experts.w2" => return Ok(Some(OverlayTarget::SharedW2(b))),
            "routed_expert_down_proj" => return Ok(Some(OverlayTarget::RoutedDown(b))),
            "routed_expert_up_proj" => return Ok(Some(OverlayTarget::RoutedUp(b))),
            _ => {}
        }
    }
    Ok(None)
}

fn check_matrix(name: &str, k: usize, n: usize, k2: i32, trellis_len: usize, suh: usize, svh: usize) -> Result<()> {
    if k % 16 != 0 || n % 16 != 0 || k == 0 || n == 0 {
        return Err(format!("{name}: K={k} N={n} must be positive multiples of 16").into());
    }
    let tw = (8 * k2) as usize;
    let expect = (k / 16) * (n / 16) * tw;
    if trellis_len != expect {
        return Err(format!("{name}: trellis has {trellis_len} int16, expected {expect} for K={k} N={n} K2={k2}").into());
    }
    if suh != k {
        return Err(format!("{name}: suh has {suh} elements, expected K={k}").into());
    }
    if svh != n {
        return Err(format!("{name}: svh has {svh} elements, expected N={n}").into());
    }
    Ok(())
}

fn read_ncto(path: &Path) -> Result<TrunkOverlay> {
    let f = File::open(path)?;
    let fsz = f.metadata()?.len();
    if fsz < 64 {
        return Err(format!("{}: truncated .ncto (smaller than the 64-byte header)", path.display()).into());
    }
    let h = pread(&f, 0, 64, "ncto header")?;
    if &h[..8] != NCTO_MAGIC {
        return Err(format!("{}: bad .ncto magic", path.display()).into());
    }
    let version = u32le(&h, 8);
    if version != 1 {
        return Err(format!("{}: unsupported .ncto version {version}", path.display()).into());
    }
    let n_tensors = u32le(&h, 16) as usize;
    let meta_off = u64le(&h, 24);
    let meta_bytes = u64le(&h, 32);
    let table_off = u64le(&h, 40);
    let total = u64le(&h, 56);
    if total != fsz {
        return Err(format!("{}: .ncto size mismatch header={total} actual={fsz}", path.display()).into());
    }
    if n_tensors == 0 || n_tensors > 4096 {
        return Err(format!("{}: .ncto invalid tensor count {n_tensors}", path.display()).into());
    }
    if meta_bytes > (16 << 20) || meta_off + meta_bytes > fsz {
        return Err(format!("{}: .ncto metadata out of bounds", path.display()).into());
    }
    if table_off + 128 * n_tensors as u64 > fsz {
        return Err(format!("{}: .ncto tensor table out of bounds", path.display()).into());
    }
    let meta: Value = if meta_bytes > 0 {
        let raw = pread(&f, meta_off, meta_bytes as usize, "ncto metadata")?;
        let end = raw.iter().rposition(|&c| c != 0).map(|p| p + 1).unwrap_or(0);
        serde_json::from_slice(&raw[..end]).unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    if let Some(cb) = meta.get("codebook").and_then(|v| v.as_str()) {
        if cb != "mul1" {
            return Err(format!("{}: .ncto codebook {cb:?} is not mul1", path.display()).into());
        }
    }
    let table = pread(&f, table_off, 128 * n_tensors, "ncto table")?;
    let mut entries = BTreeMap::new();
    for i in 0..n_tensors {
        let e = &table[128 * i..128 * (i + 1)];
        let nlen = e[..64].iter().position(|&c| c == 0).unwrap_or(64);
        if nlen == 0 || nlen == 64 {
            return Err(format!("{}: .ncto entry {i} has an invalid name", path.display()).into());
        }
        let name = std::str::from_utf8(&e[..nlen])?.to_string();
        let typ = i32le(e, 64);
        let k2 = i32le(e, 68);
        let k = u64le(e, 72) as usize;
        let n = u64le(e, 80) as usize;
        let t_off = u64le(e, 88);
        let t_bytes = u64le(e, 96);
        let suh_off = u64le(e, 104);
        let svh_off = u64le(e, 112);
        if typ != 160 + k2 || !(2..=16).contains(&k2) {
            return Err(format!("{name}: unsupported EXL3 type={typ} k2={k2}").into());
        }
        if t_bytes != (n as u64 * k as u64 * k2 as u64) / 16 {
            return Err(format!("{name}: trellis_bytes {t_bytes} mismatch for K={k} N={n} k2={k2}").into());
        }
        if t_off + t_bytes > fsz || suh_off + 2 * k as u64 > fsz || svh_off + 2 * n as u64 > fsz {
            return Err(format!("{name}: payload out of bounds").into());
        }
        let target = ncto_target(&name)?;
        let nk = u16s(&pread(&f, t_off, t_bytes as usize, &name)?);
        let suh = u16s(&pread(&f, suh_off, 2 * k, &name)?);
        let svh = u16s(&pread(&f, svh_off, 2 * n, &name)?);
        let tw = (8 * k2) as usize;
        check_matrix(&name, k, n, k2, nk.len(), suh.len(), svh.len())?;
        let trellis = transpose_tiles(&nk, k, n, tw);
        if entries.insert(target.clone(), OverlayMatrix { name: name.clone(), k, n, k2, trellis, suh, svh }).is_some() {
            return Err(format!("{name}: duplicate overlay target {target:?}").into());
        }
    }
    Ok(TrunkOverlay { path: path.to_path_buf(), format: OverlayFormat::NctoV1, meta, entries })
}

/// Native safetensors overlay. `layer_maps` = (mixer sublayer -> block, ffn sublayer -> block).
fn read_native(
    files: &[PathBuf],
    layer_maps: &(BTreeMap<usize, usize>, BTreeMap<usize, usize>),
) -> Result<TrunkOverlay> {
    use tidelm_model::safetensors::Shard;
    let mut entries = BTreeMap::new();
    let mut unknown = Vec::new();
    for path in files {
        let shard = Shard::open(path)?;
        let mut prefixes: Vec<String> = shard
            .names()
            .filter_map(|n| n.strip_suffix(".trellis").map(|p| p.to_string()))
            .collect();
        prefixes.sort();
        for p in prefixes {
            let target = match native_target(&p, &layer_maps.0, &layer_maps.1)? {
                Some(t) => t,
                None => { unknown.push(p); continue; }
            };
            let target = match target {
                // separate attention projections of a native overlay
                OverlayTarget::Mtp(s) if s.starts_with("native:") => OverlayTarget::Mtp(s),
                t => t,
            };
            let mul = format!("{p}.mul1");
            if shard.meta(&mul).is_ok() {
                let (lo, hi) = shard.span(&mul)?;
                let mut b = vec![0u8; (hi - lo) as usize];
                shard.file.pread_buffered(&mut b, lo)?;
                verify_mul1_bytes(&mul, &b)?;
            }
            let tr_name = format!("{p}.trellis");
            let meta = shard.meta(&tr_name)?;
            if meta.shape.len() != 3 {
                return Err(format!("{tr_name}: expected 3D trellis, got {:?}", meta.shape).into());
            }
            let (a, b, tw) = (meta.shape[0], meta.shape[1], meta.shape[2]);
            let k2 = k2_from_trellis_width(tw)?;
            let read = |nm: String| -> Result<Vec<u16>> {
                let (lo, hi) = shard.span(&nm)?;
                let mut b = vec![0u8; (hi - lo) as usize];
                shard.file.pread_buffered(&mut b, lo)?;
                Ok(u16s(&b))
            };
            let suh = read(format!("{p}.suh"))?;
            let svh = read(format!("{p}.svh"))?;
            // Orientation from the side vectors: suh has K entries, svh has N.
            let (k, n, transposed) = if suh.len() == 16 * a && svh.len() == 16 * b {
                (16 * a, 16 * b, false)
            } else if suh.len() == 16 * b && svh.len() == 16 * a {
                (16 * b, 16 * a, true)
            } else {
                return Err(format!("{p}: trellis {:?} does not match suh {} / svh {}", meta.shape, suh.len(), svh.len()).into());
            };
            let raw = read(tr_name.clone())?;
            check_matrix(&p, k, n, k2, raw.len(), suh.len(), svh.len())?;
            let trellis = if transposed { transpose_tiles(&raw, k, n, tw) } else { raw };
            let key = match &target {
                OverlayTarget::Mtp(s) if s.starts_with("native:") => NativeAttn::key(s, &layer_maps.0)?,
                t => t.clone(),
            };
            if entries.insert(key, OverlayMatrix { name: p.clone(), k, n, k2, trellis, suh, svh }).is_some() {
                return Err(format!("{p}: duplicate tensor in overlay").into());
            }
        }
    }
    if entries.is_empty() {
        return Err(format!("overlay: no known trunk / lm_head EXL3 tensors found (unknown: {unknown:?})").into());
    }
    Ok(TrunkOverlay {
        path: files.first().cloned().unwrap_or_default(),
        format: OverlayFormat::NativeSafetensors,
        meta: Value::Null,
        entries,
    })
}

/// Native attention projections are stored under `Mtp("attn:<block>:<which>")` keys so they
/// stay separate (the native layout never fuses them).
pub struct NativeAttn;
impl NativeAttn {
    fn key(s: &str, mixer: &BTreeMap<usize, usize>) -> Result<OverlayTarget> {
        let prefix = s.trim_start_matches("native:");
        let rest = prefix.strip_prefix("layers.").unwrap();
        let (l, tail) = rest.split_once('.').unwrap();
        let b = mixer[&l.parse::<usize>().unwrap()];
        Ok(OverlayTarget::Mtp(format!("attn:{b}:{}", tail.trim_start_matches("attention."))))
    }
    pub fn lookup<'a>(ov: &'a TrunkOverlay, block: usize, which: &str) -> Option<&'a OverlayMatrix> {
        ov.entries.get(&OverlayTarget::Mtp(format!("attn:{block}:{which}")))
    }
}

fn is_ncto(path: &Path) -> bool {
    let Ok(f) = File::open(path) else { return false };
    let mut m = [0u8; 8];
    f.read_exact_at(&mut m, 0).is_ok() && &m == NCTO_MAGIC
}

/// Open an overlay from a `.ncto` file, a safetensors file, or a directory holding either.
pub fn open_overlay(
    path: &Path,
    layer_maps: &(BTreeMap<usize, usize>, BTreeMap<usize, usize>),
) -> Result<TrunkOverlay> {
    if path.is_file() {
        if is_ncto(path) {
            return read_ncto(path);
        }
        if path.extension().map(|e| e == "safetensors").unwrap_or(false) {
            return read_native(&[path.to_path_buf()], layer_maps);
        }
        return Err(format!("{}: not a .ncto overlay and not a .safetensors file", path.display()).into());
    }
    if path.is_dir() {
        let mut sts: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .collect();
        sts.sort();
        let nctos: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && is_ncto(p))
            .collect();
        if nctos.len() == 1 && sts.is_empty() {
            return read_ncto(&nctos[0]);
        }
        if !sts.is_empty() {
            if sts.iter().any(|p| p.to_string_lossy().contains("exlr8")) || path.join("dense").is_dir() {
                return Err(format!("{}: EXLR8 dense overlays (pmcgx codebook, E4M3-rounded, 128-channel units) are not supported; tideLM reads EXL3 mul1 overlays", path.display()).into());
            }
            return read_native(&sts, layer_maps);
        }
        return Err(format!("{}: no .ncto or .safetensors overlay found", path.display()).into());
    }
    Err(format!("{}: overlay path does not exist", path.display()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_roundtrip() {
        let (k, n, tw) = (32usize, 48usize, 8usize);
        let src: Vec<u16> = (0..(k / 16) * (n / 16) * tw).map(|i| i as u16).collect();
        // src as output-major [nt, kt, tw]; transpose twice = identity
        let t = transpose_tiles(&src, k, n, tw);
        // element (ni=1, ki=0) of src sits at (1*2+0)*8
        assert_eq!(&t[(0 * 3 + 1) * tw..(0 * 3 + 1) * tw + tw], &src[(1 * 2 + 0) * tw..(1 * 2 + 0) * tw + tw]);
        let back = transpose_tiles(&t, n, k, tw);
        assert_eq!(back, src);
    }

    #[test]
    fn names() {
        assert_eq!(ncto_target("blk.7.attn_qkv.weight").unwrap(), OverlayTarget::SmqaQkv(7));
        assert_eq!(ncto_target("blk.0.gdp_qkvz.weight").unwrap(), OverlayTarget::GdpQkvz(0));
        assert_eq!(ncto_target("output.weight").unwrap(), OverlayTarget::LmHead);
        assert!(matches!(ncto_target("mtp.linear.weight").unwrap(), OverlayTarget::Mtp(_)));
        assert!(ncto_target("blk.0.foo.weight").is_err());
    }

    fn synth_ncto(bad_bytes: bool) -> Vec<u8> {
        let (k, n, k2) = (32usize, 48usize, 8i32);
        let tw = 8 * k2 as usize;
        let tb = (k / 16) * (n / 16) * tw * 2;
        let meta = br#"{"codebook":"mul1","format":"ncto_v1"}"#;
        let meta_off = 64usize;
        let table_off = 448usize;
        let payload = 1024usize;
        let suh_off = payload + tb;
        let svh_off = suh_off + 2 * k;
        let total = svh_off + 2 * n;
        let mut f = vec![0u8; total];
        f[..8].copy_from_slice(NCTO_MAGIC);
        f[8..12].copy_from_slice(&1u32.to_le_bytes());
        f[16..20].copy_from_slice(&1u32.to_le_bytes());
        f[24..32].copy_from_slice(&(meta_off as u64).to_le_bytes());
        f[32..40].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        f[40..48].copy_from_slice(&(table_off as u64).to_le_bytes());
        f[48..56].copy_from_slice(&(payload as u64).to_le_bytes());
        f[56..64].copy_from_slice(&(total as u64).to_le_bytes());
        f[meta_off..meta_off + meta.len()].copy_from_slice(meta);
        let e = table_off;
        let nm = b"blk.3.attn_qkv.weight";
        f[e..e + nm.len()].copy_from_slice(nm);
        f[e + 64..e + 68].copy_from_slice(&(160 + k2).to_le_bytes());
        f[e + 68..e + 72].copy_from_slice(&k2.to_le_bytes());
        f[e + 72..e + 80].copy_from_slice(&(k as u64).to_le_bytes());
        f[e + 80..e + 88].copy_from_slice(&(n as u64).to_le_bytes());
        f[e + 88..e + 96].copy_from_slice(&(payload as u64).to_le_bytes());
        let tbytes = if bad_bytes { tb + 2 } else { tb };
        f[e + 96..e + 104].copy_from_slice(&(tbytes as u64).to_le_bytes());
        f[e + 104..e + 112].copy_from_slice(&(suh_off as u64).to_le_bytes());
        f[e + 112..e + 120].copy_from_slice(&(svh_off as u64).to_le_bytes());
        for i in 0..(tb / 2) {
            f[payload + 2 * i..payload + 2 * i + 2].copy_from_slice(&(i as u16).to_le_bytes());
        }
        f
    }

    #[test]
    fn ncto_parse_and_transpose() {
        let dir = std::env::temp_dir().join(format!("tidelm_ncto_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("o.ncto");
        std::fs::write(&p, synth_ncto(false)).unwrap();
        let maps = (BTreeMap::new(), BTreeMap::new());
        let ov = open_overlay(&p, &maps).unwrap();
        assert_eq!(ov.format, OverlayFormat::NctoV1);
        let m = &ov.entries[&OverlayTarget::SmqaQkv(3)];
        assert_eq!((m.k, m.n, m.k2), (32, 48, 8));
        // output-major index (ni=2, ki=1) -> value (2*2+1)*64 = 320 at input-major (ki=1, ni=2)
        let tw = 64;
        assert_eq!(m.trellis[(1 * 3 + 2) * tw], 320);
        std::fs::write(&p, synth_ncto(true)).unwrap();
        assert!(open_overlay(&p, &maps).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
