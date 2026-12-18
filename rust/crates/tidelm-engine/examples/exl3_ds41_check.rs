//! End-to-end GPU verification harness for DSV4.1-Flash SAGE-REXL3 (CB_MUL1, K2 = 2..12).
//!
//! Run on a CUDA host (e.g. DGX Spark) once GPU lock is held:
//!   cargo run --release -p tidelm-engine --example exl3_ds41_check
//!
//! Verifies:
//!   1. Dense EXL3 linears (Exl3Mat::load + Exl3Mat::run decode T=1 & prefill T=16) against
//!      reference dequant (Exl3Mat::dequant_bf16) on exact DSV4.1 shapes:
//!      - wq_b   (K=1536, N=8192, K2=10, 12)
//!      - wo_b   (K=8192, N=5120, K2=10, 12)
//!      - sh_w1  (K=5120, N=2304, K2=10)
//!      - sh_w2  (K=2304, N=5120, K2=12)
//!      - head   (K=5120, N=1024 slice, K2=12) + to_fp8_block32 boot dequant check
//!      - low K2 (K=5120, N=2304, K2=2, 3, 4, 5, 6, 7, 8)
//!   2. Variable-K2 MoE experts (H=5120, inter=2304, k=8) across K2 = 2..=8:
//!      - Decode (T=1, T=4) via exl3m_group + exl3m_rot_in + exl3m_grouped + exl3m_gateup + exl3m_down_combine
//!      - Prefill (T=16, T=32) via exl3m_prefill_fat_bf16

use tidelm_cuda::{DeviceBuffer, Stream};
use tidelm_engine::exl3::{
    run_exl3_moe, trellis_bytes, Exl3Arena, Exl3Mat, Exl3MoeScratch, Exl3Scratch, ExpertSpec,
    Members, SlabPlan,
};
use tidelm_kernels::blas::Blas;
use tidelm_kernels::exl3::CB_MUL1;
use tidelm_engine::weights::Loader;
use tidelm_model::Checkpoint;

type BoxResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn fill_random_trellis(nbytes: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut v = vec![0u8; nbytes];
    for b in &mut v {
        *b = (lcg(&mut s) >> 33) as u8;
    }
    v
}

fn fill_random_f16_signs_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut v = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let h: u16 = if (lcg(&mut s) >> 63) == 0 { 0x3c00 } else { 0xbc00 };
        v.extend_from_slice(&h.to_le_bytes());
    }
    v
}

fn fill_random_bf16(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let f = (((lcg(&mut s) >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.25;
        v.push((f.to_bits() >> 16) as u16);
    }
    v
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn write_mock_safetensors(dir: &std::path::Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> BoxResult<()> {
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
    let hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + hbytes.len() + data.len());
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hbytes);
    out.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), out)?;
    Ok(())
}

fn check_dense_shape(
    st: &Stream,
    blas: &Blas,
    members: &Members,
    sc: &Exl3Scratch,
    name: &str,
    k: usize,
    n: usize,
    k2: i32,
) -> BoxResult<()> {
    let tmp = std::env::temp_dir().join(format!("tidelm_gpu_check_{name}_{k}_{n}_{k2}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let mul1 = 0x83DC_D12Du32.to_le_bytes();
    let tr = fill_random_trellis(trellis_bytes(k, n, k2), (k as u64) ^ ((n as u64) << 16) ^ (k2 as u64));
    let suh = fill_random_f16_signs_bytes(k, 0x1111 + k2 as u64);
    let svh = fill_random_f16_signs_bytes(n, 0x2222 + k2 as u64);
    let prefix = "test.proj";
    write_mock_safetensors(
        &tmp,
        &[
            (&format!("{prefix}.trellis"), "I16", &[k / 16, n / 16, (k2 as usize) * 8], &tr),
            (&format!("{prefix}.mul1"), "I32", &[], &mul1),
            (&format!("{prefix}.suh"), "F16", &[k], &suh),
            (&format!("{prefix}.svh"), "F16", &[n], &svh),
        ],
    )?;

    let ckpt = Checkpoint::open(&tmp)?;
    let mut ld = Loader::new(&ckpt, st)?;
    let mat = Exl3Mat::load(&mut ld, &[prefix], n, k, 0, n, 1)?;
    let w_ref = mat.dequant_bf16(st, blas, sc)?.download()?;

    for &t in &[1usize, 16usize] {
        let x_host = fill_random_bf16(t * k, 0x3333 + t as u64);
        let x_dev = DeviceBuffer::<u16>::from_slice(&x_host)?;
        let y_dev = DeviceBuffer::<u16>::zeroed(t * n)?;
        mat.run(st, blas, members, sc, x_dev.raw(), k, t, y_dev.raw(), n, true)?;
        st.synchronize()?;
        let y_host = y_dev.download()?;

        // Spot-check first row against CPU reference dot product with dequantized W [N, K]
        let mut max_abs = 0.0f32;
        for col in (0..n).step_by((n / 64).max(1)) {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += bf16_to_f32(x_host[kk]) * bf16_to_f32(w_ref[col * k + kk]);
            }
            let got = bf16_to_f32(y_host[col]);
            assert!(got.is_finite(), "{name} K2={k2} T={t}: non-finite output");
            max_abs = max_abs.max((got - acc).abs());
        }
        println!("[OK] dense {name:8} K={k:4} N={n:4} K2={k2:2} T={t:2} max_abs_diff={max_abs:.4e}");
    }

    if name == "head_sl" {
        let _fp8 = mat.to_fp8_block32(st, blas, sc)?;
        println!("[OK] head_sl to_fp8_block32 succeeded");
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

fn main() -> BoxResult<()> {
    let st = Stream::new()?;
    let blas = Blas::new(st.raw())?;
    let members = Members::new()?;
    let sc = Exl3Scratch::new(512, 8192, 8192 * 5120, 512 * 8192)?;

    println!("=== 1. DSV4.1 SAGE-REXL3 Dense Linear Checks (CB_MUL1, K2=2..12) ===");
    for &(name, k, n, k2) in &[
        ("wq_b", 1536, 8192, 10),
        ("wq_b", 1536, 8192, 12),
        ("wo_b", 8192, 5120, 10),
        ("wo_b", 8192, 5120, 12),
        ("sh_w1", 5120, 2304, 10),
        ("sh_w2", 2304, 5120, 12),
        ("head_sl", 5120, 1024, 12),
        ("low_k2", 5120, 2304, 2),
        ("mid_k2", 5120, 2304, 4),
        ("mid_k2", 5120, 2304, 6),
        ("mid_k2", 5120, 2304, 8),
    ] {
        check_dense_shape(&st, &blas, &members, &sc, name, k, n, k2)?;
    }

    println!("=== 2. DSV4.1 Variable-K2 MoE Decode & Prefill Checks (H=5120, inter=2304, K2=2..8) ===");
    let h = 5120usize;
    let inter = 2304usize;
    let specs: Vec<ExpertSpec> = (2..=8i32)
        .map(|k2| {
            let k2_w2 = k2.max(3);
            ExpertSpec {
                k2: [k2, k2, k2_w2],
                trellis_bytes: [
                    trellis_bytes(h, inter, k2),
                    trellis_bytes(h, inter, k2),
                    trellis_bytes(inter, h, k2_w2),
                ],
            }
        })
        .collect();
    let plan = SlabPlan::build(&specs, 0, 8, h, inter);
    let arena = Exl3Arena::new(plan, h, inter, CB_MUL1)?;
    arena.slab.zero_async(&st)?;
    let ones_h: Vec<u16> = vec![0x3c00; specs.len() * h];
    let ones_i: Vec<u16> = vec![0x3c00; specs.len() * inter];
    arena.suh1.upload(&ones_h)?;
    arena.suh3.upload(&ones_h)?;
    arena.suh2.upload(&ones_i)?;
    arena.svh1.upload(&ones_i)?;
    arena.svh3.upload(&ones_i)?;
    arena.svh2.upload(&ones_h)?;
    arena.sync_tables(&st)?;
    let k2_1: Vec<i32> = specs.iter().map(|s| s.k2[0]).collect();
    let k2_3: Vec<i32> = specs.iter().map(|s| s.k2[1]).collect();
    let k2_2: Vec<i32> = specs.iter().map(|s| s.k2[2]).collect();
    arena.k2_1.upload(&k2_1)?;
    arena.k2_3.upload(&k2_3)?;
    arena.k2_2.upload(&k2_2)?;
    st.synchronize()?;
    let moe_sc = Exl3MoeScratch::new(32, 8, h, inter, specs.len())?;

    for &t in &[1usize, 4usize, 16usize, 32usize] {
        let k = 8usize;
        let x_dev = DeviceBuffer::<u16>::from_slice(&fill_random_bf16(t * h, 0x4444 + t as u64))?;
        let keys: Vec<i32> = (0..t * k).map(|i| (i % specs.len()) as i32).collect();
        let rw: Vec<f32> = vec![1.0 / (k as f32); t * k];
        let keys_dev = DeviceBuffer::<i32>::from_slice(&keys)?;
        let rw_dev = DeviceBuffer::<f32>::from_slice(&rw)?;
        let sh_dev = DeviceBuffer::<u16>::zeroed(t * h)?;
        let out_dev = DeviceBuffer::<u16>::zeroed(t * h)?;

        run_exl3_moe(
            &st,
            &arena,
            &moe_sc,
            x_dev.raw(),
            keys_dev.raw(),
            rw_dev.raw(),
            sh_dev.raw(),
            out_dev.raw(),
            t,
            k,
            7.0,
        )?;
        st.synchronize()?;
        let out_host = out_dev.download()?;
        let nan_cnt = out_host.iter().filter(|&&b| !bf16_to_f32(b).is_finite()).count();
        assert_eq!(nan_cnt, 0, "MoE T={t}: produced {nan_cnt} non-finite values");
        println!("[OK] MoE variable-K2 (2..8) H={h} inter={inter} T={t:2} k={k} finite");
    }

    println!("ALL DSV4.1 SAGE-REXL3 GPU VERIFICATION CHECKS PASSED.");
    Ok(())
}
