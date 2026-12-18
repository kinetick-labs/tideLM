//! tidelm-server entrypoint for NemoChonk (Mistral 5 hybrid: 3-stream wide residual + GDP-3 +
//! DSA Sparse MQA + clamped-ReLU^2 Shortcut LatentMoE) EXL3 checkpoints.

use std::path::{Path, PathBuf};
use std::time::Instant;


use tidelm_nemochonk::config::{is_nemochonk_dir, load_config};
use tidelm_nemochonk::forward::{configure_kernels, NemoChonkEngine, ProfileStats};
use tidelm_nemochonk::pack::PackLayout;
use tidelm_nemochonk::weights::NemoChonkWeights;

use crate::arg;

pub fn is_nemochonk(model_dir: &Path) -> bool {
    is_nemochonk_dir(model_dir)
}

pub fn main(args: &[String], model_dir: PathBuf) -> tidelm_engine::Result<()> {
    const VALUED: [&str; 15] = [
        "--model-dir", "--max-seq", "--chunk", "--host", "--port", "--served-model-name",
        "--vision", "--mtp", "--smoke-tokens", "--smoke-steps", "--pdl",
        "--evict-first", "--graph", "--profile", "--bench-prefill",
    ];
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUED.contains(&a) {
            i += 2;
        } else {
            return Err(format!("tidelm-server (NemoChonk): unknown argument {a}").into());
        }
    }

    let num = |name: &str, d: usize| -> tidelm_engine::Result<usize> {
        Ok(arg(args, name)
            .map(|v| v.parse::<usize>())
            .transpose()
            .map_err(|e| format!("{name}: {e}"))?
            .unwrap_or(d))
    };

    let max_seq = num("--max-seq", 32768)?;
    let chunk = num("--chunk", 1024)?;
    let vision = num("--vision", 0)?;
    let pdl = num("--pdl", 1)?;
    let evict_first = num("--evict-first", 1)?;
    let use_graph = num("--graph", 1)? != 0;
    let profile = num("--profile", 0)? != 0;
    let bench_prefill = num("--bench-prefill", 0)?;
    if vision != 0 {
        return Err("NemoChonk vision encoder is not yet enabled; pass --vision 0".into());
    }

    configure_kernels(pdl != 0, evict_first != 0);

    let t0 = Instant::now();
    let cfg = load_config(&model_dir)?;
    let pack = PackLayout::discover(&model_dir)?;
    eprintln!(
        "[nemochonk] config: {} blocks ({} GDP-3, {} SparseMQA/DSA, {} MoE, {} Dense), hidden={}, vocab={}, shards={}, pdl={}, ef={}, graph={}",
        cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_smqa_layers, cfg.num_moe_layers,
        cfg.num_dense_layers, cfg.hidden_size, cfg.vocab_size, pack.expert_shards.len(),
        pdl, evict_first, use_graph as u8
    );

    let weights = NemoChonkWeights::load(&cfg, &pack)?;
    let mut engine = NemoChonkEngine::new(cfg, weights, max_seq, chunk)?;
    engine.use_cuda_graph = use_graph;
    eprintln!("[nemochonk] loaded weights + state (max_seq={max_seq}, chunk={chunk}) in {:.2}s", t0.elapsed().as_secs_f64());

    if let Some(tok_str) = arg(args, "--smoke-tokens") {
        let prompt: Vec<u32> = tok_str
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| format!("--smoke-tokens: {e}"))?;
        let steps = num("--smoke-steps", 16)?;
        let t_pf = Instant::now();
        let (mut next_tok, mut top_logit) = engine.prefill_argmax(&prompt, None)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        let mut gen = Vec::with_capacity(steps);
        let t_dec = Instant::now();
        for _ in 0..steps {
            gen.push((next_tok, top_logit));
            (next_tok, top_logit) = engine.decode_step_argmax(next_tok as u32, None)?;
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[nemochonk] smoke prefill {} toks in {pf_ms:.1} ms ({:.1} tok/s), decode {steps} toks in {dec_ms:.1} ms ({:.2} tok/s)",
            prompt.len(),
            (prompt.len() as f64) / (pf_ms / 1000.0),
            (steps as f64) / (dec_ms / 1000.0)
        );
        for (step, (tid, l)) in gen.iter().enumerate() {
            eprintln!("  step {step:02}: tok={tid} logit={l:.4}");
        }
        if bench_prefill == 0 && !profile {
            return Ok(());
        }
    }

    if bench_prefill > 0 || profile {
        let lengths: Vec<usize> = if bench_prefill > 0 {
            vec![bench_prefill]
        } else {
            vec![512, 2048, 4096]
        };
        let dec_steps = num("--smoke-steps", 32)?;
        for &n_tok in &lengths {
            engine.reset()?;
            let prompt: Vec<u32> = (0..n_tok).map(|i| 1000 + (i as u32 % 20000)).collect();
            let t_pf = Instant::now();
            let (mut next_tok, _) = engine.prefill_argmax(&prompt, None)?;
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            (next_tok, _) = engine.decode_step_argmax(next_tok as u32, None)?;
            let t_dec = Instant::now();
            for _ in 0..dec_steps {
                (next_tok, _) = engine.decode_step_argmax(next_tok as u32, None)?;
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[bench] prefill {n_tok} toks: {pf_ms:.1} ms ({:.1} tok/s) | decode {dec_steps} toks @ctx={}: {dec_ms:.1} ms ({:.2} tok/s, {:.2} ms/step)",
                (n_tok as f64) / (pf_ms / 1000.0),
                n_tok + 1,
                (dec_steps as f64) / (dec_ms / 1000.0),
                dec_ms / (dec_steps as f64),
            );
            if profile {
                engine.reset()?;
                let mut pf_prof = ProfileStats::default();
                let (tok0, _) = engine.prefill_argmax(&prompt, Some(&mut pf_prof))?;
                pf_prof.print_report(&format!("prefill_{n_tok}"), n_tok);
                let mut dec_prof = ProfileStats::default();
                let _ = engine.decode_step_argmax(tok0 as u32, Some(&mut dec_prof))?;
                dec_prof.print_report(&format!("decode_ctx_{n_tok}"), 1);
            }
        }
        return Ok(());
    }

    Err("NemoChonk HTTP serving is not yet wired; pass --smoke-tokens \"1,2,3\" or --profile 1 for GPU verification".into())
}
