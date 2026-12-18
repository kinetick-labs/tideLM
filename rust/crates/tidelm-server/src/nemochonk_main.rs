//! tidelm-server entrypoint for NemoChonk (Mistral 5 hybrid: 3-stream wide residual + GDP-3 +
//! DSA Sparse MQA + clamped-ReLU^2 Shortcut LatentMoE) EXL3 checkpoints.
//!
//! main() dispatches here automatically when `--model-dir` contains a NemoChonk `config.json`
//! or `params.json`. Supports `--smoke-tokens "1,2,3"` for quick Spark parity/smoke verification
//! and standard `--max-seq`, `--chunk`, `--vision 0`, `--mtp 0`, `--host`, `--port`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tidelm_nemochonk::config::{is_nemochonk_dir, load_config};
use tidelm_nemochonk::forward::NemoChonkEngine;
use tidelm_nemochonk::pack::PackLayout;
use tidelm_nemochonk::weights::NemoChonkWeights;

use crate::arg;

pub fn is_nemochonk(model_dir: &Path) -> bool {
    is_nemochonk_dir(model_dir)
}

fn argmax(logits: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

pub fn main(args: &[String], model_dir: PathBuf) -> tidelm_engine::Result<()> {
    const VALUED: [&str; 11] = [
        "--model-dir", "--max-seq", "--chunk", "--host", "--port", "--served-model-name",
        "--vision", "--mtp", "--smoke-tokens", "--smoke-steps", "--pdl",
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
    let chunk = num("--chunk", 512)?;
    let vision = num("--vision", 0)?;
    if vision != 0 {
        return Err("NemoChonk vision encoder is not yet enabled; pass --vision 0".into());
    }

    let t0 = Instant::now();
    let cfg = load_config(&model_dir)?;
    let pack = PackLayout::discover(&model_dir)?;
    eprintln!(
        "[nemochonk] config: {} blocks ({} GDP-3, {} SparseMQA/DSA, {} MoE, {} Dense), hidden={}, vocab={}, shards={}",
        cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_smqa_layers, cfg.num_moe_layers,
        cfg.num_dense_layers, cfg.hidden_size, cfg.vocab_size, pack.expert_shards.len()
    );

    let weights = NemoChonkWeights::load(&cfg, &pack)?;
    let mut engine = NemoChonkEngine::new(cfg, weights, max_seq, chunk)?;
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
        let mut logits = engine.prefill(&prompt)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        let mut gen = Vec::with_capacity(steps);
        let t_dec = Instant::now();
        for _ in 0..steps {
            let (next_tok, top_logit) = argmax(&logits);
            gen.push((next_tok, top_logit));
            logits = engine.decode_step(next_tok as u32)?;
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[nemochonk] smoke prefill {} toks in {pf_ms:.1} ms, decode {steps} toks in {dec_ms:.1} ms ({:.2} tok/s)", prompt.len(), (steps as f64) / (dec_ms / 1000.0));
        for (step, (tid, l)) in gen.iter().enumerate() {
            eprintln!("  step {step:02}: tok={tid} logit={l:.4}");
        }
        return Ok(());
    }

    Err("NemoChonk HTTP serving loop pending Spark parity check; pass --smoke-tokens 1,2,3 to run prefill+decode verification".into())
}
