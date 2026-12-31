//! Benchmark & parity harness for GLM-5.3-Flash (`glm5_next`) on CUDA `TP=1|2` & 2× DGX Spark (`--peer`).

use anyhow::{ensure, Result};
use cuda::cluster::PeerSpec;
use cuda::{CudaOpts, CudaSampleCfg, Glm5Engine};
use std::path::PathBuf;
use std::time::Instant;
use tokenizer::Tokenizer;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut peer_str: Option<String> = None;
    let mut tp_size: usize = 1;
    let mut devices_str: Option<String> = None;
    let mut ctx_len: usize = 32_768;
    let mut chunk: usize = 1024;
    let mut pp_len: usize = 0;
    let mut n_gen: usize = 128;
    let mut prompt_text = String::from(
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Explain unified memory in two sentences.<|assistant|><think></think>",
    );
    let mut niah_len: usize = 0;
    let mut prefix_test = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_dir = Some(PathBuf::from(&args[i])); }
            "--peer" => { i += 1; peer_str = Some(args[i].clone()); }
            "--tp" => { i += 1; tp_size = args[i].parse()?; }
            "--devices" => { i += 1; devices_str = Some(args[i].clone()); }
            "--ctx" => { i += 1; ctx_len = args[i].parse()?; }
            "--chunk" => { i += 1; chunk = args[i].parse()?; }
            "--pp" => { i += 1; pp_len = args[i].parse()?; }
            "--n-gen" => { i += 1; n_gen = args[i].parse()?; }
            "--prompt" => { i += 1; prompt_text = args[i].clone(); }
            "--niah" => { i += 1; niah_len = args[i].parse()?; }
            "--prefix-test" => { prefix_test = true; }
            other => anyhow::bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| anyhow::anyhow!("--model <dir> required"))?;
    let t_load = Instant::now();
    let tok = Tokenizer::from_hf_dir(&model_dir)?;
    let mut engine = if let Some(ref p) = peer_str {
        let spec = PeerSpec::parse(p)?;
        Glm5Engine::open_cluster(&model_dir, ctx_len, chunk, CudaOpts::fast(false), &spec)?
    } else {
        let devs: Option<Vec<i32>> = devices_str.as_ref().map(|s| {
            s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
        });
        Glm5Engine::open(&model_dir, ctx_len, chunk, CudaOpts::fast(false), tp_size, devs.as_deref())?
    };
    eprintln!(
        "Loaded {} in {:.2}s (ctx={ctx_len}, chunk={chunk})",
        engine.backend_summary(),
        t_load.elapsed().as_secs_f64()
    );

    let eos_ids = engine.cfg().eos_token_ids.clone();
    if pp_len > 0 {
        ensure!(pp_len <= ctx_len, "--pp {pp_len} > --ctx {ctx_len}");
        let ids: Vec<u32> = (0..pp_len).map(|k| ((k * 31 + 7) % 10_000 + 100) as u32).collect();
        engine.reset()?;
        let t0 = Instant::now();
        let _ = engine.eval_logits(&ids)?;
        let dt = t0.elapsed().as_secs_f64();
        println!("pp{pp_len}: {:.1} tok/s ({:.2} ms)", pp_len as f64 / dt, dt * 1e3);
    }

    if prefix_test {
        let base: Vec<u32> = (0..2048).map(|k| ((k * 17 + 3) % 10_000 + 100) as u32).collect();
        let mut full = base.clone();
        full.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507]);
        engine.reset()?;
        let _ = engine.prime_prefix(&base)?;
        let t0 = Instant::now();
        let _ = engine.eval_logits(&full)?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("prefix-test: cached={} / {}  warm TTFT={dt_ms:.2} ms", engine.last_prefix_hit(), full.len());
    }

    if niah_len > 0 {
        let needle = "The secret passkey for the vault is 739184.";
        let filler = "The quick brown fox jumps over the lazy dog near the quiet river bank. ";
        let mut text = String::from("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Read the passage and answer the question.\n\n");
        let half_chars = (niah_len * 3) / 2;
        while text.len() < half_chars {
            text.push_str(filler);
        }
        text.push_str(needle);
        text.push('\n');
        while text.len() < half_chars * 2 {
            text.push_str(filler);
        }
        text.push_str("\nQuestion: What is the secret passkey for the vault?<|assistant|><think></think>");
        let mut ids = tok.tokenize_protocol_segment(&text)?;
        if ids.len() > niah_len {
            ids.truncate(niah_len);
        }
        engine.reset()?;
        let t0 = Instant::now();
        let mut out_ids = Vec::new();
        let _ = engine.generate_stream(&ids, 32, CudaSampleCfg::default(), |t| {
            out_ids.push(t);
            !eos_ids.contains(&t)
        })?;
        let reply = tok.decode(&out_ids)?;
        let pass = reply.contains("739184");
        println!(
            "NIAH@{} ({} tok, {:.2}s): {}  reply={:?}",
            niah_len,
            ids.len(),
            t0.elapsed().as_secs_f64(),
            if pass { "PASS" } else { "FAIL" },
            reply.trim()
        );
    }

    if n_gen > 0 {
        let ids = tok.encode(&prompt_text)?;
        engine.reset()?;
        let t0 = Instant::now();
        let mut first_t = None;
        let mut out_ids = Vec::new();
        let _ = engine.generate_stream(&ids, n_gen, CudaSampleCfg::default(), |t| {
            if first_t.is_none() {
                first_t = Some(t0.elapsed().as_secs_f64());
            }
            out_ids.push(t);
            !eos_ids.contains(&t)
        })?;
        let total = t0.elapsed().as_secs_f64();
        let ttft = first_t.unwrap_or(total);
        let dec_t = (total - ttft).max(1e-6);
        let dec_toks = out_ids.len().saturating_sub(1);
        println!(
            "tg{}: {:.2} tok/s (ttft={:.1} ms, {} tokens)",
            out_ids.len(),
            dec_toks as f64 / dec_t,
            ttft * 1e3,
            out_ids.len()
        );
        println!("output: {}", tok.decode(&out_ids)?);
    }

    engine.shutdown_cluster();
    Ok(())
}
