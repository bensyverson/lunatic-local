#![cfg(target_os = "macos")]
//! TDD & isolated microbenchmark suite for the Apple10 (M5+) bit-plane split ranked `Q8_0` LM head
//! (`qwen4_lm_head_nax.metal`).

use anyhow::Result;
use half::f16;
use kernels::inkling::{ink_op_push, pipe_ink_op_spec, OP_ARGMAX_REDUCE};
use kernels::qwen4::{pipe_dense_verify_nax, verify_nax_ok};
use kernels::qwen4_lm_head::*;
use quant::Canonical;
use vk::{Buf, Gpu, Item};

fn try_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    Gpu::new().ok().filter(verify_nax_ok)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn i8_range(&mut self) -> i8 {
        (self.next() >> 56) as i8
    }
    fn f32_sym(&mut self, scale: f32) -> f32 {
        (((self.next() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale
    }
}

fn upload<T: bytemuck::Pod>(gpu: &Gpu, data: &[T]) -> Buf {
    let bytes = bytemuck::cast_slice(data);
    let b = gpu.alloc(bytes.len().max(4) as u64).unwrap();
    gpu.write_buf(&b, bytes).unwrap();
    b
}

fn read<T: bytemuck::Pod + Default + Clone>(gpu: &Gpu, buf: &Buf, n: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut out)).unwrap();
    out
}

/// CPU exact Q8_0 matmul matching `qwen4_verify_nax` (`int8 x int8 -> int32`, scaled by `f16(d) * sa`).
fn cpu_q8_matmul(codes: &[i8], params: &[u16], act_q8: &[i8], act_sa: &[f32], v: usize, k: usize, m: usize) -> Vec<f32> {
    let nb = k / 32;
    let mut out = vec![0.0f32; m * v];
    for t in 0..m {
        for r in 0..v {
            let mut acc = 0.0f32;
            for b in 0..nb {
                let d = f16::from_bits(params[r * nb + b]).to_f32();
                let sa = act_sa[t * nb + b];
                let mut isum = 0i32;
                let w_off = r * k + b * 32;
                let a_off = t * k + b * 32;
                for e in 0..32 {
                    isum += i32::from(codes[w_off + e]) * i32::from(act_q8[a_off + e]);
                }
                acc = (isum as f32).mul_add(d * sa, acc);
            }
            out[t * v + r] = acc;
        }
    }
    out
}

/// Quantize FP32 activations `[m, k]` into canonical Q8_0 `(q8, sa)` identically to `warp_quant_store`.
fn quantize_act_q8(x: &[f32], m: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let nb = k / 32;
    let mut q8 = vec![0i8; m * k];
    let mut sa = vec![0.0f32; m * nb];
    for t in 0..m {
        for b in 0..nb {
            let off = t * k + b * 32;
            let amax = x[off..off + 32].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            sa[t * nb + b] = amax / 127.0;
            for e in 0..32 {
                q8[off + e] = (x[off + e] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (q8, sa)
}

fn top_k_sorted(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut pairs: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k);
    pairs
}

fn run_split_lm(
    gpu: &Gpu,
    w0: &Buf,
    src_codes: &Buf,
    src_params: &Buf,
    norms: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    vocab: u32,
    k: u32,
    m: u32,
    splits: u32,
    most: u32,
    write_logits: bool,
    dynamic_cfg: bool,
) -> Result<(Vec<u32>, Vec<f32>, u32, u32)> {
    let nb = k / 32;
    let nt = n_tiles(vocab);
    let ranked = gpu.alloc(ranked_rows_bytes(m))?;
    let sum_a = gpu.alloc(sum_a_bytes(m, k))?;
    let out_logits = gpu.alloc((u64::from(m) * u64::from(vocab) * 4).max(4))?;
    // Poison out_logits with +999.0 to verify rejected tiles overwrite stale data with -inf!
    if write_logits {
        let poison = vec![999.0f32; (m * vocab) as usize];
        gpu.write_buf(&out_logits, bytemuck::cast_slice(&poison))?;
    }
    let out_am = gpu.alloc(tile_am_bytes(m, vocab))?;
    let out_argmax = gpu.alloc((u64::from(m) * 4).max(4))?;
    let dummy = gpu.alloc(16)?;
    let cfg_stats = upload(gpu, &[most, 0u32, 0u32, 0u32]);

    let p_prep = pipe_rank_rows(gpu, act_q8, act_sa, &ranked, &sum_a, &cfg_stats)?;
    let p_lm = pipe_lm_head_split_nax(
        gpu,
        m,
        splits,
        write_logits,
        dynamic_cfg,
        w0,
        src_codes,
        src_params,
        norms,
        act_q8,
        act_sa,
        &sum_a,
        &ranked,
        &out_logits,
        &out_am,
        &cfg_stats,
    )?;
    let p_red = pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;

    let pc_prep = PcLmPrep { m, n_blocks: nb, pad0: 0, pad1: 0 };
    let pc_lm = PcLmSplit {
        n_rows: vocab,
        n_blocks: nb,
        most: if dynamic_cfg { 0 } else { most },
        flags: 1, // track tile survival stats
    };
    let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);

    gpu.run_items(
        &[
            Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
            Item::Dispatch2(&p_lm, bytemuck::bytes_of(&pc_lm), nt, 1, true),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ],
        1,
    )?;

    let argmax = read::<u32>(gpu, &out_argmax, m as usize);
    let logits = if write_logits { read::<f32>(gpu, &out_logits, (m * vocab) as usize) } else { Vec::new() };
    let stats = read::<u32>(gpu, &cfg_stats, 4);
    Ok((argmax, logits, stats[2], stats[3]))
}

#[test]
fn repack_roundtrip_and_norms_match_cpu() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let mut rng = Rng(0xA11CE_CAFE_1234);
    for &(vocab, k) in &[(1000usize, 2048usize), (4099usize, 2048usize)] {
        let nb = k / 32;
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for c in &mut codes {
            *c = rng.i8_range();
        }
        // Explicitly cover extreme int8 values in row 0.
        for e in 0..32 {
            codes[e] = [-128i8, -127, -16, -8, -1, 0, 1, 7, 8, 15, 126, 127][e % 12];
        }
        for (idx, p) in params.iter_mut().enumerate() {
            let d = if idx == 0 { 0.0 } else if idx == 1 { -0.05 } else { rng.f32_sym(0.1) };
            *p = f16::from_f32(d).to_bits();
        }

        let b_codes = upload(&gpu, &codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;

        let w0 = read::<u8>(&gpu, &b_w0, w0_bytes(vocab as u32, k as u32) as usize);
        let norms = read::<f32>(&gpu, &b_norms, (n_tiles(vocab as u32) * 32) as usize);

        // Verify bit-for-bit 5-bit leading code packing and exact residual norms.
        for r in 0..vocab {
            let tile = r / 32;
            let lane = r % 32;
            let j_grp = lane >> 3;
            let y_row = lane & 7;
            let tile_w0 = &w0[tile * nb * 640..(tile + 1) * nb * 640];
            let mut moved_sq = 0.0f64;
            let mut whole_sq = 0.0f64;
            for b in 0..nb {
                let p0 = &tile_w0[b * 640..(b + 1) * 640];
                let fd = f16::from_bits(params[r * nb + b]).to_f32() as f64;
                let mut blk_m = 0.0f64;
                let mut blk_w = 0.0f64;
                for c in 0..4 {
                    let slot = lane * 4 + c;
                    let hi_byte = (y_row * 4 + c) * 4 + j_grp;
                    let low4 = u32::from_le_bytes(p0[slot * 4..slot * 4 + 4].try_into().unwrap());
                    let hi1 = p0[512 + hi_byte] as u32;
                    for i in 0..4 {
                        let q5_lo_got = (((low4 >> (4 * i)) & 0xF) as i32) - ((((hi1 >> i) & 1) as i32) << 4);
                        let q5_hi_got = (((low4 >> (16 + 4 * i)) & 0xF) as i32) - ((((hi1 >> (4 + i)) & 1) as i32) << 4);
                        let ql_exp = codes[r * k + b * 32 + 4 * c + i];
                        let qh_exp = codes[r * k + b * 32 + 16 + 4 * c + i];
                        assert_eq!(q5_lo_got, i32::from(ql_exp >> 3), "lo q5 mismatch r={r} b={b} c={c} i={i}");
                        assert_eq!(q5_hi_got, i32::from(qh_exp >> 3), "hi q5 mismatch r={r} b={b} c={c} i={i}");

                        let tl = (ql_exp as u8 & 7) as f64 - 3.5;
                        let th = (qh_exp as u8 & 7) as f64 - 3.5;
                        blk_m += tl * tl + th * th;
                        blk_w += (ql_exp as f64).powi(2) + (qh_exp as f64).powi(2);
                    }
                }
                moved_sq += fd * fd * blk_m;
                whole_sq += fd * fd * blk_w;
            }
            let norm_exp = moved_sq.sqrt() * (1.0 + 2.0f64.powi(-10)) + whole_sq.sqrt() * 2.0f64.powi(-11);
            let rel = (f64::from(norms[r]) - norm_exp).abs() / norm_exp.max(1e-12);
            assert!(rel < 1e-5, "norm mismatch at r={r}: got={} exp={} rel={rel}", norms[r], norm_exp);
        }
        // Padding rows must have zero norms.
        for r in vocab..(n_tiles(vocab as u32) * 32) as usize {
            assert_eq!(norms[r], 0.0, "padding norm nonzero at r={r}");
        }
    }
    Ok(())
}

#[test]
fn ranked_and_full_exactness_all_shapes() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let mut rng = Rng(0xDEADBEEF_10203040);
    let k = 2048usize;
    let nb = k / 32;

    for &vocab in &[1000usize, 4099usize] {
        let mut codes = vec![0i8; vocab * k];
        let mut params = vec![0u16; vocab * nb];
        for c in &mut codes {
            *c = rng.i8_range();
        }
        for p in &mut params {
            *p = f16::from_f32(rng.f32_sym(0.0008)).to_bits();
        }
        // Make 25 planted rows peaked with different signs so top-20 is realistic across the vocab.
        let mut x_f32 = vec![0.0f32; 32 * k];
        for v in &mut x_f32 {
            *v = rng.f32_sym(1.5);
        }
        let (act_q8, act_sa) = quantize_act_q8(&x_f32, 32, k);
        for t in 0..32 {
            for rank in 0..24 {
                let r = (t * 173 + rank * 197 + 13) % vocab;
                let gain = 0.00045 * (1.0 - rank as f32 * 0.025);
                for b in 0..nb {
                    params[r * nb + b] = f16::from_f32(gain).to_bits();
                    for e in 0..32 {
                        codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                    }
                }
            }
        }

        let b_codes = upload(&gpu, &codes);
        let b_params = upload(&gpu, &params);
        let (b_w0, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
        let b_act_q8 = upload(&gpu, &act_q8);
        let b_act_sa = upload(&gpu, &act_sa);

        let cpu_ref = cpu_q8_matmul(&codes, &params, &act_q8, &act_sa, vocab, k, 32);

        for &m in &[1u32, 2, 4, 8, 16, 32] {
            for &splits in &[4u32, 8] {
                // 1. Full mode (most = 0): exact across all rows & columns.
                let (am_full, lg_full, _, _) = run_split_lm(
                    &gpu, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                    vocab as u32, k as u32, m, splits, 0, true, false,
                )?;
                let mut max_diff = 0.0f32;
                for i in 0..(m as usize * vocab) {
                    max_diff = max_diff.max((lg_full[i] - cpu_ref[i]).abs());
                }
                assert!(
                    max_diff < 1e-4,
                    "full mode diff too large (V={vocab} M={m} splits={splits}): max_diff={max_diff}"
                );
                for t in 0..m as usize {
                    let top1 = top_k_sorted(&cpu_ref[t * vocab..(t + 1) * vocab], 1)[0].0;
                    assert_eq!(am_full[t], top1, "full argmax mismatch V={vocab} M={m} t={t}");
                }

                // 2. Greedy ranked (most = 1, WRITE_LOGITS = 0): exact argmax.
                let (am_g, _, _, _) = run_split_lm(
                    &gpu, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                    vocab as u32, k as u32, m, splits, 1, false, false,
                )?;
                assert_eq!(am_g, am_full, "greedy ranked argmax mismatch V={vocab} M={m} splits={splits}");

                // 3. Top-20 & Top-64 sampled ranked (static + dynamic cfg): exact top-K IDs & logits!
                for &(most, dyn_cfg) in &[(20u32, false), (20u32, true), (64u32, true)] {
                    let (am_r, lg_r, _, _) = run_split_lm(
                        &gpu, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
                        vocab as u32, k as u32, m, splits, most, true, dyn_cfg,
                    )?;
                    assert_eq!(am_r, am_full, "ranked most={most} argmax mismatch V={vocab} M={m}");
                    for t in 0..m as usize {
                        let ref_top = top_k_sorted(&lg_full[t * vocab..(t + 1) * vocab], most as usize);
                        let got_top = top_k_sorted(&lg_r[t * vocab..(t + 1) * vocab], most as usize);
                        assert_eq!(
                            got_top, ref_top,
                            "top-{most} mismatch V={vocab} M={m} splits={splits} dyn={dyn_cfg} t={t}"
                        );
                        // Every non-finite entry must be -inf (never NaN or +inf).
                        for &v in &lg_r[t * vocab..(t + 1) * vocab] {
                            assert!(v.is_finite() || (v.is_infinite() && v.is_sign_negative()), "bad logit {v}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ranked_adversarial_edge_cases() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 4096usize;
    let k = 2048usize;
    let nb = k / 32;
    let mut rng = Rng(0x5150_9988_7766);

    // Base random negative-shifted weights.
    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for c in &mut codes {
        *c = rng.i8_range();
    }
    for p in &mut params {
        *p = f16::from_f32(0.005).to_bits();
    }

    // Build M=4 adversarial inputs:
    // row 0: near-tie between token 5 (tile 0) and token 4090 (last tile), with token 4090 slightly higher!
    // row 1: EXACT tie between token 7 (tile 0) and token 4000 (distant tile) -> token 7 MUST win!
    // row 2: ALL NEGATIVE logits (-50..-10) across entire vocab!
    // row 3: ZERO input vector -> token 0 MUST win, top-20 must be 0..20 all 0.0!
    let mut x_f32 = vec![0.0f32; 4 * k];
    for i in 0..k {
        x_f32[0 * k + i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        x_f32[1 * k + i] = 1.0;
        x_f32[2 * k + i] = 1.0;
        x_f32[3 * k + i] = 0.0;
    }
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 4, k);

    // Make all rows negative for row 2 (`x = +1`): set codes to negative for most rows.
    for r in 0..vocab {
        for i in 0..k {
            codes[r * k + i] = -((rng.next() % 40 + 10) as i8);
        }
    }
    // Row 0 near-tie: token 5 and token 4090 aligned with row 0, token 4090 differs by +1 in last trailing bit!
    for i in 0..k {
        let v = if i % 2 == 0 { 64i8 } else { -64i8 };
        codes[5 * k + i] = v;
        codes[4090 * k + i] = v;
    }
    codes[4090 * k + 0] = 65; // +1 in trailing bit 0 -> tiny margin above token 5!
    for b in 0..nb {
        params[5 * nb + b] = f16::from_f32(0.01).to_bits();
        params[4090 * nb + b] = f16::from_f32(0.01).to_bits();
    }
    // Row 1 exact tie: token 7 and token 4000 identical.
    for i in 0..k {
        codes[7 * k + i] = 32;
        codes[4000 * k + i] = 32;
    }
    for b in 0..nb {
        params[7 * nb + b] = f16::from_f32(0.008).to_bits();
        params[4000 * nb + b] = f16::from_f32(0.008).to_bits();
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let (b_w0, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);

    let (am_full, lg_full, _, _) = run_split_lm(
        &gpu, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 4, 8, 0, true, false,
    )?;
    // Verify row 0 picks 4090, row 1 picks 7, row 3 picks 0, and row 2 max logit is strictly < 0 (Wait: token 7 has +32 so let's check row 2 separately!).
    assert_eq!(am_full[0], 4090, "row 0 near-tie setup check");
    assert_eq!(am_full[1], 7, "row 1 exact-tie setup check");
    assert_eq!(am_full[3], 0, "row 3 zero-input setup check");

    let (am_g, _, _, _) = run_split_lm(
        &gpu, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 4, 8, 1, false, false,
    )?;
    assert_eq!(am_g, am_full, "adversarial greedy mismatch");

    let (am_20, lg_20, _, _) = run_split_lm(
        &gpu, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 4, 8, 20, true, false,
    )?;
    assert_eq!(am_20, am_full, "adversarial top-20 argmax mismatch");
    for t in 0..4 {
        let ref_top = top_k_sorted(&lg_full[t * vocab..(t + 1) * vocab], 20);
        let got_top = top_k_sorted(&lg_20[t * vocab..(t + 1) * vocab], 20);
        assert_eq!(got_top, ref_top, "adversarial top-20 mismatch on row {t}");
    }

    // Separate pure all-negative test (every single logit in [-80, -10]).
    for c in &mut codes {
        *c = -((rng.next() % 50 + 20) as i8);
    }
    // Make token 3999 the least negative (-10) so it wins.
    for i in 0..k {
        codes[3999 * k + i] = -5;
    }
    let b_codes_neg = upload(&gpu, &codes);
    let (b_w0n, b_normsn) = repack_split_q8_gpu(&gpu, &b_codes_neg, &b_params, vocab as u32, k as u32)?;
    let (am_fn, lg_fn, _, _) = run_split_lm(
        &gpu, &b_w0n, &b_codes_neg, &b_params, &b_normsn, &b_act_q8, &b_act_sa,
        vocab as u32, k as u32, 1, 8, 0, true, false,
    )?;
    // Use row 1's all-+1 input as M=1:
    let b_a1 = upload(&gpu, &act_q8[k..2 * k]);
    let b_s1 = upload(&gpu, &act_sa[nb..2 * nb]);
    let (am_fn2, lg_fn2, _, _) = run_split_lm(
        &gpu, &b_w0n, &b_codes_neg, &b_params, &b_normsn, &b_a1, &b_s1,
        vocab as u32, k as u32, 1, 8, 0, true, false,
    )?;
    let _ = (am_fn, lg_fn);
    assert!(lg_fn2.iter().all(|&v| v < -1.0), "all-negative test must have all logits < -1");
    assert_eq!(am_fn2[0], 3999);
    let (am_gn2, lg_gn2, _, _) = run_split_lm(
        &gpu, &b_w0n, &b_codes_neg, &b_params, &b_normsn, &b_a1, &b_s1,
        vocab as u32, k as u32, 1, 8, 20, true, false,
    )?;
    assert_eq!(am_gn2, am_fn2);
    assert_eq!(top_k_sorted(&lg_gn2, 20), top_k_sorted(&lg_fn2, 20));
    Ok(())
}

#[test]
fn isolated_lm_head_bench_248k() -> Result<()> {
    let Some(gpu) = try_gpu() else {
        eprintln!("SKIPPING: no M5+ NAX GPU");
        return Ok(());
    };
    let vocab = 248_320usize;
    let k = 2048usize;
    let nb = k / 32;
    let mut rng = Rng(0x2026_1227_7777);

    // Fill 248,320 x 2048 Q8_0 weights with realistic LLM LM-head statistics:
    // unit-scale rows (std ~ 0.03 per element -> ||w||_2 ~ 1.35) + peaked top-20 tokens per row.
    // Repeat an 8191-row random pool so setup takes < 0.2s.
    let pool_rows = 4096usize;
    let mut pool_c = vec![0i8; pool_rows * k];
    let mut pool_p = vec![0u16; pool_rows * nb];
    for c in &mut pool_c {
        *c = ((rng.next() % 161) as i32 - 80) as i8;
    }
    for p in &mut pool_p {
        *p = f16::from_f32(0.00055).to_bits(); // ~0.03 per element
    }
    let mut codes = vec![0i8; vocab * k];
    let mut params = vec![0u16; vocab * nb];
    for r in 0..vocab {
        let pr = r % pool_rows;
        codes[r * k..(r + 1) * k].copy_from_slice(&pool_c[pr * k..(pr + 1) * k]);
        params[r * nb..(r + 1) * nb].copy_from_slice(&pool_p[pr * nb..(pr + 1) * nb]);
    }

    let mut x_f32 = vec![0.0f32; 32 * k];
    for v in &mut x_f32 {
        *v = rng.f32_sym(1.7); // ||x||_2 ~ 44 (realistic RMSNormed hidden state)
    }
    let (act_q8, act_sa) = quantize_act_q8(&x_f32, 32, k);
    // Plant realistic peaked top-20 tokens in the first 4096 ids (common BPE tokens) for each row.
    for t in 0..32 {
        for rank in 0..20 {
            let r = (rank * 173 + t * 7 + 5) % 4096;
            let d = 0.00070 * (1.0 - rank as f32 * 0.025);
            for b in 0..nb {
                params[r * nb + b] = f16::from_f32(d).to_bits();
                for e in 0..32 {
                    codes[r * k + b * 32 + e] = act_q8[t * k + b * 32 + e];
                }
            }
        }
    }

    let b_codes = upload(&gpu, &codes);
    let b_params = upload(&gpu, &params);
    let t_rep = std::time::Instant::now();
    let (b_w0, b_norms) = repack_split_q8_gpu(&gpu, &b_codes, &b_params, vocab as u32, k as u32)?;
    let repack_ms = t_rep.elapsed().as_secs_f64() * 1e3;
    let b_act_q8 = upload(&gpu, &act_q8);
    let b_act_sa = upload(&gpu, &act_sa);

    let nt = n_tiles(vocab as u32);
    let ranked = gpu.alloc(ranked_rows_bytes(32))?;
    let sum_a = gpu.alloc(sum_a_bytes(32, k as u32))?;
    let out_logits = gpu.alloc((32 * vocab * 4) as u64)?;
    let out_am = gpu.alloc(tile_am_bytes(32, vocab as u32))?;
    let out_argmax = gpu.alloc(32 * 4)?;
    let dummy = gpu.alloc(16)?;
    let cfg_stats = upload(&gpu, &[0u32; 4]);
    let p_prep = pipe_rank_rows(&gpu, &b_act_q8, &b_act_sa, &ranked, &sum_a, &cfg_stats)?;
    let p_red = pipe_ink_op_spec(&gpu, OP_ARGMAX_REDUCE, &out_am, &dummy, &dummy, &out_am, &out_argmax, &dummy)?;

    eprintln!("\n=== Isolated 248,320 x 2048 Q8_0 LM Head Bench (repack={repack_ms:.2} ms) ===");
    for &m in &[1u32, 4, 8, 16, 32] {
        // Baseline unsplit `pipe_dense_verify_nax` (greedy mode=2 and full mode=0).
        let p_base_g = pipe_dense_verify_nax(&gpu, Canonical::Q8, m, 32, 8, &b_codes, &b_params, &b_act_q8, &b_act_sa, &out_am)?;
        let p_base_f = pipe_dense_verify_nax(&gpu, Canonical::Q8, m, 32, 8, &b_codes, &b_params, &b_act_q8, &b_act_sa, &out_logits)?;
        let pc_bg: [u32; 3] = [vocab as u32, nb as u32, 2];
        let pc_bf: [u32; 3] = [vocab as u32, nb as u32, 0];
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0);

        let time_rec = |items: &[Item]| -> Result<f64> {
            let rec = gpu.record_items(items)?;
            for _ in 0..3 {
                gpu.submit_recorded(&rec)?;
            }
            let mut ts = Vec::with_capacity(11);
            for _ in 0..11 {
                ts.push(gpu.submit_recorded(&rec)? * 1e3);
            }
            ts.sort_by(f64::total_cmp);
            Ok(ts[5])
        };

        let base_g_ms = time_rec(&[
            Item::Dispatch2(&p_base_g, bytemuck::cast_slice(&pc_bg), nt, 1, false),
            Item::Dispatch2(&p_red, &push_red, 1, m, true),
        ])?;
        let base_f_ms = time_rec(&[
            Item::Dispatch2(&p_base_f, bytemuck::cast_slice(&pc_bf), nt, 1, false),
        ])?;

        // Read baseline full logits & argmax for exactness verification at V=248,320!
        let ref_argmax = read::<u32>(&gpu, &out_argmax, m as usize);
        let ref_logits = read::<f32>(&gpu, &out_logits, m as usize * vocab);

        let pc_prep = PcLmPrep { m, n_blocks: nb as u32, pad0: 0, pad1: 0 };
        for &splits in &[4u32, 8] {
            let p_rg = pipe_lm_head_split_nax(&gpu, m, splits, false, false, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a, &ranked, &out_logits, &out_am, &cfg_stats)?;
            let p_rs = pipe_lm_head_split_nax(&gpu, m, splits, true, false, &b_w0, &b_codes, &b_params, &b_norms, &b_act_q8, &b_act_sa, &sum_a, &ranked, &out_logits, &out_am, &cfg_stats)?;

            let pc_g = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 1, flags: 1 };
            let rg_ms = time_rec(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_rg, bytemuck::bytes_of(&pc_g), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let st_g = read::<u32>(&gpu, &cfg_stats, 4);
            let rej_g = 100.0 * (1.0 - st_g[2] as f64 / st_g[3].max(1) as f64);
            let got_am_g = read::<u32>(&gpu, &out_argmax, m as usize);
            assert_eq!(got_am_g, ref_argmax, "248K greedy mismatch M={m} splits={splits}");

            let pc_20 = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 20, flags: 1 };
            let r20_ms = time_rec(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_rs, bytemuck::bytes_of(&pc_20), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let st_20 = read::<u32>(&gpu, &cfg_stats, 4);
            let rej_20 = 100.0 * (1.0 - st_20[2] as f64 / st_20[3].max(1) as f64);
            let got_lg_20 = read::<f32>(&gpu, &out_logits, m as usize * vocab);

            let pc_64 = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 64, flags: 1 };
            let r64_ms = time_rec(&[
                Item::Dispatch2(&p_prep, bytemuck::bytes_of(&pc_prep), m, 1, false),
                Item::Dispatch2(&p_rs, bytemuck::bytes_of(&pc_64), nt, 1, true),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let st_64 = read::<u32>(&gpu, &cfg_stats, 4);
            let rej_64 = 100.0 * (1.0 - st_64[2] as f64 / st_64[3].max(1) as f64);

            let pc_f = PcLmSplit { n_rows: vocab as u32, n_blocks: nb as u32, most: 0, flags: 0 };
            let full_ms = time_rec(&[
                Item::Dispatch2(&p_rs, bytemuck::bytes_of(&pc_f), nt, 1, false),
                Item::Dispatch2(&p_red, &push_red, 1, m, true),
            ])?;
            let got_lg_f = read::<f32>(&gpu, &out_logits, m as usize * vocab);
            let mut max_d = 0.0f32;
            for i in 0..(m as usize * vocab) {
                max_d = max_d.max((got_lg_f[i] - ref_logits[i]).abs());
            }
            if splits == 8 {
                assert_eq!(max_d, 0.0, "248K splits=8 full must be bit-identical to base_f");
            } else {
                assert!(max_d < 1e-4, "248K full diff={max_d} M={m} splits={splits}");
            }
            for t in 0..m as usize {
                assert_eq!(
                    top_k_sorted(&got_lg_20[t * vocab..(t + 1) * vocab], 20),
                    top_k_sorted(&got_lg_f[t * vocab..(t + 1) * vocab], 20),
                    "248K top-20 bit-exact mismatch M={m} splits={splits} t={t}"
                );
            }

            eprintln!(
                "M={m:2} splits={splits} | base_g={base_g_ms:.3}ms base_f={base_f_ms:.3}ms | \
                 rank_g={rg_ms:.3}ms (rej={rej_g:5.1}%, d={:+.3}ms) | \
                 rank_k20={r20_ms:.3}ms (rej={rej_20:5.1}%, d={:+.3}ms) | \
                 rank_k64={r64_ms:.3}ms (rej={rej_64:5.1}%) | full={full_ms:.3}ms",
                rg_ms - base_g_ms,
                r20_ms - base_f_ms,
            );
        }
    }
    Ok(())
}
