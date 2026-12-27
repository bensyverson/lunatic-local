//! Lossless bit-plane split ranked `Q8_0` LM head for Apple10 (M5+) Qwen4 decode & verify (`M = 1..=32`).
//!
//! Builds a compact tile-major 5-bit leading plane `w0` (`640 B` per 32-row tile per K-block, 128-B aligned;
//! `303 MiB` for `248,320 x 2048`) and per-row Cauchy-Schwarz residual L2 `norms[ceil(V/32)*32]` (`1 MiB`),
//! reusing the already zero-copy mmap'd canonical `Q8_0` `(codes, params)` directly for surviving Pass-2 tiles
//! and full-vocab calls (`most == 0`).

use anyhow::{ensure, Result};
use vk::{Buf, Gpu, Pipe};

#[cfg(target_os = "macos")]
const QWEN4_LM_HEAD_NAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_lm_head_nax.spv"));
#[cfg(not(target_os = "macos"))]
const QWEN4_LM_HEAD_NAX: &[u8] = &[];

pub const LM_HEAD_TILE_COLS: u32 = 32;
pub const LM_HEAD_W0_BLK_BYTES: u64 = 640;
pub const LM_HEAD_RANKED_MAX_K: u32 = 64;
/// `sizeof(RankedRow)` in `qwen4_lm_head_nax.metal`: `floor (4) + norm (4) + pad (8) + best[64] (256) = 272 B`.
pub const LM_HEAD_RANKED_ROW_BYTES: u64 = 272;
/// `cfg_stats` buffer: `[most, row_mask (0 = all active), tiles_survived, tiles_total]`.
pub const LM_HEAD_CFG_STATS_BYTES: u64 = 16;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLmRepack {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLmPrep {
    pub m: u32,
    pub n_blocks: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcLmSplit {
    pub n_rows: u32,
    pub n_blocks: u32,
    pub most: u32,
    pub flags: u32,
}

#[inline]
pub fn n_tiles(vocab: u32) -> u32 {
    vocab.div_ceil(LM_HEAD_TILE_COLS)
}

#[inline]
pub fn w0_bytes(vocab: u32, k: u32) -> u64 {
    u64::from(n_tiles(vocab)) * u64::from(k / 32) * LM_HEAD_W0_BLK_BYTES
}

#[inline]
pub fn norms_bytes(vocab: u32) -> u64 {
    u64::from(n_tiles(vocab)) * u64::from(LM_HEAD_TILE_COLS) * 4
}

#[inline]
pub fn ranked_rows_bytes(max_m: u32) -> u64 {
    u64::from(max_m.max(1)) * LM_HEAD_RANKED_ROW_BYTES
}

#[inline]
pub fn sum_a_bytes(max_m: u32, k: u32) -> u64 {
    u64::from(max_m.max(1)) * u64::from(k / 32) * 4
}

#[inline]
pub fn tile_am_bytes(max_m: u32, vocab: u32) -> u64 {
    // `[M * n_tiles]` f32 values followed by `[M * n_tiles]` u32 indices (matching `OP_ARGMAX_REDUCE`).
    u64::from(max_m.max(1)) * u64::from(n_tiles(vocab)) * 8
}

/// Whether this GPU supports the Apple10 NAX bit-plane split `Q8_0` LM head.
pub fn split_lm_head_supported(gpu: &Gpu) -> bool {
    cfg!(target_os = "macos") && crate::qwen4::verify_nax_ok(gpu)
}

/// One-shot GPU repack of canonical `Q8_0` `(src_codes, src_params)` into `(dst_w0, dst_norms)`.
pub fn pipe_repack_split_q8(
    gpu: &Gpu,
    src_codes: &Buf,
    src_params: &Buf,
    dst_w0: &Buf,
    dst_norms: &Buf,
) -> Result<Pipe> {
    ensure!(cfg!(target_os = "macos"), "pipe_repack_split_q8 is macOS Metal only");
    gpu.new_pipe_sg(
        QWEN4_LM_HEAD_NAX,
        &[
            src_codes, src_params, dst_w0, dst_norms, dst_norms, dst_norms,
            dst_norms, dst_norms, dst_norms, dst_norms, dst_norms,
        ],
        16,
        256,
        &[(0, 0)],
        32,
    )
}

/// Per-step ranked-row prep (`||x||_2`, per-block `3.5 * sum(a)`, zero `floor`/`best`/`stats`).
pub fn pipe_rank_rows(
    gpu: &Gpu,
    act_q8: &Buf,
    act_sa: &Buf,
    ranked: &Buf,
    sum_a: &Buf,
    cfg_stats: &Buf,
) -> Result<Pipe> {
    ensure!(cfg!(target_os = "macos"), "pipe_rank_rows is macOS Metal only");
    gpu.new_pipe_sg(
        QWEN4_LM_HEAD_NAX,
        &[
            act_q8, act_sa, ranked, sum_a, cfg_stats, cfg_stats,
            cfg_stats, cfg_stats, cfg_stats, cfg_stats, cfg_stats,
        ],
        16,
        256,
        &[(0, 1)],
        32,
    )
}

/// Apple10 INT8 NAX bit-plane split ranked/full `Q8_0` LM head (`M = 1..=32`, `splits = 4 | 8`).
#[allow(clippy::too_many_arguments)]
pub fn pipe_lm_head_split_nax(
    gpu: &Gpu,
    m: u32,
    splits: u32,
    write_logits: bool,
    dynamic_cfg: bool,
    w0: &Buf,
    src_codes: &Buf,
    src_params: &Buf,
    norms: &Buf,
    act_q8: &Buf,
    act_sa: &Buf,
    sum_a: &Buf,
    ranked: &Buf,
    out_logits: &Buf,
    out_am: &Buf,
    cfg_stats: &Buf,
) -> Result<Pipe> {
    ensure!(
        split_lm_head_supported(gpu)
            && (1..=crate::qwen4::VERIFY_NAX_TOKENS).contains(&m)
            && matches!(splits, 4 | 8),
        "pipe_lm_head_split_nax: m={m} splits={splits}"
    );
    gpu.new_pipe_sg(
        QWEN4_LM_HEAD_NAX,
        &[w0, src_codes, src_params, norms, act_q8, act_sa, sum_a, ranked, out_logits, out_am, cfg_stats],
        16,
        splits * 32,
        &[
            (0, 2),
            (1, m),
            (2, splits),
            (3, u32::from(write_logits)),
            (4, u32::from(dynamic_cfg)),
        ],
        32,
    )
}

/// Allocate `(w0, norms)` on GPU and build the 5-bit leading plane + Cauchy-Schwarz norms in one GPU dispatch.
pub fn repack_split_q8_gpu(
    gpu: &Gpu,
    src_codes: &Buf,
    src_params: &Buf,
    vocab: u32,
    k: u32,
) -> Result<(Buf, Buf)> {
    ensure!(k > 0 && k % 32 == 0, "repack_split_q8_gpu: k={k} must be a positive multiple of 32");
    ensure!(vocab > 0, "repack_split_q8_gpu: vocab must be > 0");
    let w0 = gpu.alloc(w0_bytes(vocab, k))?;
    let norms = gpu.alloc(norms_bytes(vocab))?;
    let pipe = pipe_repack_split_q8(gpu, src_codes, src_params, &w0, &norms)?;
    let pc = PcLmRepack { n_rows: vocab, n_blocks: k / 32, pad0: 0, pad1: 0 };
    gpu.run_items(&[vk::Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), n_tiles(vocab), 1, false)], 1)?;
    Ok((w0, norms))
}
