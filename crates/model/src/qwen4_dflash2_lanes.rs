//! DFlash 2 for up to four conversations ("lanes") at once, in one GPU submission. Macs with matrix units (M5+) only.
//!
//! Every lane has its own K/V rings. A round commits the accepted taps of some lanes and drafts for some, not
//! necessarily the same. The dense projections run once, over all lanes' rows; the steps between them are
//! `cmd_propose`'s operators, once per lane on its part of the shared buffers. The drafting lanes fill the first "slots"
//! of 8 rows, so a round costs what its lanes need. One recording holds the steps of every possible round, and
//! `Gpu::submit_runs` leaves out those of absent lanes.
//!
//! A lane's result is the same bits whichever lanes, slots and tap rows a round uses: a token's sums in
//! `qwen4_prefill_nax.metal` don't depend on the other rows. They differ in rounding from `cmd_propose`'s, whose kernels
//! are others; a Q8_0 LM head also takes these activations in F16, where that one rounds them to int8.

use crate::qwen4_dflash2_gpu::{Df2DraftTree, Df2W, Proposals, Qwen4DFlash2Gpu};
use crate::qwen4_spec::DraftPolicy;
use crate::sample::{Rng, SampleCfg};
use anyhow::{ensure, Context, Result};
use kernels::qwen4::*;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd, Run};

pub const MAX_LANES: usize = 4;

/// Accepted taps of one lane: rows `taps_row .. taps_row + count` of `lane_taps_buf`, at positions `start_pos ..`.
#[derive(Clone, Copy, Debug)]
pub struct LaneCommit {
    pub lane: usize,
    pub taps_row: usize,
    pub count: usize,
    pub start_pos: u32,
}

/// What `propose_tree` takes, for one lane.
pub struct LaneDraft<'a> {
    pub lane: usize,
    pub anchor_tok: u32,
    pub anchor_emb: &'a [f32],
    pub ctx_pos: u32,
    pub max_drafts: usize,
    pub policy: &'a DraftPolicy,
    pub verify_all: bool,
    pub burst_alt: Option<(&'a [u32], usize)>,
    /// When `Some((cfg, seed))` with `cfg.temp > 0`, build a stochastic without-replacement tree with per-node
    /// proposal distributions for exact multi-child tree rejection sampling.
    pub stoch: Option<(&'a SampleCfg, u64)>,
}

/// The rounds a recorded step belongs to.
#[derive(Clone, Copy)]
enum When {
    /// Some lane commits and every committed tap row is `< 16` (`sums_of<1>` in `qwen4_prefill_nax`).
    CommitLe16,
    /// Some lane commits a tap row `>= 16` (`sums_of<2>` over `tap_rows`).
    CommitGt16,
    /// This tap row goes to this lane.
    TapRow { row: usize, lane: usize },
    /// Exactly this many lanes draft.
    Drafting(usize),
    /// At least `slot + 1` lanes draft.
    Slot(usize),
    /// This lane drafts in this slot.
    SlotLane { slot: usize, lane: usize },
}

struct Dispatch {
    when: When,
    pipe: Pipe,
    push: Vec<u8>,
    grid: [u32; 3],
}

/// Dispatches that may run side by side.
type Phase = Vec<Dispatch>;

struct Step {
    when: When,
    barrier: bool,
}

/// One slot's share of the buffers the CPU reads and writes.
struct Slot {
    frame: Buf,
    anchor: Buf,
    top_vals: Buf,
    top_ids: Buf,
}

pub(crate) struct Lanes {
    tap_rows: usize,
    taps: Buf,
    /// Per tap row `[position, 0, 0, 0]`, `FRAME_STRIDE` bytes apart.
    commit_frames: Buf,
    /// Per lane its rings, laid out as `append_save_kv_items` does.
    rings: Vec<Buf>,
    slots: Vec<Slot>,
    sel_h: Buf,
    cmd: RecordedCmd,
    steps: Vec<Step>,
    /// The recording's other buffers.
    _scratch: Vec<Buf>,
}

const FRAME_STRIDE: u64 = 256;

/// The runs of `steps` that take part. A barrier in front of steps left out moves on to the next one taken.
fn select<'a>(cmd: &'a RecordedCmd, steps: &[Step], takes_part: impl Fn(When) -> bool) -> Vec<Run<'a>> {
    let mut runs: Vec<Run> = Vec::new();
    let mut barrier = true;
    for (i, step) in (0u32..).zip(steps) {
        barrier |= step.barrier;
        if !takes_part(step.when) {
            continue;
        }
        match runs.last_mut() {
            Some(run) if run.first + run.count == i => run.count += 1, // with its recorded barrier
            _ => runs.push(Run { cmd, first: i, count: 1, barrier }),
        }
        barrier = false;
    }
    runs
}

impl Lanes {
    fn check_supported(d: &Qwen4DFlash2Gpu, gpu: &Gpu, n_lanes: usize, tap_rows: usize) -> Result<()> {
        let w = &d.lane_inputs;
        ensure!((1..=MAX_LANES).contains(&n_lanes), "DFlash2 lanes: {n_lanes} not in 1..={MAX_LANES}");
        ensure!((1..=PREFILL_NAX_TOKENS as usize).contains(&tap_rows), "DFlash2 lanes: {tap_rows} tap rows not in 1..=32");
        for p in [&w.fc, &w.sel_h, &w.lm].into_iter().chain(w.layers.iter().flat_map(|l| {
            [&l.w_attn_conv_proj, &l.w_q, &l.w_k, &l.w_v, &l.w_out, &l.w_ffn_conv_proj, &l.w_gate, &l.w_up, &l.w_down]
        })) {
            ensure!(
                mm_prefill_nax_supported(gpu, p.canon, 0, p.rows, p.k, 1),
                "DFlash2 lanes: no matrix-unit kernel here for a {:?} projection of {} by {}",
                p.canon,
                p.rows,
                p.k
            );
        }
        Ok(())
    }

    fn new(d: &Qwen4DFlash2Gpu, gpu: &Gpu, n_lanes: usize, tap_rows: usize) -> Result<Self> {
        Self::check_supported(d, gpu, n_lanes, tap_rows)?;
        let cfg = &d.cfg;
        let w = &d.lane_inputs;

        let (h, bs, win) = (cfg.h, cfg.block_size, cfg.sliding_window);
        let (nh, nkv, hd) = (cfg.nh as u32, cfg.nkv as u32, cfg.hd as u32);
        let (q_dim, kv_dim, dyn_dim) = (cfg.nh * cfg.hd, cfg.nkv * cfg.hd, cfg.dyn_dim());
        let (h32, bs32, steps32) = (h as u32, bs as u32, bs as u32 - 1);
        let (eps, top_k) = (cfg.rms_eps, cfg.selector_top_k);
        let rows = n_lanes * bs;
        let k = |i: usize| &d.keep[i];
        let dummy = k(w.dummy);
        let f32s = |n: usize| gpu.alloc(4 * n as u64);
        let f16s = |n: usize| gpu.alloc(2 * n as u64);

        let rings = (0..n_lanes).map(|_| gpu.alloc(d.kv_snapshot_bytes())).collect::<Result<Vec<_>>>()?;
        for r in &rings {
            gpu.write_buf_with(r, 0, r.size as usize, |b| b.fill(0))?;
        }
        // The target pass writes the taps of one conversation or of several to the same place.
        let taps = gpu.subview(d.taps_buf(), 0, 2 * tap_rows as u64 * u64::from(w.fc.k))?;
        let commit_frames = gpu.alloc(tap_rows as u64 * FRAME_STRIDE)?;
        let slots = (0..n_lanes)
            .map(|_| {
                let n = steps32 as usize * top_k;
                Ok(Slot { frame: f32s(4)?, anchor: f32s(h)?, top_vals: f32s(n)?, top_ids: f32s(n)? })
            })
            .collect::<Result<Vec<_>>>()?;
        let sel_h = f32s(rows * cfg.selector_rank)?;

        let (ctx, ctx_f16) = (f32s(tap_rows * h)?, f16s(tap_rows * h)?);
        // K, then V, of each layer, so that all layers commit at once.
        let ctx_kv = (0..2 * cfg.n_layer).map(|_| f32s(tap_rows * kv_dim)).collect::<Result<Vec<_>>>()?;
        let (res, sub) = (f32s(rows * h)?, f32s(rows * h)?);
        let (norm, conv) = (f16s(rows * h)?, f16s(rows * h)?);
        let dynk = f32s(rows * dyn_dim)?;
        let (q, kk, v) = (f32s(rows * q_dim)?, f32s(rows * kv_dim)?, f32s(rows * kv_dim)?);
        let noise = f16s(2 * rows * kv_dim)?;
        let attn = f16s(rows * q_dim)?;
        let (gate, up, mid) = (f32s(rows * cfg.inter)?, f32s(rows * cfg.inter)?, f16s(rows * cfg.inter)?);
        let logits = f32s(rows * d.sl_len)?;
        let use_nax_q8_lm = verify_nax_ok(gpu)
            && w.lm.canon == quant::Canonical::Q8
            && rows <= VERIFY_NAX_TOKENS as usize
            && h % 256 == 0
            && d.sl_len >= 32;
        let norm_q8 = gpu.alloc((rows * h).max(64) as u64)?;
        let norm_sa = f32s((rows * (h / 32).max(1)).max(16))?;
        let n_cand = (steps32 * w.topk_parts) as usize * top_k;
        let (part_vals, part_ids) = (f32s(n_lanes * n_cand.max(1))?, f32s(n_lanes * n_cand.max(1))?);

        // Equal parts of a buffer. A pipeline points to its buffers until it is recorded, so all of these live until then.
        let split = |b: &Buf, parts: usize| -> Result<Vec<Buf>> {
            let size = b.size / parts as u64;
            (0..parts as u64).map(|i| gpu.subview(b, i * size, size)).collect()
        };
        let [res_s, sub_s, norm_s, conv_s, dynk_s, q_s, kk_s, v_s, noise_s, attn_s, logits_s, part_vals_s, part_ids_s] =
            [&res, &sub, &norm, &conv, &dynk, &q, &kk, &v, &noise, &attn, &logits, &part_vals, &part_ids]
                .map(|b| split(b, n_lanes).expect("a buffer holds its parts"));
        let frame_rows = split(&commit_frames, tap_rows)?;
        let ctx_kv_rows = ctx_kv.iter().map(|b| split(b, tap_rows)).collect::<Result<Vec<_>>>()?;
        // K then V of each layer.
        let ring_parts = rings.iter().map(|r| split(r, 2 * cfg.n_layer)).collect::<Result<Vec<_>>>()?;
        let dense = |when: When, w: &Df2W, x: &Buf, y: &Buf, n: usize| -> Result<Dispatch> {
            // Tuned on M5 Pro (20 GPU cores) across N=8..32:
            // - `rows == 6144` (`gate`/`up`): `sgs=2` (`677 us` vs `730 us` for `sgs=4` across 5L at N=24)
            // - `rows < 2048` (`conv_proj` 512, `w_k`/`w_v`/`sel_h` 256): `sgs=1` fills more cores
            // - `rows == 2048` (`w_down`, `w_q`, `w_out`, `fc`) and `lm_head`: `sgs=4`
            let sgs = if w.rows >= 6144 && w.rows < 16384 {
                2u32
            } else if w.rows >= 2048 {
                4u32
            } else {
                1u32
            };
            let bm = sgs * 32;
            Ok(Dispatch {
                when,
                pipe: pipe_q4_mm_prefill_nax_opt(gpu, w.canon, 0, sgs, false, k(w.ci), k(w.pi), x, y, dummy, dummy)?,
                push: bytemuck::bytes_of(&PcQ4Mm { m: w.rows, n: n as u32, k: w.k, split_k: 1, hc: 1 }).to_vec(),
                grid: [w.rows.div_ceil(bm), (n as u32).div_ceil(PREFILL_NAX_TOKENS), 1],
            })
        };
        let short_rows = tap_rows.min(16);
        let commit_dense = |out: &mut Phase, w: &Df2W, x: &Buf, y: &Buf| -> Result<()> {
            out.push(dense(When::CommitLe16, w, x, y, short_rows)?);
            if tap_rows > 16 {
                out.push(dense(When::CommitGt16, w, x, y, tap_rows)?);
            }
            Ok(())
        };
        let op = |when: When, op: u32, batch: u32, b: [&Buf; 6], push: Vec<u8>, grid: [u32; 3]| -> Result<Dispatch> {
            Ok(Dispatch { when, pipe: pipe_q4_op(gpu, op, batch, b[0], b[1], b[2], b[3], b[4], b[5])?, push, grid })
        };
        // A projection of the block, for each number of drafting lanes.
        let block = |ps: &[(&Df2W, &Buf, &Buf)]| -> Result<Phase> {
            ps.iter()
                .flat_map(|&(w, x, y)| (1..=n_lanes).map(move |n| (w, x, y, n)))
                .map(|(w, x, y, n)| dense(When::Drafting(n), w, x, y, n * bs))
                .collect()
        };
        let each_slot = |f: &dyn Fn(usize) -> Result<Dispatch>| (0..n_lanes).map(f).collect::<Result<Phase>>();
        // The input convolution of a layer half, or its output's with the residual and the next norm.
        let conv_in = |base: usize| {
            each_slot(&|s| {
                let push = q4_op_push(Q4_OP_DF2_CONV, h32, cfg.conv_kernel as u32, cfg.conv_group_size as u32, 0, 0, eps, 0.0);
                let b = [&norm_s[s], k(base), &dynk_s[s], &res_s[s], dummy, &conv_s[s]];
                op(When::Slot(s), Q4_OP_DF2_CONV, 1, b, push, [bs32, 1, 1])
            })
        };
        let conv_out = |base: usize, next_norm: usize| {
            each_slot(&|s| {
                let push = q4_op_push(Q4_OP_DF2_CONV, h32, cfg.conv_kernel as u32, cfg.conv_group_size as u32, 1, 1, eps, 0.0);
                let b = [&sub_s[s], k(base), &dynk_s[s], &res_s[s], k(next_norm), &norm_s[s]];
                op(When::Slot(s), Q4_OP_DF2_CONV, 1, b, push, [bs32, 1, 1])
            })
        };

        let mut draft: Vec<Phase> = vec![each_slot(&|s| {
            let push = q4_op_push(Q4_OP_DF2_INIT_BLOCK, h32, 0, 0, 0, 0, eps, 0.0);
            let b = [&slots[s].anchor, k(w.mask_emb), k(w.layers[0].i_attn_norm), &res_s[s], &norm_s[s], &slots[s].frame];
            op(When::Slot(s), Q4_OP_DF2_INIT_BLOCK, 1, b, push, [bs32, 1, 1])
        })?];
        for (il, lw) in w.layers.iter().enumerate() {
            let mut p_ac_proj = block(&[(&lw.w_attn_conv_proj, &norm, &dynk)])?;
            if il == 0 {
                commit_dense(&mut p_ac_proj, &w.fc, &taps, &ctx)?;
            } else {
                commit_dense(&mut p_ac_proj, &lw.w_k, &ctx_f16, &ctx_kv[2 * il])?;
                commit_dense(&mut p_ac_proj, &lw.w_v, &ctx_f16, &ctx_kv[2 * il + 1])?;
            }
            draft.push(p_ac_proj);

            let mut p_ac0 = conv_in(lw.i_attn_conv_base)?;
            if il == 0 {
                let enc_push = q4_op_push(PF_OP_RMS_NORM_F16, h32, 0, 0, 0, 0, eps, 0.0);
                p_ac0.push(Dispatch {
                    when: When::CommitLe16,
                    pipe: pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &ctx, dummy, k(w.enc_norm), &ctx_f16, dummy, dummy)?,
                    push: enc_push.clone(),
                    grid: [1, short_rows as u32, 1],
                });
                if tap_rows > 16 {
                    p_ac0.push(Dispatch {
                        when: When::CommitGt16,
                        pipe: pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &ctx, dummy, k(w.enc_norm), &ctx_f16, dummy, dummy)?,
                        push: enc_push,
                        grid: [1, tap_rows as u32, 1],
                    });
                }
            }
            draft.push(p_ac0);

            let mut p_qkv = block(&[(&lw.w_q, &conv, &q), (&lw.w_k, &conv, &kk), (&lw.w_v, &conv, &v)])?;
            if il == 0 {
                commit_dense(&mut p_qkv, &lw.w_k, &ctx_f16, &ctx_kv[0])?;
                commit_dense(&mut p_qkv, &lw.w_v, &ctx_f16, &ctx_kv[1])?;
            } else {
                let (rows_k, rows_v) = (&ctx_kv_rows[2 * il], &ctx_kv_rows[2 * il + 1]);
                for (lane, ring) in ring_parts.iter().enumerate() {
                    for row in 0..tap_rows {
                        let flags = 1 | (d.normal_rope as u32) << 1;
                        let push = q4_op_push(Q4_OP_DF2_KV_COMMIT, flags, nkv, hd, win as u32, 0, eps, cfg.rope_base);
                        let b = [&rows_k[row], &rows_v[row], k(lw.i_k_norm), &ring[2 * il], &ring[2 * il + 1], &frame_rows[row]];
                        p_qkv.push(op(When::TapRow { row, lane }, Q4_OP_DF2_KV_COMMIT, 1, b, push, [nkv, 1, 1])?);
                    }
                }
            }
            draft.push(p_qkv);

            let mut p_ap = each_slot(&|s| {
                let push = q4_op_push(Q4_OP_DF2_ATTN_PREP, nh, nkv, hd, d.normal_rope as u32, bs32, eps, cfg.rope_base);
                let b = [&q_s[s], &kk_s[s], &v_s[s], k(lw.i_qk_norms), &noise_s[s], &slots[s].frame];
                op(When::Slot(s), Q4_OP_DF2_ATTN_PREP, 1, b, push, [nh + nkv, bs32, 1])
            })?;
            if il == 0 {
                let (rows_k, rows_v) = (&ctx_kv_rows[0], &ctx_kv_rows[1]);
                for (lane, ring) in ring_parts.iter().enumerate() {
                    for row in 0..tap_rows {
                        let flags = 1 | (d.normal_rope as u32) << 1;
                        let push = q4_op_push(Q4_OP_DF2_KV_COMMIT, flags, nkv, hd, win as u32, 0, eps, cfg.rope_base);
                        let b = [&rows_k[row], &rows_v[row], k(lw.i_k_norm), &ring[0], &ring[1], &frame_rows[row]];
                        p_ap.push(op(When::TapRow { row, lane }, Q4_OP_DF2_KV_COMMIT, 1, b, push, [nkv, 1, 1])?);
                    }
                }
            }
            draft.push(p_ap);
            // By now layer `il`'s committed rows are written to its rings (behind the phase barrier on `ring_attn`).
            let mut ring_attn = Phase::new();
            let use_ring_nax = df2_attn_ring_nax_supported(gpu, nh, nkv, hd);
            let (nax_gx, nax_gy) = df2_attn_ring_nax_grid(nh, nkv, bs32);
            for slot in 0..n_lanes {
                for (lane, ring) in ring_parts.iter().enumerate() {
                    let causal = if w.noncausal { 1.0 } else { 0.0 };
                    let push = q4_op_push(Q4_OP_DF2_ATTN_RING, nh, nkv, hd, win as u32, bs32, causal, 0.0);
                    let b = [&q_s[slot], &ring[2 * il], &ring[2 * il + 1], &noise_s[slot], &attn_s[slot], &slots[slot].frame];
                    if use_ring_nax {
                        let pipe = pipe_q4_df2_attn_ring_nax(gpu, b[0], b[1], b[2], b[3], b[4], b[5])?;
                        ring_attn.push(Dispatch {
                            when: When::SlotLane { slot, lane },
                            pipe,
                            push,
                            grid: [nax_gx, nax_gy, 1],
                        });
                    } else {
                        ring_attn.push(op(When::SlotLane { slot, lane }, Q4_OP_DF2_ATTN_RING, 8, b, push, [nh, bs32, 1])?);
                    }
                }
            }
            draft.push(ring_attn);
            draft.push(block(&[(&lw.w_out, &attn, &sub)])?);
            draft.push(conv_out(lw.i_attn_conv_base, lw.i_ffn_norm)?);

            draft.push(block(&[(&lw.w_ffn_conv_proj, &norm, &dynk)])?);
            draft.push(conv_in(lw.i_ffn_conv_base)?);
            draft.push(block(&[(&lw.w_gate, &conv, &gate), (&lw.w_up, &conv, &up)])?);
            draft.push(
                (1..=n_lanes)
                    .map(|n| {
                        let pairs = (n * bs * cfg.inter / 2) as u32;
                        let push = q4_op_push(Q4_OP_DF2_SWIGLU_F16, pairs, 0, 0, 0, 0, 0.0, 0.0);
                        let b = [&gate, &up, &mid, dummy, dummy, dummy];
                        op(When::Drafting(n), Q4_OP_DF2_SWIGLU_F16, 1, b, push, [pairs.div_ceil(256), 1, 1])
                    })
                    .collect::<Result<_>>()?,
            );
            draft.push(block(&[(&lw.w_down, &mid, &sub)])?);
            draft.push(conv_out(lw.i_ffn_conv_base, w.layers.get(il + 1).map_or(w.out_norm, |l| l.i_attn_norm))?);
        }
        if use_nax_q8_lm {
            let mut sel_and_q8 = block(&[(&w.sel_h, &norm, &sel_h)])?;
            for n in 1..=n_lanes {
                let push = q4_op_push(Q4_OP_F16_TO_Q8, h32, 0, 0, 0, 0, 0.0, 0.0);
                let b = [&norm, &norm_q8, &norm_sa, dummy, dummy, dummy];
                sel_and_q8.push(op(When::Drafting(n), Q4_OP_F16_TO_Q8, 1, b, push, [h32 / 256, (n * bs) as u32, 1])?);
            }
            draft.push(sel_and_q8);
            let mut lm_phase = Phase::new();
            for n in 1..=n_lanes {
                let m = (n * bs) as u32;
                let pipe = pipe_dense_verify_nax(gpu, quant::Canonical::Q8, m, 32, 8, k(w.lm.ci), k(w.lm.pi), &norm_q8, &norm_sa, &logits)?;
                let pc = kernels::inkling::PcQ8 { n_rows: d.sl_len as u32, n_blocks: h32 / 32, mode: 0 };
                lm_phase.push(Dispatch {
                    when: When::Drafting(n),
                    pipe,
                    push: bytemuck::bytes_of(&pc).to_vec(),
                    grid: [(d.sl_len as u32).div_ceil(32), 1, 1],
                });
            }
            draft.push(lm_phase);
        } else {
            draft.push(block(&[(&w.lm, &norm, &logits), (&w.sel_h, &norm, &sel_h)])?);
        }
        // In two stages, partitions and their merge, or in one.
        let stages = if w.topk_parts > 0 { vec![(w.topk_parts, w.topk_parts), (1 << 31 | w.topk_parts, 1)] } else { vec![(0, 1)] };
        for (mode, groups) in stages {
            draft.push(each_slot(&|s| {
                let has_ids = w.sl_ids.is_some() as u32;
                let push = q4_op_push(Q4_OP_DF2_TOPK16, d.sl_len as u32, top_k as u32, has_ids, 1, mode, cfg.logit_scale, 0.0);
                let io = &slots[s];
                let b = [&logits_s[s], k(w.sl_ids.unwrap_or(w.dummy)), &io.top_vals, &io.top_ids, &part_vals_s[s], &part_ids_s[s]];
                op(When::Slot(s), Q4_OP_DF2_TOPK16, 1, b, push, [steps32, groups, 1])
            })?);
        }

        let mut steps = Vec::new();
        let mut order: Vec<Dispatch> = Vec::new();
        for phase in draft {
            for (i, dispatch) in phase.into_iter().enumerate() {
                steps.push(Step { when: dispatch.when, barrier: i == 0 });
                order.push(dispatch);
            }
        }
        let items: Vec<Item> = order
            .iter()
            .zip(&steps)
            .map(|(x, step)| Item::Dispatch3(&x.pipe, &x.push, x.grid[0], x.grid[1], x.grid[2], step.barrier))
            .collect();
        let cmd = gpu.record_items(&items)?;
        let mut scratch = vec![ctx, ctx_f16, res, sub, norm, norm_q8, norm_sa, conv, dynk, q, kk, v, noise, attn, gate, up, mid, logits, part_vals, part_ids];
        scratch.extend(ctx_kv);
        Ok(Self { tap_rows, taps, commit_frames, rings, slots, sel_h, cmd, steps, _scratch: scratch })
    }
}

impl Qwen4DFlash2Gpu {
    /// Validate that this GPU and drafter quantization support multi-lane drafting without allocating.
    pub fn check_lanes_supported(&self, gpu: &Gpu, n_lanes: usize, tap_rows: usize) -> Result<()> {
        Lanes::check_supported(self, gpu, n_lanes, tap_rows)
    }

    /// Set up `n_lanes` lanes with empty rings, and room for `tap_rows` tap rows a round (32 at most). Fails where a
    /// kernel is missing: on GPUs without matrix units and for some quantizations.
    pub fn enable_lanes(&mut self, gpu: &Gpu, n_lanes: usize, tap_rows: usize) -> Result<()> {
        self.lanes = None;
        self.lanes = Some(Lanes::new(self, gpu, n_lanes, tap_rows)?);
        Ok(())
    }

    fn lanes(&self) -> &Lanes {
        self.lanes.as_ref().expect("enable_lanes comes first")
    }

    /// F16 `[tap_rows, n_taps * h]`, which the target pass writes: the first rows of `taps_buf`. So anything that runs the
    /// target for the single-lane drafter overwrites taps that wait for their commit here.
    pub fn lane_taps_buf(&self) -> &Buf {
        &self.lanes().taps
    }

    /// Bytes of one lane's rings, and of its save.
    pub fn lane_ring_bytes(&self) -> u64 {
        self.kv_snapshot_bytes()
    }

    /// Copy the single-lane rings to `lane`.
    pub fn append_lane_from_live<'a>(&'a self, lane: usize, items: &mut Vec<Item<'a>>) {
        self.append_save_kv_items(&self.lanes().rings[lane], items);
    }

    /// Save `lane`'s rings as `append_save_kv_items` does the single-lane ones.
    pub fn append_lane_save<'a>(&'a self, lane: usize, dst: &'a Buf, items: &mut Vec<Item<'a>>) {
        items.push(Item::Copy(&self.lanes().rings[lane], 0, dst, 0, self.lane_ring_bytes()));
    }

    /// Run `before`, commit the taps in `commits` and draft a tree for each of `drafts` into `trees`, in one submission.
    /// Any lanes may take part in either, each at most once in `drafts`, which sees the lane's rows of `commits`. Returns
    /// the GPU's seconds.
    pub fn lanes_commit_and_draft(
        &mut self,
        gpu: &Gpu,
        before: &[Run],
        commits: &[LaneCommit],
        drafts: &[LaneDraft],
        trees: &mut [Df2DraftTree],
    ) -> Result<f64> {
        let l = self.lanes.as_ref().context("DFlash2 lanes are not enabled")?;
        ensure!(drafts.len() == trees.len(), "{} drafts for {} trees", drafts.len(), trees.len());

        let mut lane_of_row = [None; PREFILL_NAX_TOKENS as usize];
        let mut commit_end = 0usize;
        for c in commits {
            ensure!(c.lane < l.rings.len() && c.taps_row + c.count <= l.tap_rows, "no such lane or tap rows: {c:?}");
            if c.count > 0 {
                commit_end = commit_end.max(c.taps_row + c.count);
            }
            for i in 0..c.count {
                let row = c.taps_row + i;
                ensure!(lane_of_row[row].replace(c.lane).is_none(), "tap row {row} committed twice");
                let frame = [c.start_pos + i as u32, 0, 0, 0];
                gpu.write_buf_at(&l.commit_frames, row as u64 * FRAME_STRIDE, bytemuck::cast_slice(&frame))?;
            }
        }

        let mut lane_of_slot: Vec<usize> = Vec::with_capacity(l.slots.len());
        let mut jobs = Vec::with_capacity(l.slots.len());
        for (d, tree) in drafts.iter().zip(trees) {
            tree.clear_with_root(d.anchor_tok);
            let max_k = d.max_drafts.min(7).min(self.cfg.block_size - 1);
            if max_k == 0 {
                continue;
            }
            ensure!(d.lane < l.rings.len() && !lane_of_slot.contains(&d.lane), "lane {} can't draft here", d.lane);
            let slot = &l.slots[lane_of_slot.len()];
            gpu.write_buf(&slot.frame, bytemuck::cast_slice(&[d.ctx_pos, d.anchor_tok, 0, 0]))?;
            gpu.write_buf(&slot.anchor, bytemuck::cast_slice(d.anchor_emb))?;
            lane_of_slot.push(d.lane);
            jobs.push((d, max_k, tree));
        }

        let mut runs = before.to_vec();
        runs.extend(select(&l.cmd, &l.steps, |when| match when {
            When::CommitLe16 => commit_end > 0 && commit_end <= 16,
            When::CommitGt16 => commit_end > 16,
            When::TapRow { row, lane } => lane_of_row[row] == Some(lane),
            When::Drafting(n) => lane_of_slot.len() == n,
            When::Slot(slot) => slot < lane_of_slot.len(),
            When::SlotLane { slot, lane } => lane_of_slot.get(slot) == Some(&lane),
        }));
        let secs = gpu.submit_runs(&runs)?;

        // Choosing the drafts takes the CPU about 0.1 ms a lane. Threads save 0.2 ms of a round of 3.
        let grow = &|s: usize, (d, max_k, tree): (&LaneDraft, usize, &mut Df2DraftTree)| -> Result<()> {
            let n = (self.cfg.block_size - 1) * self.cfg.selector_top_k;
            let n_h = self.cfg.block_size * self.cfg.selector_rank;
            let (mut top_vals, mut top_ids, mut sel_h) = (vec![0.0f32; n], vec![0u32; n], vec![0.0f32; n_h]);
            gpu.read_buf(&l.slots[s].top_vals, bytemuck::cast_slice_mut(&mut top_vals))?;
            gpu.read_buf(&l.slots[s].top_ids, bytemuck::cast_slice_mut(&mut top_ids))?;
            gpu.read_buf_at(&l.sel_h, (s * n_h * 4) as u64, bytemuck::cast_slice_mut(&mut sel_h))?;
            let rows = Proposals { top_vals: &top_vals, top_ids: &top_ids, sel_h: &sel_h };
            let (mut chain, mut probs) = (Vec::new(), Vec::new());
            self.walk(rows, d.anchor_tok, &mut chain, Some(&mut probs));
            let mut drng = d.stoch.map(|(_, seed)| Rng::new(seed));
            let stoch = d.stoch.zip(drng.as_mut()).map(|((cfg, _), rng)| (cfg, rng));
            self.grow_tree_with_stoch(rows, &chain, &probs, max_k, d.policy, d.verify_all, true, d.burst_alt, stoch, tree);
            Ok(())
        };
        if jobs.len() <= 1 {
            if let Some(job) = jobs.into_iter().next() {
                grow(0, job)?;
            }
        } else {
            std::thread::scope(|scope| {
                let mut jobs = jobs.into_iter().enumerate();
                let first = jobs.next();
                let others: Vec<_> = jobs.map(|(s, job)| scope.spawn(move || grow(s, job))).collect();
                first.map_or(Ok(()), |(s, job)| grow(s, job))?;
                others.into_iter().try_for_each(|t| t.join().expect("a tree"))
            })?;
        }
        Ok(secs)
    }
}
