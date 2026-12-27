//! Up to four conversations decoded together ("lanes"), on Macs with matrix units (M5+).
//!
//! One pass of the target verifies up to 16 rows, 4 or 8 for each lane. The steps that treat every row alike run once,
//! over all rows. Those that read or write a conversation's state (`state_steps`) run once per lane on its part of the
//! row buffers, side by side. `Gpu::submit_runs` puts the parts together from one recording for each number of rows and
//! one for each lane, width and first row.
//!
//! A lane decodes in the history bank that its prompt was saved to: its rows from `bank.tokens.len()` on belong to the
//! lane, the ones before stay as they are, so other requests may resume from them. While it runs, nothing else writes to
//! that bank, resizes or empties it (`lane_owns`). Its other state (recurrent, index ring, the drafter's rings) lies in
//! buffers of the lane. The live buffers serve prompts: `lane_admit` prefills there and copies the state over.
//!
//! What a round accepts is committed by the next one, in the same submission as its drafts, and until then waits in the
//! row buffers. So whatever else runs the target must call `flush_lanes` first; restoring a prefix and
//! `eval_logits_batch` do.
//!
//! Use: `new_with_lanes`, then `lane_admit` for each request and `lanes_round` until all have ended.

use super::*;
use crate::qwen4_dflash2_lanes::{LaneCommit, LaneDraft};
use std::collections::HashMap;
use std::time::Instant;
use vk::Run;

pub const MAX_LANES: usize = crate::qwen4_dflash2_lanes::MAX_LANES;
/// Most rows of a pass.
pub(super) const PASS_ROWS: usize = kernels::qwen4::VERIFY_NAX_TOKENS as usize;
/// Rows of the recorded passes (multiples of 4 up to `PASS_ROWS = 32`).
pub(super) const PASS_WIDTHS: [u32; 8] = [4, 8, 12, 16, 20, 24, 28, 32];
/// Tokens of a prefill chunk while lanes wait for it: about 0.4 s on an M5 Pro.
const SHARED_CHUNK: usize = 1024;

/// A pass's steps that treat all rows alike. Before step `cuts[i]` go the lanes' steps of `LaneLayer` i.
pub(super) struct Pass {
    pub cmd: RecordedCmd,
    pub cuts: Vec<usize>,
}

/// Indices into `keep` of the pass's scratch, all with a row for each token.
pub(super) struct RowBufs {
    pub res_hc: usize,
    pub ple_normed: usize,
    pub ple_gated: usize,
    pub qkvz: Vec<usize>,
    pub ba: Vec<usize>,
    pub qkv_silu: usize,
    pub gb: usize,
    pub delta_out: usize,
    pub attn_q8: usize,
    pub attn_sa: usize,
    pub q_gate: usize,
    pub k_in: usize,
    pub v_in: usize,
    pub q_buf: usize,
    pub gate_buf: usize,
    pub idx_q: usize,
    pub idx_k: usize,
    pub idx_scores: usize,
    pub idx_sel: usize,
    pub part_o: usize,
    pub part_ml: usize,
    pub dummy: usize,
    /// One word: bit t says that row t is in use.
    pub used: usize,
}

/// Weights (indices into `keep`) of the steps that touch a conversation's state, in the order of the pass.
enum LaneLayer {
    Ple(usize),
    Gdn(u32, [usize; 4]),
    Qsa { idx: u32, qk_norms: usize, idx_norms: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    /// `short`: attention reads the whole context, so nothing is chosen from the index.
    Verify { short: bool },
    Commit,
}

/// Steps that may run side by side: the first and how many.
type Phase = (u32, u32);

struct Recording {
    cmd: RecordedCmd,
    /// For each cut of the pass its phases, one after the other. A commit has one "cut".
    cuts: Vec<Vec<Phase>>,
}

/// A lane's own state, in the layout of the live one.
struct LaneBufs {
    frame: Buf,
    gdn_state: Buf,
    gdn_conv: Buf,
    ple_conv: Buf,
    idx_raw: Buf,
}

/// Rows of the last pass that wait for their commit.
#[derive(Clone, Copy)]
struct Pending {
    first: usize,
    width: usize,
    n: usize,
    /// The accepted rows, four bits each, if they aren't the first ones.
    path: Option<u32>,
    start: u32,
}

struct Lane {
    bank: usize,
    /// The conversation as far as it went through the target. The bank and the state hold it once `pending` is committed.
    toks: Vec<u32>,
    /// Emitted, but not yet through the target.
    next: u32,
    pending: Option<Pending>,
    /// `PrefixSlot::df2_from`.
    df2_from: usize,
    prompt_len: usize,
    left: usize,
    drafting: bool,
    sample: Option<(SampleCfg, Rng)>,
    draft_rng: Option<Rng>,
    burst: ShadowBurstDrafter,
    policy: DraftPolicy,
}

pub(super) struct Lanes {
    n: usize,
    shape: StateShape,
    rows: RowBufs,
    layers: Vec<LaneLayer>,
    passes: Vec<Pass>,
    /// Allocated by the first `lanes_prepare`.
    bufs: Vec<LaneBufs>,
    recordings: Vec<HashMap<(Kind, usize, usize), Recording>>,
    lanes: Vec<Option<Lane>>,
    totals: LaneTotals,
}

/// A request for `lane_admit`; the fields mean what `generate_stream_spec`'s arguments do.
#[derive(Clone, Copy)]
pub struct LaneRequest<'a> {
    /// The whole prompt: `lane_admit` restores what it can of it.
    pub prompt: &'a [u32],
    pub max_new: usize,
    /// 0: no drafts.
    pub n_draft: usize,
    pub sample: Option<(&'a SampleCfg, u64)>,
    pub prediction: Option<&'a [u32]>,
    pub shadow_views: &'a [Vec<u32>],
}

pub struct Admitted {
    /// The reply's first token. The caller streams it, and calls `lane_end` if it ends the reply.
    pub first: Option<u32>,
    pub cached_tokens: usize,
    pub outcome: Admission,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// Runs in this lane from the next round on.
    Lane(usize),
    /// `max_new` is reached already.
    Done,
    /// Served its first token but found no lane; as `LaneEnd::Alone`.
    Alone(Why),
}

/// Why a reply has to go on alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// No history bank could take the conversation, or its bank could not grow. Prompts under 16 tokens never get one.
    Memory,
    /// Fewer than 8 rows are left of the context.
    ContextEnd,
    AllLanesTaken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneEnd {
    /// The sink returned `false`.
    Stopped,
    /// `max_new` tokens are out.
    Length,
    /// The reply is not finished. To go on, send prompt and reply so far as the prompt of a new request; the prefix cache
    /// holds all of it but the last token.
    Alone(Why),
}

/// Where rounds spent their time, summed since the engine was built.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaneTotals {
    pub rounds: usize,
    /// Lanes in those rounds.
    pub turns: usize,
    /// Rows verified, and tokens emitted for them.
    pub rows: usize,
    pub tokens: usize,
    /// Commit and draft; the target pass. Both as the caller sees them, waiting included.
    pub draft_secs: f64,
    pub pass_secs: f64,
    /// The GPU's part of the two.
    pub draft_gpu_secs: f64,
    pub pass_gpu_secs: f64,
    /// Whole rounds, sinks included.
    pub round_secs: f64,
}

/// One lane's rows of a pass. `tree.tokens` go to the rows from `first` on.
struct Part<'a> {
    lane: usize,
    first: usize,
    width: usize,
    tree: &'a Df2DraftTree,
}

/// Whether the model's formats and shapes have kernels for 16 rows.
pub(super) fn fits(gpu: &Gpu, cfg: &Qwen4Config, blocks: &[BlockW], head: [&DenseW; 3], qctx: QuantCtx) -> bool {
    let off = |var: &str, vals: [&str; 2]| std::env::var(var).is_ok_and(|v| vals.contains(&v.as_str()));
    let qctx = QuantCtx { nax_rows: PASS_ROWS as u32, ..qctx };
    let any = qctx.i_dummy + 1;
    // `floats`: the projection has FP32 activations at hand, not only quantized ones.
    let dense = |w: &DenseW, floats: bool| {
        w.nax_verify_tile(gpu, PASS_ROWS as u32, if floats { any } else { qctx.i_dummy }, any, any, qctx).is_some()
    };
    let experts = |w: &ExpsW| moe_verify_nax_supported(gpu, canonical_moe_fmt(w.canon), w.rows, w.k);
    verify_nax_ok(gpu)
        && !off("LUNATIC_QWEN4_MM_MOE", ["0", "false"])
        && cfg.hc_mult == 4
        && (cfg.n_embd, cfg.n_expert, cfg.n_expert_used) == (2048, 256, 8)
        && head.iter().all(|w| dense(w, true))
        && blocks.iter().all(|b| {
            let mixer = match &b.mixer {
                MixerW::Gdn { w_qkvz, w_ba, w_out, .. } => dense(w_qkvz, true) && dense(w_ba, true) && dense(w_out, false),
                MixerW::Qsa { w_q, w_k, w_v, w_idx_q, w_idx_k, w_out, .. } => {
                    [w_q, w_k, w_v, w_idx_q, w_idx_k].iter().all(|w| dense(w, true)) && dense(w_out, false)
                }
            };
            let shared = match &b.w_sh_gate_up {
                Some(w) => dense(w, true),
                None => dense(&b.w_sh_gate, true) && dense(&b.w_sh_up, true),
            };
            mixer
                && shared
                && dense(&b.w_sh_down, false)
                && b.ple.as_ref().is_none_or(|p| dense(&p.w_key, true) && dense(&p.w_val, true))
                && [&b.w_hc_attn_down, &b.w_hc_attn_up, &b.w_hc_ffn_down, &b.w_hc_ffn_up, &b.w_router].iter().all(|w| dense(w, true))
                && b.w_gate_exps.canon == b.w_up_exps.canon
                && experts(&b.w_gate_exps)
                && experts(&b.w_down_exps)
        })
}

/// The phases of `steps`, whose first has index `at`.
fn phases(steps: &[Q4Step], at: usize) -> Vec<Phase> {
    let mut out: Vec<Phase> = Vec::new();
    for (i, step) in (at as u32..).zip(steps) {
        match out.last_mut().filter(|_| !step.4) {
            Some((_, n)) => *n += 1,
            None => out.push((i, 1)),
        }
    }
    out
}

/// Phase k of all `lanes` side by side, after phase k - 1 of all.
fn side_by_side<'a>(lanes: &[(&'a RecordedCmd, &[Phase])], runs: &mut Vec<Run<'a>>) {
    for k in 0..lanes.iter().map(|(_, phases)| phases.len()).max().unwrap_or(0) {
        let mut barrier = true;
        for (cmd, phases) in lanes {
            if let Some(&(first, count)) = phases.get(k) {
                runs.push(Run { cmd, first, count, barrier });
                barrier = false;
            }
        }
    }
}

/// Rows of a pass for lanes whose drafts are reached with these probabilities, likeliest first: how many each gets, its
/// root included.
///
/// A row's cost is the experts that no other row needs, about 0.7 ms on an M5 Pro, in rounds of 5 ms a token. Eight rows
/// for a lane rather than four cost little more by themselves.
fn share_rows(reach: &[&[f32]], verify_all: bool) -> Vec<usize> {
    const ROW: f32 = 0.14;
    // Inside FRAGS=1 (<= 16 total rows), widening one of 3 lanes from 4 -> 8 (8+4+4 = 16) uses the 4 free rows
    // with minimal extra cost, so gate it lightly; crossing 16 flips to FRAGS=2 (+5..6 ms/pass) and stays gated by EIGHT_OVER16.
    const EIGHT: f32 = 0.02;
    const EIGHT_OVER16: f32 = 0.85;
    let min = if verify_all { 0.0 } else { ROW };
    let mut rows: Vec<usize> = reach.iter().map(|p| 1 + p.iter().take(7).take_while(|&&p| p >= min).count()).collect();
    let gain = |i: usize| reach[i][..rows[i] - 1].iter().skip(3).map(|p| p - min).sum::<f32>();
    let mut wide: Vec<(f32, usize)> = (0..rows.len()).filter(|&i| rows[i] > 4).map(|i| (gain(i), i)).collect();
    wide.sort_by(|a, b| b.0.total_cmp(&a.0));
    let places = PASS_ROWS / 4 - rows.len();
    let base_rows = 4 * rows.len();
    for (place, (gain, i)) in wide.into_iter().enumerate() {
        let thresh = if verify_all {
            0.0
        } else if base_rows + 4 * (place + 1) > 16 {
            EIGHT_OVER16
        } else {
            EIGHT
        };
        if place >= places || gain < thresh {
            rows[i] = 4;
        }
    }
    rows
}

impl Lanes {
    pub(super) fn new(shape: StateShape, rows: RowBufs, blocks: &[BlockW], passes: Vec<Pass>, n: usize) -> Self {
        let mut layers = Vec::new();
        for b in blocks {
            layers.extend(b.ple.as_ref().map(|p| LaneLayer::Ple(p.i_conv_w)));
            layers.push(match &b.mixer {
                MixerW::Gdn { gdn_idx, i_conv_w, i_ssm_dt, i_ssm_a, i_ssm_norm, .. } => {
                    LaneLayer::Gdn(*gdn_idx, [*i_conv_w, *i_ssm_dt, *i_ssm_a, *i_ssm_norm])
                }
                MixerW::Qsa { qsa_idx, i_qk_norms, i_idx_norms, .. } => {
                    LaneLayer::Qsa { idx: *qsa_idx, qk_norms: *i_qk_norms, idx_norms: *i_idx_norms }
                }
            });
        }
        assert!(passes.iter().all(|p| p.cuts.len() == layers.len()));
        Self {
            n,
            shape,
            rows,
            layers,
            passes,
            bufs: Vec::new(),
            recordings: Vec::new(),
            lanes: (0..n).map(|_| None).collect(),
            totals: LaneTotals::default(),
        }
    }

    pub(super) fn owns(&self, bank: usize) -> bool {
        self.lanes.iter().flatten().any(|l| l.bank == bank)
    }

    fn running(&self) -> Vec<usize> {
        (0..self.n).filter(|&i| self.lanes[i].is_some()).collect()
    }

    /// Record the steps that touch the state of `lane`, for `width` rows from row `first` on. `kv`, `pool` and `cap`:
    /// its bank.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        taps: Option<(&Buf, usize)>,
        commit_backing: Option<&Buf>,
        bank: &AttentionBank,
        lane: usize,
        kind: Kind,
        width: usize,
        first: usize,
    ) -> Result<Recording> {
        let (s, r, own) = (&self.shape, &self.rows, &self.bufs[lane]);
        // A pipeline points to its buffers until it is recorded, so all views live until then.
        let view = |i: usize, row_bytes: u32| -> Result<Buf> {
            gpu.subview(&keep[i], first as u64 * u64::from(row_bytes), width as u64 * u64::from(row_bytes))
        };
        let (hc, val, qh, kvh) = (s.hc_dim * 4, s.nv * s.d_state, s.nh * s.hd, s.nkv * s.hd);
        let res_hc = view(r.res_hc, hc)?;
        let (ple_normed, ple_gated) = (view(r.ple_normed, hc)?, view(r.ple_gated, hc)?);
        let qkvz = r.qkvz.iter().map(|&i| view(i, s.qkvz_dim * 4)).collect::<Result<Vec<_>>>()?;
        let ba = r.ba.iter().map(|&i| view(i, 2 * s.nv * 4)).collect::<Result<Vec<_>>>()?;
        let (qkv_silu, gb) = (view(r.qkv_silu, s.conv_dim * 4)?, view(r.gb, 2 * s.nv * 4)?);
        let delta_out = view(r.delta_out, val * 4)?;
        // Recurrent and attention layers have rows of different lengths here.
        let [gdn_out, qsa_out] = [val, qh].map(|n| Ok::<_, anyhow::Error>((view(r.attn_q8, n)?, view(r.attn_sa, n / 32 * 4)?)));
        let (gdn_out, qsa_out) = (gdn_out?, qsa_out?);
        let (q_gate, k_in, v_in) = (view(r.q_gate, 2 * qh * 4)?, view(r.k_in, kvh * 4)?, view(r.v_in, kvh * 4)?);
        let (q_buf, gate_buf) = (view(r.q_buf, qh * 4)?, view(r.gate_buf, qh * 4)?);
        let (idx_q, idx_k) = (view(r.idx_q, s.idx_h * s.idx_hd * 4)?, view(r.idx_k, s.idx_hd * 4)?);
        // The bank has no more blocks than the live pool, for which the scores have room.
        let idx_scores = view(r.idx_scores, (keep[r.idx_scores].size / PASS_ROWS as u64) as u32)?;
        let idx_sel = view(r.idx_sel, s.top_blk * 4)?;
        let (part_o, part_ml) = (view(r.part_o, s.qsa_dec_sk * qh * 4)?, view(r.part_ml, s.qsa_dec_sk * s.nh * 2 * 4)?);
        let gdn = StateBufs {
            frame: &own.frame,
            gdn_state: &own.gdn_state,
            gdn_conv: &own.gdn_conv,
            ple_conv: &own.ple_conv,
            kv: &bank.kv,
            idx_raw: &own.idx_raw,
            idx_pool: &bank.pool,
            kv_rows: bank.cap as u32,
            res_hc: &res_hc,
            ple_normed: &ple_normed,
            ple_gated: &ple_gated,
            qkvz: qkvz.iter().collect(),
            ba: ba.iter().collect(),
            qkv_silu: &qkv_silu,
            gb: &gb,
            delta_out: &delta_out,
            attn_q8: &gdn_out.0,
            attn_sa: &gdn_out.1,
            q_gate: &q_gate,
            k_in: &k_in,
            v_in: &v_in,
            q_buf: &q_buf,
            gate_buf: &gate_buf,
            idx_q: &idx_q,
            idx_k: &idx_k,
            idx_scores: &idx_scores,
            idx_sel: &idx_sel,
            part_o: &part_o,
            part_ml: &part_ml,
            dummy: &keep[r.dummy],
        };
        let qsa = StateBufs { attn_q8: &qsa_out.0, attn_sa: &qsa_out.1, ..gdn.clone() };

        let m = width as u32;
        let (mut steps, mut pipes, mut cuts) = (Vec::new(), Vec::new(), Vec::new());
        // The rows of a draft tree's accepted path move up behind each other, in the bank and among the taps.
        let taps = taps.map(|(b, row_bytes)| Ok::<_, anyhow::Error>((view_of(gpu, b, first, width, row_bytes)?, row_bytes))).transpose()?;
        let n_gdn = self.layers.iter().filter(|l| matches!(l, LaneLayer::Gdn(..))).count();
        let silu_row_b = u64::from(s.conv_dim) * 4;
        let gb_row_b = u64::from(2 * s.nv) * 4;
        let silu_layer_b = (PASS_ROWS as u64 * silu_row_b).next_multiple_of(256);
        let gb_layer_b = (PASS_ROWS as u64 * gb_row_b).next_multiple_of(256);
        let parallel_commit = kind == Kind::Commit
            && n_gdn > 0
            && (first as u64 * silu_row_b) % 256 == 0
            && (first as u64 * gb_row_b) % 256 == 0
            && commit_backing.is_some_and(|b| b.size >= n_gdn as u64 * (silu_layer_b + gb_layer_b));

        if kind == Kind::Commit {
            let n_qsa = self.layers.iter().filter(|l| matches!(l, LaneLayer::Qsa { .. })).count() as u32;
            let head_words = if s.kv_q8 { 68 } else { s.hd / 2 };
            let tap_words = taps.as_ref().map_or(0, |(_, bytes)| (bytes / 4) as u32);
            let (d, t) = (gdn.dummy, taps.as_ref().map_or(gdn.dummy, |(b, _)| b));
            let p = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_TREE_COMPACT_KV, m, &bank.kv, t, d, d, d, &own.frame)?);
            let push = q4_op_push(Q4_OP_TREE_COMPACT_KV, n_qsa, bank.cap as u32, 2 * s.nkv * head_words, tap_words, 0, 0.0, 0.0);
            steps.push(q4_step(p, push, n_qsa + u32::from(tap_words > 0), 1, !parallel_commit));
        }
        let (mut _rep_silu_keep, mut _rep_gb_keep) = (Vec::new(), Vec::new());
        if parallel_commit {
            let backing = commit_backing.unwrap();
            let gb_base = n_gdn as u64 * silu_layer_b;
            let mut rep_silu = Vec::with_capacity(n_gdn);
            let mut rep_gb = Vec::with_capacity(n_gdn);
            for gi in 0..n_gdn {
                rep_silu.push(gpu.subview(backing, gi as u64 * silu_layer_b + first as u64 * silu_row_b, width as u64 * silu_row_b)?);
                rep_gb.push(gpu.subview(backing, gb_base + gi as u64 * gb_layer_b + first as u64 * gb_row_b, width as u64 * gb_row_b)?);
            }
            for layer in &self.layers {
                match layer {
                    LaneLayer::Ple(w) => ple_conv_step(&mut steps, &mut pipes, gpu, s, m, &gdn, &keep[*w], false)?,
                    LaneLayer::Qsa { idx, idx_norms, .. } => {
                        idx_commit_step(&mut steps, &mut pipes, gpu, s, m, &qsa, *idx, &keep[*idx_norms], false)?;
                    }
                    LaneLayer::Gdn(i, w) => {
                        gdn_replay_conv_step(&mut steps, &mut pipes, gpu, s, m, &gdn, *i, &keep[w[0]], &rep_silu[*i as usize], false)?;
                    }
                }
            }
            let mut first_w1 = true;
            for layer in &self.layers {
                if let LaneLayer::Gdn(i, w) = layer {
                    gdn_replay_qk_step(&mut steps, &mut pipes, gpu, s, m, m, &gdn, *i, &keep[w[1]], &keep[w[2]], &rep_silu[*i as usize], &rep_gb[*i as usize], first_w1)?;
                    first_w1 = false;
                }
            }
            let mut first_w2 = true;
            for layer in &self.layers {
                if let LaneLayer::Gdn(i, _) = layer {
                    gdn_replay_delta_step(&mut steps, &mut pipes, gpu, s, m, &gdn, *i, &rep_silu[*i as usize], &rep_gb[*i as usize], first_w2)?;
                    first_w2 = false;
                }
            }
            cuts.push(phases(&steps, 0));
            _rep_silu_keep = rep_silu;
            _rep_gb_keep = rep_gb;
        } else {
            for layer in &self.layers {
                let at = steps.len();
                match (layer, kind) {
                    (LaneLayer::Ple(w), _) => ple_conv_step(&mut steps, &mut pipes, gpu, s, m, &gdn, &keep[*w], true)?,
                    (LaneLayer::Gdn(i, w), _) => {
                        gdn_state_steps(&mut steps, &mut pipes, gpu, s, m, &gdn, *i, w.map(|i| &keep[i]), kind == Kind::Commit)?;
                    }
                    (LaneLayer::Qsa { idx, idx_norms, .. }, Kind::Commit) => {
                        idx_commit_step(&mut steps, &mut pipes, gpu, s, m, &qsa, *idx, &keep[*idx_norms], true)?;
                    }
                    (LaneLayer::Qsa { idx, qk_norms, idx_norms }, Kind::Verify { short }) => {
                        qsa_state_steps(&mut steps, &mut pipes, gpu, s, m, &qsa, *idx, &keep[*qk_norms], &keep[*idx_norms], !short, false)?;
                    }
                }
                if kind != Kind::Commit {
                    cuts.push(phases(&steps[at..], at));
                }
            }
            if kind == Kind::Commit {
                cuts.push(phases(&steps, 0));
            }
        }
        let items: Vec<Item> = steps.iter().map(|Q4Step(p, push, gx, gy, bar, _)| Item::Dispatch2(&pipes[*p], push, *gx, *gy, *bar)).collect();
        Ok(Recording { cmd: gpu.record_items(&items)?, cuts })
    }
}

fn view_of(gpu: &Gpu, b: &Buf, first: usize, width: usize, row_bytes: usize) -> Result<Buf> {
    gpu.subview(b, (first * row_bytes) as u64, (width * row_bytes) as u64)
}

impl Qwen4Gpu {
    /// How many conversations this engine can decode at once: 0 unless it was built with `new_with_lanes`, on an M5 or
    /// later, for a model whose formats have the kernels, without MTP head or expert streaming; and never more than there
    /// are history banks.
    pub fn max_lanes(&self) -> usize {
        let n = self.lanes.as_ref().map_or(0, |l| l.n).min(self.attn_banks.len());
        if n > 1 { n } else { 0 }
    }

    /// Lanes that are running.
    pub fn running_lanes(&self) -> usize {
        self.lanes.as_ref().map_or(0, |l| l.running().len())
    }

    /// Whether lane `i` runs. All lanes are gone after an error of `lanes_round`, and also when `reset_state` (as for a
    /// prompt with images) or a failed commit while another request was served took them: a caller compares its own list
    /// after each call, and sends what is missing again with the reply so far, as after `LaneEnd::Alone`.
    pub fn lane_is_running(&self, i: usize) -> bool {
        self.lanes.as_ref().is_some_and(|l| l.lanes.get(i).is_some_and(Option::is_some))
    }

    pub fn lane_totals(&self) -> LaneTotals {
        self.lanes.as_ref().map(|l| l.totals).unwrap_or_default()
    }

    /// Bytes that `lanes_prepare` allocates: the state of every lane.
    pub fn lane_state_bytes(&self) -> u64 {
        let own = self.gdn_state_bytes + self.gdn_conv_bytes + self.ple_conv_bytes;
        let rings = self.dflash2.as_ref().map_or(0, |d| d.lane_ring_bytes());
        self.max_lanes() as u64 * (own as u64 + self.keep[self.i_idx_raw].size + rings)
    }

    /// Allocate the lanes' state, once; `lane_admit` does it if nobody did. Prompt history gives way where memory is short.
    /// Fails if it does not fit even so, or if the drafter's formats have no kernels for lanes. `lane_admit` then fails
    /// too, so call this first, and serve one request at a time if it fails: nothing has changed for those, nor in the
    /// prompt history.
    pub fn lanes_prepare(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.max_lanes();
        if n == 0 {
            bail!("this engine has no lanes");
        }
        if !self.lanes.as_ref().unwrap().bufs.is_empty() {
            return Ok(());
        }
        // Validate drafter lane support before emptying any cached prompt history banks.
        if let Some(df2) = &self.dflash2 {
            df2.check_lanes_supported(gpu, n, PASS_ROWS)?;
        }
        let bytes = self.lane_state_bytes();
        let used = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
        // Look before any history is given up.
        let banks = (0..self.attn_banks.len()).filter(|&i| self.can_empty_bank(i, usize::MAX)).map(|i| &self.attn_banks[i]);
        let freed: u64 = banks.map(|b| b.kv.size + b.pool.size - self.emptied_bank().1).sum();
        if self.bank_cap(gpu).is_some_and(|cap| used() + bytes > cap + freed) {
            bail!("{} MiB for lanes would pass the GPU memory cap", bytes >> 20);
        }
        self.empty_other_banks(gpu, usize::MAX, bytes)?;
        let before_alloc = used();
        let bufs = (0..n)
            .map(|_| {
                Ok(LaneBufs {
                    frame: gpu.alloc(96)?,
                    gdn_state: gpu.alloc(self.gdn_state_bytes as u64)?,
                    gdn_conv: gpu.alloc(self.gdn_conv_bytes as u64)?,
                    ple_conv: gpu.alloc(self.ple_conv_bytes as u64)?,
                    idx_raw: gpu.alloc(self.keep[self.i_idx_raw].size)?,
                })
            })
            .collect::<Result<Vec<_>>>();
        let ready = bufs.and_then(|b| {
            if let Some(df2) = &mut self.dflash2 {
                df2.enable_lanes(gpu, n, PASS_ROWS)?;
            }
            Ok(b)
        });
        match ready {
            Ok(b) => {
                let l = self.lanes.as_mut().unwrap();
                l.recordings = b.iter().map(|_| HashMap::new()).collect();
                l.bufs = b;
                Ok(())
            }
            Err(e) => {
                let delta = used().saturating_sub(before_alloc);
                gpu.allocated.fetch_sub(delta, std::sync::atomic::Ordering::Relaxed);
                Err(e)
            }
        }
    }

    /// Free what lanes hold and never offer them again: `max_lanes` is 0 from here on. For after `lanes_prepare` failed.
    pub fn give_up_lanes(&mut self) {
        self.lanes = None;
    }

    /// Start a request as a lane: restore what the prefix cache holds of its prompt, prefill the rest, choose its first
    /// token and set the lane up.
    ///
    /// `between` runs after each chunk of a long prompt while other lanes are running, so that the caller can give them
    /// rounds (`lanes_round`, `lane_end`), but it must not admit. It returns `false` to give this request up, which is an
    /// error here. The cancel flag works as for any prefill.
    ///
    /// Requests admitted while none runs start the drafter's shortlist afresh; later ones add to it. `sc` is the target's
    /// sidecar, from which the drafter takes the rows of new tokens.
    pub fn lane_admit(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        req: &LaneRequest,
        between: &mut dyn FnMut(&mut Self) -> Result<bool>,
    ) -> Result<Admitted> {
        self.lane_admit_with_first(gpu, sc, req, between, &mut |_, _, _| true)
    }

    /// Like `lane_admit`, invoking `on_first(self, first_tok, cached_tokens)` as soon as token 0 is
    /// sampled (before `PromptEnd` bank checkpointing, live->lane state copy, shortlist observation,
    /// and `ShadowBurstDrafter` setup). Returning `false` from `on_first` ends the reply immediately.
    pub fn lane_admit_with_first(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        req: &LaneRequest,
        between: &mut dyn FnMut(&mut Self) -> Result<bool>,
        on_first: &mut dyn FnMut(&Self, u32, usize) -> bool,
    ) -> Result<Admitted> {
        if req.prompt.is_empty() {
            bail!("empty prompt");
        }
        self.lanes_prepare(gpu)?;
        let l = self.lanes.as_ref().unwrap();
        let Some(lane) = l.lanes.iter().take(l.bufs.len()).position(Option::is_none) else {
            return Ok(Admitted { first: None, cached_tokens: 0, outcome: Admission::Alone(Why::AllLanesTaken) });
        };
        let alone = l.running().is_empty();

        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        self.prefetch_mmap_ple(req.prompt, 512);
        let cached = self.restore_prefix_or_reset(gpu, req.prompt, false)?;
        let exact_hit = if cached == req.prompt.len() {
            self.take_restored_exact()
        } else {
            self.clear_restored_exact();
            None
        };

        let mut rng = req.sample.map(|(_, seed)| Rng::new(seed));
        let sample = req.sample.map(|(cfg, _)| cfg);
        let mut pause = |eng: &mut Self| -> Result<bool> {
            let go_on = between(eng)?;
            eng.flush_lanes(gpu)?; // the next chunk overwrites what pending commits read
            Ok(go_on)
        };
        let old_chunk = self.prefill.as_ref().and_then(|pf| pf.chunk_override());
        if !alone {
            let chunk = self.prefill.as_ref().map_or(SHARED_CHUNK, |pf| pf.chunk_cap().min(SHARED_CHUNK));
            self.set_prefill_chunk_cap(Some(chunk));
        }
        let pause: Option<&mut dyn FnMut(&mut Self) -> Result<bool>> = if alone { None } else { Some(&mut pause) };
        let first_res = self.first_token_inner(gpu, &req.prompt[cached..], false, exact_hit, sample, rng.as_mut(), pause, true, None);
        self.set_prefill_chunk_cap(old_chunk);
        let (first, pending_ft) = first_res?;
        let emitted = req.max_new > 0;
        let keep_going = emitted && on_first(self, first, cached);
        let admitted = |outcome| Ok(Admitted { first: emitted.then_some(first), cached_tokens: cached, outcome });
        if req.max_new <= 1 || !keep_going {
            if let Some(p) = pending_ft {
                let _ = self.finish_first_token_ckpt(gpu, p, false, None);
            }
            return admitted(Admission::Done);
        }

        // The lane needs a bank that holds the prompt and nothing after it, plus its own copy of
        // the live recurrent/index/drafter state. Fuse both GPU copies into one submission when possible.
        let mut lane_copied = false;
        if let Some(p) = pending_ft {
            lane_copied = self.finish_first_token_ckpt(gpu, p, false, Some(lane))?;
        }
        if self.bank_for_lane().is_none() {
            lane_copied = self.save_prefix_ckpt_exact_inner(
                gpu,
                false,
                None,
                None,
                prefix_cache::AnchorKind::PromptEnd,
                (!lane_copied).then_some(lane),
            )?;
        }
        let Some(bank) = self.bank_for_lane() else { return admitted(Admission::Alone(Why::Memory)) };

        if !lane_copied {
            let mut items = Vec::with_capacity(8);
            self.append_lane_from_live_items(lane, &mut items);
            gpu.run_items(&items, 1)?;
        }

        if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc) {
            if alone {
                df2.restart_shortlist(gpu, sc)?;
            }
            df2.observe_tokens(gpu, sc, req.prompt)?;
            df2.observe_tokens(gpu, sc, req.prediction.unwrap_or_default())?;
            df2.observe_tokens(gpu, sc, &[first])?;
        }

        let toks = self.tok_hist.clone();
        let sample = req.sample.filter(|(cfg, _)| cfg.temp > 0.0).map(|(cfg, _)| (cfg.clone(), rng.expect("a seed comes with it")));
        let draft_rng = req
            .sample
            .filter(|(cfg, _)| cfg.temp > 0.0)
            .map(|(_, seed)| Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9));
        let costs = self.step_costs.map(|t| if sample.is_none() { t.greedy } else { t.sampled });
        let state = Lane {
            bank,
            next: first,
            pending: None,
            df2_from: self.df2_from_at(toks.len()),
            prompt_len: toks.len(),
            left: req.max_new - 1,
            drafting: req.n_draft > 0 || req.prediction.is_some_and(|p| !p.is_empty()) || !req.shadow_views.is_empty(),
            sample,
            draft_rng,
            burst: ShadowBurstDrafter::new(&toks, req.prediction, req.shadow_views),
            policy: DraftPolicy::new(costs.unwrap_or_else(|| StepCosts::untimed(true)), costs.is_some()),
            toks,
        };
        let l = self.lanes.as_mut().unwrap();
        l.recordings[lane].clear(); // they point to the last lane's bank
        l.lanes[lane] = Some(state);
        admitted(Admission::Lane(lane))
    }

    /// Admit a batch of simultaneous queued `Kind::Lane` requests (`1..=free_lanes`), emitting each
    /// request's first token via `on_first(idx, self, first_tok, cached_tokens)` as soon as it is
    /// ready.
    ///
    /// Overlaps each request's GPU prefill with async PLE (`pread` or `mmap`) prefetch for the next
    /// queued prompt and defers non-TTFT drafter shortlist observation and `ShadowBurstDrafter`
    /// construction until after every request in the batch has emitted token 0.
    ///
    /// If any request fails partway through the batch, all lanes already admitted earlier in the
    /// batch are finalized cleanly so their state stays intact.
    pub fn lanes_admit_batch(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        reqs: &[LaneRequest],
        cancels: &[Option<std::sync::Arc<std::sync::atomic::AtomicBool>>],
        on_first: &mut dyn FnMut(usize, &Self, u32, usize) -> bool,
    ) -> Vec<Result<Admitted>> {
        let mut results: Vec<Result<Admitted>> = Vec::with_capacity(reqs.len());
        if reqs.is_empty() {
            return results;
        }
        if let Err(e) = self.lanes_prepare(gpu) {
            for idx in 0..reqs.len() {
                results.push(Err(anyhow::anyhow!("{e:#}")));
                let _ = idx;
            }
            return results;
        }
        let alone_before = self.lanes.as_ref().unwrap().running().is_empty();
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        self.set_prompt_hints(Default::default());
        for req in reqs {
            self.prefetch_mmap_ple(req.prompt, 512);
        }

        struct DeferredLane<'a> {
            lane: usize,
            bank: usize,
            first: u32,
            toks: Vec<u32>,
            df2_from: usize,
            req: &'a LaneRequest<'a>,
            rng: Option<Rng>,
        }
        let mut deferred: Vec<DeferredLane<'_>> = Vec::with_capacity(reqs.len());

        for (idx, req) in reqs.iter().enumerate() {
            if req.prompt.is_empty() {
                results.push(Err(anyhow::anyhow!("empty prompt")));
                continue;
            }
            let free_lane = {
                let l = self.lanes.as_ref().unwrap();
                l.lanes
                    .iter()
                    .enumerate()
                    .take(l.bufs.len())
                    .find(|(li, s)| s.is_none() && !deferred.iter().any(|d| d.lane == *li))
                    .map(|(li, _)| li)
            };
            let Some(lane) = free_lane else {
                results.push(Ok(Admitted {
                    first: None,
                    cached_tokens: 0,
                    outcome: Admission::Alone(Why::AllLanesTaken),
                }));
                continue;
            };

            let cancel_flag = cancels.get(idx).and_then(|c| c.clone());
            self.set_cancel_flag(cancel_flag.clone());
            let _cancel_scope = cancel_flag.map(cancel::scope);
            if self.is_cancelled() {
                results.push(Err(anyhow::anyhow!("generation cancelled by client")));
                continue;
            }

            let res: Result<Admitted> = (|| {
                let cached = self.restore_prefix_or_reset(gpu, req.prompt, false)?;
                let exact_hit = if cached == req.prompt.len() {
                    self.take_restored_exact()
                } else {
                    self.clear_restored_exact();
                    None
                };
                let mut rng = req.sample.map(|(_, seed)| Rng::new(seed));
                let sample = req.sample.map(|(cfg, _)| cfg);
                let next_ple = reqs.get(idx + 1).map(|r| r.prompt);
                let (first, pending_ft) = self.first_token_inner(
                    gpu,
                    &req.prompt[cached..],
                    false,
                    exact_hit,
                    sample,
                    rng.as_mut(),
                    None,
                    true,
                    next_ple,
                )?;
                let emitted = req.max_new > 0;
                let keep_going = emitted && on_first(idx, self, first, cached);
                let admitted = |outcome| {
                    Ok(Admitted {
                        first: emitted.then_some(first),
                        cached_tokens: cached,
                        outcome,
                    })
                };
                if req.max_new <= 1 || !keep_going {
                    if let Some(p) = pending_ft {
                        let _ = self.finish_first_token_ckpt(gpu, p, false, None);
                    }
                    return admitted(Admission::Done);
                }

                let mut lane_copied = false;
                if let Some(p) = pending_ft {
                    lane_copied = self.finish_first_token_ckpt(gpu, p, false, Some(lane))?;
                }
                if self.bank_for_lane().is_none() {
                    lane_copied = self.save_prefix_ckpt_exact_inner(
                        gpu,
                        false,
                        None,
                        None,
                        prefix_cache::AnchorKind::PromptEnd,
                        (!lane_copied).then_some(lane),
                    )?;
                }
                let Some(bank) = self.bank_for_lane() else {
                    return admitted(Admission::Alone(Why::Memory));
                };
                if !lane_copied {
                    let mut items = Vec::with_capacity(8);
                    self.append_lane_from_live_items(lane, &mut items);
                    gpu.run_items(&items, 1)?;
                }
                let toks = self.tok_hist.clone();
                let df2_from = self.df2_from_at(toks.len());
                // Reserve this lane's bank immediately so subsequent items in the batch cannot reuse/overwrite it.
                let placeholder = Lane {
                    bank,
                    next: first,
                    pending: None,
                    df2_from,
                    prompt_len: toks.len(),
                    left: req.max_new - 1,
                    drafting: false,
                    sample: None,
                    draft_rng: None,
                    burst: ShadowBurstDrafter::new(&[], None, &[]),
                    policy: DraftPolicy::new(StepCosts::untimed(true), false),
                    toks: Vec::new(),
                };
                let l = self.lanes.as_mut().unwrap();
                l.recordings[lane].clear();
                l.lanes[lane] = Some(placeholder);
                deferred.push(DeferredLane { lane, bank, first, toks, df2_from, req, rng });
                admitted(Admission::Lane(lane))
            })();
            results.push(res);
        }
        self.set_cancel_flag(None);

        // Finalize deferred drafter shortlist observation + `ShadowBurstDrafter` setup after all
        // requests in the batch have emitted token 0.
        if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc) {
            if alone_before && !deferred.is_empty() {
                let _ = df2.restart_shortlist(gpu, sc);
            }
            for d in &deferred {
                let _ = df2.observe_tokens(gpu, sc, d.req.prompt);
                let _ = df2.observe_tokens(gpu, sc, d.req.prediction.unwrap_or_default());
                let _ = df2.observe_tokens(gpu, sc, &[d.first]);
            }
        }
        let step_costs = self.step_costs;
        let l = self.lanes.as_mut().unwrap();
        for d in deferred {
            let sample = d
                .req
                .sample
                .filter(|(cfg, _)| cfg.temp > 0.0)
                .map(|(cfg, _)| (cfg.clone(), d.rng.expect("a seed comes with it")));
            let draft_rng = d
                .req
                .sample
                .filter(|(cfg, _)| cfg.temp > 0.0)
                .map(|(_, seed)| Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9));
            let costs = step_costs.map(|t| if sample.is_none() { t.greedy } else { t.sampled });
            let state = Lane {
                bank: d.bank,
                next: d.first,
                pending: None,
                df2_from: d.df2_from,
                prompt_len: d.toks.len(),
                left: d.req.max_new - 1,
                drafting: d.req.n_draft > 0
                    || d.req.prediction.is_some_and(|p| !p.is_empty())
                    || !d.req.shadow_views.is_empty(),
                sample,
                draft_rng,
                burst: ShadowBurstDrafter::new(&d.toks, d.req.prediction, d.req.shadow_views),
                policy: DraftPolicy::new(costs.unwrap_or_else(|| StepCosts::untimed(true)), costs.is_some()),
                toks: d.toks,
            };
            l.lanes[d.lane] = Some(state);
        }
        results
    }

    /// Append the GPU copies that initialize `lane`'s private recurrent/index/drafter buffers from live state.
    pub(super) fn append_lane_from_live_items<'a>(&'a self, lane: usize, items: &mut Vec<Item<'a>>) {
        let own = &self.lanes.as_ref().unwrap().bufs[lane];
        let k = |i: usize| &self.keep[i];
        items.push(Item::Copy(k(self.i_gdn_state), 0, &own.gdn_state, 0, own.gdn_state.size));
        items.push(Item::Copy(k(self.i_gdn_conv), 0, &own.gdn_conv, 0, own.gdn_conv.size));
        items.push(Item::Copy(k(self.i_ple_conv), 0, &own.ple_conv, 0, own.ple_conv.size));
        items.push(Item::Copy(k(self.i_idx_raw), 0, &own.idx_raw, 0, own.idx_raw.size));
        if let Some(df2) = &self.dflash2 {
            df2.append_lane_from_live(lane, items);
        }
    }

    /// The live conversation's bank, if a lane can have it.
    fn bank_for_lane(&self) -> Option<usize> {
        self.live_bank_idx.filter(|&b| !self.lane_owns(b) && self.attn_banks[b].tokens == self.tok_hist)
    }

    /// One round: commit what the last one accepted, draft for every lane, verify all drafts in one pass, and hand the
    /// accepted tokens to `sink(lane, token)`, which returns `false` to end that lane's reply. Returns the lanes that ended.
    /// The turn's end of those is in the prefix cache, as after `generate_stream_spec`.
    ///
    /// After an error all lanes are gone, without a trace in the prefix cache but for their prompts.
    pub fn lanes_round(&mut self, gpu: &Gpu, sc: Option<&Sidecar>, sink: &mut dyn FnMut(usize, u32) -> bool) -> Result<Vec<(usize, LaneEnd)>> {
        if self.running_lanes() == 0 {
            return Ok(Vec::new());
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let round = self.lanes_round_inner(gpu, sc, sink);
        if round.is_err() {
            self.drop_lanes();
        }
        round
    }

    fn lanes_round_inner(&mut self, gpu: &Gpu, sc: Option<&Sidecar>, sink: &mut dyn FnMut(usize, u32) -> bool) -> Result<Vec<(usize, LaneEnd)>> {
        let t0 = Instant::now();
        let mut ended = Vec::new();
        for i in self.lanes.as_ref().unwrap().running() {
            if let Err(why) = self.room_for_pass(gpu, i)? {
                self.close_lane(gpu, i)?;
                ended.push((i, LaneEnd::Alone(why)));
            }
        }
        let running = self.lanes.as_ref().unwrap().running();
        if running.is_empty() {
            return Ok(ended);
        }

        let (mut trees, bursts, drafted) = self.draft_for_lanes(gpu, &running)?;
        let verify_all = std::env::var("LUNATIC_VERIFY_ROWS").is_ok_and(|v| v == "all");
        let reach: Vec<&[f32]> = trees.iter().map(|t| &t.cum_probs[1..]).collect();
        let rows = share_rows(&reach, verify_all);
        trees.iter_mut().zip(&rows).for_each(|(t, &n)| t.truncate(n));
        // Lanes of 8 rows first, so that every lane starts at a multiple of its width.
        let mut order: Vec<usize> = (0..running.len()).collect();
        order.sort_by_key(|&j| rows[j] <= 4);
        let mut first = 0;
        let parts: Vec<Part> = order
            .iter()
            .map(|&j| {
                let width = if rows[j] > 4 { 8 } else { 4 };
                first += width;
                Part { lane: running[j], first: first - width, width, tree: &trees[j] }
            })
            .collect();
        self.pass_for_lanes(gpu, &parts)?;

        // Follow the target through each lane's drafts.
        let vocab = self.cfg.vocab_size as usize;
        let mut preds = [0u32; PASS_ROWS];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut preds))?;
        let logits = &self.keep[self.i_logits];
        assert!(logits.host_visible && logits.size >= (PASS_ROWS * vocab * 4) as u64);
        // SAFETY: in bounds and page-aligned, and the GPU is done with it until the next submission, after the last use.
        let logits: &[f32] = unsafe { std::slice::from_raw_parts(logits.ptr as *const f32, PASS_ROWS * vocab) };
        let spec_reject = self.spec_reject;
        let walk = |part: &Part, sample: &mut Option<(SampleCfg, Rng)>| {
            let t = part.tree;
            let parents = (!t.is_linear).then_some(&t.parents[..]);
            let proposals = (!t.proposals.is_empty()).then_some((&t.proposals[..], &t.is_deterministic[..]));
            let sample_pair = sample.as_mut().map(|(cfg, rng)| (&*cfg, rng));
            verify_draft_tree(
                &t.tokens,
                parents,
                proposals,
                spec_reject,
                sample_pair,
                |node| Ok(preds[part.first + node]),
                |node, cfg| {
                    let row = part.first + node;
                    Ok(target_distribution(&logits[row * vocab..][..vocab], cfg))
                },
            )
        };
        let l = self.lanes.as_mut().unwrap();
        let mut samplers: Vec<_> = parts.iter().map(|p| l.lanes[p.lane].as_mut().unwrap().sample.take()).collect();
        let walked: Vec<Result<(Vec<usize>, u32)>> = std::thread::scope(|scope| {
            let mut jobs = parts.iter().zip(&mut samplers);
            let own = jobs.next();
            // A draw costs a pass over the vocabulary; reading an argmax costs nothing.
            let others: Vec<_> = jobs
                .map(|(p, s)| if s.is_some() { Err(scope.spawn(move || walk(p, s))) } else { Ok(walk(p, s)) })
                .collect();
            own.map(|(p, s)| walk(p, s))
                .into_iter()
                .chain(others.into_iter().map(|w| w.unwrap_or_else(|t| t.join().expect("sampling"))))
                .collect()
        });

        let mut seen: Vec<u32> = Vec::new();
        for ((part, sampler), walked) in parts.iter().zip(samplers).zip(walked) {
            let (path, bonus) = walked?;
            let l = self.lanes.as_mut().unwrap();
            let lane = l.lanes[part.lane].as_mut().unwrap();
            lane.sample = sampler;
            // A reply that ends on an accepted draft keeps what plain decoding would have: all tokens but the last.
            let mut end = None;
            let mut n = 1;
            for tok in path.iter().map(|&node| part.tree.tokens[node]).chain([bonus]) {
                lane.next = tok;
                lane.left -= 1;
                l.totals.tokens += 1;
                seen.push(tok);
                if !sink(part.lane, tok) {
                    end = Some(LaneEnd::Stopped);
                } else if lane.left == 0 {
                    end = Some(LaneEnd::Length);
                }
                if end.is_some() || n > path.len() {
                    break;
                }
                n += 1;
            }
            let kept: Vec<u32> = [0].iter().chain(&path[..n - 1]).map(|&node| part.tree.tokens[node]).collect();
            let pack = path[..n - 1].iter().zip(1..).fold(0, |p, (&node, i)| p | (node as u32 & 15) << (4 * i));
            lane.pending = Some(Pending {
                first: part.first,
                width: part.width,
                n,
                path: (!part.tree.is_linear).then_some(pack),
                start: lane.toks.len() as u32,
            });
            lane.toks.extend_from_slice(&kept);
            lane.burst.push_committed(&kept);
            let j = running.iter().position(|&i| i == part.lane).expect("a running lane");
            if let Some(bp) = &bursts[j] {
                let hits = bp.tokens.iter().zip(path.iter().map(|&node| part.tree.tokens[node])).take_while(|&(&a, b)| a == b).count();
                let after = path.get(hits).map_or(bonus, |&node| part.tree.tokens[node]);
                lane.burst.record_cut_outcome(bp, hits, after);
            }
            if drafted[j] {
                lane.policy.stepped(true, part.tree.tokens.len() - 1, 1 + path.len(), Some(part.tree.raw_pred_acc));
            }
            l.totals.turns += 1;
            l.totals.rows += part.tree.tokens.len();
            ended.extend(end.map(|e| (part.lane, e)));
        }
        drop(parts);
        if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc) {
            df2.observe_tokens(gpu, sc, &seen)?;
        }
        for &(i, _) in ended.iter().filter(|(_, e)| !matches!(e, LaneEnd::Alone(_))) {
            self.close_lane(gpu, i)?;
        }
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.rounds += 1;
        totals.round_secs += t0.elapsed().as_secs_f64();
        Ok(ended)
    }

    /// Make sure that lane `i` can write 8 more rows, or say why it can't.
    fn room_for_pass(&mut self, gpu: &Gpu, i: usize) -> Result<std::result::Result<(), Why>> {
        let lane = self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap();
        let (bi, need) = (lane.bank, lane.toks.len() + 8);
        if need > self.ctx_rows().min(self.ctx as usize) {
            return Ok(Err(Why::ContextEnd));
        }
        if need <= self.attn_banks[bi].cap {
            return Ok(Ok(()));
        }
        // The pending commit moves rows in the old storage.
        self.flush_some(gpu, &[i])?;
        let toks = self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap().toks.clone();
        let rows = toks.len();
        self.attn_banks[bi].tokens = toks;
        let cap = grown_bank_capacity(need, self.ctx_rows());
        let (kv_b, pool_b) = self.bank_bytes(cap);
        let grown = self
            .check_bank_fits(gpu, bi, kv_b + pool_b, false)
            .and_then(|()| self.empty_other_banks(gpu, bi, kv_b + pool_b))
            .and_then(|()| self.copy_bank(gpu, bi, cap, rows));
        match grown {
            Ok((kv, pool)) => {
                self.lanes.as_mut().unwrap().recordings[i].clear();
                self.replace_bank_storage(gpu, bi, kv, pool, cap);
                Ok(Ok(()))
            }
            Err(e) => {
                eprintln!("Qwen4: history bank {bi} could not grow to {need} tokens ({e}); its request goes on alone");
                Ok(Err(Why::Memory))
            }
        }
    }

    /// Drafts for the lanes `running`, and the commits of all pending rows in the same submission. Per lane its tree
    /// (at least the root), the lookup's proposal, and whether the drafter ran.
    #[allow(clippy::type_complexity)]
    fn draft_for_lanes(&mut self, gpu: &Gpu, running: &[usize]) -> Result<(Vec<Df2DraftTree>, Vec<Option<BurstProposal>>, Vec<bool>)> {
        let t0 = Instant::now();
        let mut trees: Vec<Df2DraftTree> = running.iter().map(|_| Df2DraftTree::default()).collect();
        let (mut bursts, mut drafted) = (Vec::new(), Vec::new());
        let has_df2 = self.dflash2.is_some();
        let mut anchors = vec![Vec::new(); running.len()];
        let mut ple_rows = Vec::new();
        for (j, &i) in running.iter().enumerate() {
            let lane = self.lanes.as_mut().unwrap().lanes[i].as_mut().unwrap();
            let (max_k, next) = (lane.left.min(7), lane.next);
            trees[j].clear_with_root(next);
            let bp = if lane.drafting && max_k > 0 { lane.burst.propose(next, max_k) } else { None };
            let sure = bp.as_ref().is_some_and(|bp| {
                let long = bp.match_len >= if lane.prompt_len >= 128 { 5 } else { 8 };
                if has_df2 {
                    bp.from_prompt && (bp.from_prediction || bp.locked_cursor || long && bp.tokens.len() >= 3)
                } else {
                    !bp.tokens.is_empty()
                }
            });
            if let (Some(bp), true) = (&bp, sure) {
                let step = if bp.from_prediction || bp.locked_cursor { 0.95f32 } else if has_df2 { 0.9 } else { 0.7 };
                for (k, &tok) in (0u8..).zip(bp.tokens.iter().take(max_k)) {
                    let p = step.powi(i32::from(k) + 1);
                    trees[j].push(tok, k, p, p);
                }
            }
            drafted.push(has_df2 && lane.drafting && !sure && max_k > 0);
            bursts.push(bp);
            let toks = &self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap().toks;
            if self.ple_table.is_some() {
                ple_rows.extend(self.cfg.ple_row_indices(next, &toks[toks.len().saturating_sub(2)..]));
            }
            if drafted[j] {
                anchors[j].resize(self.cfg.n_embd as usize, 0.0);
                self.embed_token(next, &mut anchors[j]);
            }
        }
        if let Some(ple) = &mut self.ple_table {
            ple.start_prefetch(&ple_rows);
        }

        let mut stoch_seeds = vec![None; running.len()];
        if self.spec_reject {
            let l = self.lanes.as_mut().unwrap();
            for (j, &i) in running.iter().enumerate() {
                if drafted[j] {
                    if let Some(drng) = l.lanes[i].as_mut().unwrap().draft_rng.as_mut() {
                        stoch_seeds[j] = Some(drng.next_u64());
                    }
                }
            }
        }
        let all = self.lanes.as_ref().unwrap().running();
        self.write_commits(gpu, &all)?;
        let l = self.lanes.as_ref().unwrap();
        let (before, commits) = l.commit_runs(&all);
        let secs = if let Some(df2) = &mut self.dflash2 {
            let picked: Vec<usize> = (0..running.len()).filter(|&j| drafted[j]).collect();
            let drafts: Vec<LaneDraft> = picked
                .iter()
                .map(|&j| {
                    let lane = l.lanes[running[j]].as_ref().unwrap();
                    LaneDraft {
                        lane: running[j],
                        anchor_tok: lane.next,
                        anchor_emb: &anchors[j],
                        ctx_pos: lane.toks.len() as u32,
                        max_drafts: lane.left.min(7),
                        policy: &lane.policy,
                        verify_all: true, // `share_rows` weighs the lanes' drafts against each other
                        burst_alt: bursts[j].as_ref().filter(|bp| !bp.tokens.is_empty() && bp.match_len >= 3).map(|bp| {
                            let bonus = if bp.from_prediction { 24 } else if bp.locked_cursor { 12 } else { 0 };
                            (bp.tokens.as_slice(), bp.match_len + bonus)
                        }),
                        stoch: stoch_seeds[j].and_then(|seed| lane.sample.as_ref().map(|(cfg, _)| (cfg, seed))),
                    }
                })
                .collect();
            let mut grown: Vec<Df2DraftTree> = picked.iter().map(|&j| std::mem::take(&mut trees[j])).collect();
            let secs = df2.lanes_commit_and_draft(gpu, &before, &commits, &drafts, &mut grown)?;
            for (j, tree) in picked.into_iter().zip(grown) {
                trees[j] = tree;
            }
            secs
        } else {
            gpu.submit_runs(&before)?
        };
        self.committed(&all);
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.draft_gpu_secs += secs;
        totals.draft_secs += t0.elapsed().as_secs_f64();
        Ok((trees, bursts, drafted))
    }

    /// Record what `lanes` need for committing their pending rows, and write the frames.
    fn write_commits(&mut self, gpu: &Gpu, lanes: &[usize]) -> Result<()> {
        for &i in lanes {
            let Some(p) = self.lanes.as_ref().unwrap().lanes[i].as_ref().and_then(|l| l.pending) else { continue };
            self.ensure_recording(gpu, i, Kind::Commit, p.width, p.first)?;
            let tree = if p.path.is_some() { Q4_RMODE_TREE } else { 0 };
            let mut frame = [0u32; 24];
            (frame[0], frame[2], frame[6]) = (p.start, 1, 0x5000_0000 | tree | p.n as u32);
            frame[12] = p.path.unwrap_or(0);
            gpu.write_buf(&self.lanes.as_ref().unwrap().bufs[i].frame, bytemuck::cast_slice(&frame))?;
        }
        Ok(())
    }

    /// The pending rows of `lanes` are in their state now.
    fn committed(&mut self, lanes: &[usize]) {
        for &i in lanes {
            if let Some(lane) = &mut self.lanes.as_mut().unwrap().lanes[i] {
                lane.pending = None;
            }
        }
    }

    /// Commit the pending rows of `lanes`.
    fn flush_some(&mut self, gpu: &Gpu, lanes: &[usize]) -> Result<()> {
        self.write_commits(gpu, lanes)?;
        let (before, commits) = self.lanes.as_ref().unwrap().commit_runs(lanes);
        if !before.is_empty() {
            match &mut self.dflash2 {
                Some(df2) => df2.lanes_commit_and_draft(gpu, &before, &commits, &[], &mut [])?,
                None => gpu.submit_runs(&before)?,
            };
        }
        self.committed(lanes);
        Ok(())
    }

    /// Commit what the last round accepted. Needed before anything else runs the target.
    pub(super) fn flush_lanes(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(l) = &self.lanes else { return Ok(()) };
        let running = l.running();
        let flushed = self.flush_some(gpu, &running);
        if flushed.is_err() {
            self.drop_lanes();
        }
        flushed
    }

    /// Give up all lanes. Their banks keep the prompts, below which no lane wrote.
    pub(super) fn drop_lanes(&mut self) {
        if let Some(l) = &mut self.lanes {
            l.lanes.iter_mut().for_each(|s| *s = None);
            l.recordings.iter_mut().for_each(HashMap::clear);
        }
    }

    /// End lane `i` now: its reply is complete, its client is gone, or it is to go on alone. Its state goes to the prefix
    /// cache, so that the next turn, or the same request sent again with the reply so far, resumes there. No-op for a lane
    /// that isn't running.
    pub fn lane_end(&mut self, gpu: &Gpu, i: usize) -> Result<()> {
        if self.lanes.as_ref().is_none_or(|l| l.lanes.get(i).is_none_or(Option::is_none)) {
            return Ok(());
        }
        let closed = self.close_lane(gpu, i);
        if closed.is_err() {
            self.drop_lanes();
        }
        closed
    }

    fn close_lane(&mut self, gpu: &Gpu, i: usize) -> Result<()> {
        self.flush_some(gpu, &[i])?;
        let l = self.lanes.as_mut().unwrap();
        l.recordings[i].clear();
        let lane = l.lanes[i].take().expect("a running lane");
        let len = lane.toks.len();
        let tick = self.next_tick();
        let bank = &mut self.attn_banks[lane.bank];
        bank.tokens = lane.toks;
        bank.mtp_kv_len = bank.mtp_kv_len.min(lane.prompt_len);
        bank.last_used_tick = tick;
        if len == lane.prompt_len || self.prefix_slots.len() <= self.attn_banks.len() {
            return Ok(());
        }

        // The turn's end, as `save_prefix_ckpt_exact` saves the live one.
        let target = AnchorBank::Bank(lane.bank);
        let kind = prefix_cache::AnchorKind::GenEnd;
        let toks = self.attn_banks[lane.bank].tokens.clone();
        let live = std::mem::replace(&mut self.tok_hist, toks);
        let slot = self.choose_anchor_slot(target, len, kind, KNOWN, None);
        let toks = std::mem::replace(&mut self.tok_hist, live);
        let Some(si) = slot else { return Ok(()) };
        let ps = &mut self.prefix_slots[si];
        ps.tokens.clear();
        ps.park = Default::default();
        (ps.has_res_end, ps.has_mtp, ps.exact_pred, ps.exact_logits) = (false, false, None, None);

        let own = &self.lanes.as_ref().unwrap().bufs[i];
        let ps = &self.prefix_slots[si];
        let k = |i: usize| &self.keep[i];
        let mut items = vec![
            Item::Copy(&own.gdn_state, 0, k(ps.i_gdn), 0, own.gdn_state.size),
            Item::Copy(&own.gdn_conv, 0, k(ps.i_gconv), 0, own.gdn_conv.size),
            Item::Copy(&own.ple_conv, 0, k(ps.i_pconv), 0, own.ple_conv.size),
        ];
        let key = self.cfg.idx_head_dim as u64 * 2;
        let tail = ((len & !3) & 4095) as u64;
        for layer in 0..self.n_qsa_total as u64 {
            items.push(Item::Copy(&own.idx_raw, (layer * 4096 + tail) * key, k(ps.i_idx_tail), layer * 4 * key, 4 * key));
        }
        if let (Some(df2), Some(dst), true) = (&self.dflash2, ps.i_df2_kv, lane.df2_from < len) {
            df2.append_lane_save(i, k(dst), &mut items);
        }
        gpu.run_items(&items, 1)?;
        drop(items);
        let tick = self.next_tick();
        let ps = &mut self.prefix_slots[si];
        (ps.bank, ps.tokens, ps.df2_from) = (target, toks, lane.df2_from);
        (ps.kind, ps.worth, ps.last_used_tick, ps.tail_base_slot) = (kind, KNOWN, tick, tail as u32);
        Ok(())
    }

    fn ensure_recording(&mut self, gpu: &Gpu, i: usize, kind: Kind, width: usize, first: usize) -> Result<()> {
        let l = self.lanes.as_ref().unwrap();
        let key = (kind, width, first);
        if l.recordings[i].contains_key(&key) {
            return Ok(());
        }
        let bank = &self.attn_banks[l.lanes[i].as_ref().expect("a running lane").bank];
        let taps = self.dflash2.as_ref().map(|d| (d.lane_taps_buf(), d.cfg.target_layers.len() * self.cfg.n_embd as usize * 2));
        let commit_backing = self.prefill.as_ref().map(|pf| pf.big2_buf());
        let rec = l.record(gpu, &self.keep, taps, commit_backing, bank, i, kind, width, first)?;
        self.lanes.as_mut().unwrap().recordings[i].insert(key, rec);
        Ok(())
    }

    /// Verify the trees of `parts` in one pass. Leaves every row's logits and argmax in `i_logits` and `i_argmax`.
    fn pass_for_lanes(&mut self, gpu: &Gpu, parts: &[Part]) -> Result<()> {
        let t0 = Instant::now();
        let total: usize = parts.iter().map(|p| p.width).sum();
        let short_limit = self.cfg.idx_top_k / self.cfg.idx_kpool.max(1) * 4;
        let (e, hc_dim) = (self.cfg.n_embd as usize, self.cfg.hc_dim() as usize);
        let mut kinds = Vec::new();
        let (mut used, mut ple_rows) = (0u32, Vec::new());
        self.scratch_res_in.clear();
        self.scratch_res_in.resize(total * hc_dim, 0.0); // unused rows start from zeros
        let mut emb_stack = [0.0f32; 2048];
        let mut emb_heap = Vec::new();
        let emb: &mut [f32] = if e <= emb_stack.len() {
            &mut emb_stack[..e]
        } else {
            emb_heap.resize(e, 0.0);
            &mut emb_heap[..]
        };
        for p in parts {
            let lane = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane");
            let (pos, n) = (lane.toks.len() as u32, p.tree.tokens.len());
            debug_assert!(n <= p.width && pos as usize + p.width <= self.attn_banks[lane.bank].cap);
            if self.ple_table.is_some() {
                ple_rows.extend(self.ple_rows_after(&lane.toks, &p.tree.tokens, n, pos, Some(p.tree)));
            }
            for (row, &tok) in (p.first..).zip(&p.tree.tokens) {
                used |= 1 << row;
                self.embed_token(tok, emb);
                self.scratch_res_in[row * hc_dim..][..hc_dim].chunks_exact_mut(e).for_each(|s| s.copy_from_slice(emb));
            }
            let tree = if p.tree.is_linear { 0 } else { Q4_RMODE_TREE };
            let mut frame = [0u32; 24];
            (frame[0], frame[2], frame[6]) = (pos, 1, 0x2000_0000 | tree | n as u32);
            if !p.tree.is_linear {
                p.tree.write_frame_tree(p.width, &mut frame);
            }
            gpu.write_buf(&self.lanes.as_ref().unwrap().bufs[p.lane].frame, bytemuck::cast_slice(&frame))?;
            let kind = Kind::Verify { short: pos + p.width as u32 <= short_limit };
            self.ensure_recording(gpu, p.lane, kind, p.width, p.first)?;
            kinds.push((kind, p.width, p.first));
        }
        gpu.write_buf(&self.keep[self.i_res_hc], bytemuck::cast_slice(&self.scratch_res_in))?;
        if let Some(ple) = &mut self.ple_table {
            let t_ple = Instant::now();
            let dim = self.cfg.ple_emb_dim() as usize;
            let n: usize = parts.iter().map(|p| p.tree.tokens.len()).sum();
            self.scratch_ple_in.resize(n * dim, 0.0);
            ple.gather_into(&ple_rows, &mut self.scratch_ple_in)?;
            let mut at = 0;
            for p in parts {
                let len = p.tree.tokens.len() * dim;
                gpu.write_buf_at(&self.keep[self.i_ple_emb], (p.first * dim * 4) as u64, bytemuck::cast_slice(&self.scratch_ple_in[at..at + len]))?;
                at += len;
            }
            self.ple_io_secs += t_ple.elapsed().as_secs_f64();
        }

        let l = self.lanes.as_ref().unwrap();
        gpu.write_buf(&self.keep[l.rows.used], bytemuck::cast_slice(&[used, 0, 0, 0]))?;
        let pass = &l.passes[total / 4 - 1];
        let recs: Vec<&Recording> = parts.iter().zip(&kinds).map(|(p, key)| &l.recordings[p.lane][key]).collect();
        let mut runs = Vec::new();
        let mut from = 0;
        for (c, &cut) in pass.cuts.iter().enumerate() {
            runs.push(Run { cmd: &pass.cmd, first: from, count: cut as u32 - from, barrier: true });
            from = cut as u32;
            let lanes: Vec<_> = recs.iter().map(|r| (&r.cmd, &r.cuts[c][..])).collect();
            side_by_side(&lanes, &mut runs);
        }
        runs.push(Run { cmd: &pass.cmd, first: from, count: pass.cmd.n_steps() - from, barrier: true });
        let secs = gpu.submit_runs(&runs)?;
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.pass_gpu_secs += secs;
        totals.pass_secs += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

impl Lanes {
    /// The runs that commit the pending rows of `lanes` to their state, and the same rows for the drafter. The frames and
    /// recordings must be there (`write_commits`).
    fn commit_runs(&self, lanes: &[usize]) -> (Vec<Run<'_>>, Vec<LaneCommit>) {
        let (mut recs, mut commits, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        for &i in lanes {
            let Some(p) = self.lanes[i].as_ref().and_then(|l| l.pending) else { continue };
            let rec = &self.recordings[i][&(Kind::Commit, p.width, p.first)];
            recs.push((&rec.cmd, &rec.cuts[0][..]));
            commits.push(LaneCommit { lane: i, taps_row: p.first, count: p.n, start_pos: p.start });
        }
        side_by_side(&recs, &mut runs);
        (runs, commits)
    }
}

/// For tests: a pass with given drafts and any accepted path, and the state it leaves.
#[doc(hidden)]
impl Qwen4Gpu {
    /// Verify `(lane, rows, tree)` in one pass, the lanes' rows in this order; `rows` is 4 or 8. Every node's logits.
    /// Commits what is pending first, as a round does.
    pub fn lanes_verify(&mut self, gpu: &Gpu, trees: &[(usize, usize, &Df2DraftTree)]) -> Result<Vec<Vec<f32>>> {
        self.flush_lanes(gpu)?;
        for &(lane, ..) in trees {
            if let Err(why) = self.room_for_pass(gpu, lane)? {
                bail!("lane {lane} has no room: {why:?}");
            }
        }
        let mut first = 0;
        let parts: Vec<Part> = trees
            .iter()
            .map(|&(lane, width, tree)| {
                first += width;
                Part { lane, first: first - width, width, tree }
            })
            .collect();
        self.pass_for_lanes(gpu, &parts)?;
        let vocab = self.cfg.vocab_size as usize;
        let mut out = Vec::new();
        for p in &parts {
            let mut v = vec![0.0f32; p.tree.tokens.len() * vocab];
            gpu.read_buf_at(&self.keep[self.i_logits], (p.first * vocab * 4) as u64, bytemuck::cast_slice_mut(&mut v))?;
            out.push(v);
            let lane = self.lanes.as_mut().unwrap().lanes[p.lane].as_mut().unwrap();
            lane.pending = Some(Pending { first: p.first, width: p.width, n: 0, path: None, start: lane.toks.len() as u32 });
        }
        Ok(out)
    }

    /// What an error in the middle of a round does.
    pub fn lanes_abort(&mut self) {
        self.drop_lanes();
    }

    /// Accept the nodes `path` (the root, then each a child of the one before) of what `lanes_verify` checked last.
    pub fn lane_keep(&mut self, lane: usize, tree: &Df2DraftTree, path: &[usize]) {
        let lane = self.lanes.as_mut().unwrap().lanes[lane].as_mut().unwrap();
        let p = lane.pending.as_mut().unwrap();
        let pack = path.iter().zip(0..).fold(0, |p, (&node, i)| p | (node as u32) << (4 * i));
        (p.n, p.path) = (path.len(), (!tree.is_linear).then_some(pack));
        lane.toks.extend(path.iter().map(|&node| tree.tokens[node]));
    }

    /// The state of a lane, or of the live conversation, after `len` tokens: every part that the next token reads. Commits
    /// what is pending first.
    pub fn conversation_state(&mut self, gpu: &Gpu, lane: Option<usize>, len: usize) -> Result<Vec<(&'static str, Vec<u8>)>> {
        self.flush_lanes(gpu)?;
        let own = lane.map(|i| &self.lanes.as_ref().unwrap().bufs[i]);
        let bank = lane.map(|i| &self.attn_banks[self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap().bank]);
        let k = |i: usize| &self.keep[i];
        let (kv, pool, cap) = bank.map_or((k(self.i_kv_cache), k(self.i_idx_pool), self.ctx_rows()), |b| (&b.kv, &b.pool, b.cap));
        let key = self.cfg.idx_head_dim as usize * 2;
        let kv_row = self.kv_token_bytes as usize;
        let mut out = Vec::new();
        let mut read = |name, buf: &Buf, spans: Vec<(usize, usize)>| -> Result<()> {
            let mut v = vec![0u8; spans.iter().map(|s| s.1).sum()];
            let mut at = 0;
            for (off, n) in spans {
                gpu.read_buf_at(buf, off as u64, &mut v[at..at + n])?;
                at += n;
            }
            out.push((name, v));
            Ok(())
        };
        read("recurrent", own.map_or(k(self.i_gdn_state), |o| &o.gdn_state), vec![(0, self.gdn_state_bytes)])?;
        read("conv", own.map_or(k(self.i_gdn_conv), |o| &o.gdn_conv), vec![(0, self.gdn_conv_bytes)])?;
        read("ple conv", own.map_or(k(self.i_ple_conv), |o| &o.ple_conv), vec![(0, self.ple_conv_bytes)])?;
        let layers = 0..self.n_qsa_total;
        read("kv", kv, layers.clone().map(|l| (l * cap * kv_row, len * kv_row)).collect())?;
        read("index pool", pool, layers.clone().map(|l| (l * (cap / 4) * key, len / 4 * key)).collect())?;
        let tail = (len & !3) & 4095;
        read("index ring", own.map_or(k(self.i_idx_raw), |o| &o.idx_raw), layers.map(|l| ((l * 4096 + tail) * key, len % 4 * key)).collect())?;
        if let Some(df2) = &self.dflash2 {
            let rings = gpu.alloc_readback(df2.kv_snapshot_bytes())?;
            let mut items = Vec::new();
            match lane {
                Some(i) => df2.append_lane_save(i, &rings, &mut items),
                None => df2.append_save_kv_items(&rings, &mut items),
            }
            gpu.run_items(&items, 1)?;
            read("drafter rings", &rings, vec![(0, rings.size as usize)])?;
            gpu.allocated.fetch_sub(rings.size, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::share_rows;

    #[test]
    fn share_rows_packs_8_4_4_inside_16_rows() {
        // 3 lanes: lane 0 has modest extra rows (gain = (0.18 - ROW) + (0.15 - ROW) = 0.05),
        // which should widen to 8+4+4 = 16 rows (staying inside FRAGS=1) rather than 4+4+4 = 12.
        let l0 = [0.85, 0.60, 0.35, 0.18, 0.15, 0.10, 0.05];
        let l1 = [0.75, 0.50, 0.25, 0.10, 0.05, 0.02, 0.01];
        let l2 = [0.70, 0.45, 0.22, 0.08, 0.04, 0.02, 0.01];
        let rows = share_rows(&[&l0, &l1, &l2], false);
        assert!(rows[0] > 4, "best of 3 lanes should widen into free FRAGS=1 rows, got {rows:?}");
        assert_eq!(rows[1], 4);
        assert_eq!(rows[2], 4);
        let pass_width: usize = rows.iter().map(|&r| if r > 4 { 8 } else { 4 }).sum();
        assert_eq!(pass_width, 16, "3 lanes should pack 8+4+4=16 rows, got {rows:?}");
    }

    #[test]
    fn share_rows_gates_over_16_behind_eight_over16() {
        // 3 lanes: lane 0 and lane 1 both want >4 rows, but lane 1's extra gain (~0.52) is below EIGHT_OVER16 (0.85).
        // Lane 0 widens (16 <= 16), lane 1 stays at 4 (20 > 16 gated).
        let l0 = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50];
        let l1 = [0.85, 0.70, 0.55, 0.35, 0.30, 0.25, 0.20];
        let l2 = [0.60, 0.40, 0.20, 0.10, 0.05, 0.02, 0.01];
        let rows = share_rows(&[&l0, &l1, &l2], false);
        assert!(rows[0] > 4, "first lane should widen to 8, got {rows:?}");
        assert_eq!(rows[1], 4, "second lane must stay gated by EIGHT_OVER16, got {rows:?}");
        assert_eq!(rows[2], 4);

        // When lane 1 also has very high confidence (e.g. copy burst, gain > 0.85), crossing 16 is allowed.
        let l1_burst = [0.99, 0.98, 0.97, 0.95, 0.92, 0.90, 0.88];
        let rows_burst = share_rows(&[&l0, &l1_burst, &l2], false);
        assert!(rows_burst[0] > 4 && rows_burst[1] > 4, "high-gain burst should cross 16, got {rows_burst:?}");
        assert_eq!(rows_burst[2], 4);
    }

    #[test]
    fn share_rows_two_lanes_pack_8_8_and_four_lanes_gate_at_16() {
        // 2 lanes: base_rows = 8, widening both reaches 16 (still FRAGS=1).
        let a = [0.80, 0.55, 0.30, 0.22, 0.17, 0.05, 0.02];
        let b = [0.78, 0.52, 0.28, 0.20, 0.17, 0.05, 0.02];
        let r2 = share_rows(&[&a, &b], false);
        assert!(r2[0] > 4 && r2[1] > 4, "2 lanes should pack 8+8=16, got {r2:?}");

        // 4 lanes: base_rows = 16, even the first widening crosses 16 (20 > 16) -> gated by EIGHT_OVER16.
        let c = [0.85, 0.70, 0.55, 0.35, 0.30, 0.25, 0.20];
        let d = [0.50, 0.30, 0.20, 0.05, 0.02, 0.01, 0.01];
        let r4 = share_rows(&[&c, &a, &b, &d], false);
        assert_eq!(r4, vec![4, 4, 4, 4], "4 lanes with modest gain should stay 4+4+4+4=16, got {r4:?}");
    }

    #[test]
    fn share_rows_verify_all_widens_all_lanes() {
        let low = [0.01; 7];
        let r3 = share_rows(&[&low, &low, &low], true);
        assert_eq!(r3, vec![8, 8, 8]);
    }
}
