//! Qwen4 speculative decoding, the parts that need no GPU: the decode log, step costs, and when and how far to draft.

use std::fmt;
use std::path::Path;
use std::time::Instant;

/// Where decode time goes. Every moment between two [`DecodeLog::lap`] calls is booked to one phase, so the phases add
/// up to the decode wall time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Drafting, including the previous step's state commit when both go to the GPU in one submission.
    Draft,
    /// The target pass over this many tokens (padded to a recorded width), including reading its logits.
    Verify(usize),
    /// Host sampling and acceptance.
    Sample,
    /// State commits that were submitted on their own.
    Commit,
    /// Prompt lookup, token callbacks, shortlist upkeep.
    Other,
}

/// Steps by verified width: 1, 2, up to 4, up to 8, up to 16, wider.
const WIDTHS: [&str; 6] = ["1", "2", "4", "8", "16", "wide"];

pub(crate) fn width_class(rows: usize) -> usize {
    match rows {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        _ => 5,
    }
}

/// Counts every decode step, unlike `SpecStats::rounds`, which leaves out plain steps when a drafter is loaded.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeLog {
    mark: Option<Instant>,
    verify: [f64; 6],
    draft: f64,
    sample: f64,
    commit: f64,
    other: f64,
    steps: [usize; 6],
    tokens: [usize; 6],
    pub drafts: usize,
    /// Drafts of which no token was verified.
    pub dropped: usize,
}

impl DecodeLog {
    pub fn start(&mut self) {
        self.mark = Some(Instant::now());
    }

    /// Book the time since the last lap to `phase`.
    pub fn lap(&mut self, phase: Phase) {
        let now = Instant::now();
        let secs = self.mark.replace(now).map_or(0.0, |m| (now - m).as_secs_f64());
        match phase {
            Phase::Draft => self.draft += secs,
            Phase::Verify(rows) => self.verify[width_class(rows)] += secs,
            Phase::Sample => self.sample += secs,
            Phase::Commit => self.commit += secs,
            Phase::Other => self.other += secs,
        }
    }

    /// Count one step that verified `rows` tokens and advanced the text by `tokens`.
    pub fn step(&mut self, rows: usize, tokens: usize) {
        self.steps[width_class(rows)] += 1;
        self.tokens[width_class(rows)] += tokens;
    }

    pub fn total_steps(&self) -> usize {
        self.steps.iter().sum()
    }

    pub fn total_tokens(&self) -> usize {
        self.tokens.iter().sum()
    }

    pub fn wall_secs(&self) -> f64 {
        self.verify.iter().sum::<f64>() + self.draft + self.sample + self.commit + self.other
    }
}

impl fmt::Display for DecodeLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (steps, tokens, wall) = (self.total_steps().max(1) as f64, self.total_tokens(), self.wall_secs());
        write!(
            f,
            "{tokens} tok in {wall:.3}s = {:.1} tok/s, {} steps, {:.3} tok/step, {:.2} ms/step |",
            tokens as f64 / wall.max(1e-9), self.total_steps(), tokens as f64 / steps, 1e3 * wall / steps
        )?;
        for (i, name) in WIDTHS.iter().enumerate().filter(|&(i, _)| self.steps[i] > 0) {
            let n = self.steps[i] as f64;
            write!(f, " M={name}: {}x{:.2}ms {:.2}tok", self.steps[i], 1e3 * self.verify[i] / n, self.tokens[i] as f64 / n)?;
        }
        write!(
            f,
            " | drafts {} ({} dropped) | verify {:.3}s draft {:.3}s sample {:.3}s commit {:.3}s other {:.3}s",
            self.drafts, self.dropped, self.verify.iter().sum::<f64>(), self.draft, self.sample, self.commit, self.other
        )
    }
}

/// What each part of a decode step costs, in ms (only the ratios matter to [`DraftPolicy`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCosts {
    /// One plain M=1 step.
    pub plain: f32,
    /// One DFlash-2 draft.
    pub draft: f32,
    /// Verifying up to 2, 4, 8 and 16 rows, with the state commit that follows.
    pub verify: [f32; 4],
}

impl StepCosts {
    /// For devices nobody timed. Relative to a whole one-draft round, of which the draft is taken to be a fifth. A plain
    /// step counts as no cheaper than verifying one draft, so a finished draft is always used.
    pub fn untimed(fast_wide_verify: bool) -> Self {
        let (m4, m8, m16) = if fast_wide_verify { (1.24, 1.72, 2.12) } else { (1.34, 1.85, 2.60) };
        Self { plain: 0.85, draft: 0.2, verify: [0.8, m4 - 0.2, m8 - 0.2, m16 - 0.2] }
    }

    /// The target pass that checks `k` drafts.
    pub fn target(&self, k: usize) -> f32 {
        match k {
            0 => self.plain,
            1 => self.verify[0],
            2..=3 => self.verify[1],
            4..=7 => self.verify[2],
            _ => self.verify[3],
        }
    }

    fn values(&self) -> [f32; 6] {
        [self.plain, self.draft, self.verify[0], self.verify[1], self.verify[2], self.verify[3]]
    }

    /// `None` for numbers no timing can produce.
    pub fn from_values(v: [f32; 6]) -> Option<Self> {
        let ok = v.iter().all(|x| x.is_finite() && *x > 0.0 && *x < 1e5) && v[2] <= v[3] && v[3] <= v[4] && v[4] <= v[5];
        ok.then_some(Self { plain: v[0], draft: v[1], verify: [v[2], v[3], v[4], v[5]] })
    }

    /// Five-number legacy format (M=2, 4, 8 only): extrapolates M=16 at 1.26× M=8.
    pub fn from_values_5(v: [f32; 5]) -> Option<Self> {
        let v16 = (v[4] * 1.26).min(9.9e4);
        Self::from_values([v[0], v[1], v[2], v[3], v[4], v16])
    }
}

/// Step costs at T = 0 and at T > 0, where every verified row's logits are also read back and sampled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostTable {
    pub greedy: StepCosts,
    pub sampled: StepCosts,
}

impl CostTable {
    /// Five or six numbers for both modes, or 10 or 12 for T = 0 and then T > 0, separated by commas or spaces.
    pub fn parse(s: &str) -> Option<Self> {
        let v: Vec<f32> =
            s.split([',', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().ok()).collect::<Option<_>>()?;
        let at5 = |i: usize| StepCosts::from_values_5(v.get(i..i + 5)?.try_into().ok()?);
        let at6 = |i: usize| StepCosts::from_values(v.get(i..i + 6)?.try_into().ok()?);
        match v.len() {
            5 => Some(Self { greedy: at5(0)?, sampled: at5(0)? }),
            6 => Some(Self { greedy: at6(0)?, sampled: at6(0)? }),
            10 => Some(Self { greedy: at5(0)?, sampled: at5(5)? }),
            12 => Some(Self { greedy: at6(0)?, sampled: at6(6)? }),
            _ => None,
        }
    }

    /// The timing saved under `key` in `file`.
    pub fn load(file: &Path, key: &str) -> Option<Self> {
        let text = std::fs::read_to_string(file).ok()?;
        text.lines().rev().find_map(|l| Self::parse(l.strip_prefix(key)?.strip_prefix(' ')?))
    }

    /// Save under `key`, replacing an older timing and keeping the newest `SAVED` configurations.
    pub fn save(&self, file: &Path, key: &str) -> std::io::Result<()> {
        const SAVED: usize = 32;
        let old = std::fs::read_to_string(file).unwrap_or_default();
        let mut lines: Vec<String> = old.lines().filter(|l| l.split(' ').next() != Some(key)).map(str::to_string).collect();
        lines.push(format!("{key} {self}"));
        let text = lines[lines.len().saturating_sub(SAVED)..].join("\n") + "\n";
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = file.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, file)
    }
}

impl fmt::Display for CostTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v: Vec<String> =
            self.greedy.values().iter().chain(&self.sampled.values()).map(|x| format!("{x:.3}")).collect();
        f.write_str(&v.join(","))
    }
}

/// Median of five timings of each of `N` kinds of step; `run(kind)` performs one and returns its time.
///
/// The kinds take turns. One after the other, a moment of other work on the GPU could cover all five timings of one kind
/// and make it look dear next to the rest, and the saved table would then hold drafting back on every later load.
pub fn median_times<const N: usize>(mut run: impl FnMut(usize) -> anyhow::Result<f32>) -> anyhow::Result<[f32; N]> {
    let mut ms = [[0.0f32; 5]; N];
    for round in 0..5 {
        for kind in 0..N {
            ms[kind][round] = run(kind)?;
        }
    }
    Ok(ms.map(|mut t| {
        t.sort_by(f32::total_cmp);
        t[2]
    }))
}

/// Names one configuration in the file of saved timings: this build, macOS, the given files, the `LUNATIC_*`/`QWEN4_*`
/// settings and `rest`. A change to any of them means timing again.
pub fn cost_key(files: &[Option<&Path>], rest: &str) -> String {
    fn stamp(p: &Path) -> String {
        let m = p.metadata().ok();
        let modified = m.as_ref().and_then(|m| m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
        format!("{} {:?} {modified:?}\n", p.display(), m.map(|m| m.len()))
    }
    let mut id = format!("{rest}\n");
    if let Ok(exe) = std::env::current_exe() {
        id += &stamp(&exe);
    }
    id += &std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").unwrap_or_default();
    files.iter().flatten().for_each(|f| id += &stamp(f));
    let mut vars: Vec<String> = std::env::vars_os()
        .map(|(k, v)| format!("{}={}\n", k.to_string_lossy(), v.to_string_lossy()))
        .filter(|kv| kv.starts_with("LUNATIC_") || kv.starts_with("QWEN4_"))
        .filter(|kv| !kv.starts_with("LUNATIC_SPEC_COSTS=") && !kv.starts_with("LUNATIC_LOG_SPEC="))
        .collect();
    vars.sort();
    id += &vars.concat();
    let hash = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    format!("{hash:016x}")
}

/// Decides, for one request, whether to draft and how many drafts to verify.
///
/// A finished draft has been paid for, so the width is the `k` with the largest `tokens(k) - rate * ms(k)`: time spent
/// here is time not spent producing tokens at the recent rate. Whether to draft at all is decided before paying, from
/// what recent drafts brought in. On ordinary text half of all drafts don't repay their cost, but nothing known
/// beforehand tells which, so the pause only triggers on text where drafts lose on average.
///
/// The inputs are past tokens, draft probabilities and fixed costs, never a clock. So a request repeats its decisions,
/// and since each verified row is sampled from the target without looking at the draft, no decision here can change the
/// distribution of the output.
#[derive(Clone, Debug)]
pub struct DraftPolicy {
    costs: StepCosts,
    may_pause: bool,
    /// Decayed totals behind `rate`.
    tokens: f32,
    ms: f32,
    /// What a draft brought in on average, in tokens, after its cost.
    worth: f32,
    /// Plain steps between probes while paused, else 0, and how many are left.
    pause: u32,
    plain_left: u32,
    /// Accepted and predicted drafts per round, averaged; their ratio corrects the draft probabilities.
    accepted: f32,
    predicted: f32,
}

impl DraftPolicy {
    /// The rate looks back about 20 steps: long enough to average over rounds, short enough to follow the text.
    const RATE_DECAY: f32 = 0.95;
    /// About 32 drafts. A single draft's worth says next to nothing about the next one.
    const WORTH_STEP: f32 = 1.0 / 32.0;
    const PAUSE: u32 = 4;
    /// At most 1 draft per 32 plain steps on hopeless text, which costs under 1%.
    const MAX_PAUSE: u32 = 32;

    /// `timed` costs may pause drafting; with guessed ones that could lose speed, so drafting never stops.
    pub fn new(costs: StepCosts, timed: bool) -> Self {
        let tokens = 1.0 / (1.0 - Self::RATE_DECAY);
        Self {
            costs,
            may_pause: timed,
            tokens,
            // A modest first guess: 1.4 times plain decoding.
            ms: tokens * costs.plain / 1.4,
            worth: 1.0,
            pause: 0,
            plain_left: 0,
            accepted: 2.2,
            predicted: 2.2,
        }
    }

    pub fn want_draft(&self) -> bool {
        self.plain_left == 0
    }

    /// Correction for a drafter that is right more or less often on this text than its probabilities say. It is far
    /// too sure of itself outside English and code.
    pub fn logit_bias(&self) -> f32 {
        (self.accepted / self.predicted.max(0.25)).ln().clamp(-2.0, 0.5)
    }

    /// How many drafts to verify, given the probability `reach[i]` that draft `i` is reached and accepted.
    pub fn width(&self, reach: &[f32]) -> usize {
        let rate = self.tokens / self.ms;
        let plain = 1.0 - rate * self.costs.target(0);
        let (mut best, mut best_k, mut tokens) = (plain, 0, 1.0);
        for (i, p) in reach.iter().enumerate() {
            tokens += p;
            let value = tokens - rate * self.costs.target(i + 1);
            if value >= best {
                (best, best_k) = (value, i + 1);
            }
        }
        best_k
    }

    /// Book a finished step: `k` drafts verified, `tokens` produced. `predicted` is the acceptance the drafter's own
    /// probabilities promised for those `k`.
    pub fn stepped(&mut self, drafted: bool, k: usize, tokens: usize, predicted: Option<f32>) {
        if !drafted && k == 0 {
            self.plain_left = self.plain_left.saturating_sub(1);
        }
        if k > 15 {
            return; // a wide lookup burst, which has no fixed cost
        }
        let ms = self.costs.target(k) + if drafted { self.costs.draft } else { 0.0 };
        if drafted && self.may_pause {
            // Against a plain step, with time valued at the recent rate.
            let worth = tokens as f32 - 1.0 - self.tokens / self.ms * (ms - self.costs.plain);
            self.worth += Self::WORTH_STEP * (worth - self.worth);
            if self.pause > 0 {
                // This was a probe. One that pays resumes drafting at once.
                self.pause = if worth > 0.0 { 0 } else { (2 * self.pause).min(Self::MAX_PAUSE) };
                if self.pause == 0 {
                    self.worth = self.worth.max(0.25);
                }
            } else if self.worth < 0.0 {
                self.pause = Self::PAUSE;
            }
            self.plain_left = self.pause;
        }
        self.tokens = Self::RATE_DECAY * self.tokens + tokens as f32;
        self.ms = Self::RATE_DECAY * self.ms + ms;
        if let Some(p) = predicted.filter(|_| k > 0) {
            self.accepted = 0.93 * self.accepted + 0.07 * (tokens as f32 - 1.0);
            self.predicted = 0.93 * self.predicted + 0.07 * p.max(0.1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M5: StepCosts = StepCosts { plain: 15.0, draft: 4.0, verify: [19.0, 24.5, 36.0, 45.36] };

    /// Runs `steps` steps where every draft has this probability per token and `accept` of them hold.
    fn drafts_in(policy: &mut DraftPolicy, steps: usize, p: f32, accept: usize) -> usize {
        let mut n = 0;
        for _ in 0..steps {
            let drafted = policy.want_draft();
            let mut k = 0;
            if drafted {
                n += 1;
                let reach: Vec<f32> = (1..=7).map(|i| p.powi(i)).collect();
                k = policy.width(&reach);
            }
            policy.stepped(drafted, k, 1 + accept.min(k), None);
        }
        n
    }

    #[test]
    fn width_treats_the_draft_as_spent() {
        // At 1.4 tokens per 15 ms, one draft is worth verifying when p > 1.4 * (19 - 15) / 15 = 0.373.
        assert_eq!(DraftPolicy::new(M5, true).width(&[0.38]), 1);
        assert_eq!(DraftPolicy::new(M5, true).width(&[0.37]), 0);
        // Sure drafts fill the widest pass, and a bucket that is paid for is filled.
        assert_eq!(DraftPolicy::new(M5, true).width(&[1.0; 7]), 7);
        assert_eq!(DraftPolicy::new(M5, true).width(&[1.0; 15]), 15);
        assert_eq!(DraftPolicy::new(M5, true).width(&[0.95, 0.9, 0.01]), 3);
        assert_eq!(DraftPolicy::new(M5, true).width(&[]), 0);
    }

    #[test]
    fn pauses_only_where_drafts_never_pay_and_recovers() {
        let mut good = DraftPolicy::new(M5, true);
        assert_eq!(drafts_in(&mut good, 500, 0.95, 6), 500);
        let mut p = DraftPolicy::new(M5, true);
        drafts_in(&mut p, 300, 0.05, 0);
        let probes = drafts_in(&mut p, 330, 0.05, 0);
        assert!((8..=12).contains(&probes), "{probes} drafts in 330 hopeless steps");
        // Within one probe interval of the text turning predictable, every step drafts again.
        assert!(drafts_in(&mut p, 33, 0.95, 6) >= 1);
        assert_eq!(drafts_in(&mut p, 100, 0.95, 6), 100);
        // Guessed costs never stop drafting, nor discard a draft.
        let mut guess = DraftPolicy::new(StepCosts::untimed(false), false);
        assert_eq!(drafts_in(&mut guess, 300, 0.05, 0), 300);
        assert!(guess.width(&[0.05]) >= 1);
    }

    /// The table is saved for good, so other work on the GPU for a moment must not make one kind of step look dear.
    #[test]
    fn a_short_load_leaves_the_timings_alone() {
        const QUIET: [f32; 6] = [14.7, 2.7, 19.1, 24.3, 6.0, 32.6];
        for start in (0..500).step_by(5) {
            let load = start as f32..start as f32 + 150.0;
            let mut clock = 0.0;
            let got = median_times::<6>(|kind| {
                let ms = QUIET[kind] * if load.contains(&clock) { 2.0 } else { 1.0 };
                clock += ms;
                Ok(ms)
            });
            assert_eq!(got.unwrap(), QUIET, "150 ms of load from {start} ms on");
        }
    }

    /// Whatever parses, however absurd: a width within the drafts, and drafting that always comes back.
    #[test]
    fn no_cost_table_breaks_the_policy() {
        let mut rng = crate::sample::Rng::new(7);
        for _ in 0..3000 {
            let mut v = [0.0f32; 6].map(|_| 10f32.powf(rng.next_f64() as f32 * 48.0 - 43.5));
            v[2..].sort_by(f32::total_cmp);
            let Some(costs) = StepCosts::from_values(v) else { continue };
            let mut p = DraftPolicy::new(costs, true);
            let mut paused = 0;
            for _ in 0..400 {
                let drafted = p.want_draft();
                let reach: Vec<f32> = (1..=15).map(|i| (rng.next_f64() as f32).powi(i)).collect();
                let k = if drafted { p.width(&reach) } else { 0 };
                assert!(k <= 15);
                p.stepped(drafted, k, 1 + (rng.next_f64() * (k + 1) as f64) as usize, drafted.then_some(1.0));
                paused = if drafted { 0 } else { paused + 1 };
                assert!(paused <= DraftPolicy::MAX_PAUSE, "{v:?} stopped drafting");
                assert!(p.logit_bias().is_finite());
            }
        }
    }

    #[test]
    fn costs_round_trip_and_reject_nonsense() {
        let t = CostTable::parse("15,4,19,24.5,36").unwrap();
        assert_eq!((t.greedy, t.sampled), (M5, M5));
        assert_eq!(CostTable::parse(&t.to_string()), Some(t));
        let t6 = CostTable::parse("15,4,19,24.5,36,45.36").unwrap();
        assert_eq!(t6, t);
        for bad in ["", "1,2,3", "15,4,19,24.5,NaN", "15,4,19,24.5,-36", "15,4,40,24.5,36", "15,4,19,24.5,36,30", "15,4,19,24.5,x"] {
            assert_eq!(CostTable::parse(bad), None, "{bad:?}");
        }
        let dir = std::env::temp_dir().join(format!("lunatic-costs-{}", std::process::id()));
        let file = dir.join("c.txt");
        assert_eq!(CostTable::load(&file, "a"), None);
        t.save(&file, "a").unwrap();
        let u = CostTable::parse("10,3,12,14,20").unwrap();
        u.save(&file, "b").unwrap();
        u.save(&file, "a").unwrap();
        assert_eq!((CostTable::load(&file, "a"), CostTable::load(&file, "b")), (Some(u), Some(u)));
        assert_eq!(std::fs::read_to_string(&file).unwrap().lines().count(), 2);
        std::fs::write(&file, "a garbage\n").unwrap();
        assert_eq!(CostTable::load(&file, "a"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
