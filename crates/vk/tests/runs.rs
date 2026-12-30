#![cfg(target_os = "macos")]
//! `Gpu::submit_runs`: parts of several recordings in one command buffer.
use vk::{Item, Run};

const WORDS: usize = 1 << 18;
const BYTES: u64 = WORDS as u64 * 4;

#[test]
fn runs_execute_the_chosen_steps_in_order() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [a, b, c] = [gpu.alloc(BYTES)?, gpu.alloc(BYTES)?, gpu.alloc(BYTES)?];
    // Values whose bytes differ make a fill a compute dispatch, which only its barrier orders.
    let fills = gpu.record_items(&[
        Item::Fill(&a, 0, BYTES, 0x0102_0304, true),
        Item::Fill(&a, 0, BYTES, 0x0506_0708, true),
        Item::Fill(&b, 0, BYTES, 0x1112_1314, true),
    ])?;
    let copies = gpu.record_items(&[Item::Copy(&a, 0, &c, 0, BYTES), Item::Copy(&b, 0, &c, 0, BYTES / 2)])?;
    assert_eq!((fills.n_steps(), copies.n_steps()), (3, 2));
    let read = |buf: &vk::Buf| -> anyhow::Result<Vec<u32>> {
        let mut v = vec![0u32; WORDS];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };
    let run = |cmd, first, count| Run { cmd, first, count, barrier: true };

    for _ in 0..20 {
        // The second fill first, then the first one, whose recording says it needs no barrier.
        gpu.submit_runs(&[run(&fills, 1, 1), run(&fills, 0, 1), run(&copies, 0, 1)])?;
        assert!(read(&c)?.iter().all(|&v| v == 0x0102_0304));

        let ticket = gpu.submit_runs_async(&[run(&copies, 1, 0), run(&fills, 1, 2), Run::whole(&copies)])?;
        gpu.wait_cmd(ticket)?;
        let got = read(&c)?;
        assert!(got[..WORDS / 2].iter().all(|&v| v == 0x1112_1314));
        assert!(got[WORDS / 2..].iter().all(|&v| v == 0x0506_0708));
    }

    gpu.submit_runs(&[])?;
    assert!(gpu.submit_runs(&[run(&fills, 2, 2)]).is_err());
    assert!(gpu.submit_runs(&[run(&fills, 4, 1)]).is_err());
    assert!(gpu.submit_runs(&[run(&fills, 4, 0)]).is_err());
    // A barrier on an empty run must carry to the following non-empty run.
    for _ in 0..20 {
        gpu.submit_runs(&[
            Run { cmd: &fills, first: 1, count: 1, barrier: true },
            Run { cmd: &fills, first: 0, count: 0, barrier: true },
            Run { cmd: &fills, first: 0, count: 1, barrier: false },
            run(&copies, 0, 1),
        ])?;
        assert!(read(&c)?.iter().all(|&v| v == 0x0102_0304));
    }
    // A recording still runs whole after parts of it did.
    gpu.submit_recorded(&fills)?;
    assert!(read(&a)?.iter().all(|&v| v == 0x0506_0708));
    Ok(())
}

#[test]
fn submit_runs_gated_makes_between_writes_visible_and_handles_errors() -> anyhow::Result<()> {
    // Runs concurrently with `runs_execute_the_chosen_steps_in_order` on the shared singleton `Gpu`
    // with NO external mutex, proving `gate_mu` prevents cross-thread stealing or AB-BA deadlock.
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [pre_buf, cpu_buf, dst_pre, dst_cpu] = [
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
    ];
    let pre_cmd = gpu.record_items(&[
        Item::Fill(&pre_buf, 0, BYTES, 0x0102_0304, true),
        Item::Fill(&pre_buf, 0, BYTES, 0x0506_0708, true),
    ])?;
    // `post_cmd` consumes BOTH `pre_buf` (GPU->GPU visibility across cb1->cb2) and `cpu_buf` (CPU->GPU visibility).
    let post_cmd = gpu.record_items(&[
        Item::Copy(&pre_buf, 0, &dst_pre, 0, BYTES),
        Item::Copy(&cpu_buf, 0, &dst_cpu, 0, BYTES),
    ])?;

    let read = |buf: &vk::Buf| -> anyhow::Result<Vec<u32>> {
        let mut v = vec![0u32; WORDS];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };

    // 1. Verify `post_cmd` waits on the shared event until `between` finishes writing `cpu_buf`,
    //    observes both `pre_cmd`'s GPU output and `between`'s CPU writes, and reports positive elapsed time.
    let zero = vec![0u32; WORDS];
    for round in 0u32..16 {
        let sentinel = 0xDEAD_0000u32 | round;
        let payload = vec![sentinel; WORDS];
        gpu.write_buf(&pre_buf, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&dst_pre, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&dst_cpu, bytemuck::cast_slice(&zero))?;
        let secs = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
            if round % 4 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(400));
            }
            gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload))?;
            // Allocating and dropping a buffer inside `between` must not AB-BA deadlock with concurrent submitters.
            let _tmp = gpu.alloc(4096)?;
            Ok(())
        })?;
        assert!(secs > 0.0, "round {round}: submit_runs_gated must report positive elapsed seconds, got secs={secs} (metal4={})", gpu.has_metal4());
        assert!(read(&dst_pre)?.iter().all(|&v| v == 0x0506_0708), "round {round}: post_cmd missed pre_cmd GPU output");
        assert!(read(&dst_cpu)?.iter().all(|&v| v == sentinel), "round {round}: post_cmd missed CPU write");
    }

    // 2. Verify empty-pre and empty-post edge cases work cleanly.
    let payload_empty = vec![0xCAFE_BABEu32; WORDS];
    gpu.submit_runs_gated(&[], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload_empty))
    })?;
    assert!(read(&dst_cpu)?.iter().all(|&v| v == 0xCAFE_BABE));

    gpu.write_buf(&pre_buf, bytemuck::cast_slice(&zero))?;
    let mut ran_between = false;
    let s_pre_only = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[], || -> anyhow::Result<()> {
        ran_between = true;
        Ok(())
    })?;
    assert!(ran_between && s_pre_only > 0.0);
    assert!(read(&pre_buf)?.iter().all(|&v| v == 0x0506_0708));

    // 3. Verify returning `Err` from `between` signals, drains cleanly, and leaves the queue healthy.
    let err_res = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        anyhow::bail!("simulated PLE I/O error")
    });
    assert!(err_res.is_err());

    // 4. Verify re-entrant GPU submission inside `between` returns `Err` cleanly instead of self-deadlocking.
    let reentrant = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        let inner = gpu.submit_runs(&[Run::whole(&pre_cmd)]);
        assert!(inner.is_err(), "re-entrant submit_runs inside between must fail fast");
        Ok(())
    });
    assert!(reentrant.is_ok());

    // 5. Verify panic unwind inside `between` still signals and drains without hanging the queue.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
            panic!("simulated between panic")
        });
    }));
    assert!(panicked.is_err());

    // Queue remains healthy after error, re-entrancy rejection, and panic unwind.
    let after = vec![0x1357_9BDFu32; WORDS];
    gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&after))?;
    gpu.submit_runs(&[Run::whole(&post_cmd)])?;
    assert!(read(&dst_cpu)?.iter().all(|&v| v == 0x1357_9BDF));
    Ok(())
}

#[test]
fn chained_async_wait_returns_before_tail_completes() -> anyhow::Result<()> {
    use std::time::{Duration, Instant};

    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };

    const DELAY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Push {
    uint iters;
    uint add_val;
};
kernel void main0(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant Push& pc [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint acc = src[tid];
    for (uint i = 0; i < pc.iters; ++i) {
        acc = acc * 1664525u + 1013904223u;
    }
    dst[tid] = acc + pc.add_val;
}
"#;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Push {
        iters: u32,
        add_val: u32,
    }
    fn cpu_lcg(mut x: u32, iters: u32, add_val: u32) -> u32 {
        for _ in 0..iters {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        }
        x.wrapping_add(add_val)
    }

    let seed_buf = gpu.alloc(16)?;
    let mid_buf = gpu.alloc(16)?;
    let out_buf = gpu.alloc(16)?;
    let fast_pipe = gpu.native_pipe(DELAY_MSL, &[&seed_buf, &mid_buf], 8, 1)?;
    let slow_pipe = gpu.native_pipe(DELAY_MSL, &[&mid_buf, &out_buf], 8, 1)?;

    // Calibrate the slow tail kernel so it runs ~45 ms on this GPU.
    let probe_iters = 1_000_000u32;
    gpu.write_buf(&mid_buf, bytemuck::cast_slice(&[7u32; 4]))?;
    let probe_pc = Push { iters: probe_iters, add_val: 0 };
    let _ = gpu.run(&slow_pipe, bytemuck::bytes_of(&probe_pc), 1, 1)?;
    let probe_secs = gpu.run(&slow_pipe, bytemuck::bytes_of(&probe_pc), 1, 1)?;
    let slow_iters = if probe_secs > 1e-6 {
        ((probe_iters as f64) * (0.045 / probe_secs)).clamp(500_000.0, 120_000_000.0) as u32
    } else {
        20_000_000
    };
    let fast_pc = Push { iters: 16, add_val: 0x11 };
    let slow_pc = Push { iters: slow_iters, add_val: 0x22 };

    let fast_cmd = gpu.record_items(&[Item::Dispatch(&fast_pipe, bytemuck::bytes_of(&fast_pc), 1)])?;
    let slow_cmd = gpu.record_items(&[Item::Dispatch(&slow_pipe, bytemuck::bytes_of(&slow_pc), 1)])?;

    // Verify calibrated slow kernel actually takes >= 20 ms so our timing separation is unambiguous.
    let sync_slow_secs = gpu.submit_runs(&[Run::whole(&slow_cmd)])?;
    assert!(
        sync_slow_secs >= 0.020,
        "calibrated slow kernel too fast ({sync_slow_secs:.4}s, iters={slow_iters})"
    );

    for round in 0u32..3 {
        let seed = 0x1000_0000u32 + round;
        gpu.write_buf(&seed_buf, bytemuck::cast_slice(&[seed, 0, 0, 0]))?;
        gpu.write_buf(&mid_buf, bytemuck::cast_slice(&[0u32; 4]))?;
        gpu.write_buf(&out_buf, bytemuck::cast_slice(&[0u32; 4]))?;

        let t0 = Instant::now();
        let tk_first = gpu.submit_runs_async(&[Run::whole(&fast_cmd)])?;
        let tk_second = gpu.submit_runs_async(&[Run::whole(&slow_cmd)])?;
        assert_ne!(tk_first, tk_second, "distinct async submissions must get distinct tickets");

        let secs_first = gpu.wait_cmd(tk_first)?;
        let after_first = t0.elapsed();

        let mut mid = [0u32; 4];
        gpu.read_buf(&mid_buf, bytemuck::cast_slice_mut(&mut mid))?;
        let expected_mid = cpu_lcg(seed, fast_pc.iters, fast_pc.add_val);
        assert_eq!(mid[0], expected_mid, "round {round}: tk_first output not visible after wait_cmd(tk_first)");

        let secs_second = gpu.wait_cmd(tk_second)?;
        let after_second = t0.elapsed();

        let mut out = [0u32; 4];
        gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut out))?;
        let expected_out = cpu_lcg(expected_mid, slow_pc.iters, slow_pc.add_val);
        assert_eq!(out[0], expected_out, "round {round}: tk_second did not observe tk_first GPU output");
        assert!(secs_first > 0.0, "round {round}: tk_first timing lost ({secs_first})");
        assert!(secs_second > 0.0, "round {round}: tk_second timing lost ({secs_second})");

        let gap = after_second.saturating_sub(after_first);
        assert!(
            gap >= Duration::from_millis(15) && after_first < after_second / 2,
            "round {round}: wait_cmd(tk_first) waited for tk_second! after_first={after_first:?} after_second={after_second:?} gap={gap:?} (metal4={})",
            gpu.has_metal4()
        );
    }

    // Ring wrap-around (> 4 concurrent tickets), per-slot dynamic push isolation, and `settle_async`.
    let mut ring_bufs = Vec::new();
    let mut ring_pipes = Vec::new();
    for _ in 0..6 {
        let b = gpu.alloc(16)?;
        gpu.write_buf(&b, bytemuck::cast_slice(&[0u32; 4]))?;
        let p = gpu.native_pipe(DELAY_MSL, &[&seed_buf, &b], 8, 1)?;
        ring_bufs.push(b);
        ring_pipes.push(p);
    }
    gpu.write_buf(&seed_buf, bytemuck::cast_slice(&[0x42u32, 0, 0, 0]))?;
    let mut tickets = Vec::new();
    for (i, pipe) in ring_pipes.iter().enumerate() {
        let pc = Push { iters: 64, add_val: 0x100 + i as u32 };
        let tk = gpu.run_items_async(&[Item::Dispatch(pipe, bytemuck::bytes_of(&pc), 1)])?;
        tickets.push(tk);
    }
    for (i, tk) in tickets.into_iter().enumerate() {
        let secs = gpu.wait_cmd(tk)?;
        assert!(secs > 0.0, "ring ticket {i} lost timing ({secs})");
        let mut got = [0u32; 4];
        gpu.read_buf(&ring_bufs[i], bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got[0], cpu_lcg(0x42, 64, 0x100 + i as u32), "ring ticket {i} push/output mismatch");
    }

    // Verify `settle_async` drains an un-waited speculative tail cleanly and preserves its cached result.
    gpu.write_buf(&seed_buf, bytemuck::cast_slice(&[0x99u32, 0, 0, 0]))?;
    gpu.write_buf(&mid_buf, bytemuck::cast_slice(&[0u32; 4]))?;
    gpu.write_buf(&out_buf, bytemuck::cast_slice(&[0u32; 4]))?;
    let tk_main = gpu.submit_runs_async(&[Run::whole(&fast_cmd)])?;
    let tk_tail = gpu.submit_runs_async(&[Run::whole(&slow_cmd)])?;
    let _ = gpu.wait_cmd(tk_main)?;
    gpu.settle_async()?;
    let mut out = [0u32; 4];
    gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut out))?;
    let expected_mid = cpu_lcg(0x99, fast_pc.iters, fast_pc.add_val);
    assert_eq!(out[0], cpu_lcg(expected_mid, slow_pc.iters, slow_pc.add_val), "settle_async did not drain tail");
    let cached_tail_secs = gpu.wait_cmd(tk_tail)?;
    assert!(cached_tail_secs > 0.0, "wait_cmd after settle_async must preserve cached tail timing");
    assert!(gpu.wait_cmd(vk::GpuCmdTicket(u64::MAX)).is_err(), "bogus future ticket must fail");

    Ok(())
}
