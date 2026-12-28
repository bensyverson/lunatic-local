#![cfg(target_os = "macos")]
//! `Gpu::submit_runs`: parts of several recordings in one command buffer.
use std::sync::Mutex;
use vk::{Item, Run};

static GPU_LOCK: Mutex<()> = Mutex::new(());

const WORDS: usize = 1 << 18;
const BYTES: u64 = WORDS as u64 * 4;

#[test]
fn runs_execute_the_chosen_steps_in_order() -> anyhow::Result<()> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [pre_buf, cpu_buf, dst_buf] = [gpu.alloc(BYTES)?, gpu.alloc(BYTES)?, gpu.alloc(BYTES)?];
    let pre_cmd = gpu.record_items(&[
        Item::Fill(&pre_buf, 0, BYTES, 0x0102_0304, true),
        Item::Fill(&pre_buf, 0, BYTES, 0x0506_0708, true),
    ])?;
    let post_cmd = gpu.record_items(&[Item::Copy(&cpu_buf, 0, &dst_buf, 0, BYTES)])?;

    let read = |buf: &vk::Buf| -> anyhow::Result<Vec<u32>> {
        let mut v = vec![0u32; WORDS];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };

    // 1. Verify `post_cmd` waits on the shared event until `between` finishes writing `cpu_buf`,
    //    and observes every written word across repeated rounds.
    let zero = vec![0u32; WORDS];
    for round in 0u32..16 {
        let sentinel = 0xDEAD_0000u32 | round;
        let payload = vec![sentinel; WORDS];
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&zero))?;
        let secs = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
            if round % 4 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(400));
            }
            gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload))?;
            Ok(())
        })?;
        assert!(secs > 0.0, "round {round}: submit_runs_gated must report positive elapsed seconds, got secs={secs} (metal4={})", gpu.has_metal4());
        assert!(read(&dst_buf)?.iter().all(|&v| v == sentinel), "round {round}: post_cmd missed CPU write");
        assert!(read(&pre_buf)?.iter().all(|&v| v == 0x0506_0708), "round {round}: pre_cmd did not run");
    }

    // 2. Verify empty-pre and empty-post edge cases work cleanly.
    let payload_empty = vec![0xCAFE_BABEu32; WORDS];
    gpu.submit_runs_gated(&[], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload_empty))
    })?;
    assert!(read(&dst_buf)?.iter().all(|&v| v == 0xCAFE_BABE));

    // 3. Verify returning `Err` from `between` still signals the gate, drains the GPU without hanging,
    //    and leaves the queue healthy for subsequent commands.
    let err_res = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        anyhow::bail!("simulated PLE I/O error")
    });
    assert!(err_res.is_err());

    let after = vec![0x1357_9BDFu32; WORDS];
    gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&after))?;
    gpu.submit_runs(&[Run::whole(&post_cmd)])?;
    assert!(read(&dst_buf)?.iter().all(|&v| v == 0x1357_9BDF));
    Ok(())
}
