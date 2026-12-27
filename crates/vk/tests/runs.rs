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
