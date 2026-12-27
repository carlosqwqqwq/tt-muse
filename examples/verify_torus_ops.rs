//! Exclusive HW lane only. Overwrites L1 scratch and layer 0/3 KV slots 0..256.
use tt_muse::{cpu_ref::*, ondevice_attn as a, ondevice_ops::*, torus_comm as c};
use std::time::{Duration, Instant};
use tt_bare::{Device, Kernel, Memory, Tiles};

fn wave(n: usize, seed: usize) -> Vec<f32> {
    (seed..seed + n)
        .map(|i| ((i * 43 % 157) as f32 - 78.) / 64.)
        .collect()
}
fn put(d: &mut Device, m: Memory, p: usize, v: &[f32]) {
    let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    unsafe { d.write_memory(m, p, &bytes).unwrap() }
}
fn check(d: &mut Device, t: usize, p: usize, v: &[f32]) {
    let mut b = vec![0; 4 * v.len()];
    unsafe { d.read_memory(Memory::L1(t), p, &mut b).unwrap() }
    let got: Vec<_> = b
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let err = compare(v, &got).0;
    assert!(err < 3e-5, "tile {t}, L1 {p:#x}, error {err}")
}
fn run(d: &mut Device, k: Kernel, name: &str, arg: u32) {
    let mut launch = unsafe { d.prepare_kernel(Tiles::ALL, k).unwrap() };
    let now = Instant::now();
    launch
        .run_with_timeout(&[arg; 120], Duration::from_secs(120))
        .unwrap();
    println!(
        "{name} arg={arg} launch_us={:.2}",
        now.elapsed().as_secs_f32() * 1e6
    )
}
fn comm(d: &mut Device) {
    for mode in 0..6 {
        let stride = c::shard_bytes(mode as u32) as usize / 4;
        let n = match mode {
            0 => H,
            1 => H / 2,
            _ => 120 * stride,
        };
        let mut expected = vec![0.; n];
        for t in 0..120 {
            let mut input: Vec<_> = (0..n).map(|i| (t + i % 113) as f32).collect();
            if mode >= 4 {
                let i = c::owner_index(t as u32) as usize * stride;
                expected[i..i + stride].copy_from_slice(&input[i..i + stride]);
                input[..i].fill(-1.);
                input[i + stride..].fill(-1.);
            } else if mode >= 2 || t == 0 {
                for (a, b) in expected.iter_mut().zip(&input) {
                    *a += b
                }
            }
            put(d, Memory::L1(t), c::CTRL as usize, &[0.; 288]);
            put(d, Memory::L1(t), c::DATA as usize, &input);
        }
        run(
            d,
            c::collective_image(),
            [
                "broadcast32",
                "broadcast16",
                "allreduce",
                "scatter",
                "gather_qkvg",
                "gather_gate_up",
            ][mode],
            mode as u32,
        );
        for t in 0..120 {
            if mode == 3 {
                let i = c::owner_index(t as u32) as usize * stride;
                check(d, t, c::DATA as usize + 4 * i, &expected[i..i + stride])
            } else {
                check(d, t, c::DATA as usize, &expected)
            }
        }
    }
}
fn ops(d: &mut Device) {
    let w = wave(H, 7);
    let pre = wave(H, 34);
    for mode in 0..6 {
        let mut expected = vec![];
        for t in 0..120 {
            let n = if mode == 4 { width(t) } else { H };
            let mut x = wave(n, t);
            let mut y = wave(n, t + 1);
            for (addr, data) in [(X, &x), (Y, &y), (W, &w), (PRE, &pre)] {
                put(d, Memory::L1(t), addr, data)
            }
            put(d, Memory::L1(t), SYNC, &[0.; 32]);
            match mode {
                4 => {
                    for (a, b) in x.iter_mut().zip(&y) {
                        *a = *a * (1. / (1. + (-*a).exp())) * b
                    }
                }
                5 => {
                    reference_norm(&mut y, &w, 1., 1e-8);
                    for (a, b) in x.iter_mut().zip(&y) {
                        *a += b
                    }
                    y.clone_from(&x);
                    reference_norm(&mut y, &pre, 1., 1e-5)
                }
                _ => reference_norm(
                    &mut x,
                    if mode == 0 { &[] } else { &w },
                    if mode == 3 { 0. } else { 1. },
                    if mode == 2 { 1e-8 } else { 1e-5 },
                ),
            }
            expected.push((x, y))
        }
        run(d, fused_image(), "fused", mode);
        for (t, (x, y)) in expected.iter().enumerate() {
            check(d, t, X, x);
            if mode == 5 {
                check(d, t, Y, y)
            }
        }
    }
}
fn attention(d: &mut Device, l: u32) {
    let mut cache = Cache::new();
    let pos = 256;
    for i in 0..=pos {
        let mut k = wave(256, i * 256);
        let v = wave(256, i * 331);
        if i == pos {
            put(d, Memory::L1(0), a::KV, &[k.clone(), v.clone()].concat())
        }
        reference_heads(&mut k, i, l % 4 != 3, 1.);
        if i < pos {
            let (b, addr) = a::address(l, i as u32);
            put(
                d,
                Memory::Gddr(b as usize),
                addr as usize,
                &[k.clone(), v.clone()].concat(),
            )
        }
        cache.push_back((k, v));
    }
    let mut q = wave(4096, 3);
    let gate = wave(4096, 7);
    let tile = |h: usize| h / 8 * 12 + h % 8;
    for h in 0..32 {
        let m = Memory::L1(tile(h));
        put(d, m, a::CTRL as usize, &[0.; 144]);
        put(d, m, a::Q, &q[h * 128..][..128]);
        put(d, m, a::G, &gate[h * 128..][..128]);
        put(d, m, a::DIV, &a::divisors());
    }
    reference_heads(&mut q, pos, l % 4 != 3, 3.87);
    let expected = reference_attention(&cache, &q, &gate);
    run(d, a::gqa_image(), "gqa", l << 18 | pos as u32);
    check(d, 0, a::KV, &cache.back().unwrap().0);
    for h in 0..32 {
        check(d, tile(h), a::Q, &q[h * 128..][..128]);
        check(d, tile(h), a::OUT, &expected[h * 128..][..128])
    }
}
fn main() -> tt_bare::Result<()> {
    let mut d = Device::open()?;
    d.topology()?;
    comm(&mut d);
    ops(&mut d);
    attention(&mut d, 0);
    attention(&mut d, 3);
    println!("all outputs verified");
    Ok(())
}
