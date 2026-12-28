//! Bounded still-image decoders. RGB samples are interleaved in raster order.

type Image = (usize, usize, Vec<[u8; 3]>);
fn size(w: usize, h: usize) -> Option<usize> {
    w.checked_mul(h).filter(|n| (1..=40_000_000).contains(n))
}
fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (x, y) = b.split_at_checked(n)?;
    *b = y;
    Some(x)
}
fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = vec![];
    let (mut bits, mut n) = (0u32, 0);
    for b in s.bytes().filter(|b| !b.is_ascii_whitespace()) {
        let v = match b {
            b'A'..=b'Z' => b - 65,
            b'a'..=b'z' => b - 71,
            b'0'..=b'9' => b + 4,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return None,
        };
        bits = bits << 6 | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    Some(out)
}
pub fn decode(path: &str) -> Result<Image, String> {
    let b = if path.starts_with("data:") {
        let (kind, s) = path.split_once(',').ok_or("invalid data URI")?;
        if !matches!(
            kind,
            "data:image/webp;base64"
                | "data:image/bmp;base64"
                | "data:image/png;base64"
                | "data:image/jpeg;base64"
        ) {
            return Err("unsupported data URI".into());
        }
        base64(s).ok_or("invalid base64")?
    } else {
        std::fs::read(path).map_err(|e| e.to_string())?
    };
    if b.starts_with(b"P5") || b.starts_with(b"P6") {
        return pnm(&b).ok_or_else(|| "invalid portable map".into());
    }
    decode_bytes(&b)
}
pub(super) fn decode_bytes(b: &[u8]) -> Result<Image, String> {
    let (w, h) = ::image::ImageReader::new(std::io::Cursor::new(b))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_dimensions()
        .map_err(|e| e.to_string())?;
    size(w as usize, h as usize).ok_or("image too large")?;
    let rgb = ::image::load_from_memory(b)
        .map_err(|e| e.to_string())?
        .into_rgb8();
    Ok((w as usize, h as usize, rgb.pixels().map(|p| p.0).collect()))
}
fn pnm(mut b: &[u8]) -> Option<Image> {
    fn number(b: &mut &[u8]) -> Option<usize> {
        loop {
            match b.first()? {
                b'#' => *b = &b[b.iter().position(|&a| a == 10)?..],
                a if a.is_ascii_whitespace() => *b = &b[1..],
                _ => break,
            }
        }
        let n = b.iter().take_while(|a| a.is_ascii_digit()).count();
        std::str::from_utf8(take(b, n)?).ok()?.parse().ok()
    }
    let mode = match take(&mut b, 2)? {
        b"P2" => 2,
        b"P3" => 3,
        b"P5" => 5,
        b"P6" => 6,
        _ => return None,
    };
    let (w, h, max) = (number(&mut b)?, number(&mut b)?, number(&mut b)?);
    let n = size(w, h)?;
    if !(1..=65535).contains(&max) || !b.first()?.is_ascii_whitespace() {
        return None;
    }
    b = &b[if b.starts_with(b"\r\n") { 2 } else { 1 }..];
    let mut sample = || {
        let v = if mode < 5 {
            number(&mut b)?
        } else if max < 256 {
            take(&mut b, 1)?[0] as usize
        } else {
            u16::from_be_bytes(take(&mut b, 2)?.try_into().ok()?) as usize
        };
        if v > max {
            return None;
        }
        Some(((v * 255 + max / 2) / max) as u8)
    };
    let mut out = vec![];
    for _ in 0..n {
        let a = sample()?;
        out.push(if matches!(mode, 2 | 5) {
            [a; 3]
        } else {
            [a, sample()?, sample()?]
        });
    }
    Some((w, h, out))
}
// Muse processor uses merged 28px cells and a 4096-token image budget.
fn grid(w: usize, h: usize) -> (usize, usize) {
    let (mut a, mut b) = (w as f64 / 28., h as f64 / 28.);
    let ratio = a / b;
    if a * b > 4096. {
        b = (4096. / ratio).sqrt();
        a = b * ratio;
    }
    // _smart_resize uses min(set(product(...)), key=aspect_error).
    // Ties (notably square images) depend on CPython's 64-bit tuple hash
    // and the iteration order of its eight-slot small set.
    let mut slots = [None; 8];
    for y in [b.floor() as usize, b.ceil() as usize] {
        for x in [a.floor() as usize, a.ceil() as usize] {
            let mut hash = 2870177450012600261u64;
            for n in [y, x] {
                hash = hash
                    .wrapping_add((n as u64).wrapping_mul(14029467366897019727))
                    .rotate_left(31)
                    .wrapping_mul(11400714785074694791);
            }
            hash = hash.wrapping_add(2 + (2870177450012600261 ^ 3527539));
            let mut i = hash as usize & 7;
            while slots[i].is_some() && slots[i] != Some((x, y)) {
                hash >>= 5;
                i = (i * 5 + 1 + hash as usize) & 7;
            }
            slots[i] = Some((x, y));
        }
    }
    let mut best = None;
    let mut err = f64::INFINITY;
    for (x, y) in slots.into_iter().flatten() {
        if (1..=4096).contains(&(x * y)) {
            let e = (y as f64 / x as f64 - h as f64 / w as f64).abs();
            if e < err {
                best = Some((2 * x, 2 * y));
                err = e;
            }
        }
    }
    best.unwrap_or_else(|| {
        (
            2 * (a.round_ties_even() as usize).clamp(1, 4096),
            2 * (b.round_ties_even() as usize).clamp(1, 4096),
        )
    })
}
// Antialiased bicubic (a=-0.5), half-pixel coordinates, normalized edge taps.
fn taps(src: usize, dst: usize) -> Vec<Vec<(usize, f64)>> {
    let ratio = src as f64 / dst as f64;
    let scale = ratio.max(1.);
    (0..dst)
        .map(|i| {
            let c = (i as f64 + 0.5) * ratio - 0.5;
            let mut weights = vec![];
            let mut z = 0.;
            for j in (c - 2. * scale).ceil() as usize..src.min((c + 2. * scale) as usize + 1) {
                let x = (j as f64 - c).abs() / scale;
                let t = if x < 1. {
                    1. + (1.5 * x - 2.5) * x * x
                } else {
                    ((2.5 - 0.5 * x) * x - 4.) * x + 2.
                };
                weights.push((j, t));
                z += t;
            }
            for (_, t) in &mut weights {
                *t = (*t / z * 4194304.).round() / 4194304.;
            }
            weights
        })
        .collect()
}
pub fn preprocess(path: &str) -> Result<(Vec<f32>, usize, usize), String> {
    process(decode(path)?)
}
pub(super) fn process((w, h, img): Image) -> Result<(Vec<f32>, usize, usize), String> {
    let (gw, gh) = grid(w, h);
    let dst_w = gw * 14;
    let dst_h = gh * 14;
    let xs = taps(w, dst_w);
    let ys = taps(h, dst_h);
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);

    // Separable bicubic resize: horizontal pass quantized to u8, then vertical pass.
    // Bit-exact equivalent to the fused 2D reference.
    let mut horiz = vec![[0u8; 3]; h * dst_w];
    let h_step = h.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, h_out) in horiz.chunks_mut(h_step * dst_w).enumerate() {
            let r0 = chunk_idx * h_step;
            let img = &img;
            let xs = &xs;
            scope.spawn(move || {
                for (dr, dst_row) in h_out.chunks_exact_mut(dst_w).enumerate() {
                    let src_row = &img[(r0 + dr) * w..][..w];
                    for (px, xt) in dst_row.iter_mut().zip(xs.iter()) {
                        let (mut c0, mut c1, mut c2) = (0f64, 0f64, 0f64);
                        for &(j, b) in xt {
                            let p = src_row[j];
                            c0 += b * p[0] as f64;
                            c1 += b * p[1] as f64;
                            c2 += b * p[2] as f64;
                        }
                        px[0] = c0.round().clamp(0., 255.) as u8;
                        px[1] = c1.round().clamp(0., 255.) as u8;
                        px[2] = c2.round().clamp(0., 255.) as u8;
                    }
                }
            });
        }
    });

    let mut out = vec![0f32; gw * gh * 1176];
    let row_stride = gw * 1176;
    let g_step = gh.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(g_step * row_stride).enumerate() {
            let gy0 = chunk_idx * g_step;
            let horiz = &horiz;
            let ys = &ys;
            scope.spawn(move || {
                for (dgy, patch_row) in out_chunk.chunks_exact_mut(row_stride).enumerate() {
                    let gy = gy0 + dgy;
                    for dy in 0..14 {
                        let yt = &ys[gy * 14 + dy];
                        for gx in 0..gw {
                            let patch = &mut patch_row[gx * 1176..][..1176];
                            let x_base = gx * 14;
                            for dx in 0..14 {
                                let x = x_base + dx;
                                let (mut c0, mut c1, mut c2) = (0f64, 0f64, 0f64);
                                for &(r, a) in yt {
                                    let p = horiz[r * dst_w + x];
                                    c0 += a * p[0] as f64;
                                    c1 += a * p[1] as f64;
                                    c2 += a * p[2] as f64;
                                }
                                let idx = dy * 14 + dx;
                                for (c, v) in [c0, c1, c2].into_iter().enumerate() {
                                    let p = (v.round().clamp(0., 255.) as f32) / 127.5 - 1.;
                                    patch[idx + c * 196] = p;
                                    patch[idx + c * 196 + 588] = p;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    Ok((out, gh, gw))
}

#[test]
fn separable_resize_is_bit_exact() {
    let (w, h) = (73, 59);
    let img: Vec<[u8; 3]> = (0..w * h)
        .map(|i| [(i * 37 % 256) as u8, (i * 73 % 256) as u8, (i * 19 % 256) as u8])
        .collect();
    let (fast, gh, gw) = process((w, h, img.clone())).unwrap();
    let xs = taps(w, gw * 14);
    let ys = taps(h, gh * 14);
    let mut reference = vec![0f32; gw * gh * 1176];
    for (y, yt) in ys.iter().enumerate() {
        for (x, xt) in xs.iter().enumerate() {
            let offset = (y / 14 * gw + x / 14) * 1176 + y % 14 * 14 + x % 14;
            for c in 0..3 {
                let mut v = 0.;
                for &(r, a) in yt {
                    let horizontal = xt.iter().map(|&(j, b)| b * img[r * w + j][c] as f64).sum::<f64>();
                    v += a * horizontal.round().clamp(0., 255.);
                }
                let p = (v.round().clamp(0., 255.) as f32) / 127.5 - 1.;
                reference[offset + c * 196] = p;
                reference[offset + c * 196 + 588] = p;
            }
        }
    }
    assert_eq!(fast, reference);
}

#[test]
fn portable_maps() {
    assert_eq!(pnm(b"P5\n2 1\n255\n\n\xff").unwrap().2, [[10; 3], [255; 3]]);
    assert_eq!(
        pnm(b"P3\n# color\n1 1 15\n15 0 1").unwrap().2,
        [[255, 0, 17]]
    );
    assert_eq!(grid(56, 28), (4, 2));
    assert_eq!(grid(100, 100), (8, 8));
    assert_eq!(grid(448, 448), (32, 32));
    assert_eq!(base64("YWJjZA==").unwrap(), b"abcd");
}

#[test]
fn image_data_uris() {
    assert_eq!(decode("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAAAAAC4HznGAAAAEElEQVR4nGNMZWBgYmBgAAAC2wBpOW5FDAAAAABJRU5ErkJggg==").unwrap(),(3,2,vec![[101;3];6]));
    assert_eq!(decode("data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAACAAMBAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/AMSv/9k=").unwrap(),(3,2,vec![[101;3];6]));
}
