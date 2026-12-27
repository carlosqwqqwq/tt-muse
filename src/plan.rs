use tt_muse::safetensors::{self, Model};

pub(super) fn report(model: &Model<'_>, kv: &str, million: bool, limit: usize) {
    println!(
        "layer0 up/down channel energy correlation (low-first,high-first) {:?}",
        safetensors::channel_check(model)
    );
    let a = model.m[2];
    let mut hist = [[0usize; 16]; 2];
    for &b in &a.data[..1 << 20] {
        hist[0][(b & 15) as usize] += 1;
        hist[1][(b >> 4) as usize] += 1;
    }
    let n: usize = model.m[1..]
        .iter()
        .map(|a| a.cols / 16 * 9 * a.rows())
        .sum();
    println!(
        "5 shards, 2778 tensors, 1619 text, 52 layers, {} matrices\npacked_bytes={n} kv_end={} limit=4000000000 context={limit}\nq0 low/high={hist:?}",
        model.m.len(),
        if million {
            model.audit();
            (tt_muse::schedule::KV_1M + tt_muse::schedule::BANK_1M) as usize
        } else {
            model.audit()
        }
    );
    let meta = 8 * (65536 + model.norms.iter().map(|v| v.len() * 4).sum::<usize>());
    let bytes = 8 * if million {
        tt_muse::schedule::BANK_1M
    } else {
        tt_muse::schedule::PACKED_BANK_BYTES
    } as usize;
    assert_eq!(model.m.len() - 1, 417);
    assert_eq!(n, tt_muse::fast_loader::BYTES);
    assert_eq!(
        (n, meta, bytes),
        (
            14_911_064_064,
            45_039_616,
            if million {
                3_969_318_912
            } else {
                1_897_332_736
            }
        )
    );
    println!(
        "device_matrices=417 banks=8 nvfp4_bytes={n} meta_bytes={meta} {kv}_kv_bytes={bytes} persistent_bytes={}",
        n + meta + bytes
    );
}
