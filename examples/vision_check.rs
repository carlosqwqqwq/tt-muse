use std::time::Instant;
use tt_muse::{
    safetensors::{Store, default_model_dir},
    vision,
};
fn save(name: &str, data: &[f32]) {
    std::fs::write(
        name,
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
}
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap();
    if let Some(out) = args.next() {
        let (_, _, rgb) = vision::decode(&path).unwrap();
        std::fs::write(out, rgb.as_flattened()).unwrap();
        return;
    }
    let s = Store::open(&default_model_dir());
    let start = Instant::now();
    let (pixels, h, w) = vision::preprocess(&path).unwrap();
    let mut first = vec![];
    let layout = if std::env::var_os("VISION_SWAPPED").is_some() {
        vision::PositionLayout::Swapped
    } else {
        vision::PositionLayout::Ij
    };
    if std::env::var_os("VISION_DEVICE").is_some() {
        let mut card = tt_muse::p150a::Card::load(&s.model());
        let start = Instant::now();
        let y = vision::forward_device(&mut card, &s, &pixels, h, w, layout);
        println!("grid={h}x{w} device={:?}", start.elapsed());
        save("device.f32", &y);
        return;
    }
    let y = vision::forward(&s, &pixels, h, w, layout, |i, x| {
        if i == 0 {
            first = x.to_vec()
        }
    });
    println!("grid={h}x{w} elapsed={:?}", start.elapsed());
    save("pixels.f32", &pixels);
    save("layer0.f32", &first);
    save("projection.f32", &y);
}
