#[tt_bare::kernel]
fn probe(_tile: u32, _hart: u32, x: u32) -> u32 {
    let y;
    unsafe {
        core::arch::asm!(".option push",".option arch,+f","fmv.w.x ft0,{x}","fmadd.s ft0,ft0,ft0,ft0","fmv.x.w {y},ft0",".option pop",x=in(reg)x,y=out(reg)y);
    }
    y
}
fn main() -> tt_bare::Result<()> {
    let mut device = tt_bare::Device::open()?;
    let result = probe(&mut device, &[2f32.to_bits(); 120])?;
    println!("tile 0 {:?}", result[0].map(f32::from_bits));
    assert_eq!(result, [[6f32.to_bits(); 5]; 120]);
    Ok(())
}
