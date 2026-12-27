//! Exact FP32 prompt embeddings, with FP4 data and E4M3 scales on PCIe.
//! Store the 4096 distinct results of the two original rounded products
//! once per bank. The 3776 B coded row, including 32 B of padding,
//! follows the L1 table. The row gate precedes each overwrite. This
//! keeps the residual padding available for optional trace records.

pub const STRIDE: u32 = 3776;
pub const TABLE: u32 = 4096 * 4;
#[cfg(any(test,target_arch="riscv32"))]
#[allow(dead_code)]
pub const RAW:u32=0x40000+TABLE;
pub const FLAG: u32 = 1 << 28;
#[inline(always)]
pub const fn chunk_bytes(banks:u32)->u32 {TABLE+STRIDE*(512/banks)}
#[inline(always)]
#[cfg(any(test,target_arch="riscv32"))]
#[allow(dead_code)]
pub const fn blocks(h:u32)->core::ops::Range<u32> {(h-1)*104..h*104}

#[cfg(not(target_arch="riscv32"))]
pub fn pack(
    m:crate::nvfp4::Matrix<'_>, ids:&[usize], lut:&[f32], out:&mut [u8], banks:u32
) {
    assert_eq!(ids.len(),512);
    assert_eq!(m.cols,6656);
    assert_eq!(lut.len(),4096);
    assert!(matches!(banks,1|8));
    let size=chunk_bytes(banks) as usize;
    let dst=&mut out[..size*banks as usize];
    for (d,&x) in dst[..TABLE as usize].as_chunks_mut::<4>().0.iter_mut().zip(lut) {
        *d=(x*m.global).to_le_bytes();
    }
    for b in 1..banks as usize { dst.copy_within(..TABLE as usize,b*size); }
    for (row,&id) in ids.iter().enumerate() {
        assert!(id<m.rows());
        let off=row%banks as usize*size+TABLE as usize+row/banks as usize*STRIDE as usize;
        let o=&mut dst[off..off+STRIDE as usize];
        o[..3328].copy_from_slice(&m.data[id*3328..][..3328]);
        o[3328..3744].copy_from_slice(&m.scales[id*416..][..416]);
        o[3744..].fill(0);
    }
}

// Four integer harts produce 1664 independent elements apiece. No
// conversion on the card, including for a signed zero or a halfway value.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn unpack(h:u32,r:u32) {
    let data=RAW as *const u8;
    unsafe {
        for i in blocks(h) {
            let scale=data.add((3328+i) as usize).read() as u32;
            let table=(0x40000+scale*64) as *const u32;
            for j in i*8..i*8+8 {
                let byte=data.add(j as usize).read() as usize;
                let p=(r+j*8) as *mut u32;
                p.write(table.add(byte&15).read());
                p.add(1).write(table.add(byte>>4).read());
            }
        }
    }
}
