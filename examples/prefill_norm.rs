//! Compare old and proposed full-width normalization on nonzero L1 data.
use tt_bare::{Device, Memory, Tiles};
#[tt_bare::tile(module = "src/hw_nvfp4.rs",module = "src/ondevice_ops.rs", module = "src/peak_vec.rs", module = "src/peak_wire.rs", module = "src/peak_x.rs", module = "examples/probes/head_tiling.rs", module = "examples/probes/norm_macros.rs", module = "examples/probes/norm.rs")]
mod row_norm {
    #[brisc] fn r0(_:u32,a:u32)->u32 {norm::run::<0>(a)}
    #[ncrisc] fn r1(_:u32,a:u32)->u32 {norm::run::<1>(a)}
    #[trisc0] fn r2(_:u32,a:u32)->u32 {norm::run::<2>(a)}
    #[trisc1] fn r3(_:u32,a:u32)->u32 {norm::run::<3>(a)}
    #[trisc2] fn r4(_:u32,a:u32)->u32 {norm::run::<4>(a)}
}
fn main() -> tt_bare::Result<()> {
    let mut d=Device::open()?;
    unsafe { d.write_memory(Memory::L1(0),0x1d000,&[0;128])?; }
    let inverse=row_norm_on(&mut d,Tiles::new(0..1)?,&[8;120])?;
    assert_eq!(inverse[0][4],0);
    println!("32768 exact inverse RMS values across all normal exponents and zero");
    let mut rng=42_u32;
    let mut v = vec![0u8;4*65536];
    for rep in 0..12 {
        for word in v.as_chunks_mut::<4>().0 {
            rng=rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let u=(rng & 0x807f_ffff)|(((rng>>23)%35+104)<<23);
            *word=u.to_le_bytes();
        }
        let mut expected=[vec![],vec![]];
        let scratch=vec![0x5au8;0x1280];
        for k in [0,1,2,3,7,16,17,19,4,5,21,10,11,12,13,14,15] {
            unsafe {
                d.write_memory(Memory::L1(0),0x1d000,&[0;128])?;
                d.write_memory(Memory::L1(0),0x20000,&v)?;
                if (12..16).contains(&k) {d.write_memory(Memory::L1(0),0x6ffc0,&scratch)?;}
            }
            let h=row_norm_on(&mut d,Tiles::new(0..1)?,&[k;120])?;
            if (12..16).contains(&k) {
                let mut data=vec![0u8;scratch.len()];
                unsafe {d.read_memory(Memory::L1(0),0x6ffc0,&mut data)?;}
                let pitch=128+(k as usize&1)*16;
                for (i,&byte) in data.iter().enumerate() {
                    if i<64 || i>=64+32*pitch || (i-64)%pitch>=128 { assert_eq!(byte,0x5a); }
                }
            }
            let mut obs=vec![0;4*65536+12];
            unsafe { d.read_memory(Memory::L1(0),0x20000,&mut obs)?; }
            let data=obs.as_chunks::<4>().0;
            let m=data.len();
            if rep < 2 {
                println!("{rep} kind={k} cycles={} sum_cycles={} sum={} inv={}",
                  h[0][4],u32::from_le_bytes(data[m-1]), f32::from_le_bytes(data[m-3]), f32::from_le_bytes(data[m-2]));
            }
            obs.truncate(obs.len()-4);
            let test=&mut expected[if matches!(k,4|5|10..=15|21) {0}else{k as usize%2}];
            if k<2 || k==4 || k==10 { *test=obs; } else {
                let mut count=0;
                for (i,(&a,&b)) in test.as_chunks::<4>().0.iter().zip(obs.as_chunks::<4>().0).enumerate() {
                    if a!=b {
                        if count<4 {println!("at 0x{:x} expected={:08x} got={:08x}",0x20000+i*4,u32::from_le_bytes(a),u32::from_le_bytes(b)); }
                        count+=1;
                    }
                }
                assert_eq!(count,0);
            }
        }
    }
    println!("exact for all rows and untouched guards");
    Ok(())
}
