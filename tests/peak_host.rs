//! Byte-exact DMA reconstruction, including partial final slabs.
#[path="../src/peak_host.rs"]
mod host;

#[test]
fn partial_tap_slabs_keep_their_row_and_layer_order() {
    const H:usize=6656;
    let guard=0x3f013733u32;
    for n in [1,8,38,39,40,127,128,256,512] {
        let mut dst=vec![f32::from_bits(guard); (n+2)*5*H];
        let d=&mut dst[5*H..(n+1)*5*H];
        let row=H*4;
        for i in 0..5 {
            let mut start=0;
            while start<n {
                let rows=(n-start).min(host::CAP/row);
                let words=(0..rows*H)
                    .map(|j|((j+start*H) as u32 ^ ((i as u32+1)<<27)).to_le_bytes())
                    .collect::<Vec<_>>();
                host::copy_words(words.as_flattened(), H, &mut d[(start*5+i)*H..], 5);
                start+=rows;
            }
        }
        for r in 0..n {
            for i in 0..5 {
                for j in [0usize,1,255,H-1] {
                    let x=d[(r*5+i)*H+j].to_bits();
                    assert_eq!(x,((r*H+j) as u32)^((i as u32+1)<<27));
                }
            }
        }
        assert!(dst[..5*H].iter().chain(&dst[(n+1)*5*H..]).all(|f|f.to_bits()==guard));
    }
}

#[test]
fn all_logit_words_survive_direct_transfer() {
    let n=202048;
    let mut dst=vec![0f32;n];
    let words=(0..n).map(|i|(i as u32).wrapping_mul(0x7fff81ff).to_le_bytes()).collect::<Vec<_>>();
    host::copy_words(words.as_flattened(),n,&mut dst,1);
    for (a,b) in dst.iter().zip(words) {assert_eq!(a.to_le_bytes(),b);}
}

#[test]
fn wide_million_preserves_full_attention_cycles() {
    let mut clock = 0_u64;
    let mut lo = 0_u32;
    let mut hi = 0_u32;
    for rounds in [52, 52, 52] {
        for _ in 0..rounds {
            let dt = 530_471_821;
            let (next, carry) = lo.overflowing_add(dt);
            hi += u32::from(carry);
            lo = next;
            clock += u64::from(dt);
        }
        let mut info = [413, lo, 116, 163, hi];
        assert_eq!(host::take_attention_high(&mut info) + u64::from(info[1]), clock);
        assert_eq!(info, [413, lo, 116, 163, 0]);
    }
    for pos in [0, 64, 8192, 65536, 262144, 1048576-512] {
        // Both supported widths use the *same* generated image and argument.
        assert!(host::million_timeout(pos) >= std::time::Duration::from_secs(3));
    }
    assert!(host::million_timeout(1_048_064) >= std::time::Duration::from_secs(16));
}
