//! Host-side invariants for full-width prefill benchmarks.
#[path = "../examples/probes/roof_layout.rs"]
mod layout;

#[path="../examples/probes/norm_macros.rs"]
mod norm_macros;

#[test]
fn centered_norm_has_no_register_or_store_conflicts() {
    use norm_macros::*;
    // Decode SFPLOADMACRO's address-dependent high VD bit, the two
    // template selectors and the delayed write. A MAD reads on cycle t
    // and can first be consumed on t+2. RWC can change before the store.
    for n in [2560,4096] {
        let mut busy=[0;8];
        let mut active=[None;8];
        let mut stores=Vec::new();
        let mut unit=std::collections::BTreeSet::new();
        for i in 0..n/32 {
            let t=3*i;
            let ops=centered(i%8);
            for q in 0..2 {
                let word=ops[q as usize];
                let v=((word>>20)&3)+((word&1)<<2);
                let reg=v as usize;
                assert_eq!(word&0xffcf_fc00,0x9303_e000 | q<<22);
                assert_eq!((i/8*16)+(word&0x3fe),i*2+q*256);
                assert_ne!(reg,3);
                assert!(busy[reg]<=t+q);
                let seq=if q==0 {NORM_X} else {NORM_W};
                let template=(seq>>8)&255;
                assert_eq!(template&199,132+q);
                let issue=t+q+1+((template>>3)&7);
                assert!(unit.insert(issue));
                active[reg]=Some((i,q,issue+2));
                if q==0 {
                    assert_eq!((seq>>24)&199,3);
                    let store=t+1+((seq>>27)&7);
                    assert!(store>=t+5+2);
                    busy[reg]=store+1;
                    stores.push(store);
                } else {
                    assert_eq!(seq>>24,0);
                    busy[reg]=t+6;
                }
            }
            let mul=centered((i+1)%8)[2];
            assert_eq!(mul&0xff00_0f0f,0x8600_0902);
            assert!(unit.insert(t+5));
            assert_eq!((mul>>16)&15,(mul>>4)&15);
            for q in 0..2 {
                let v=(mul>>(16-4*q))&15;
                let (owner,kind,ready)=active[v as usize].unwrap();
                assert_eq!((owner,kind),(i,q));
                assert!(ready<=t+5);
            }
        }
        assert_eq!(stores.last(),Some(&(n/32*3+4)));
        assert_eq!(unit.len(),(n/32*3) as usize);
    }
}

#[test]
fn scale_macros_do_not_truncate_the_post_norm_tail() {
    use norm_macros::*;
    for end in [160,256] {
        let mut busy=[0u32;8];
        for i in 0..end/2 {
            let word=scale(i%16);
            let reg=(((word>>20)&3)+((word&1)<<2)) as usize;
            assert_eq!(word&0xffcf_fc00,0x9303_e000);
            assert_eq!((i/16*32)+(word&0x3fe),i*2);
            assert_ne!(reg,1);
            assert!(busy[reg]<=i);
            assert_eq!(SCALE_X,0x1300_8400);
            busy[reg]=i+4;
        }
        assert_eq!(busy.iter().max(),Some(&(end/2+3)));
    }
}

#[test]
fn projection_lengths_match_checkpoint() {
    let expected = [(8704,6656),(6656,4096),(39936,6656),(6656,19968)];
    for (p,shape) in expected.into_iter().enumerate() {
        assert_eq!(tt_muse::schedule::shape((p as u32)<<26),shape);
    }
    assert_eq!(layout::projection_ops(1),967_835_648);
    assert_eq!(layout::projection_cycles(512, [2,2,1,1]),1_185_656);
}

#[test]
fn causal_pairs_at_both_window_edges() {
    for first in [0, 63, 64, 65, 2047, 2048, 2049, 65536] {
        for n in [1, 63, 64, 65, 127, 128, 512, 2049] {
            for local in [true,false] {
                let expected: u64 = (first..first+n).map(|i| if local { (i+1).min(2048) } else {i+1}).sum();
                assert_eq!(layout::pairs(first,n,local), expected);
            }
        }
    }
}

#[test]
fn fold_and_mask() {
    assert_eq!(layout::executed_pairs(0,64,false),4096);
    assert_eq!(layout::executed_pairs(0,512,true),36*4096);
    assert_eq!(layout::executed_pairs(2048,512,true),33*8*4096);
    assert_eq!(layout::executed_pairs(2048,512,false),(32*8+36)*4096);
}

#[path = "../src/peak_stripe.rs"]
mod stripe;

#[test]
fn residual_rows_cover_eight_banks_and_do_not_alias() {
    use tt_muse::schedule::{HIDDEN, LONG_CHUNKS, TRACE, X_LONG};
    let mut seen = [[false;64 * LONG_CHUNKS as usize];8];
    for chunk in 0..LONG_CHUNKS {
        let input = core::array::from_fn(|i| i);
        let host = stripe::bank_order(&input);
        for r in 0..512 {
            let (bank, idx) = stripe::bank_row(chunk, r);
            assert!(bank < 8 && idx < LONG_CHUNKS * 64);
            let used = &mut seen[bank as usize][idx as usize];
            assert!(!*used);
            *used = true;
            assert!(X_LONG + (idx + 1) * HIDDEN <= TRACE);
            assert_eq!(host[(bank * 64 + idx % 64) as usize], r as usize);
        }
    }
    assert!(seen.into_iter().flatten().all(|x| x));
    for slot in 0..4 {
        let mut hist = [0; 8];
        for t in 0..120 {
            hist[stripe::bank_row(0, t+120*slot).0 as usize] += 1;
        }
        assert_eq!(hist,[15;8]);
    }
}

#[path = "../src/peak_vec.rs"]
mod peak_vec;

#[path = "../examples/probes/head_tiling.rs"]
mod head_tiling;

#[test]
fn transposed_head_sums_are_independent_and_ordered() {
    let mut x=0x724b9f4u32;
    for turn in 0..8 {
        let mut partial=[[0f32;32];32];
        for head in &mut partial {
            for _ in 0..4 {
                for p in &mut *head {
                    x=x.wrapping_mul(1664525).wrapping_add(1013904223);
                    let f=f32::from_bits(if turn==0 {0} else {(x&0x807fffff)|((114+x%25)<<23)});
                    *p=f.mul_add(f,*p);
                }
            }
        }
        for mode in 0..4 {
            let (stride,transpose)=head_tiling::layout(mode);
            let mut scratch=[None;1152];
            for h in 0..32 {
                for k in 0..32 {
                    let (r,c)=if transpose {(k,h)}else{(h,k)};
                    assert!(scratch[r*stride/4+c].replace(partial[h][k]).is_none());
                }
            }
            let mut sums=[0f32;32];
            let step=if transpose {stride/4}else{1};
            let lane=if transpose {1}else{stride/4};
            for k in 0..32 {
                for h in 0..32 { sums[h]+=scratch[k*step+h*lane].unwrap(); }
            }
            for h in 0..32 {
                let expected=partial[h].into_iter().fold(0f32,|s,v|s+v);
                assert_eq!(expected.to_bits(),sums[h].to_bits());
            }
            assert!(0x44000+stride*32<=0x45200);
        }
    }
}

#[test]
fn qk_norm_keeps_four_ordered_products_in_each_of_32_lanes() {
    let mut seed=81137u32;
    let mut raw=[0f32;34*128];
    for x in &mut raw {
        seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *x=f32::from_bits((seed&0x807fffff)|((110+seed%35)<<23));
    }
    let mut seen=vec![false;raw.len()];
    for h in 0..34 {
        let mut lanes=[0f32;32];
        for off in peak_vec::QK_OFFSETS {
            for l in 0..32 {
                let idx=h*128+off/4+l;
                assert!(!seen[idx]);
                seen[idx]=true;
                lanes[l]=raw[idx].mul_add(raw[idx],lanes[l]);
            }
        }
        let candidate=lanes.into_iter().fold(0f32,|a,b|a+b);
        let mut expected=0f32;
        for l in 0..32 {
            let mut x=0f32;
            for i in 0..4 {
                let a=raw[h*128+l+32*i];
                x=a.mul_add(a,x);
            }
            expected+=x;
        }
        assert_eq!(expected.to_bits(), candidate.to_bits());
    }
    assert!(seen.into_iter().all(|x|x));
}

#[test]
fn residual_order_and_bf16_ties() {
    use tt_muse::ondevice_ops::{apply_post_norm_residual_slice, pack_bf16};
    let mut y = Vec::new();
    let mut w = Vec::new();
    let mut r = Vec::new();
    for i in 0..6656_u32 {
        let v = f32::from_bits(0x3e000001+i*745);
        y.push(if i%2==0 {v}else{-v});
        w.push(v / 10.);
        r.push(v - 0.25);
    }
    let mut expected = r.clone();
    apply_post_norm_residual_slice(&mut expected,&y,&w,1.1734567);
    let mut applied=vec![0.;6656];
    for i in 0..6656 {
        applied[i]=peak_vec::apply(y[i], w[i], 1.1734567);
        assert_eq!((r[i]+applied[i]).to_bits(),expected[i].to_bits());
    }
    let src=[0x3f80_7fff,0x3f80_8000,0x3f80_8001,0xbf81_8000u32].map(f32::from_bits);
    let mut dst=[0;4];
    pack_bf16(&src,&mut dst);
    assert_eq!(dst, [0x3f80,0x3f80,0x3f81,0xbf82]);
}

#[test]
fn final_row_after_partition_and_no_out_of_range_write() {
    for n in 1..=512 {
        let mut flat=vec![0;n];
        for t in 0..120 {
            let n_slots=(n+119-t)/120;
            for slot in 0..n_slots {
                flat[t+120*slot]+=1;
                assert!(slot<5);
            }
        }
        assert!(flat.iter().all(|&count|count==1));
        assert_eq!(peak_vec::last(n),((n-1)%120, (n-1)/120));
    }
}

#[path = "../src/peak_wire.rs"]
mod wire;
use wire as peak_wire;

#[test]
fn noc_direction_is_bounded_and_reversible() {
    for src in 0..120 {
        for dst in 0..120 {
            // Commands use the translated worker range. Distance uses the
            // two banks of six physically enabled columns on this P150a.
            assert_eq!(wire::xy(src), [1,2,3,4,5,6,7,10,11,12,13,14][(src%12)as usize]+(src/12+2)*64);
            let xy=|i:u32| ([1,2,3,4,5,6,11,12,13,14,15,16][(i%12)as usize],i/12+2);
            let ((x,y),(u,v))=(xy(src),xy(dst));
            let d=[(u+17-x)%17+(v+12-y)%12,(x+17-u)%17+(y+12-v)%12];
            let n=wire::direction(src,dst);
            assert_eq!(d[n as usize],d[0].min(d[1]));
            if d[0]!=d[1] { assert_eq!(wire::direction(dst,src),1-n); }
        }
    }
}

#[path = "../src/peak_layer.rs"]
mod layer;

#[test]
fn expansion_addresses_and_credits() {
    use tt_muse::schedule::{LAYER_BYTES,PANEL8};
    let count=LAYER_BYTES/18432;
    for block in [1,2,4,8] {
        let mut seen=vec![false;(count*8) as usize];
        for t in 0..120 {
            let steps = layer::steps(t/8,count,block,15);
            for n in 0..steps {
                let col = layer::column(t/8,n,block,15);
                assert!(col<count);
                let seen=&mut seen[((t%8)*count+col)as usize];
                assert!(!*seen);
                *seen=true;
            }
            assert!(layer::column(t/8,steps,block,15)>=count);
        }
        assert!(seen.into_iter().all(|v|v));
    }
    for n in 0..layer::SLOTS {
        assert!(layer::input(n)>=0x20000);
        assert!(layer::input(n)+20480<=layer::output(0));
        assert!(layer::output(n)+PANEL8<=0x158000);
        assert_eq!(layer::output(n)&65535,0);
        assert_eq!(layer::output(n+layer::SLOTS),layer::output(n));
        if n+1<layer::SLOTS {
            assert!(layer::input(n)+20480<=layer::input(n+1));
            assert!(layer::output(n)+PANEL8<=layer::output(n+1));
        }
    }
    for delay in [0,1,3,1000] {
        let mut fetched=0;
        let mut converted=0;
        let mut sent=0;
        let mut acked=0;
        for tick in 0..2500 {
            if fetched < 124 && layer::credit(fetched) <= converted { fetched += 1; }
            if converted<fetched && layer::credit(converted)<=acked { converted+=1; }
            if sent<converted { sent+=1; }
            if tick>=delay && acked<sent { acked+=1; }
            assert!(fetched-converted<=layer::SLOTS && converted-acked<=layer::SLOTS);
        }
        assert_eq!(acked,124);
    }
}

#[test]
fn layer_workers_are_bijective() {
    for route in 0..7 {
        let mut roles=std::collections::BTreeSet::new();
        let mut width=0;
        for t in 0..120 {
            let (bank,lane,parallel,port)=layer::route(t,route);
            width=parallel;
            if lane>=parallel {continue;}
            assert!(bank<8 && port<3);
            assert!(roles.insert((bank,lane)));
        }
        assert_eq!(roles.len(),8*width as usize);
    }
}

#[path = "../src/peak_x.rs"]
mod peak_x;

#[path = "../examples/probes/x_overlap.rs"]
mod x_overlap;

#[test]
fn overlap_x_packets_publish_only_completed_words() {
    for count in [8,13] {
        for linear in [true,false] {
            let mut seen=vec![false; (512*count*512) as usize];
            let mut issued=[0;2];
            for t in 0..count*8 {
                let part=t/count;
                let mut harts=[0;2];
                for p in 0..4 {
                    for piece in 0..if linear {1}else{32} {
                        let (offset,len)=x_overlap::packet(linear,p,piece);
                        assert_eq!(offset%64,0);
                        assert!(len<=16384 && offset+len<=65536);
                        let peer=part/4*4*count+t%count;
                        let dst=0x90000 + part%4*65536+offset;
                        assert!(dst+len<=0xd0000);
                        let lane=x_overlap::link(t,peer,count,offset/16384);
                        assert!(lane<2);
                        if t!=peer { harts[lane as usize]+=1; }
                        for i in offset/2..(offset+len)/2 {
                            let face=i/1024;
                            let row=i%1024/16;
                            let col=face*16+i%16;
                            assert_eq!(if linear {face/8}else{row/16},p);
                            let index=((part*64+row)*count+t%count)*512+col;
                            assert!(!std::mem::replace(&mut seen[index as usize],true));
                            for packed in [false,true] {
                                let start=x_overlap::input(packed,p,face%8,row);
                                let width=if packed {2}else{4};
                                if linear {
                                    assert_eq!(start,(row*512+face*16)*width);
                                    assert!(start+16*width<=64*512*width);
                                }
                            }
                        }
                    }
                    for (sum,h) in issued.iter_mut().zip(&mut harts) {
                        assert!(*h<=32);
                        *sum+=*h;
                        *h=0;
                    }
                }
            }
            assert!(seen.iter().all(|x|*x));
            assert_eq!(issued.iter().sum::<u32>(),count*6*if linear {4}else{128});
        }
    }
}

#[allow(dead_code)]
#[path = "../src/peak_attn_layout.rs.in"]
mod flash;

#[test]
fn tilized_attention_strips_match_the_full_o_multicast() {
    // One 256 × 512 BF16 panel per active multicast source. Number
    // the scalar destinations in native (token, channel) order.
    let mut seen=vec![false;512*4096];
    for wave in 0..3 {
        for tile in 0..120 {
            let rank=tile/12*6+tile%6;
            let group=tile%12/6;
            let (block, head, within, rows)=flash::assignment(wave, rank);
            assert_eq!(rows%16,0);
            assert_eq!(within%16,0);
            let mut sent=0;
            for i in (0..rows).step_by(16) {
                let token=block*64+(within+i)%64;
                let h=group*16+flash::strip_head(head+(within+i)/64, token);
                let (dst,base)=peak_x::o_strip(token,h);
                assert_eq!(dst,token/256*32+h/4);
                assert_eq!(base%512,0);
                for f in 0..8 {
                    sent+=1;
                    for r in 0..16 {
                        assert_eq!(h%16,flash::strip_head(head+(within+i+r)/64,token+r));
                        let (owner,q,_)=flash::query(token+r,h);
                        assert_eq!(owner,tile);
                        assert_eq!(q,flash::query_buffers(wave).0+(i+r)*512);
                        let src=peak_x::o_local(i+r,f);
                        assert_eq!(src,i*256+f*512+r*32);
                        assert!(src+32<=rows*256);
                        let addr=base+f*2048+r*32;
                        assert!((0x90000..0xd0000).contains(&addr));
                        let face=(addr-0x90000)/2048;
                        let row=dst/32*256+face/32*64+addr%2048/32;
                        let ch=dst%32*512+face%32*16;
                        assert_eq!((row,ch),(token+r,h*128+f*16));
                        for col in 0..16 {
                            let bit=&mut seen[(row*4096+ch+col) as usize];
                            assert!(!*bit);
                            *bit=true;
                        }
                    }
                }
            }
            assert!(sent<=24);
        }
    }
    assert!(seen.into_iter().all(|bit|bit));
}

#[test]
fn scatter_only_releases_rows_that_have_been_normalized() {
    for count in [8,13] {
        let mut seen = vec![false;512*count as usize];
        for t in 0..120 {
            for c in (t..512).step_by(120) {
                let slot = c/120;
                if count == 13 {
                    assert_eq!(peak_x::rms_ticket(c),slot+1);
                    assert!(peak_x::rms_ticket(c)>slot);
                }
                for j in 0..count {
                    let i=(j+t)%count;
                    let peer=c/64*count+i;
                    assert!(peer<count*8);
                    assert!(!std::mem::replace(&mut seen[(peer*64+c%64)as usize], true));
                }
            }
        }
        assert!(seen.iter().all(|&v|v));
    }
}

#[test]
fn gather_stripes_have_unique_writers() {
    for count in [8,13] {
        let mut seen=vec![[false;12];2*count as usize];
        for t in 0..count*8 {
            let part=t/count;
            if part%4==0 {continue}
            let peer=part/4*4*count+t%count;
            for packet in 0..4 {
                let dst=part%4*4+packet;
                let noc=peak_x::gather_noc(t,peer,part,packet,0);
                assert!(noc<2);
                assert!(!std::mem::replace(&mut seen[((peer/(count*4))*count+peer%count)as usize][(dst-4)as usize],true));
                assert!(0x90000+(dst+1)*16384<=0xd0000);
            }
        }
        assert!(seen.into_iter().flatten().all(|v|v));
    }
}

#[test]
fn residual_and_norm_dma_spread_over_ports_without_implicit_splits() {
    let mut ports = [[0; 3]; 8];
    for t in 0..120 {
        for bank in 0..8 {
            let xy = wire::gddr_xy(t, bank);
            assert_eq!(xy & 63, 17 + bank / 4);
            let y = (xy >> 6) - 12;
            assert_eq!(y / 3, bank % 4);
            if bank == t % 8 {
                ports[bank as usize][(y % 3) as usize] += 1;
            }
        }
    }
    assert_eq!(ports, [[5; 3]; 8]);
    for bytes in [64, 256, 512, 2048, 16384, 17408, 18432, 26624, 65536] {
        let mut off = 0;
        while off < bytes {
            let n = wire::packet(bytes - off);
            assert!(n > 0 && n <= 16384 && n % 64 == 0);
            off += n;
        }
        assert_eq!(off, bytes);
    }
}

#[test]
fn peer_reads_use_both_nius_while_gddr_has_separate_directions() {
    // BRISC and NCRISC are reversed on the two X relays.
    for relay in [105, 119] {
        for owner in 0..104 {
            let noc = if relay == 119 { 1 } else { 0 };
            assert!(wire::valid_link(wire::xy(owner), false, noc));
        }
    }
    for bank in 0..8 {
        let target = wire::gddr_xy(0,bank);
        assert!(wire::valid_link(target, false, 0));
        assert!(!wire::valid_link(target, false, 1));
        assert!(!wire::valid_link(target, true, 0));
        assert!(wire::valid_link(target, true, 1));
    }
}

#[test]
fn kv_batch_publish_cannot_release_any_of_eight_live_pages() {
    for readers in [31,59] {
        for total in (1..=72).chain([129,256,1024,4096]) {
            let mut last = 0;
            let mut safe = 0;
            let mut last_ack=0;
            for i in 0..total {
                // i-8 is the last data in this page.
                if i >= 8 { assert!(safe > i-8); }
                if i%2==0 && i+1<total { continue }
                let (target,retire)=wire::kv_fence(i,total,readers);
                if i < 7 || i+1 == total {
                    assert_eq!(target,0);
                    continue;
                }
                assert_eq!(target,last_ack+readers);
                assert_eq!(retire,i-5);
                // Even a single slow reader prevents the next reuse.
                assert!((0..readers).all(|fast|last_ack+fast < target));
                assert!(retire <= last+2);
                last_ack=target;
                safe=retire;
                last=i+1;
            }
        }
    }
}

#[test]
fn appended_layer_batches_do_not_prefetch_beyond_the_last_stripe() {
    for start in 1..512u32 {
        let mut seen=[false;64];
        let chunks=64.min(512-start);
        let mut i=0;
        while i<chunks {
            let pos=(start+i)*512;
            let width=stripe::group_width(pos,chunks-i,false,32);
            let slot=stripe::x_slot(pos);
            assert!(width>=1 && slot+width<=64);
            for j in 0..width {
                let k=stripe::x_slot(pos+j*512);
                assert_eq!(k,slot+j);
                assert_eq!(k,((pos+j*512)>>9)&63);
                assert!(!std::mem::replace(&mut seen[k as usize],true));
                for row in [0,119,120,479,511] {
                    let (b,offset)=stripe::bank_row(k,row);
                    assert!(b<8 && offset<64*64);
                }
            }
            i+=width;
        }
        assert_eq!(seen.into_iter().filter(|&v| v).count() as u32,chunks);
    }
}

#[test]
fn grouped_long_arguments_preserve_positions_modes_taps_and_head() {
    for base in [0,512,65536,131072,229376] {
        for mode in [3<<29, 1<<18 | 1<<29, 1<<18 | 2<<29] {
            for layer in [1,4,49,52] {
                for available in [1,2,3,8,17,31,64] {
                    let n=stripe::group_width(base,available,false,32);
                    assert!(n>=1 && n<=available && n<=32);
                    assert!(n*(base+n*512).div_ceil(64)<=32768);
                    assert_eq!(stripe::group_width(base,available,true,32),1);
                    for head in [0,1<<27] {
                        let arg=mode|layer<<19|base|head|(n-1);
                        for j in 0..n {
                            let value=stripe::chunk_arg(arg,j);
                            let logits=if j+1==n {head} else {0};
                            assert_eq!(value,mode|layer<<19|(base+512*j)|logits);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn only_the_terminal_layer_may_stop_after_kv_for_consumed_rows() {
    for layer in 0..52 {
        for logits in [false,true] {
            for taps in [false,true] {
                for trace in [false,true] {
                    let skip=wire::kv_only(layer,logits,taps,trace);
                    assert_eq!(skip,layer==51 && !logits && !taps && !trace);
                    if !skip {continue}
                    assert_eq!(wire::query_waves(skip),1);
                }
            }
        }
    }
    assert_eq!(wire::query_waves(false),3);
}

#[test]
fn residual_io_orders_pacr_write_ack_and_next_read() {
    // Explore all publication interleavings, including a long-delayed row
    // or read ACK. No in-flight transfer is allowed to reuse its slot.
    use stripe::{flush_row, row_io};
    for layer in 0..=52 {
        for taps in [false, true] {
            for end in [false,true] {
                let arg = row_io(layer, taps, 62, end);
                let active = layer > 0 && layer < 52 && !taps;
                assert_eq!(arg != 0,active);
                if !active {continue}
                for t in 0..120 {
                    let n=(512+119-t)/120;
                    for published in 0..=n {
                        for flushed in 0..=published {
                            for filled in 0..=flushed {
                                if flushed<published {
                                    let (bank,offset)=flush_row(arg,t,flushed,false);
                                    assert_eq!((bank,offset),stripe::bank_row(62,t+flushed*120));
                                    assert!(flushed>=filled);
                                }
                                if filled<flushed && !end {
                                    let (bank,offset)=flush_row(arg,t,filled,true);
                                    assert_eq!((bank,offset),stripe::bank_row(63,t+filled*120));
                                    assert!(offset < 4096);
                                    assert!(filled<published);
                                }
                            }
                        }
                    }
                    for slot in 0..n {
                        let r=0x158000+slot*0x8000;
                        assert!(r+32768 <= 0x180000);
                        assert!(0x90000+slot*0x28000+32768<=0x158000);
                    }
                }
            }
        }
    }
}

use tt_muse::nvfp4;
#[path = "../src/peak_embed.rs"]
mod embed;

#[test]
fn compressed_prompt_reconstructs_all_fp32_words_without_aliasing() {
    use tt_muse::schedule::{HIDDEN,X_LONG,TRACE,WIDE_INPUT,ACTIVATIONS};
    assert_eq!(embed::FLAG,1<<28);
    let ids:[usize;512]=core::array::from_fn(|i|(i*173+41)%117);
    let data=(0..117*3328).map(|i| (i*35+i/7)as u8).collect::<Vec<_>>();
    let scales=(0..117*416).map(|i| ((i*17%127)+128*(i%2)) as u8).collect::<Vec<_>>();
    let m=nvfp4::Matrix{data:&data,scales:&scales,global:0.0017723129,cols:6656};
    let table=nvfp4::lut();
    for banks in [1u32,8] {
        let per=embed::chunk_bytes(banks) as usize;
        assert_eq!(per%64,0);
        assert!(per*banks as usize<=(512*HIDDEN)as usize);
        if banks==1 {assert!(WIDE_INPUT+per as u32<=ACTIVATIONS);}
        else {assert!(X_LONG+63*64*HIDDEN+per as u32<=TRACE);}
        let mut buf=vec![0x55;per*banks as usize+4096];
        embed::pack(m,&ids,&table,&mut buf,banks);
        for (row,id) in ids.iter().copied().enumerate() {
            let bank=row%banks as usize;
            let base=bank*per;
            let start=base+embed::TABLE as usize+row/banks as usize*embed::STRIDE as usize;
            let r=&buf[start..start+embed::STRIDE as usize];
            let mut seen=[false;6656];
            let expected=m.values(id).collect::<Vec<_>>();
            for h in 1..=4 {
                for i in embed::blocks(h) {
                    for j in 0..16 {
                        let k=16*i as usize+j;
                        let n=(r[k/2]>>(4*(k%2)))&15;
                        let p=base+(r[3328+i as usize] as usize*16+n as usize)*4;
                        assert_eq!(&buf[p..p+4],&expected[k].to_le_bytes());
                        assert!(!std::mem::replace(&mut seen[k],true));
                    }
                }
            }
            assert!(seen.into_iter().all(|v|v));
        }
        assert!(buf[per*banks as usize..].iter().all(|&x|x==0x55));
    }
    assert!(embed::RAW+embed::STRIDE<=0x50000);
}

#[test]
fn attention_scatter_is_the_o_unpack_layout() {
    // Last QKV source was consumed before wave 0 begins. No later
    // flash page, tilized X output or live residual may be overwritten.
    let mut seen = [[false; 256]; 64];
    for token in 0..512 {
        for head in 0..32 {
            let (peer,addr) = peak_x::o_input(token,head);
            assert!(addr>=0xd0000 && addr+512<=0x158000);
            assert_eq!(peer,token/64*8+head/4);
            let within=addr-peak_x::O_SCRATCH;
            assert_eq!(within,token%64*2048+head%4*512);
            let slot=&mut seen[peer as usize][within as usize/512];
            assert!(!*slot);
            *slot=true;
        }
    }
    assert!(seen.into_iter().flatten().all(|v|v));
}

#[test]
fn fixed_width_reciprocal_is_the_same_after_four_fma_steps() {
    let width=6656.0_f32;
    let mut r=f32::from_bits(0x7ef311c3-width.to_bits());
    for _ in 0..4 { r=r.mul_add((-width).mul_add(r,1.),r); }
    assert_eq!(r.to_bits(),peak_vec::WIDTH_RECIP);
    assert_eq!(r,1./width);
}

#[test]
fn each_x_element_gets_one_rne_bias() {
    let mut coverage = [0u8; 6656];
    for (offset,n) in [(0usize,4096usize),(4096,2560)] {
        for row in (0..n/16).step_by(8) {
            for vector in (0..8).step_by(2) {
                let begin=offset+16*(row+vector);
                for v in &mut coverage[begin..begin+32] { *v+=1; }
            }
        }
    }
    assert_eq!(coverage,[1;6656]);
    for early in [false,true] {
        for k in [8,13] {
            let at_norm=early && k==13;
            let at_pack=peak_x::bias_on_pack(early,k);
            assert_ne!(at_norm,at_pack);
            for hi in 0..=65535u32 {
                if hi & 0x7f80 == 0x7f80 { continue }
                for low in [0,0x7fff,0x8000,0x8001,0xffff] {
                    let y=hi<<16|low;
                    let round=|x:u32| x + 0x7fff + (x>>16 & 1);
                    let biased=if at_norm {round(y)} else {y};
                    let packed=if at_pack {round(biased)} else {biased};
                    let inc=(low>0x8000 || low==0x8000 && hi&1!=0) as u32;
                    assert_eq!(packed>>16,hi+inc);
                }
            }
        }
    }
}

#[test]
fn fused_norm_bias_consumes_both_parities_with_the_same_ties() {
    // Execute the eight integer SFPU words with no tensor hardware.
    // W-even and W-odd are dead. Neither inverse RMS nor the bias
    // constant can be clobbered before the next four-row replay.
    for hi in 0..=65535u32 {
        for lo in [0,0x7fff,0x8000,0x8001,0xffff] {
            let x = hi<<16|lo;
            let y = (!hi)<<16|lo;
            let mut r = [x,0xaa55,y,1.234f32.to_bits(),0xffff,0x7fff,0x55aa,0x5555];
            for word in peak_vec::NORM_BIAS {
                let src = ((word>>8)&15) as usize;
                let dst = ((word>>4)&15) as usize;
                let shift=(word as i32)<<8>>20;
                assert!(matches!(dst, 0|2|4|6));
                r[dst] = match (word>>24,word&15) {
                    (0x7a,5) if shift<0 => r[src]>>-shift,
                    (0x7a,5) => r[src]<<shift,
                    (0x79,4) => r[src].wrapping_add(r[dst]),
                    _ => panic!("unsupported instruction {word:x}"),
                };
            }
            for (i,input) in [(0,x),(2,y)] {
                let expected=input.wrapping_add(0x7fff+((input>>16)&1));
                assert_eq!(r[i],expected);
            }
        }
    }
    assert_eq!(peak_vec::norm_replay(true), (4,20));
    assert_eq!(peak_vec::norm_replay(false), (8,24));
    for early in [false,true] {
        for n in [4096,2560] {
            let (rows,words)=peak_vec::norm_replay(early);
            assert_eq!(n%(rows*16),0);
            assert_eq!(words,rows/4*(12+if early {8}else{0}));
            assert!(words<=32);
        }
    }
}

#[test]
fn x_pacr_replay_stays_in_one_instruction_stream() {
    // A launch writes exactly 32 BF16 faces. All eight rows of each SFPU
    // replay group are retired before the PACR reuses its instruction RAM.
    let source = include_str!("../src/peak_x.rs");
    let body = source.split("pub fn tile_x").nth(1).unwrap().split("pub fn route").next().unwrap();
    let code = body.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    assert!(code.contains("0x04000103u32"));
    assert!(code.contains("repeat15;0x41008100u32"));
    assert!(code.contains("0x41010101u32"));
    assert!(code.contains("1..32{crate::tt_bare::tensix_seq!(0x04000100u32)"));
    assert_eq!(code.matches("drain();").count(), 2);
    assert!(code.contains("0x04000183u32"));
    assert!(code.contains("0x04000180u32"));
}

#[test]
fn fine_exp_pairs_each_macro_load_with_its_delayed_store_and_sum() {
    let (_, stream) = include_str!("../src/softmax_fine.rs.in")
        .split_once("tensix_seq!(").unwrap();
    let words: Vec<u32> = stream.split_whitespace().filter_map(|word| {
        let hex = word.trim_end_matches(',').strip_prefix("0x")?.strip_suffix("u32")?;
        Some(u32::from_str_radix(hex, 16).unwrap())
    }).collect();
    let offsets = [0, 2, 8, 10, 16, 18, 24, 26];
    assert_eq!(words.len(), 78);
    for (k, offset) in offsets.into_iter().enumerate() {
        let reg = (k as u32 % 4) << 20;
        let t = k * 6;
        assert_eq!(words[t], 0x9303e000 | reg | offset);
        assert_eq!(words[t + 7], 0x8207f041 | reg >> 12);
        assert_eq!(words[t + 17], 0x7204e000 | reg | offset);
        let load = if k == 0 { 0x7003e000 } else { 0x7013e000 };
        assert_eq!(words[62 + (2*k).saturating_sub(1)], load | offset);
        if k != 0 {
            assert_eq!(words[62 + 2*k], 0x850a0100);
        }
    }
}
