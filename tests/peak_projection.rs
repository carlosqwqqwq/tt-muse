use tt_muse::schedule::shape;
#[path = "../src/projection_schedule.rs"]
mod projection_schedule;
use projection_schedule::*;

#[test]
fn pre_norm_delivery_matches_actual_layer_visits() {
    // p=0 reads the first row even for the terminal KV-only layer.
    // The grouped program is relaunched for a single one-based layer.
    for (first, end) in [(0, 52), (0, 1)].into_iter()
        .chain((0..52).map(|l| (l, l+1))) {
        for kv_only in [false,true] {
            let mut sent=vec![first*4];
            let mut used=Vec::new();
            for l in first..end {
                let phases=if kv_only && l==51 {1} else {4};
                for p in 0..phases {
                    if p&1==0 {
                        used.push(4*l+p);
                        assert_eq!(sent,used);
                    } else if let Some(i)=following_norm(l,p,end) {
                        assert!(i<208 && i&1==0);
                        sent.push(i);
                    }
                }
            }
            assert_eq!(sent,used);
        }
    }
    // The extra unpack reads discarded lanes up to 32 KiB. Both W
    // receivers are live only after all previous projection users retire.
    assert!(PRE_NORM_W>=X_ARRIVALS+4*64);
    assert!(PRE_NORM_W>=0x50000+0x20000);
    assert!(PRE_NORM_W+32768<=0x90000);
    assert!(PRE_NORM_W+32768<=NORM_W);
    assert_eq!(PRE_NORM_W%64,0);
}

#[test]
fn post_norm_prefetch_has_a_free_sender_and_unaliased_storage() {
    const WIDTH:u32=6656*4;
    for p in 0..4 {
        let senders:Vec<_>=(0..120).filter(|&t| norm_sender(t,p)).collect();
        if p%2==0 { assert!(senders.is_empty());continue; }
        assert_eq!(senders,[104]);
        for t in senders {
            assert!(t>=X_CONSUMERS && !(106..119).contains(&t));
            assert!(![RELAY_A,RELAY_B].contains(&t));
            for glu in [false,true] {
                assert_eq!(down_source(t,glu),None);
                let k=shape(p<<26).1/512;
                for i in 0..k {
                    for h in 0..2 { assert_ne!(t,x_owner(k,i,h,glu)); }
                }
            }
        }
        // All input packets stop below the new row. The two unpack
        // instructions read a total of 32 KiB including unused lanes.
        assert!(0xd0000+2*262144<=NORM_W);
        assert!(0x90000+4*0x28000+WIDTH<=NORM_W);
        assert!(NORM_W+32768<=0x158000);
        assert_eq!(NORM_W%64,0);
        assert_eq!((WIDTH-16384)%64,0);
        for l in 0..52 {
            // All eight GDDR banks carry the identical metadata array.
            let d=0x4000000+0x10000+(l*4+p)*WIDTH;
            assert!(d+WIDTH<=0x4800000 && d%64==0);
        }
    }
}

#[test]
fn qkv_schedule_never_assigns_more_than_ten_slices_per_tile() {
    let (columns, inner) = shape(0);
    let mut assigned = [0u32; 120];
    let mut seen = vec![0; columns as usize / 64 * 8];
    for panel in 0..inner / 512 {
        for group in 0..columns / 64 {
            for slice in 0..8 {
                let owner = qkv_owner(group, slice);
                assert!(owner < 120);
                assert_eq!(owner % 8, group % 8);
                if panel == 0 {
                    assigned[owner as usize] += 1;
                }
                let order = &mut seen[(group * 8 + slice) as usize];
                assert_eq!(*order, panel);
                *order += 1;
            }
        }
    }
    assert_eq!(assigned.iter().sum::<u32>(), 136 * 8);
    assert_eq!(seen, [13u32; 136 * 8]);
    assert_eq!(*assigned.iter().max().unwrap(), 10);
}

#[test]
fn qkv_one_read_per_panel_and_nonoverlapping_helpers() {
    let mut seen = [0u8; 136 * 8];
    let mut deliveries = [None; 120];
    let mut reads = [0u32; 136];
    for tile in 0..120 {
        reads[tile as usize] += 1;
        for slice in 0..8 {
            seen[(tile * 8 + slice) as usize] += 1;
        }
        if tile >= 104 {
            let group = qkv_share(tile);
            assert_eq!(group % 8, tile % 8);
            reads[group as usize] += 1;
            for s in (0..8).step_by(EXTRA as usize) {
                let helper = qkv_owner(group, s);
                assert!(helper < HELPERS);
                assert_eq!(deliveries[helper as usize].replace(group), None);
            }
        }
    }
    for tile in 0..HELPERS {
        let (group, first) = qkv_extra(tile);
        assert_eq!(deliveries[tile as usize], Some(group));
        for slice in first..first + EXTRA {
            assert_eq!(qkv_owner(group, slice), tile);
            seen[(group * 8 + slice) as usize] += 1;
        }
    }
    assert_eq!(reads, [1; 136]);
    assert_eq!(seen, [1; 1088]);
}

// A delayed tile must be able to finish both Gate and Up before
// the next K panel overwrites any of its input bytes.
#[test]
fn x_quarter_waits_for_the_last_reader_of_the_final_product() {
    for (k, products) in [(8, 1), (13, 2), (39, 1)] {
        let mut epochs = [0; X_CONSUMERS as usize];
        let mut arrivals = [0; 4];
        for step in 0..k {
            for tile in 0..X_CONSUMERS as usize {
                for pass in 0..products {
                    for slice in 0..8 {
                        let q = slice / 2;
                        let last = pass + 1 == products;
                        let epoch = step * 4 + q + 1;
                        let release = x_release(step, last, slice);
                        assert_eq!(release, (last && slice % 2 == 1).then_some(epoch));
                        let count = &mut arrivals[q as usize];
                        assert!(*count < (step + 1) * X_CONSUMERS);
                        if let Some(next) = release {
                            assert_eq!(epochs[tile] + 1, next);
                            epochs[tile] = next;
                            *count += 1;
                            assert_eq!(
                                *count == (step + 1) * X_CONSUMERS,
                                tile + 1 == X_CONSUMERS as usize,
                            );
                        }
                    }
                }
            }
            assert_eq!(arrivals, [(step + 1) * X_CONSUMERS; 4]);
            assert_eq!(epochs, [(step + 1) * 4; X_CONSUMERS as usize]);
        }
    }
}

#[test]
fn relay_reads_each_source_once_and_owns_its_niu() {
    assert_ne!(RELAY_A, RELAY_B);
    for glu in [false, true] {
        for k in [8, 13, 39] {
            let mut sources = [false; 120];
            for step in 0..k {
                for half in 0..2 {
                    let owner = x_owner(k, step, half, glu);
                    assert!(owner < X_CONSUMERS);
                    assert!(!std::mem::replace(&mut sources[owner as usize], true));
                }
            }
            let mut pages = vec![[false; 4]; k as usize];
            pages[0] = [true; 4]; // Initial two 256-row multicasts.
            for sender in [RELAY_A, RELAY_B] {
                assert!((X_CONSUMERS..120).contains(&sender));
                let lane = u32::from(sender == RELAY_B);
                for i in 0..(k - 1) * 2 {
                    let q = lane + 2 * (i % 2);
                    let step = 1 + i / 2;
                    assert_eq!(x_relay(q), sender);
                    assert_eq!(x_arrivals(q), X_ARRIVALS + i % 2 * 64);
                    assert!(!std::mem::replace(
                        &mut pages[step as usize][q as usize],
                        true
                    ));
                    let slot = x_relay_slot(i);
                    assert!(slot >= 0x20000 && slot + 131072 <= 0x80000);
                    assert_ne!(slot, x_relay_slot(i + 1));
                    assert_ne!(slot, x_relay_slot(i + 2));
                    assert_eq!(slot, x_relay_slot(i + 3));
                }
            }
            assert!(pages.into_iter().flatten().all(|published| published));
        }
    }
    assert!(X_FREE + 64 <= X_REPLY);
    assert!(X_REPLY + 64 <= X_READY);
    assert!(X_READY + 4 * 64 <= 0x1b800);
    assert!(X_ARRIVALS + 2 * 64 <= 0x90000);
}

#[test]
fn weight_routes_stay_balanced_across_each_banks_three_ports() {
    for bank in 0..8 {
        let mut counts = [0u32; 3];
        for t in (bank..X_CONSUMERS).step_by(8) {
            counts[x_port(t) as usize] += 1;
        }
        counts.sort_unstable();
        assert_eq!(counts, [4, 4, 5]);
    }
}

#[test]
fn qkv_markers_cover_all_slices_without_touching_extra_weights() {
    assert!(X_REPLY+128<=X_READY);
    for step in 1..13 {
        let mut ready=[0;8];
        for half in [1,0] {
            let owner=x_owner(13,step,half,true);
            // Supplier BRISCs use both NIUs. All X senders are distinct.
            assert!(owner<104);
            let flag=qkv_ready(half);
            assert_eq!(flag,X_READY+128*half);
            for s in 0..8 {
                if (flag..flag+128).contains(&(X_READY+s/2*64)) {
                    assert_eq!(ready[s as usize],0);
                    ready[s as usize]=step;
                }
            }
            assert!(ready[half as usize*4..half as usize*4+4].iter().all(|n|*n==step));
        }
        assert_eq!(ready,[step;8]);
    }
}

#[test]
fn shared_niu_has_no_hardware_request_splitting() {
    // A different initiator writing NOC_CMD_CTRL while automatic
    // splitting is active can lock the NIU. Treat every half-row
    // transfer as potentially concurrent with a GDDR read.
    for n in [64u32,128,131072,262144] {
        let packet=cast_packet(n);
        assert!(packet>0 && n%packet==0);
        if n==262144 {assert!(packet<=16384);}
        assert_eq!((n/packet)*packet.div_ceil(16384),n.div_ceil(16384));
    }
}

#[test]
fn glu_parities_and_replay_cover_native_dst() {
    let src = include_str!("../src/peak_glu_exp.rs.in");
    // Gate and Up occupy all 512 Dst rows. SiLU first uses immediate
    // coefficients, then the dead first group of Up, never live rows.
    assert!(!src.contains("record_flash"));
    let body = src.split_once("fn record_glu_exp(first: bool) {").unwrap()
        .1.split_once("\n    }").unwrap().0;
    let (record, ops) = body.split_once("        issue!(0x71204b40)").unwrap();
    let (common, rest) = ops.split_once("        if first {").unwrap();
    let (cold, warm) = rest.split_once("        } else {").unwrap();
    let count = |s: &str| s.matches("issue!(").count() + 2 * s.matches("imm(").count();
    for (tail, n) in [(cold, 27), (warm, 23)] {
        assert_eq!(1 + count(common) + count(tail), n);
        assert!(record.contains(&format!("0x{:08x}", 0x04000003 | n << 4)));
    }
    assert!(!common.contains("0x93") && !cold.contains("0x93"));
    assert_eq!(warm.matches("0x93").count(), 2);
    assert!(warm.contains("0x9373e101") && warm.contains("0x9393e102"));
    assert!(src.contains("if a < 8 { record_glu_exp(a == 0); } else { issue!(0x04000170); }"));
    assert_eq!(src.matches("record_glu_exp(").count(), 2);
    assert!(src.contains("0x04000203") && src.contains("0x04000200"));
    let before_first_up = src.find("op(0x9323e102 + a);").unwrap();
    let c3 = src.find("issue!(0x7204e100);").unwrap();
    let ln2 = src.find("issue!(0x7204e102);").unwrap();
    assert!(before_first_up < c3 && c3 < ln2);
    for offset in (4..256).step_by(4) {
        assert!((256 + offset..260 + offset).all(|row| (260..512).contains(&row)));
    }
    assert!(src.contains("0x91000081") && src.contains("0xa28e0800"));
    let mut packed=[false;4096];
    let mut native=[false;4096];
    for f in 0..4 {
        for r in (0..64).step_by(4) {
            let start=r/8*32+r%8+f*8;
            for row in r..r+4 {
                for parity in 0..2 {
                    for k in 0..8 {
                        let col=k*2+parity;
                        let ix=(start+row-r)*16+col;
                        let out=f*1024+row*16+col;
                        assert_eq!(ix,(row/8*32+f*8+row%8)*16+col);
                        assert!(!std::mem::replace(&mut native[ix],true));
                        assert!(!std::mem::replace(&mut packed[out],true));
                    }
                }
            }
        }
    }
    assert!(packed.iter().all(|&v|v) && native.iter().all(|&v|v));
}

#[test]
fn a_partial_write_or_old_ack_never_releases_x() {
    // One MC per quarter. Each lane receives two quarters per step.
    for first in [0u32, 1, 0x7fff_fff1, 0xffff_fff7, u32::MAX] {
        for step in 1..39 {
            for slice in [0,2,4,6] {
                let expected=(2*(step-1)+slice/4+1)*8;
                for delta in [u32::MAX,0,expected-1,expected,expected+1] {
                    let ack=first.wrapping_add(delta);
                    assert_eq!(x_delivered(first,ack,step,slice),delta!=u32::MAX && delta>=expected);
                }
                assert_eq!(x_relay(slice/2), if slice%4==0 {RELAY_A}else{RELAY_B});
            }
        }
    }
}

#[test]
fn pack_replay_never_waits_for_future_qk_sources() {
    // Blackhole STALLWAIT. SETC16 (B7) must wait for pack completion
    // (C3). Waiting on either source bank (C5,C6) can deadlock when
    // the next QK is queued before this PACR releases Dst.
    for src in [include_str!("../src/peak_gemm_build.rs"),include_str!("../src/projection_pack.rs.in")] {
        let words:Vec<u32>=src.split("0xa2").skip(1)
            .filter_map(|s| u32::from_str_radix(s.get(..6)?,16).ok())
            .filter(|&w| w&8!=0).collect();
        assert!(!words.is_empty());
        for word in words {
            assert_eq!(word & 0x1fff, 8);
            assert_eq!((word >> 15) & 0x84, 0x84);
        }
    }
}
#[test]
fn direct_down_token_chain_matches_all_producers() {
    for glu in [false, true] {
        let mut senders = [None; 76];
        for t in 0..120 {
            if let Some((step, half)) = down_source(t, glu) {
                assert!((1..39).contains(&step));
                assert!(half < 2);
                assert_eq!(t, x_owner(39, step, half, glu));
                let rank = 2 * (step - 1) + half;
                assert!(senders[rank as usize].replace(t).is_none());
            }
        }
        for (rank, sender) in senders.into_iter().enumerate() {
            let t = sender.unwrap();
            let (step, half) = down_source(t, glu).unwrap();
            if rank < 75 {
                let next = x_owner(39, step + half, 1 - half, glu);
                assert_eq!(Some(next), senders[rank + 1]);
            }
            for lane in 0..2 {
                let slice = half * 4 + lane * 2;
                let epoch = x_release(step - 1, true, slice + 1);
                assert_eq!(epoch, Some((rank as u32) * 2 + lane + 1));
                let base = u32::MAX - 6;
                for n in 0..8 {
                    let ack = base.wrapping_add((rank as u32) * 8 + n);
                    assert!(!x_delivered(base, ack, step, slice));
                }
                let ack = base.wrapping_add((rank as u32 + 1) * 8);
                assert!(x_delivered(base, ack, step, slice));
            }
        }
    }
    assert!(X_ARRIVALS >= 0x70000);
    assert!(X_ARRIVALS + 4 * 64 <= 0x90000);
}

#[test]
fn down_group_permutation_preserves_weights_and_scatter_destinations() {
    let mut seen = [false; 104];
    let mut counts = [0; 8];
    for tile in 0..104 {
        let group = wire_group(tile);
        assert!(!std::mem::replace(&mut seen[group as usize], true));
        if tile < 96 {
            assert_eq!(group % 8 < 4, tile % 12 < 6);
        } else {
            assert_eq!(group, tile);
        }
        let bank = group % 8;
        counts[bank as usize] += 1;
        for step in 0..39 {
            let index = group / 8 * 39 + step;
            assert_eq!(index / 39 * 8 + bank, group);
        }
    }
    assert_eq!(counts, [13; 8]);
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn every_packed_row_reaches_one_canonical_destination() {
    for (strips, direct) in [(136, false), (104, false), (104, true)] {
        let mut writes = vec![0; strips as usize * 512];
        for tile in 0..strips.min(120) {
            let helper = strips == 136 && tile < HELPERS;
            for pass in 0..1 + helper as u32 {
                let primary = if direct { wire_group(tile) } else { tile };
                let (group, first) = if pass == 0 { (primary, 0) } else { qkv_extra(tile) };
                let count = if pass == 0 { 512 } else { EXTRA * 64 };
                let mut rows = [false; 512];
                for h in 0..4 {
                    for i in h * count / 4..(h + 1) * count / 4 {
                        let local = (i + tile * 7) & (count - 1);
                        assert!(!std::mem::replace(&mut rows[local as usize], true));
                        let token = first * 64 + local;
                        assert!(token < 512);
                        if strips == 136 {
                            assert_eq!(qkv_owner(group, token / 64), tile);
                        } else if direct {
                            assert_eq!(wire_group(group), tile);
                        }
                        let src = 0x50000 + pass * 0x20000 + local * 256;
                        let dst = 0x90000 + token / 120 * 0x28000 + group * 256;
                        assert!(src + 256 <= if pass == 0 { 0x70000 } else { 0x80000 });
                        assert!(dst + 256 <= 0x158000);
                        let reconstructed = (dst - 0x90000) / 0x28000 * 120 + token % 120;
                        assert_eq!(reconstructed, token);
                        let out = (dst - 0x90000) % 0x28000 / 256;
                        assert_eq!(out, group);
                        writes[(token * strips + out) as usize] += 1;
                    }
                }
            }
        }
        assert!(writes.into_iter().all(|n| n == 1));
    }
}

#[test]
fn every_long_weight_panel_has_one_source_and_one_retirement() {
    let mut seen = vec![[0u8; 8]; 1846];
    for (stage, base, windows) in [(0, 0, 1), (1, 221, 1), (2, 325, 3), (3, 1339, 1)] {
        let k = shape(stage << 26).1 / 512;
        for tile in 0..if stage == 0 { 120 } else { 104 } {
            for window in 0..windows {
                let supplier = stage == 0 && tile >= 104;
                let stride = 1 + (supplier || stage == 2) as u32;
                let mut outstanding = [None; 2];
                for n in 0..k * stride + 2 {
                    let slot = &mut outstanding[(n % 2) as usize];
                    if n >= 2 {
                        assert_eq!(slot.take(), Some(n - 2));
                    }
                    if n < k * stride {
                        let owner = if supplier && n % 2 == 0 {
                            qkv_share(tile)
                        } else if stage == 3 {
                            wire_group(tile)
                        } else {
                            tile
                        };
                        let group = owner / 8 + 13 * window
                            + if stage == 2 { 39 * (n % stride) } else { 0 };
                        let offset = base + group * k + n / stride;
                        seen[offset as usize][(owner % 8) as usize] += 1;
                        assert!(slot.replace(n).is_none());
                    }
                }
                assert_eq!(outstanding, [None; 2]);
            }
        }
    }
    assert!(seen.into_iter().flatten().all(|n| n == 1));
}

#[test]
fn seed_pass_only_writes_original_panels_within_the_temporary_layer() {
    use tt_muse::schedule::{weights, LAYER_BYTES, RING_BYTES, PANEL8};
    for layer in [0,1,3,28,51] {
        let mut visited=vec![[false;8];(RING_BYTES/PANEL8)as usize];
        for p in 0..4 {
            let k=shape(p<<26).1/512;
            for window in 0..if p==2 {3}else{1} {
                let w=weights(layer,p)+window*13*k*18432;
                for t in 0..if p==0 {120}else{104} {
                    let supplier=p==0 && t>=104;
                    for j in 0..1+(supplier||p==2)as u32 {
                        let src=if supplier && j==0 {qkv_share(t)}else{t};
                        let group=src/8+if p==2 && j!=0 {39}else{0};
                        for i in 0..k {
                            let addr=w+(group*k+i)*18432;
                            let panel=seed_panel(addr-weights(0,0),LAYER_BYTES);
                            assert_eq!(panel,(addr-weights(layer,0))/18432);
                            assert!(!std::mem::replace(&mut visited[panel as usize][(t%8) as usize],true));
                        }
                    }
                }
            }
        }
        assert!(visited.into_iter().flatten().all(|w|w));
    }
}

#[test]
fn seed_ack_can_never_satisfy_a_live_x_multicast() {
    for qkv in [false,true] {
        for i in 0..13 {
            let target=seed_release(qkv,i);
            // All staged X sends on non-QKV use disjoint relay tiles.
            // Step zero's shared multicast is drained by the entry gate.
            assert_eq!(target,if qkv {i}else{0});
            if target>0 {
                for completed in 0..i { assert!(completed < target); }
            }
        }
    }
}

#[test]
fn one_qkv_loop_spans_both_weight_panels_without_a_new_k() {
    let mut coverage=[[0u32;8];136];
    for step in 0..13 {
        for t in 0..120 {
            for s in 0..if t<HELPERS {8+EXTRA}else{8} {
                let (group,slice) = if s<8 {(t,s)} else {
                    let (g,first)=qkv_extra(t);
                    (g,extra_slice(first,s))
                };
                assert_eq!(qkv_owner(group,slice),t);
                assert_eq!(group%8,t%8);
                assert!(slice<8);
                let y=0x50000+s*16384;
                assert!(y+16384<=0x80000);
                assert_eq!(y,if s<8 {0x50000+s*16384} else {0x70000+(s-8)*16384});
                let k=&mut coverage[group as usize][slice as usize];
                assert_eq!(*k,step);
                *k+=1;
            }
        }
    }
    assert_eq!(coverage,[[13;8];136]);
}

#[test]
fn physical_projection_assignment_is_bijective_and_bounded() {
    let mut seen=[false;104];
    let mut ports=[[0;3];8];
    let mut hops=0;
    for t in 0..104 {
        let owner=local_group(t);
        assert!(!std::mem::replace(&mut seen[owner as usize],true));
        let (b,p)=((owner%8)as usize,x_port(owner)as usize);
        ports[b][p]+=1;
        let (x,y)=(t%12+if t%12<6 {1}else{5},t/12+2);
        let (u,v)=(if b<4 {0}else{9},[[0,1,11],[2,10,3],[9,4,8],[5,7,6]][b%4][p]);
        let path=(x+17-u)%17+(y+12-v)%12;
        assert!(path<=10);
        hops+=path;
    }
    assert_eq!(hops,571);
    for mut bank in ports {bank.sort(); assert_eq!(bank,[4,4,5]);}
}

#[test]
fn expansion_helpers_read_each_weight_once_and_wait_before_reusing_slots() {
    use tt_muse::schedule::PANEL8;

    assert!(X_READY + 4 * 64 <= ASSIST && ASSIST + 8 * 64 <= 0x1c000);
    for (k, paired) in [(8, false), (13, true), (39, false)] {
        let count = k << paired as u32;
        let mut owners = vec![[false; 104]; count as usize];
        let mut seen = vec![0; (104 * k * if paired { 4 } else { 1 }) as usize];
        for t in 106..119 {
            assert_ne!(t, RELAY_A);
            assert_ne!(t, RELAY_B);
            for glu in [false, true] {
                for step in 0..k {
                    for half in 0..2 {
                        assert_ne!(t, x_owner(k, step, half, glu));
                    }
                }
            }
            let mut epoch = [0; 8];
            for j in 0..assist_count(count) {
                let s = assist_slot(j);
                let peer = assist_owner(t, j);
                let n = assist_visit(j);
                assert_eq!(s, peer / 13);
                // The eight helper slots and the single remote slot
                // each hold a complete BF16 or BFP8 operand. Each NIU
                // command transmits at most one 16 KiB packet.
                for (bytes, packets) in [(PANEL8, 3), (65536, 4)] {
                    let base = 0x20000 + s * 65536;
                    assert!(base + bytes <= 0xa0000);
                    assert!(0x30000 + bytes <= 0x40000);
                    assert_eq!(bytes.div_ceil(16384), packets);
                }
                assert!(peer < X_CONSUMERS);
                assert!(assist_remote(peer, n));
                assert!(!std::mem::replace(&mut owners[n as usize][peer as usize], true));
                assert_eq!(assist_source(peer), t);
                if t != 106 {
                    assert_eq!(peer % 12, t % 12);
                }
                assert_eq!(epoch[s as usize], j / 8);
                assert_eq!(j / 8, (n - 1) / 3);
                let owner = local_group(peer);
                let panel = assist_panel(owner, k, paired, n);
                assert_eq!(std::mem::replace(&mut seen[(panel * 8 + owner % 8) as usize], 1), 0);
                epoch[s as usize] += 1;
            }
        }
        for t in 0..104 {
            let mut ack = 0;
            let owner = local_group(t);
            for n in 0..count {
                let remote = assist_remote(t, n);
                assert_eq!(owners[n as usize][t as usize], remote);
                if remote {
                    assert_ne!(n, 0);
                    assert!(!assist_remote(t, n - 1));
                    ack += 1;
                    assert_eq!(ack, n.div_ceil(3));
                    assert_eq!(n + 3 < count, (n + 1..count).any(|i| assist_remote(t, i)));
                } else {
                    let row = owner / 8 + if paired && n % 2 == 1 { 39 } else { 0 };
                    let panel = row * k + n / (1 + paired as u32);
                    assert_eq!(panel, assist_panel(owner, k, paired, n));
                    seen[(panel * 8 + owner % 8) as usize] += 1;
                }
            }
        }
        for owner in 0..104 {
            for n in 0..count {
                let panel = assist_panel(owner, k, paired, n);
                assert_eq!(seen[(panel * 8 + owner % 8) as usize], 1);
            }
        }
    }
}

#[test]
fn long_qkv_releases_after_all_duplicates_and_preserves_k_and_parity() {
    let mut visits = [[0; 10]; 120];
    let mut outputs = [[0; 8]; 136];
    let mut arrivals = [0; 120];
    for step in 0..13 {
        for tile in 0..120 {
            let helper = tile < HELPERS;
            let extra = qkv_extra(tile).1;
            let insert = helper;
            let slices = if helper { 8 + EXTRA } else { 8 };
            let mut retired = 0;
            for issued in 0..slices {
                let slot = if insert { q_issue(issued) } else { issued };
                // H3 and H4 both index Dst by issued parity, including
                // the 8 -> 4 and 7 -> 9 transitions in logical storage.
                assert_eq!(issued & 1, (step * slices + issued) & 1);
                let order = &mut visits[tile as usize][slot as usize];
                assert_eq!(*order, step);
                *order += 1;
                let x = if slot < 8 { slot } else { q_slice(extra, slot) };
                let group = if slot < 8 { tile } else { qkv_extra(tile).0 };
                let row = &mut outputs[group as usize][x as usize];
                assert_eq!(*row, step);
                *row += 1;
                assert_eq!(x / 4, retired);
                if let Some(epoch) = q_release(step, issued, slices) {
                    assert_eq!(epoch, 2 * step + retired + 1);
                    if step < 12 {
                        let peer = x_owner(13, step + 1, retired, false);
                        assert!(peer < 104);
                        assert_eq!(peer % 52, step + 1);
                        arrivals[peer as usize] += 1;
                    }
                    retired += 1;
                }
            }
            assert_eq!(retired, 2);
            if helper && step < 12 {
                let peer = qkv_extra(tile).0 - 16;
                assert!((104..120).contains(&peer));
                arrivals[peer as usize] += 1;
            }
        }
        for t in 104..120 {
            assert_eq!(arrivals[t], (step + 1).min(12) * PARTS);
        }
    }
    for t in 0..104 {
        assert_eq!(arrivals[t], if (1..13).contains(&(t % 52)) { 120 } else { 0 });
    }
    assert_eq!(outputs, [[13; 8]; 136]);
    assert_eq!(Q_RELEASE, W_READY);
    assert_eq!(Q_READY, W_FREE);
    assert_eq!(Q_READY, Q_RELEASE + 64);
}

#[test]
fn long_streamed_products_keep_the_same_x_y_and_accumulation_order() {
    for (k, paired) in [(8, false), (13, true), (39, false)] {
        let count = k << paired as u32;
        let mut visits = [0; 16];
        let mut released = 0;
        for s in 0..8 * count {
            let ix = s >> 3;
            let sub = s & 7;
            let step = ix >> paired as u32;
            let y = s & if paired { 15 } else { 7 };
            assert_eq!(y, sub + if paired && ix % 2 == 1 { 8 } else { 0 });
            assert_eq!(visits[y as usize], step);
            visits[y as usize] += 1;
            let retire = !paired || ix % 2 == 1;
            if let Some(epoch) = x_release(step, retire, sub) {
                released += 1;
                assert_eq!(epoch, released);
            }
        }
        assert_eq!(released, 4 * k);
        assert!(visits[..if paired { 16 } else { 8 }].iter().all(|&v| v == k));
    }
}

#[test]
fn long_qkv_reads_each_weight_once_and_scatter_is_a_bijection() {
    let mut seen = vec![false; 136 * 512];
    let mut weights = [false; 136 * 13];
    for t in 0..120 {
        for i in 0..13 {
            let panel = t / 8 * 13 + i;
            assert!(!std::mem::replace(&mut weights[(panel * 8 + t % 8) as usize], true));
            if t >= 104 {
                assert_eq!(panel + 26, qkv_share(t) / 8 * 13 + i);
                let second = (panel + 26) * 8 + t % 8;
                assert!(!std::mem::replace(&mut weights[second as usize], true));
                assert_ne!(q_extra_slot(i), q_extra_slot(i + 1));
                for addr in [q_extra_slot(i), q_extra_slot(i + 1)] {
                    assert!(addr >= 0x20000 && addr + 34816 <= 0x90000);
                    assert!(addr + 34816 <= 0x30000 || addr >= 0x80000);
                }
            }
        }
        for pass in 0..1 + (t < HELPERS) as u32 {
            let (g, first) = if pass == 0 { (t, 0) } else { qkv_extra(t) };
            let count = if pass == 0 { 512 } else { EXTRA * 64 };
            for i in 0..count {
                let local = (i + 7 * t) & (count - 1);
                let c = if pass == 0 { local } else {
                    q_slice(first, 8 + local / 64) * 64 + local % 64
                };
                assert_eq!(c % 64, local % 64);
                assert!(c < 512);
                assert!(!std::mem::replace(&mut seen[(g * 512 + c) as usize], true));
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
    assert!(weights.into_iter().all(|v| v));
}

#[test]
fn glu_overlap_keeps_all_local_pages_disjoint_and_every_reader_live() {
    let regions = [
        (0x10000, 34816), (0x20000, 34816), (0x30000, 8 * 8192),
        (0x50000, 8 * 16384), (0x70000, 8 * 16384), (0x90000, 262144),
        (0xd0000, 262144), (0x110000, 262144), (X_FREE, 64),
        (0x1d080, 64), (0x1d0c0, 64), (0x1d000, 64), (0x1d040, 64),
    ];
    for (i, (a, n)) in regions.iter().copied().enumerate() {
        for (b, m) in regions[i + 1..].iter().copied() {
            assert!(a + n <= b || b + m <= a);
        }
    }
    for window in 0..3 {
        let mut writes = std::collections::BTreeSet::new();
        for t in 0..104 {
            let group = local_group(t);
            for page in 0..8 {
                let peer = window * 13 + group / 8 + 13 + page / 4 * 52;
                let dst = 0x90000 + page % 4 * 65536 + group % 8 * 8192;
                assert!(peer < 104 && (0..2).all(|h| peer != x_owner(13, 0, h, true)));
                assert!(dst + 8192 <= 0xd0000);
                assert!(writes.insert((peer, dst)));
            }
        }
        assert_eq!(writes.len(), 832);
    }
    // The producer cannot block on either reader. Any reader may lag
    // as far as the team barrier, because every page has a unique slot.
    for route in 0..256 {
        let orders = [0, 1].map(|h| (0..8).filter(|&p| (route >> p) & 1 == h).collect::<Vec<_>>());
        let mut states = vec![(0, [0, 0])];
        let mut seen = std::collections::BTreeSet::new();
        while let Some((done, sent)) = states.pop() {
            if !seen.insert((done, sent)) { continue; }
            let current = if done == 0 { x_release(12, true, 7).unwrap() } else { glu_ready(done - 1) };
            let mut can_advance = false;
            if done < 8 {
                states.push((done + 1, sent));
                can_advance = true;
            }
            for (h, order) in orders.iter().enumerate() {
                if let Some(&page) = order.get(sent[h]) {
                    if current >= glu_ready(page) {
                        assert!(page < done);
                        let mut next = sent;
                        next[h] += 1;
                        states.push((done, next));
                        can_advance = true;
                    }
                }
            }
            if !can_advance {
                assert_eq!(done, 8);
                assert_eq!(sent[0] + sent[1], 8);
            }
        }
    }
}
