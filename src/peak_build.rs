// Build specialization for the two full-width images. Small-batch, decode,
// MTP, folded 2D and million-context images have distinct memory layouts.
pub fn striped_x(engine: &mut String) {
    let key = "        let (bank, addr) = long_x((a >> 9) & 63);";
    assert_eq!(engine.matches(key).count(),1);
    engine.insert_str(0, include_str!("peak_stripe.rs"));
    engine.replace_range(engine.find(key).unwrap()..engine.find(key).unwrap()+key.len(),
                         "        let x_chunk = (a >> 9) & 63;");
    let key = "                        bank,\n                        addr + (t + slot * width) * HIDDEN,";
    assert_eq!(engine.matches(key).count(),2);
    *engine=engine.replace(key, "                        super::bank_row(x_chunk, t + slot * width).0,
                        X_LONG + super::bank_row(x_chunk, t + slot * width).1 * HIDDEN,");
}

pub fn norm(engine: &mut String, overlap: bool, pipe_y: bool, pipeline: bool) {
    // Host selects only the 512-row images. Other widths retain their own
    // normalization and row ownership policies. Scaleless embedding
    // normalization uses the same ordered sum and epsilon as pre-norm.
    let embed_norm="ops::norm(data(r, 6656), &[], Norm::Scaleless);";
    assert_eq!(engine.matches(embed_norm).count(),1);
    *engine=engine.replace(embed_norm, r#"unsafe {
                            use super::super::peak_vec;
                            let inv=peak_vec::inverse(peak_vec::squares::<false>(r,1.),false);
                            crate::tt_bare::trisc2::rvv::scale(r,6656,inv);
                        }"#);
    let at = engine.find("    #[inline(never)]\n    pub(crate) fn norm<").unwrap();
    engine.insert_str(at, &include_str!("peak_norm.rs.in").replace("OVERLAP_X", &overlap.to_string()).replace("PIPE_Y",&pipe_y.to_string())
        .replace("        // STREAM_IO", if pipeline { include_str!("peak_io.rs.in") } else { "" }));
    let start=engine.find("                    } else if p == 0 || p == 2 {\n                        for slot in 0..owners {").unwrap();
    let stop=engine[start..].find("                    }\n                    if b > 1 {").unwrap()+start;
    engine.replace_range(start..stop,"                    } else if p == 0 || p == 2 {
                        wide_norm(t,h,l*4+p,owners,0);
");
    let start=engine.find("                    if WIDTH != 2 && is_prefill && h == 0 && owners > 0").unwrap();
    let stop=engine[start..].find("                    if !is_prefill").unwrap()+start;
    engine.replace_range(start..stop,"");
    let start=engine.find("                    } else if !(MATRIX && b >= 256) || p != 2 {").unwrap();
    let end=engine[start..].find("                    // Post-norm residuals remain local").unwrap()+start;
    engine.replace_range(start..end, r#"                    } else if p == 1 || p == 3 {
                        wide_norm(t,h,l*4+p,owners,0);
                    } else if p == 0 {
                        let s=data(S,8);
                        for slot in 0..owners {
                            let y=0x90000+slot*0x28000;
                            if h==2 { hw_nvfp4::load_pair(y,y+18432); }
                            local_gate::<512>().wait();
                            if h==3 { super::super::peak_vec::scale_dst(y,s[0],s[3]); }
                            if h==4 {
                                scale(y+16384,256,s[1]);
                                scale(y+17408,256,s[2]);
                            }
                            local_gate::<512>().wait();
                        }
                    }
"#);
}

pub fn gate_query(engine:&mut String,hw:&mut String) {
    // Keep the projection barrier. Move its per-row scale to the
    // first flash wave with exactly the same FP32 multiplies. The
    // dedicated T0 issues both the unpack and SFPU so Dst needs no
    // cross-hart ownership change before the gate polynomial.
    let key="                    } else if p == 0 {\n                        let s=data(S,8);";
    assert_eq!(engine.matches(key).count(),1);
    let start=engine.find(key).unwrap();
    let end=start+engine[start..].find("                    // Post-norm residuals").unwrap();
    engine.replace_range(start..end,"                    }\n");
    let key="    load_pair(g, g);";
    assert_eq!(hw.matches(key).count(),1);
    *hw=hw.replace(key,"    // Low Dst holds the scaled gate.");
    let a=engine.find("            for slot in 0..5 {\n                let token = slot * 120 + t;").unwrap();
    let start=a+engine[a..].find("                let base = 0x90000 + slot * 0x28000;").unwrap();
    let end=start+engine[start..].find("                if (ROLE == 2 && hart == 2) || ROLE == 4").unwrap();
    engine.replace_range(start..end,r#"                let (gate,base)=f::gate_query(slot);
                if ROLE==2 && hart==2 {
                    let s=data(S,8);
                    hw_nvfp4::load_pair(gate,base);
                    super::super::peak_vec::scale_pair(base,s[3],s[0],false,true);
                    counter(f::CTRL+64*f::SCALED_Q).swap(slot+1);
                    hw_nvfp4::gate_horner(gate);
                }
                if ROLE==4 {
                    let s=data(S,8);
                    scale(base+16384,256,s[1]);
                    scale(base+17408,256,s[2]);
                    prepare_qk(base, l, pos + token, f::DIV, slot+1);
                }
"#);
    for (old,new) in [
        ("fn prepare_qk(a: u32, l: u32, pos: u32, div: u32)",
         "fn prepare_qk(a: u32, l: u32, pos: u32, div: u32, ticket:u32)"),
        ("            flash_angles(pos, div);\n        }\n        for i in 0..34 {",
         "            flash_angles(pos, div);\n        }\n        use super::super::fpu_attn as f;\n        counter(f::CTRL+64*f::SCALED_Q).wait(ticket);\n        for i in 0..34 {"),
    ] {
        assert_eq!(engine.matches(old).count(),1,"{old}");
        *engine=engine.replace(old,new);
    }
}

pub fn post_weights(engine:&mut String, all:bool) {
    // O and Down projections use 104 workers. Tile 104 has no slices,
    // expansion, X relay or Y writes on either product. Its BRISC
    // returns from the final matmul barrier as peers start scatter.
    let at=engine.find("    fn wide_norm(").unwrap();
    let at=engine[..at].rfind("    #[inline(never)]").unwrap();
    engine.insert_str(at,r#"    #[inline(never)]
    fn deliver_norm(t:u32, i:u32, dst:u32) {
        io(t,dst,META+0x10000+i*HIDDEN,HIDDEN,false);
        super::super::peak_wire::kv_multicast(t,Mesh::ALL,dst,HIDDEN);
    }

"#);
    let anchor="                        if H == 3 {\n                            total += mc";
    assert_eq!(engine.matches(anchor).count(),1);
    let at=engine.find(anchor).unwrap();
    let next=if all {r#"                            if let Some(i)=following_norm(l,p,layers) {
                                deliver_norm(t,i,PRE_NORM_W);
                            }
"#} else {""};
    engine.insert_str(at,&format!(r#"                        if h==0 && norm_sender(t,p) {{
                            deliver_norm(t,l*4+p,NORM_W);
{next}                        }}
"#));
    if all {
        // On entry all harts are past the preceding chunk's retirement
        // barrier. R, compressed embedding scratch and angle tables are
        // disjoint. Initial team.sync precedes the first wide_norm.
        let at=engine.find("            let width = if is_prefill && MATRIX").unwrap();
        engine.insert_str(at,r#"            if h==0 && t==X_CONSUMERS {
                deliver_norm(t,layer.saturating_sub(1)*4,PRE_NORM_W);
            }
"#);
    }
    // The existing team.sync between the projection and wide_norm
    // orders all 238 multicast acknowledgements before the row reads.
    for (old,new) in [
        ("io(t, W, META+0x10000+i*HIDDEN,HIDDEN,false);",
         if all {""} else {"if !post {io(t,NORM_W,META+0x10000+i*HIDDEN,HIDDEN,false);}"}),
        ("{y}else{r})+off,W+off);",if all {
            "{y}else{r})+off,(if post {NORM_W}else{PRE_NORM_W})+off);"
        } else {"{y}else{r})+off,NORM_W+off);"}),
    ] {
        assert_eq!(engine.matches(old).count(),1,"{old}");
        *engine=engine.replace(old,new);
    }
}

pub fn stage_x(engine:&mut String, overlap: bool, direct_o:bool) {
    let start=engine.find("    pub(crate) fn stage_x<").unwrap();
    let start=engine[..start].rfind("    #[inline(never)]").unwrap();
    let end=start+engine[start..].find("    #[inline(never)]\n    pub(crate) fn prefill<").unwrap();
    engine.replace_range(start..end,&include_str!("peak_stage.rs.in").replace("OVERLAP_X", &overlap.to_string()).replace("DIRECT_O",&direct_o.to_string()));
}

pub fn expansion(hw:&mut String) {
    let fast = std::env::var("MUSE_BUILD_EXPAND_FAST").as_deref() != Ok("0");
    let a=hw.find("    fn pack<const FAST:").unwrap();
    let first=if fast { "            cfg(13, 8192);" } else { "            if matches!(WIDTH" };
    let a=a+hw[a..].find(first).unwrap();
    let b=a+hw[a..].find("        } else {\n            pack_rows").unwrap();
    let body = if fast { include_str!("peak_pack_fast.rs.in") } else { include_str!("peak_pack.rs.in") };
    hw.replace_range(a..b,body);
    let a=hw.find("    fn pack<const FAST:").unwrap();
    let b=hw[a..].find("    // Publish the ready flag").unwrap()+a;
    let mut pack=hw[a..b].replace("cfg(","direct_cfg(");
    if fast {
        let y = "direct_cfg(12, 32 << 16);";
        assert_eq!(pack.matches(y).count(), 1);
        pack=pack.replace(y,"direct_cfg(12, 1024 << 16);");
    }
    hw.replace_range(a..b,&pack);
    let a=hw.find("    pub fn expand<const H:").unwrap();
    let b=hw[a..].find("    // Row-contiguous decode").unwrap()+a;
    let expand=include_str!("peak_expand.rs.in")
        .replace("    const STRIDED_EXPAND: bool = false;", &format!("    const STRIDED_EXPAND: bool = {fast};"))
        .replace("                    // STRIDED_UNPACK\n",include_str!("peak_unpack_fast.rs.in"));
    hw.replace_range(a..b,&expand);
}

pub fn glu(engine:&mut String, hw:&mut String, optimized_silu:bool) {
    let glu=include_str!("peak_glu.rs.in");
    let glu=if engine.contains("const PREFETCH_GLU:") {
        let flag = "const PREFETCH_GLU: bool = false;";
        assert_eq!(engine.matches(flag).count(), 1);
        *engine = engine.replace(flag, "const PREFETCH_GLU: bool = true;");
        let key = "                if t < 104 {";
        assert_eq!(glu.matches(key).count(), 1);
        glu.replace(key, r#"                if RING_READ {
                    if t < 104 {
                        if H < 2 { stream_glu_io(t, H, window, w); }
                        if H == 2 || H == 4 { stream_glu_pages(H); }
                    }
                } else if t < 104 {"#)
    } else if engine.contains("const SEED:") {glu.to_owned()} else {
        glu.replace("let physical=local_group(t);","let physical=t;")
    };
    let start=engine.find("                // Both products have identical native").unwrap();
    let stop=start+engine[start..].find("                team.sync();\n                continue;").unwrap();
    engine.replace_range(start..stop,&glu);
    if optimized_silu {
        let a=hw.find("    pub fn silu_rows(").unwrap();
        let b=a+hw[a..].find("    // Record 32 instructions").unwrap();
        hw.replace_range(a..b,include_str!("peak_glu_exp.rs.in"));
    }
}

pub fn layer(out:&std::path::Path, mut hw:String, source:&str) -> String {
    // The separate long-context image never contains a matrix product.
    // Give the packer its own slots without changing the resident ABI.
    expansion(&mut hw);
    let dir=out.join("peak_layer");
    std::fs::create_dir_all(&dir).unwrap();
    let path=dir.join("hw_nvfp4.rs");
    for (a,b) in [
        ("let strip = (addr - 0x40000) / 8192;", "let strip = addr % 65536 / 8192;"),
        ("0x40000 + strip * 256","(addr & !65535) + strip * 256"),
        ("let dst = if base & 1 == 0 { 0x40000 } else { 0x80000 };",
         "let dst = super::super::peak_layer::output(base & 7);"),
        ("let base = base & !1;", "let base = base & !7;"),
    ] {
        assert_eq!(hw.matches(a).count(),1,"{a}");
        hw=hw.replace(a,b);
    }
    std::fs::write(&path,hw).unwrap();
    let mut image=format!(r#"#[tt_bare::tile(module="src/schedule.rs",module={:?},module="src/peak_layer.rs")]
pub mod prefill_stream_expand {{
"#, path.to_str().unwrap());
    for (h,role) in ["brisc","ncrisc","trisc0","trisc1","trisc2"].iter().enumerate() {
        image.push_str(&format!("    #[{role}] fn r{h}(t:u32,a:u32)->u32{{peak_layer::run::<{h}>(t,a)}}\n"));
    }
    image.push_str("}\n");
    let p=source.find("pub mod prefill_long_expand {").unwrap();
    let begin=source[..p].rfind("#[tt_bare::tile(").unwrap();
    let end=p+source[p..].find("\n}").unwrap()+2;
    let reference=source[begin..end].replace("        prefill_v2::layer::<",
        "        let start=crate::tt_bare::rdcycle(); prefill_v2::layer::<")
        .replace(">(t, a)",">(t, a); crate::tt_bare::rdcycle().wrapping_sub(start)");
    std::fs::write(out.join("layer_example.rs"),reference+"\n"+&image).unwrap();
    image
}

// Keep all range and idle checks. Only the dedicated 512-row images use
// this closed set of call sites, with no outstanding transfer at entry.
pub fn direct_io(engine: &mut String) {
    let start=engine.find("    pub(crate) fn transfer(t:").unwrap();
    let stop=start+engine[start..].find("    #[inline(never)]\n    pub(crate) fn broadcast").unwrap();
    engine.replace_range(start..stop,r#"    pub(crate) fn transfer(t:u32,a:u32,p:u32,d:u32,n:u32,write:bool,noc:tt::Noc) {
        use super::super::peak_wire;
        if p>128 { panic!() }
        let xy = if p<120 {
            peak_wire::xy(p)
        } else {
            let bank = if p>120 {p-121} else if (META..INPUT).contains(&d) || d>=ACTIVATIONS {t%8} else {0};
            peak_wire::gddr_xy(t,bank)
        };
        peak_wire::copy(t,a,xy,d,n,write,noc as u32);
    }
"#);
}

pub fn kv_cast(engine:&mut String,fpu:&mut String) {
    let key="    fn credit(";
    assert_eq!(engine.matches(key).count(),1);
    *engine=engine.replace(key,"    pub(crate) fn credit(");
    let begin=fpu.find("pub unsafe fn run_wide<").unwrap();
    let start=begin+fpu[begin..].find("            let mut group = Group::new(tile, mesh,").unwrap();
    let end=start+fpu[start..].find("        } else {\n            let (q, g) = query_buffers(").unwrap();
    fpu.replace_range(start..end,include_str!("peak_kv.rs.in"));
}

pub fn grouped_long(engine:&mut String) {
    // The generated engine serves only WIDTH=512. The resident short
    // launch retains the single-chunk ABI. The layer image carries the
    // BRISC epoch between calls, so no tile can observe a premature reset.
    let f=engine.find("    pub fn specialize<").unwrap();
    let begin=f+engine[f..].find("        if WIDTH != 1 {").unwrap();
    let end=begin+engine[begin..].find("    fn core_run<").unwrap();
    engine.replace_range(begin..end,r#"        let mut epoch=0;
        let mut cycles=0u32;
        let extra=if SPECIAL { a & 63 } else { 0 };
        for i in 0..=extra {
            let arg=if SPECIAL { super::chunk_arg(a,i) } else { a };
            cycles=cycles.wrapping_add(core_run::<H,WIDTH,MATRIX,LONG,SPECIAL,C>(
                t,arg,&mut epoch,i==extra
            ));
        }
        cycles
    }
"#);
    let core=engine.find("    fn core_run<").unwrap();
    let arg=core+engine[core..].find("        a: u32,\n").unwrap()+"        a: u32,\n".len();
    engine.insert_str(arg,"        epoch: &mut u32,\n        last_chunk: bool,\n");
    for (key,code) in [
        ("let mut team = Team::<WIDTH> { t, h, epoch: 0 };","let mut team = Team::<WIDTH> { t, h, epoch: *epoch };"),
        ("        team.sync();\n        if h == 0 {\n            unsafe {\n                for i in 0..9 {",
         "        team.sync();\n        *epoch=team.epoch;\n        if h == 0 && last_chunk {\n            unsafe {\n                for i in 0..9 {")
    ] {
        assert_eq!(engine.matches(key).count(),1);
        *engine=engine.replace(key,code);
    }
}

pub fn overlap_rows(engine:&mut String) {
    let begin=engine.find("    fn core_run<").unwrap();
    let key="        let logits = a >> 27 & 1 != 0;";
    let at=begin+engine[begin..].find(key).unwrap()+key.len();
    engine.insert_str(at,"\n        let stream=super::row_io(layer, trace || a>>25&1!=0, x_chunk, last_chunk);");
    for (from,to) in [
        ("if h == 0 && layer != 0 {\n                    stream_io(",
         "if h == 0 && stream!=0 && *epoch!=0 {\n                    // Already fetched by the previous chunk.\n                } else if h == 0 && layer != 0 {\n                    stream_io("),
        ("} else if p == 1 || p == 3 {\n                        wide_norm(t,h,l*4+p,owners,0);",
         "} else if p == 1 || p == 3 {\n                        wide_norm(t,h,l*4+p,owners,if p==3 {stream}else{0});"),
        ("if layer != 0 && layer < 52 && H == 0 {",
         "if stream==0 && layer != 0 && layer < 52 && H == 0 {"),
    ] {
        assert_eq!(engine.matches(from).count(),1,"{from}");
        *engine=engine.replace(from,to);
    }
}

pub fn terminal_kv(engine:&mut String) {
    // No later layer reads the terminal residual on intermediate chunks.
    // The layer's complete K/V append and the final request's head remain
    // mandatory. Earlier layers still evaluate all incoming query rows.
    let intro="                for p in 0..4 {\n                    let (rows, k) = shape(p << 26);";
    let begin=engine.find("                            // Avoid a final 64-token wave").unwrap();
    let end=begin+engine[begin..].find("                        } else if !is_prefill {").unwrap();
    engine.replace_range(begin..end,r#"                            // Only wave 2 contains token 511. Keep the original
                            // row assignment, causal mask and arithmetic on that wave.
                            let tail = l == 51 && logits && !tap && !trace && b == 512;
                            for wave in 0..super::super::peak_wire::query_waves(kv_only || tail) {
                                let offset=wave*192;
                                flash::<H, WIDTH, C>(&mut team,if tail {1} else {(b-offset).min(192)},pos,l,offset/64,kv_only);
                            }
"#);
    let at=engine.find(intro).unwrap();
    engine.insert_str(at,"                let kv_only=super::super::peak_wire::kv_only(l,logits,tap,trace);\n");
    let end="                        start = if h == 2 { clock() } else { 0 };\n                    }\n                }\n                if (trace || tap) && h == 0 {";
    assert_eq!(engine.matches(end).count(),1);
    let at=engine.find(end).unwrap()+end.find("\n").unwrap();
    engine.insert_str(at,"\n                        if kv_only { break; }");
    let f=engine.find("    fn flash<const H:").unwrap();
    let stop=f+engine[f..].find("    // Each bank receives").unwrap();
    let mut flash=engine[f..stop].to_owned();
    for (old,new) in [
        ("_big: bool,","kv_only: bool,"),
        ("let wave = offset / 3;", "let wave = if b == 1 { 2 } else { offset / 3 };"),
        ("                    for j in 0..32 {","                    for j in 0..if kv_only {0} else {32} {"),
        ("if t < height * 12 && t % 6 < cols {","if !kv_only && t < height * 12 && t % 6 < cols {"),
        ("if offset == 6 {","if wave == 2 || kv_only {")
    ] {
        assert_eq!(flash.matches(old).count(),1,"{old}");
        flash=flash.replace(old,new);
    }
    if flash.contains("peak_x::o_input(") {
        // One logical row, one worker per head. Pad to the minimum
        // supported 32-row pipeline shape. Slot 31 is causal row 63.
        for (old, new) in [
            ("let cols = 6;", "let single = b == 1; let cols = if single {4} else {6};"),
            ("let height = 10;", "let height = if single {4} else {10};"),
            ("for j in 0..if kv_only {0}", "for j in 0..if kv_only || (single && token != 511) {0}"),
            ("let (peer, q, g) = f::query(token, j);", r#"let (peer, q, g) = if single {
                            let (q,g) = f::query_buffers(2);
                            (j/16*6 + j%16/4*12 + j%4, q+31*512, g+31*512)
                        } else { f::query(token, j) };"#),
            ("let (block, head, within, rows) = f::assignment(wave, rank);", r#"let (block, head, within, rows) = if single {
                if ROLE == 0 && hart == 0 {
                    let (q,g) = f::query_buffers(2);
                    for i in 0..31*128 {
                        unsafe {
                            ((q+i*4) as *mut u32).write_volatile(0);
                            ((g+i*4) as *mut u32).write_volatile(0x3f800000);
                        }
                    }
                }
                (7, rank, 32, 32)
            } else { f::assignment(wave, rank) };"#),
            ("for i in 0..rows {\n                    let token = block", "for i in (if single {31} else {0})..rows {\n                    let token = block"),
            ("let head = f::strip_head(head + (within + i) / 64, token);", "let head = if single {head} else {f::strip_head(head + (within + i) / 64, token)};"),
        ] {
            assert_eq!(flash.matches(old).count(),1,"{old}");
            flash = flash.replace(old,new);
        }
    }
    engine.replace_range(f..stop,&flash);
}

// Use the same resident expansion for the first 512 rows of a long
// window, keeping the layer-major input/output and argument encoding.
// The original layer image serves all subsequent chunks unchanged.
pub fn seed_layer(engine:&str)->String {
    let mut src=engine.to_owned();
    for (from,to) in [
        ("    const SEED: bool = false;", "    const SEED: bool = true;"),
        ("prefill::<H, MATRIX, WIDTH, SPECIAL>(","prefill::<H, MATRIX, WIDTH, false>("),
        ("WIDTH == 2 || MATRIX && !C::MILLION && a & (1 << 18) != 0,", "true,"),
        // Later chunks may need O and the complete FFN even on layer 52.
        ("let kv_only=super::super::peak_wire::kv_only(l,logits,tap,trace);", "let kv_only=false;")
    ] {
        assert_eq!(src.matches(from).count(),1,"{from}");
        src=src.replace(from,to);
    }
    src
}

pub fn scalar_mask(hw:String)->String {
    let old="crate::tt_bare::trisc2::rvv::fill_face(base + a * 4, bits, b - a);";
    assert_eq!(hw.matches(old).count(),1);
    hw.replace(old, "for i in a..b { ((base + i*4) as *mut u32).write_volatile(bits); }")
}

pub fn prompt(engine:&mut String) {
    // Uploaded as compressed only for aligned 512-token launches, and
    // only in the first layer of a layer-major window. Do not prefetch
    // from its GDDR row as if it were a full FP32 residual.
    let key="        let stream=super::row_io(layer, trace || a>>25&1!=0,";
    assert_eq!(engine.matches(key).count(),1);
    *engine=engine.replace(key,r#"        let compressed=a & super::super::peak_embed::FLAG != 0;
        let stream=super::row_io(layer, trace || compressed || a>>25&1!=0,"#);
    let key="                if h == 0 && stream!=0 && *epoch!=0 {";
    assert_eq!(engine.matches(key).count(),1);
    engine.insert_str(engine.find(key).unwrap(),include_str!("peak_prompt.rs.in"));
}

// Reduce the 512-row resident code to three copies of the outer loop.
// BRISC/NCRISC share scalar and NoC code. TRISC0/1 can both issue Tensix
// operations. Only TRISC2 may reach the RVV and FP32 math helpers. Each
// of the five harts still receives its own timing and barrier state.
pub fn compact_harts(engine: &mut String) {
    let start=engine.find("    fn core_run<").unwrap();
    let end=start+engine[start..].find("\n    }").unwrap();
    let mut core=engine[start..end].to_owned();
    for (from,to) in [
        ("        let h = H;",""),
        ("        last_chunk: bool,","        last_chunk: bool,\n        h: u32,"),
        ("if H == 2 && (WIDTH == 512","if H == 2 && h == 2 && (WIDTH == 512"),
        ("if h == 4 && !head_only","if H == 4 && !head_only"),
        ("if h==4 {\n                                scale","if H==4 {\n                                scale"),
        ("if h==2 { hw_nvfp4::load_pair","if H==2 && h==2 { hw_nvfp4::load_pair"),
        ("if h==3 { super::super::peak_vec::scale_dst","if H==2 && h==3 { super::super::peak_vec::scale_dst"),
        ("if H == 3 {\n                            total += mc\n                        } else if H == 0 {","if h == 3 {\n                            total += mc\n                        } else if h == 0 {"),
        ("layer < 52 && H == 0 {", "layer < 52 && h == 0 {"),
        ("flash::<H, WIDTH, C>(&mut team,","flash_harts::<H, WIDTH, C>(h,&mut team,"),
    ] {
        assert_eq!(core.matches(from).count(),1,"{from}");
        core=core.replace(from,to);
    }
    engine.replace_range(start..end,&format!("    #[inline(never)]\n{core}"));
    for (from,to) in [
        ("cycles=cycles.wrapping_add(core_run::<H,WIDTH,MATRIX,LONG,SPECIAL,C>(\n                t,arg,&mut epoch,i==extra\n            ));",r#"cycles=cycles.wrapping_add(if H<2 {
                core_run::<0,WIDTH,MATRIX,LONG,SPECIAL,C>(t,arg,&mut epoch,i==extra,H)
            } else if H<4 {
                core_run::<2,WIDTH,MATRIX,LONG,SPECIAL,C>(t,arg,&mut epoch,i==extra,H)
            } else {
                core_run::<4,WIDTH,MATRIX,LONG,SPECIAL,C>(t,arg,&mut epoch,i==extra,H)
            });"#),
        // Both data movers execute one projection scheduler. Bit zero
        // selects a distinct NoC job. Limit it to 0/1 so that neither
        // branch can reach the TRISCs' Tensix instructions.
        (r#"if H == 0 {
            prefill_projection::<WIDTH, RING_READ, 0>(team, k, groups, w, hi, bfp, H)
        } else if H == 1 {
            prefill_projection::<WIDTH, RING_READ, 1>(team, k, groups, w, hi, bfp, H)"#,
         r#"if H < 2 {
            prefill_projection::<WIDTH, RING_READ, 0>(team, k, groups, w, hi, bfp, team.h)"#),
        ("        let H = DOMAIN;", "        let H = if DOMAIN < 2 { hart & 1 } else { DOMAIN };"),
        ("prefill_projection::<WIDTH, RING_READ, 2>(team, k, groups, w, hi, bfp, H)", "prefill_projection::<WIDTH, RING_READ, 2>(team, k, groups, w, hi, bfp, team.h)"),
        ("peak_x::route(t,H,count","peak_x::route(t,team.h,count"),
        ("peak_x::gather(t,H,count","peak_x::gather(t,team.h,count"),
        ("if H==2 { hw_nvfp4::load_pair(src,src+16384); }","if H==2 && team.h==2 { hw_nvfp4::load_pair(src,src+16384); }"),
    ] {
        assert_eq!(engine.matches(from).count(),1,"{from}");
        *engine=engine.replace(from,to);
    }
}

// Redirect each 128-element attention output to its final O input
// worker. The team.sync after the last flash wave already retires
// all of these writes, so stage_x no longer needs a second transfer.
pub fn direct_o(engine: &mut String) {
    let old = r#"                    attn_packet(
                        f::OUT + i * 512,
                        token % 120,
                        0x90000 + token / 120 * 0x28000 + (group * 16 + head) * 512,"#;
    let new = r#"                    let (dst,addr)=super::super::peak_x::o_input(token,group*16+head);
                    attn_packet(
                        f::OUT + i * 512,
                        dst,
                        addr,"#;
    assert_eq!(engine.matches(old).count(),1);
    *engine=engine.replace(old,new);
}

// The 512-row layout has 2 or 3 complete 16-token strips per worker.
// Keep the same final FP32 gate multiply, then perform RNE on that hart.
// Each of the 16 O sources collects 4 x 64 x 512 BF16 values in the
// exact order expected by projection_multicast. No extra barrier is
// needed after the existing per-wave ACK drain and team.sync.
pub fn tile_o(engine:&mut String,fpu:&mut String) {
    let at=engine.find("    fn flash_harts<").unwrap();
    let start=at+engine[at..].find("                for i in 0..rows {\n                    let token = block * 64").unwrap();
    let end=start+engine[start..].find("\n                attn_drain();").unwrap();
    engine.replace_range(start..end,r#"                for i in (0..rows).step_by(16) {
                    use super::super::peak_x;
                    let token = block * 64 + (within + i) % 64;
                    let head = f::strip_head(head + (within + i) / 64, token);
                    let (peer,base) = peak_x::o_strip(token,group*16+head);
                    for face in 0..8 {
                        attn_packet(f::OUT+peak_x::o_local(i,face),peer,base+face*2048,512);
                    }
                }"#);
    let at=engine.find("    pub(crate) fn stage_x<").unwrap();
    let gate=at+engine[at..].find("        let t=team.t;").unwrap();
    engine.insert_str(gate,"        if count==8 { return; }\n");
    let at=fpu.find("unsafe fn finish_flash(").unwrap();
    let end=at+fpu[at..].find("\n}").unwrap();
    let mut code=fpu[at..end].to_owned();
    for (from,to) in [
        (r#""2:", "flw ft7,0({state})","#,r#""csrrwi {saved},vxrm,1",
            "2:", "flw ft7,0({state})", "mv {o},{dst}","#),
        (r#""vse32.v v0,({dst})",
            "addi {gate},{gate},128", "addi {dst},{dst},128","#,
         r#""vsetvli {tmp},zero,e16,m4,ta,ma", "vnclipu.wi v16,v0,16",
            "vsetivli zero,16,e16,m2,ta,ma", "vse16.v v16,({o})",
            "addi {o},{o},512", "vse16.v v18,({o})", "addi {o},{o},512",
            "addi {gate},{gate},128","#),
        (r#""5:", "bne {dst},{end},2b","#,
         r#""5:", "addi {dst},{dst},32", "andi {tmp},{dst},511",
            "bnez {tmp},7f", "add {dst},{dst},{next}", "7:",
            "bne {gate},{end},2b", "csrw vxrm,{saved}","#),
        ("end=in(reg)OUT + rows * 512,",
         "end=in(reg)g+rows*512, saved=out(reg)_, o=out(reg)_, next=in(reg)3584u32,"),
        (".option arch,+f,+zve32f", ".option arch,+f,+zicsr,+zve32f"),
    ] {
        assert_eq!(code.matches(from).count(),1,"{from}");
        code=code.replace(from,to);
    }
    fpu.replace_range(at..end,&code);
}
