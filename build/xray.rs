// Diagnostic images only. One writer per word after the launch join.
pub fn instrument(mut s: String) -> String {
    s.push_str(r#"
#[inline(never)]
pub(crate) fn xr(i:u32,start:u32){
    let p=(0x1f000+i*4) as *mut u32;
    unsafe{p.write_volatile(p.read_volatile().wrapping_add(crate::tt_bare::rdcycle().wrapping_sub(start)))}
}
"#);
    let mut patch = |a: &str, b: &str| {
        assert!(s.contains(a), "{a}");
        s = s.replacen(a, b, 1);
    };
    patch(
        "counter(0x1b700).swap(0);",
        "data(0x1f000,20).fill(0.);counter(0x1b700).swap(0);",
    );
    patch(
        "n += 1;\n                counter(0x1b500)",
        "xr(19,last);n+=1;\n                counter(0x1b500)",
    );
    patch(
        "let e = q\n                    .read(",
        "let last=clock();let e = q\n                    .read(",
    );
    patch("// BRISC owns", "let begin=clock(); // BRISC owns");
    patch("if dst != 0 {", "if dst != 0 { let st=clock();");
    patch(
        "q.wait(e).unwrap();\n                    counter(0x1b700)",
        "q.wait(e).unwrap();xr(if dst==0xd4000 {3}else{2},st);\n                    counter(0x1b700)",
    );
    patch(
        "while counter(0x1b540).load() < n + 1 - RING_SLOTS {\n                        serve(q);\n                    }",
        "if counter(0x1b540).load()<n+1-RING_SLOTS { let st=clock(); while counter(0x1b540).load()<n+1-RING_SLOTS {serve(q);} xr(1,st); }",
    );
    patch(
        "// RING_HEAD",
        "xr(0,begin); (0x1f014 as *mut u32).write_volatile(n);",
    );
    patch(
        "sem(4).wait(serial + i + 1);",
        "if sem(4).load()<serial+i+1 {let st=crate::tt_bare::rdcycle(); sem(4).wait(serial+i+1);super::xr(4,st);}",
    );
    patch(
        "// Begin compact batch packing",
        "let pack=clock(); // Begin compact batch packing",
    );
    patch(
        "let bytes = span * 1024;\n                    send(t, 0xbc000, 119, 0x88000 + t * bytes, bytes);",
        "xr(6,pack);let st=clock();let bytes=span*1024;send(t,0xbc000,119,0x88000+t*bytes,bytes);xr(7,st);",
    );
    patch("let mut offset=0;", "let mc=clock();let mut offset=0;");
    patch("self.epoch += 1;", "let pubstart=clock();self.epoch += 1;");
    patch(
        "q.multicast(One,slot(2),mesh,slot(2),false,tt::Axis::X).unwrap();\n                        }\n                    })",
        "q.multicast(One,slot(2),mesh,slot(2),false,tt::Axis::X).unwrap();q.barrier();xr(16,mc);\n                        }\n                    });xr(if n==0 {8}else{9},pubstart);",
    );
    patch(
        "send(t, y, owner * 8 + t % 8, dst, length);",
        "let st=clock();send(t,y,owner*8+t%8,dst,length);if grid {xr(10,st);}",
    );
    patch(
        "grid_project::<H>(t,count,k,length,pitch);",
        "let st=clock();grid_project::<H>(t,count,k,length,pitch);if H==2 {xr(11,st);}",
    );
    patch(
        "small_norm(addr, 128)",
        "{let st=clock();small_norm(addr,128);xr(12,st)}",
    );
    patch(
        "crate::tt_bare::trisc2::rvv::rope_rotate(addr, table);",
        "let st=clock();crate::tt_bare::trisc2::rvv::rope_rotate(addr,table);xr(13,st);",
    );
    patch(
        "f::batch_io(t, bank, addr, 0xd4000, BLOCK, true)",
        "let st=clock();f::batch_io(t,bank,addr,0xd4000,BLOCK,true);xr(14,st);",
    );
    patch(
        "if H == 4 {\n                        for j in (lane..groups)",
        "if H == 4 {let red=clock();\n                        for j in (lane..groups)",
    );
    patch(
        "                    }\n                    // H4 untilizes",
        "if grid {xr(15,red);}}\n                    // H4 untilizes",
    );
    s
}

// Keep trace and verifier images free of diagnostic instructions.
pub fn math(ring: &std::path::Path, dir: &std::path::Path, attrs: &mut String) {
    for file in ["hw_nvfp4.rs", "fpu_attn.rs"] {
        let src = ring.join("batch").join(file);
        let dst = dir.join(file);
        let text = std::fs::read_to_string(&src).unwrap();
        let code = if file == "hw_nvfp4.rs" {
            text.replace(
                "let mask=(y-0x54000)/16;",
                "let start=crate::tt_bare::rdcycle();let mask=(y-0x54000)/16;",
            )
            .replace(
                "if mask!=64 { mask_decode(mask,0); }",
                "if mask!=64 { mask_decode(mask,0); }super::super::engine::xr(17,start);",
            )
        } else {
            text.replace("if j.leader == 1 {","if j.leader == 1 {let start=crate::tt_bare::rdcycle();")
                .replace("slot(i), 17408, true);","slot(i), 17408, true);super::engine::xr(14,start);")
                .replace("if H == 4 { block_state(16); }","if H == 4 {let start=crate::tt_bare::rdcycle();block_state(16);super::engine::xr(18,start);}")
        };
        assert_ne!(code, text);
        std::fs::write(&dst, code).unwrap();
        *attrs = attrs.replace(src.to_str().unwrap(), dst.to_str().unwrap());
    }
}
