pub fn projection(mut engine: String, legacy_mask: bool) -> String {
    let begin = engine.find("    #[inline(never)]\n    pub(crate) fn prefill<").unwrap();
    let end = engine[begin..].find("    // Between untilize barriers").unwrap() + begin;
    let paired = engine[begin..].find("            if paired {\n                // Both products").unwrap() + begin;
    let stop = engine[paired..].find("            // Untilize two groups").unwrap() + paired;
    let body = include_str!("projection.rs.in")
        .replace("    // SEED_IO",include_str!("peak_seed.rs.in"))
        .replace("            // PAIRED_ACTIVATION\n", &engine[paired..stop]);
    engine.replace_range(begin..end, &body);
    engine.insert_str(begin, &format!("    const LEGACY_MASK: bool = {legacy_mask};\n"));
    let at=engine.find("    pub struct Team<const WIDTH:").unwrap();
    engine.insert_str(at,include_str!("peak_sync.rs.in"));
    let publish="            self.publish(0, 0)";
    assert_eq!(engine.matches(publish).count(),1);
    engine=engine.replace(publish, r#"            local_gate::<WIDTH>().wait();
            if self.h==0 {
                self.epoch+=1;
                sync_tiles(self.t,self.epoch);
            }
            local_gate::<WIDTH>().wait();"#);
    engine
}

pub fn projection_hw(mut hw: String) -> String {
    let start = hw.find("    pub fn matrix_panels<").unwrap();
    let end = hw[start..].find("    // TRISC0 unpacks").unwrap() + start;
    let mut matrix = hw[start..end].to_owned();
    let fmt = "let fmt = fmt & 255;";
    let acquire = "configure(if rows { 124 } else { 76 }, x / 16 - 1);";
    let release = "op(0xa2400006);\n                drain();";
    assert_eq!(matrix.matches(fmt).count(), 1);
    assert_eq!(matrix.matches(acquire).count(), 1);
    assert_eq!(matrix.matches(release).count(), 1);
    matrix = matrix.replace(fmt, r#"
        use super::super::{engine::device::counter, projection_schedule::*};
        let local_ack = panels == 32 && !SHARED && fmt & (1 << 17) != 0;
        let row_pack = panels == 32 && !SHARED && fmt & 65536 != 0;
        let extra = fmt >> 18 & 7;
        let step = fmt >> 10 & 63;
        let read_x = panels == 32 && !SHARED && fmt & 256 != 0;
        let retire_x = panels == 32 && !SHARED && fmt & 512 != 0;
        let fmt = fmt & 255;"#)
        .replace("x + s * 65536", "x + (if read_x && s>=8 {extra_slice(extra,s)}else{s}) * 65536")
        .replace(acquire, &format!(r#"
                if read_x && s == 8 {{
                    wait_marker(0x1b600, step + 1);
                    configure(76, 0x80000 / 16 - 1);
                }}
                if read_x && s<8 && s % 2 == 0 {{
                    if local_ack {{
                        let lane = s / 2 % 2;
                        let niu = 0xffb20000u32 + (lane << 16);
                        let start = (X_READY + lane * 64) as *mut u32;
                        if step == 0 {{
                            if s < 4 {{
                                // The release multicast (except its source)
                                // has already started on
                                // this recipient. The first X credit for this lane
                                // is still local, so the relay cannot have sent X.
                                unsafe {{
                                    start.write_volatile(((niu + 0x2f0) as *const u32).read_volatile());
                                }}
                            }}
                        }} else {{
                            // Blackhole NIU_SLV_WR_ACK_SENT increments after the
                            // complete L1 write. Eight packets per quarter, with
                            // no other non-posted writes between team barriers.
                            let ack = (niu + 0x2c4) as *const u32;
                            unsafe {{
                                let first = start.read_volatile();
                                while !x_delivered(first,ack.read_volatile(),step,s) {{}}
                            }}
                            fence();
                        }}
                    }} else if step != 0 {{
                        wait_marker(X_READY + s / 2 * 64, step);
                    }}
                }}
                {acquire}"#))
        .replace(release, &format!(r#"{release}
                if let Some(epoch) = x_release(step, retire_x, s) {{
                    counter(X_FREE).swap(epoch);
                }}"#));
    // Keep the shared QK/PV height, mask and replay hooks intact.
    projection_setup(&mut matrix);
    let gate = "        // Protect live Dst";
    let pack = "pack_rows::<FAST>((s & 1) * 256, 16384);";
    let reset = "                    configure(71, 0);";
    for key in [gate, pack, reset] {
        assert_eq!(matrix.matches(key).count(), 1);
    }
    matrix = matrix.replace(gate, r#"        if H == 2 && row_pack {
            direct_cfg(220, 1);
            fence();
        }
        // Protect live Dst"#)
        .replace(pack, include_str!("projection_pack.rs.in").trim_end())
        .replace(reset, r#"                    configure(71, 0);
                    if row_pack { direct_cfg(220, 0); }"#);
    hw.replace_range(start..end, &matrix);
    replay_pack_rows(&mut hw);
    hw.replace("matches!(WIDTH, 2 | 3 | 256)", "matches!(WIDTH, 2 | 3 | 256 | 512)")
        .replace("let strip = (addr - 0x40000) / 8192;", "let strip = addr % 65536 / 8192;")
        .replace("0x40000 + strip * 256", "(addr & !65535) + strip * 256")
        .replace("pack::<FAST, WIDTH>(0x40000 + p * 8192,", "pack::<FAST, WIDTH>(dst + p * 8192,")
        .replace("if H == 2 {\n            for (i, v) in [(1, 0), (49, 0)", "let dst = if base & 1 == 0 { 0x40000 } else { 0x80000 }; let base = base & !1; if H == 2 {\n            for (i, v) in [(1, 0), (49, 0)")
}

// For compact prefill images whose products are all row-major.
// Apply before any attention-specific replay and height changes.
pub(crate) fn projection_small(hw: &mut String) {
    let start = hw.find("    pub fn matrix_panels<").unwrap();
    let end = hw[start..].find("    // TRISC0 unpacks").unwrap() + start;
    let mut matrix = hw[start..end].to_owned();
    projection_setup(&mut matrix);
    hw.replace_range(start..end, &matrix);
    replay_pack_rows(hw);
}

fn replay_pack_rows(hw: &mut String) {
    let start = hw.find("    fn pack_rows<const FAST: bool>").unwrap();
    let end = start + hw[start..].find("    fn batch_pack_group").unwrap();
    let mut pack = hw[start..end].to_owned();
    let rows = "unsafe { crate::tt_bare::tensix::pack_rows::<64, 0>() }";
    assert_eq!(pack.matches(rows).count(), 1);
    pack = pack.replace(rows, r#"// AddrMod 3 advances Dst Y by four after each PACR.
            // Record nine rows, replay six times, then flush row 63.
            // This T2 replay is local to the pack. STALLWAIT uses C3
            // only. SrcA and SrcB may already hold a future QK when
            // PACR must release Dst. Block SETC16 (B7) and PACR (B2).
            unsafe {
                crate::tt_bare::tensix_seq!(0xb2280004u32, 0x50840000u32, 0x04000093u32);
                crate::tt_bare::tensix_seq!(repeat 9; 0x41018000u32);
                crate::tt_bare::tensix_seq!(repeat 6; 0x04000090u32);
                crate::tt_bare::tensix_seq!(0x41018001u32, 0xa2420008u32, 0xb2280000u32)
            }"#);
    hw.replace_range(start..end, &pack);
}

fn projection_setup(matrix: &mut String) {
    let begin = matrix.find("        let configure =").unwrap();
    let end = begin + matrix[begin..].find("        let shape =").unwrap();
    matrix.replace_range(begin..end, "        let configure = direct_cfg;\n");
    let begin = matrix.find("            if H == 2 {").unwrap();
    let end = begin + matrix[begin..].find("                let nop = 0x02000000;").unwrap();
    matrix.replace_range(begin..end, include_str!("projection_setup.rs.in"));
    let begin = matrix.find("                    for (i, v) in [\n                        (12, 64 << 16),").unwrap();
    let end = begin + matrix[begin..].find("                    fence();").unwrap();
    matrix.replace_range(begin..end, r#"                    // H2 set cfg70 before the gate. Hold accumulation
                    // mode fixed through this product's last PACR.
                    if s == 0 {
                        direct_cfg(12, 64 << 16);
                        direct_cfg(18, 1);
                        direct_cfg(68, 0);
                        direct_cfg(40, 0);
                        direct_cfg(71, (accumulate as u32) << 19);
                    }
                    direct_cfg(69, y / 16 - 1);
"#);
    let reset = "if !SHORT || panels == 32 {\n                    configure(71, 0);";
    assert_eq!(matrix.matches(reset).count(), 1);
    *matrix = matrix.replace(reset, "if s + 1 == slices {\n                    configure(71, 0);");
}

// Helper expanders use the low bits of an aligned panel address to
// select one of eight 64 KiB slots. Normal and QKV panels retain their
// original destinations. Only the full-size BFP8 image uses this ABI.
pub fn assist(engine: &mut String, hw: &mut String) {
    let flag = "const ASSIST_EXPAND: bool = false;";
    assert_eq!(engine.matches(flag).count(), 1);
    *engine = engine.replace(flag, "const ASSIST_EXPAND: bool = true;");
    let select = "let dst = if base & 1 == 0 { 0x40000 } else { 0x80000 };\n        let base = base & !1;";
    assert_eq!(hw.matches(select).count(), 1);
    *hw = hw.replace(select, r#"let dst = if base & 8 != 0 {
            0x20000 + (base & 7) * 65536
        } else if base & 1 == 0 { 0x40000 } else { 0x80000 };
        let base = base & !15;"#);
}

// Kept in the long image only. The small, seed and resident images do
// not pay for cross-K W credits, or for the QKV helper permutation.
pub fn projection_long(hw: &str) -> String {
    let mut hw = hw.to_owned();
    let a = hw.find("    pub fn matrix_panels<").unwrap();
    let b = a + hw[a..].find("    // TRISC0 unpacks").unwrap();
    let mut body = hw[a..b].to_owned();
    for (from, to) in [
        ("        let fmt = fmt & 255;", r#"        let fused = local_ack && slices > 10;
        let duo = fused && !row_pack;
        let qstream = !local_ack && read_x && retire_x;
        let insert = qstream && slices == 13 * (8 + EXTRA);
        let fmt = fmt & 255;"#),
        ("        for s in 0..slices {", r#"        // All 512-row products have even span. Dst parity and
        // accumulator order therefore survive every K transition.
        let count = if fused { slices >> 3 } else if qstream { 13 } else { 1 };
        let span = if insert { 8 + EXTRA } else if fused || qstream { 8 } else { slices };
        for ix in 0..count {
            let step = if fused || qstream { ix >> (duo as u32) } else { step };
            let read_x = if fused { !duo || ix % 2 == 0 } else { read_x };
            let retire_x = if fused { !duo || ix % 2 == 1 } else { retire_x };
            let accumulate = if fused || qstream { step != 0 } else { accumulate };
            let right = right + (ix & 1) * 65536;
            let y = y + if duo && ix % 2 == 1 { 131072 } else { 0 };
            if H == 2 && (fused || qstream) {
                counter(if qstream { Q_READY } else { W_READY }).wait(ix + 1);
                configure(76, right / 16 - 1);
            }
            for s in 0..span {"#),
        ("            let first = first && s == 0;", r#"            let first = first && ix == 0 && s == 0;
            let sub = if insert { q_issue(s) } else { s };"#),
        ("if read_x && s>=8 {extra_slice(extra,s)}else{s}",
         "if insert && sub >= 8 { q_slice(extra, sub) } else { sub }"),
        ("            let y = y + s * 16384;\n            if H == 2 {", r#"            let issued = s;
            let s = sub;
            let y = y + s * 16384;
            let s = issued;
            if H == 2 {
                let s = sub;
                // Shared W is ready at slot 8. Return to the primary
                // panel at slot 4, then reuse the shared W at slot 9.
                if insert && s == 9 {
                    configure(76, 0x80000 / 16 - 1);
                }
                if insert && s == 4 {
                    configure(76, right / 16 - 1);
                }"#),
        ("                if let Some(epoch) = x_release(step, retire_x, s) {",
         r#"                // C1 and C2 then Manual TTSync retire every L1 read
                // before H0 can send this generation's X and W credits.
                let epoch = if qstream {
                    q_release(step, issued, span)
                } else {
                    x_release(step, retire_x, s)
                };
                if let Some(epoch) = epoch {"#),
        ("                if s + 1 == slices {\n                    configure(71, 0);",
         "                if s + 1 == span && ix + 1 == count {\n                    configure(71, 0);"),
        ("        }\n        if H >= 2 && (!SHORT || H != 2) {",
         r#"            }
            if H == 2 && fused { counter(W_FREE).swap(ix + 1); }
        }
        if H >= 2 && (!SHORT || H != 2) {"#),
        ("op(0xa2400006);", "op(0xa2440006);"),
        ("op(0xa2010010);", "op(0xa2210010);"),
        ("                    if s == 0 {\n                        direct_cfg(12, 64 << 16);",
         "                    if sub == 0 {\n                        direct_cfg(12, 64 << 16);"),
    ] {
        assert_eq!(body.matches(from).count(), 1, "{from}");
        body = body.replace(from, to);
    }
    // Indent the old slice loop inside the new panel loop.
    let start = body.find("            for s in 0..span {\n").unwrap() + "            for s in 0..span {\n".len();
    let stop = body.find("            }\n            if H == 2 && fused {").unwrap();
    let inner = body[start..stop].lines().map(|line| format!("    {line}\n")).collect::<String>();
    body.replace_range(start..stop, &inner);
    hw.replace_range(a..b, &body);
    hw
}
