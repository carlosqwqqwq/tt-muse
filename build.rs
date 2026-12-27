// tt_bare hashes the entire module text into the image. Instrument private
// OUT_DIR copies only. Fail closed if an upstream phase boundary moves.
use std::{env, fs, path::PathBuf};
#[path = "build/decode.rs"]
mod decode;
#[path = "build/dflash.rs"]
mod dflash;
#[path = "build/patch.rs"]
mod patch;
#[path = "src/peak_assist_build.rs"]
mod peak_assist;
#[path = "src/peak_build.rs"]
mod peak_build;
#[path = "src/peak_gemm_build.rs"]
mod peak_gemm;
#[path = "src/peak_million_build.rs"]
mod peak_million;
#[path = "src/peak_pipe_build.rs"]
mod peak_pipe;
#[path = "src/peak_policy.rs"]
mod peak_policy;
#[path = "src/peak_softmax_build.rs"]
mod peak_softmax;
#[path = "src/peak_trace_build.rs"]
mod peak_trace;
#[path = "build/phase_hooks.rs"]
mod phase_hooks;
#[path = "build/prefill.rs"]
mod prefill;
#[path = "build/tail.rs"]
mod tail;
#[path = "build/trace.rs"]
mod trace;
#[path = "build/verify.rs"]
mod verify;
#[path = "build/xray.rs"]
mod xray;

use dflash::draft_body8;
use patch::{after, before};
use prefill::{optimized_prefill, prefill_feature};

fn main() {
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_B8_MOMENTS");
    println!("cargo:rerun-if-changed=src/batch_moments.rs.in");
    println!("cargo:rustc-check-cfg=cfg(muse_draft_body8)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_DFLASH_BODY");
    if draft_body8() {
        println!("cargo:rustc-cfg=muse_draft_body8");
    }
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PEAK");
    println!("cargo:rerun-if-changed=src/peak_policy.rs");
    println!("cargo:rustc-check-cfg=cfg(muse_peak)");
    if optimized_prefill() {
        println!("cargo:rustc-cfg=muse_peak");
    }
    println!("cargo:rustc-check-cfg=cfg(muse_peak_million)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_1M_OFFLOAD");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_1M_PACR");
    println!("cargo:rerun-if-changed=src/million_pacr.rs.in");
    println!("cargo:rerun-if-changed=src/million_sum.rs.in");
    println!("cargo:rerun-if-changed=src/million_state.rs.in");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_PREFILL_1M");
    println!("cargo:rerun-if-changed=src/peak_million_build.rs");
    println!("cargo:rerun-if-changed=src/peak_million.rs");
    println!("cargo:rerun-if-changed=src/kv_bfp4.rs");
    println!("cargo:rerun-if-changed=src/packed_softmax.rs.in");
    println!("cargo:rerun-if-changed=src/packed_global.rs.in");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_VERIFY_FINE");
    println!("cargo:rerun-if-changed=src/verify_fine.rs.in");
    println!("cargo:rerun-if-changed=src/verify_gate.rs.in");
    println!("cargo:rerun-if-changed=src/softmax_pack_q.rs.in");
    println!("cargo:rerun-if-changed=src/softmax_fine.rs.in");
    println!("cargo:rerun-if-changed=src/packed_decode.rs.in");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_DFLASH_HIFI2");
    println!("cargo:rerun-if-changed=src/draft_geometry.rs.in");
    println!("cargo:rerun-if-changed=src/draft_attention.rs.in");
    println!("cargo:rerun-if-changed=src/draft_qkv.rs.in");
    println!("cargo:rerun-if-changed=src/draft_stream.rs.in");
    println!("cargo:rerun-if-changed=src/draft_select.rs.in");
    println!("cargo:rerun-if-changed=src/draft_conv.rs.in");
    println!("cargo:rerun-if-changed=src/draft_ring.rs.in");
    println!("cargo:rerun-if-changed=src/verify_thirtytwo.rs.in");
    println!("cargo:rerun-if-changed=src/verify_sixteen.rs.in");
    println!("cargo:rerun-if-changed=src/verify_hybrid_suffix.rs.in");
    println!("cargo:rerun-if-changed=src/verify_hybrid.rs.in");
    println!("cargo:rerun-if-changed=src/verify_append.rs.in");
    println!("cargo:rerun-if-changed=src/verify_hybrid_poly.rs.in");
    println!("cargo:rerun-if-changed=src/margin_reduce.rs.in");
    println!("cargo:rerun-if-changed=src/verify_eight.rs.in");
    println!("cargo:rerun-if-env-changed=MUSE_XRAY");
    println!("cargo:rerun-if-changed=build/xray.rs");
    println!("cargo:rerun-if-changed=src/tree_block.rs.in");
    println!("cargo:rerun-if-changed=src/eight_matrix.rs.in");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut kernels = String::new();
    println!("cargo:rerun-if-changed=src/peak_attn_correct.rs.in");
    println!("cargo:rustc-check-cfg=cfg(muse_causal_mask)");
    println!("cargo:rerun-if-env-changed=MUSE_BUILD_CAUSAL_MASK");
    let causal = env::var("MUSE_BUILD_CAUSAL_MASK").as_deref() != Ok("0");

    if causal {
        prefill::causal_images(&out, &mut kernels);
    }
    // Later passes specialize the module declarations emitted by earlier passes.
    let (window_hw, window_kernels) = decode::window(&out, &mut kernels);
    trace::assemble(&out, &mut kernels, window_hw, &window_kernels);
    decode::parallel(&out, &mut kernels);
    dflash::assemble(&out, &mut kernels);
    let warm_pair = tail::assemble(&out, &mut kernels);
    prefill::assemble(&out, &mut kernels, causal, warm_pair);
    fs::write(out.join("profiled.rs"), kernels).unwrap();
}
include!("src/peak_attn_build.rs");
