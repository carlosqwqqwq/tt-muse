//! Switches shared by the build script and the host kernel selector.
//! The configuration never changes MUSE_WIDE, MUSE_MLP or KV precision.

pub fn enabled(default: bool, value: Option<&str>) -> bool {
    match value {
        Some("1") => true,
        Some("0") => false,
        None => default,
        Some(value) => panic!("expected 0 or 1, got {value:?}"),
    }
}

/// Removing a specialized transfer can increase code size. In particular
/// the generic tt_bare transfer and KV group include their own control
/// logic. These defaults apply only to the automatic build. Individual
/// experiments based on MUSE_BUILD_PEAK=0 retain their original switches.
#[allow(dead_code)]
pub struct WideBundle {
    pub direct: bool,
    pub cast: bool,
    pub stream: bool,
    pub norm: bool,
    pub assist: bool,
}

#[allow(dead_code)]
impl WideBundle {
    pub fn resolve(projection: bool, attention: bool, x: bool, io: bool, multicast: bool) -> Self {
        let direct = projection && attention && io;
        let cast = direct && multicast;
        let generic = projection && attention && !cast;
        Self {
            direct,
            cast,
            stream: projection && (!direct || cast),
            norm: x && attention && !generic,
            assist: projection && !generic,
        }
    }
}

#[allow(dead_code)] // Only the build script selects guest GLU templates.
pub fn glu_pipe(optimized: bool, value: Option<&str>) -> &str {
    match value {
        Some(v @ ("0" | "1" | "2")) => v,
        None => {
            if optimized {
                "2"
            } else {
                "0"
            }
        }
        Some(value) => panic!("MUSE_BUILD_GLU_PIPE must be 0, 1 or 2, got {value:?}"),
    }
}

/// A continuation must have the same weight format and use the packed
/// 512-row ABI at its absolute position. Preserve the BF16 resident H path.
#[allow(dead_code)]
pub fn can_append(optimized: bool, mode: Option<&str>, v2: bool, pos: usize, packed: usize) -> bool {
    optimized && !v2 && matches!(mode, Some("A" | "B"))
        && pos == packed && pos.is_multiple_of(512)
}

/// The layer-major path uses a temporary BFP8 copy. It can start earlier
/// only in modes whose regular path also uses BFP8. Keep the original
/// transition for baseline, V2, reference builds and explicit overrides.
#[allow(dead_code)] // Runtime only.
pub fn long(
    optimized: bool,
    mode: Option<&str>,
    million: bool,
    v2: bool,
    tokens: usize,
    forced: Option<&str>,
) -> bool {
    if tokens < 2048 || (million && (!optimized || v2 || !matches!(mode, Some("A" | "B")))) {
        return false;
    }
    if let Some(value) = forced {
        return value == "1";
    }
    if v2 {
        return true;
    }
    let threshold = match (optimized, mode) {
        (true, Some("A")) => 2048,
        (true, Some("B")) => 2560,
        _ => 4096,
    };
    tokens >= threshold
}
