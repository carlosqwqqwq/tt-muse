//! Geometry shared by the host, the suffix images and the CPU layout tests.
//! Query rows occupy their absolute offset in a 64-token attention panel.
//! Projection rows, tap rows and the last-row head stay densely numbered.

/// A direct SFPU image processes one KV format throughout its launch.
/// Split 8+1 as 7+2, retaining single-token Decode only where necessary.
pub fn sfpu_tail_width(pos: usize, remaining: usize, crossover: usize) -> usize {
    let available = if pos < crossover {
        remaining.min(crossover - pos)
    } else {
        remaining
    };
    if available == 9 { 7 } else { available.min(8) }
}

/// Return destination tile, column strip on that tile, and partial index.
/// The first lane that intersects a group owns its primary result. Later
/// lanes are merged in increasing lane order, as in Decode's merge().
pub fn sfpu_destination(p: u32, stripe: u32, lane: u32, groups: u32, k: u32) -> (u32, u32, u32) {
    let first = ((stripe / 8 * k + 1) * 15 - 1) / (groups * k);
    let (owner, slot) = match p {
        0 => (stripe / 8, stripe % 8),
        2 => (stripe % 104, stripe / 104),
        _ => (stripe / 4, stripe % 4),
    };
    (owner, slot, lane - first)
}

/// FP32 suffixes start at 256 or later. Decode then uses three disjoint
/// shards whose endpoints increase monotonically with the visible length.
/// The union for b queries lets each mesh reuse one history read.
pub fn short_history(pos: u32, b: u32, id: u32) -> core::ops::Range<u32> {
    let first = pos + 1;
    let last = pos + b;
    first - first * (id + 1) / 3..last - last * id / 3
}

/// A 1024-token FP32 cache contributes at most 346 records to a
/// union of eight causally clipped queries in any one of three shards.
/// Its first ten pages fit below SAVED. Page 10 and the transposition
/// scratch reuse the two halves of the temporary 8-row O input.
pub const SHORT_RAW: u32 = 0x16c000;
pub fn short_page(page: u32) -> u32 {
    if page < 10 {
        0x28000 + page * 65536
    } else {
        0x15c000
    }
}
pub fn short_clip(start: u32, end: u32, first: u32) -> (u32, u32) {
    (
        start.saturating_sub(first).min(32),
        end.saturating_sub(first).min(32),
    )
}

/// Split a bank-local read at the next local page boundary. Reserve
/// rank zero to read and publish while ranks 1..=11 own one transpose.
pub fn short_transfer(index: u32, remaining: u32) -> (u32, u32, u32) {
    let offset = index % 32;
    (1 + index / 32, offset, remaining.min(32 - offset))
}

/// The converged four-step reciprocal of 6656 in ondevice_ops::div.
/// The product still needs its residual correction for each input.
pub const SUFFIX_RECIP_WIDTH: f32 = 1.0 / 6656.0;
/// One 64-byte slot for the eight FP32 sums from a single owner.
pub fn suffix_sum_offset(tile: u32) -> u32 {
    tile * 64
}

/// A key strip covers sixteen channels. Each V strip covers 64 channels.
/// Channel offsets here are relative to the selected pair [K, V].
pub fn strip_channels(lane: u32) -> (u32, u32) {
    if lane < 8 {
        (lane * 16, 16)
    } else {
        (128 + (lane - 8) * 64, 64)
    }
}

/// Map the first local K or V strip to the worker's actual byte range.
/// All spans are independently addressable with 64-byte NoC transactions.
/// A key header and its payload are separate, a V half is contiguous.
pub fn strip_spans(lane: u32, bytes: u32) -> [(u32, u32, u32); 2] {
    if lane < 8 {
        let payload = (bytes / 2 - 512) / 8;
        [(0, lane * 64, 64), (512, 512 + lane * payload, payload)]
    } else {
        [
            (bytes / 2, bytes / 2 + (lane - 8) * (bytes / 4), bytes / 4),
            (0, 0, 0),
        ]
    }
}

/// Number of nonempty Decode shards per GQA group for this query.
pub fn packed_active(layer: u32, pos: u32) -> u32 {
    let first = if layer % 4 == 3 {
        0
    } else {
        pos.saturating_sub(2047) / 64
    };
    (pos / 64 + 1 - first).min(60)
}

/// Rotate the row owners inside each partial subtree. Drop high row bits
/// when the last subtree has fewer than eight live ranks.
pub fn packed_root(n: u32, row: u32) -> u32 {
    let mut i = row;
    if i >= n {
        i &= 3;
    }
    if i >= n {
        i &= 1;
    }
    if i >= n {
        i = 0;
    }
    i
}

/// Physical sender and receiver for one logical Decode merge. The lower
/// rank always owns the left operand, even when sending it to the right.
#[inline(never)]
pub fn packed_route(rank: u32, n: u32, row: u32, step: u32) -> Option<(u32, u32)> {
    if rank >= n {
        return None;
    }
    let col = if step < 12 { rank % 12 } else { rank };
    let start = rank - col % (2 * step);
    let end = (start + 2 * step)
        .min(n)
        .min(if step < 12 { rank - col + 12 } else { 60 });
    let right = start + step;
    if right >= end {
        return None;
    }
    let a = start + packed_root(step, row);
    let b = right + packed_root(end - right, row);
    let dst = start + packed_root(end - start, row);
    (rank == a || rank == b).then_some((a + b - dst, dst))
}

/// One physical rank per visible block and query for each causal edge.
/// Long global rows keep Decode's original multi-block partitioning.
pub fn packed_parallel(layer: u32, pos: u32) -> bool {
    layer % 4 != 3 || pos / 64 < 53
}

/// Physical to logical Decode rank within a single 64-token panel.
/// Ranks 52..59 consume the exact packed image after appending this row.
/// At SWA wrap the same panel is also the oldest live block until slot 63.
/// Ranks 44..51 then consume a second copy with that complementary mask.
/// All other workers hold immutable blocks while their assigned query
/// rows run. The last row of each wrapped panel drops logical rank zero.
pub fn packed_worker(layer: u32, pos: u32, row: u32, phys: u32) -> Option<u32> {
    let n = packed_active(layer, pos);
    if n > 53 {
        return None;
    }
    if phys == 52 + row {
        return Some(n - 1);
    }
    if pos >= 2048 && layer % 4 != 3 {
        if n == 33 && phys == 44 + row {
            return Some(0);
        }
        // Flatten [31 blocks][8 queries] into 42 jobs of at most
        // six consecutive items. One worker reads up to two blocks.
        let begin = phys * 6;
        let skip = (row + 8 - begin % 8) % 8;
        let index = begin + skip;
        return (skip < 6 && index < 31 * 8).then(|| index / 8 + u32::from(n == 33));
    }
    let count = n - 1;
    if count == 0 {
        return None;
    }
    let begin = row % (52 / count) * count;
    (begin..begin + count).contains(&phys).then(|| phys - begin)
}

/// Three disjoint, ten-row FP32 history meshes. Rotate the 32 live
/// query heads through 40 workers to balance eight consecutive tokens.
pub fn short_tile(id: u32, rank: u32) -> u32 {
    rank / 4 * 12 + id * 4 + rank % 4
}
pub fn short_owner(head: u32, row: u32) -> u32 {
    (head + row * 8) % 40
}
pub fn short_head(rank: u32, row: u32) -> Option<u32> {
    let head = (rank + 80 - row * 8) % 40;
    (head < 32).then_some(head)
}

/// Start from zero only on the first row of a genuinely empty panel.
/// At an SWA wrap the unconsumed lanes still belong to the oldest block.
pub fn packed_fresh(layer: u32, pos: u32) -> bool {
    pos.is_multiple_of(64) && (pos < 2048 || layer % 4 == 3)
}

/// Bound the current work group by the next 64-row boundary. Multi-block
/// Global reads use the existing one-row pipeline and commit after each row.
pub fn packed_end(start: u32, begin: u32, rows: u32, parallel: bool) -> u32 {
    if parallel {
        rows.min(begin + 64 - start % 64)
    } else {
        begin + 1
    }
}

/// Distribute one complete FP32 recurrence per (row, head) over all tiles.
/// A wave of up to 64 rows needs at most 18 local query slots.
pub fn fresh_owner(row: u32, head: u32) -> (u32, u32) {
    let job = row * 32 + head;
    (job % 120, job / 120)
}
pub fn fresh_job(tile: u32, slot: u32) -> (u32, u32) {
    let job = slot * 120 + tile;
    (job / 32, job % 32)
}
pub fn fresh_jobs(tile: u32, rows: u32) -> u32 {
    (rows * 32 + 119 - tile) / 120
}

/// The first 288 old and newly appended rows fit below local Y. The
/// remainder goes above the two Y slots, away from the residual stream.
pub const FRESH_SPLIT: u32 = 288;
pub fn fresh_history(i: u32) -> u32 {
    if i < FRESH_SPLIT {
        0x30000 + i * 2048
    } else {
        0x110000 + (i - FRESH_SPLIT) * 2048
    }
}

/// One producer per 64-row projection page and 512-channel K panel.
pub fn fresh_stage(row: u32, panel: u32, count: u32) -> (u32, u32) {
    (row / 64 * count + panel, row % 64)
}
pub fn fresh_live(tile: u32, count: u32, rows: u32) -> u32 {
    rows.saturating_sub(tile / count * 64).min(64)
}

/// The first 64-row page for a K panel is already on its broadcaster.
/// A 256-row job has up to three further 64 KiB pages per broadcaster.
pub fn stage_gather(tile: u32, count: u32, rows: u32) -> Option<(u32, u32)> {
    (tile >= count && tile / count * 64 < rows)
        .then(|| (tile % count, 0xb0000 + tile / count * 65536))
}

/// Round one nonempty page to the 16-row tile_x group. The final
/// two byte counts are the FP32 input padding and each BF16 face tail.
pub fn stage_padding(live: u32) -> (u32, u32, u32) {
    let bulk = live.div_ceil(16) * 16;
    (bulk, (bulk - live) * 2048, (64 - bulk) * 32)
}

/// In each local page of 32 keys, four adjacent vectors hold the
/// successive FMA inputs for one of the original dot_32 lanes.
pub fn fresh_key(group: u32, channel: u32) -> u32 {
    group * 16384 + (channel % 32 * 4 + channel / 32) * 128
}
pub fn fresh_value(group: u32, row: u32) -> u32 {
    32768 + group * 16384 + row * 512
}

/// One 512-channel panel of a token per job. Gate and Up have identical
/// mappings except for the two separate 42-job regions on each tile.
pub fn fresh_glu(row: u32, strip: u32, rows: u32) -> (u32, u32) {
    let job = strip % 312 / 8 * rows + row;
    (
        job % 120,
        (strip / 312 * 42 + job / 120) * 2048 + strip % 8 * 256,
    )
}
pub fn fresh_glu_jobs(tile: u32, rows: u32) -> u32 {
    (rows * 39 + 119 - tile) / 120
}

/// Scratch, Gate, Up and number of 512-channel panels in one
/// contiguous 4096-float activation page. Both operands remain live
/// until their final multiply. Scratch expires before Down staging.
pub fn fresh_glu_page(page: u32, jobs: u32) -> (u32, u32, u32, u32) {
    let gate = 0xc0000 + page * 16384;
    (
        0x30000 + page * 16384,
        gate,
        gate + 42 * 2048,
        (jobs - page * 8).min(8),
    )
}

/// Each 128-row resident wave has two 64-row blocks. Each KV head
/// owns a separate eight-row, four-column rectangle on the device.
pub fn resident_query(token: u32, head: u32) -> (u32, u32, u32) {
    let rank = token / 64 % 2 * 16 + head % 16;
    (
        token / 128,
        rank / 4 * 12 + head / 16 * 6 + rank % 4,
        token % 64,
    )
}
pub fn resident_token(wave: u32, tile: u32, row: u32) -> (u32, u32) {
    let rank = tile / 12 * 4 + tile % 6;
    (
        wave * 128 + rank / 16 * 64 + row,
        tile % 12 / 6 * 16 + rank % 16,
    )
}
pub fn resident_window(layer: u32, begin: u32, wave: u32) -> (u32, u32) {
    let first = begin + 2 * wave;
    (
        if layer % 4 == 3 {
            0
        } else {
            first.saturating_sub(32)
        },
        first + 2,
    )
}
