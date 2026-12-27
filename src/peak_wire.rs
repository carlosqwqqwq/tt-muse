// A bounded burst of acknowledged L1-to-L1 writes using Blackhole NoC
// command buffer 1 and transaction 1. No posted writes or path reservation.
// Callers own the selected NIU, keep the source live through drain(), and
// do not release a receiver's buffer before its consumer has completed.
#[inline(always)]
pub const fn xy(tile: u32) -> u32 {
    (tile % 12 + if tile % 12 < 7 {1}else{3}) | ((tile / 12 + 2) << 6)
}

// The command's translated worker XY is distinct from the physical
// coordinates returned by the P150a's harvesting table. Distance only.
#[inline(always)]
const fn physical_xy(tile:u32)->u32 {
    (tile % 12 + if tile % 12 < 6 {1}else{5}) | ((tile / 12 + 2) << 6)
}

// The 17 by 12 router mesh wraps in both directions. In NoC 0 coordinates
// NoC 0 travels east then south, NoC 1 north then west.
#[inline(always)]
pub const fn direction(from:u32, to:u32) -> u32 {
    let (a,b)=(physical_xy(from),physical_xy(to));
    let x=((b&63)+17-(a&63))%17;
    let y=((b>>6)+12-(a>>6))%12;
    ((x+y)*2 > (if x==0 {0}else{17})+(if y==0 {0}else{12})) as u32
}

#[cfg(target_arch="riscv32")]
pub struct Writes(u32);
#[cfg(target_arch="riscv32")]
impl Writes {
    #[inline(always)]
    fn set(&self, off:u32, x:u32) {
        unsafe { crate::tt_bare::dataflow::write_command(self.0,off,x) }
    }
    #[inline(never)]
    pub fn new(t:u32,noc:u32,bytes:u32)->Self {
        let s=Self(0xffb20800 + noc*65536);
        s.drain();
        s.set(4,0);
        s.set(8,xy(t));
        s.set(16,0);
        s.set(24,1<<10);
        s.set(28,0x12);
        s.set(32,bytes);
        s.set(36,0);
        s
    }
    #[inline(never)]
    pub fn send(&self,src:u32,peer:u32,dst:u32) {
        self.set(0,src);
        self.set(12,dst);
        self.set(20,xy(peer));
        crate::tt_bare::fence();
        self.set(64,1);
        unsafe { while ((self.0+64) as *const u32).read_volatile()!=0 {} }
    }
    #[inline(never)]
    pub fn drain(&self) {
        crate::tt_bare::fence();
        unsafe { while ((self.0-0x5bc) as *const u32).read_volatile() & 255 != 0 {} }
        crate::tt_bare::fence();
    }
}

// Three physical endpoints per bank share a single address space.
// Consecutive cohorts of eight workers rotate the selected port. Each
// port has exactly five readers for a replicated, t%8 tensor.
#[inline(always)]
pub const fn gddr_xy(tile: u32, bank: u32) -> u32 {
    let port = (tile / 8 + bank) % 3;
    (17 + bank / 4) | ((12 + 3 * (bank % 4) + port) << 6)
}

#[inline(always)]
pub const fn packet(remaining: u32) -> u32 {
    if remaining < 16384 { remaining } else { 16384 }
}

#[inline(always)]
pub const fn valid_link(remote_xy:u32, write:bool, noc:u32) -> bool {
    noc < 2 && (remote_xy & 63 < 17 || noc == write as u32)
}

// Short synchronous transfers have no nested ownership. GDDR reads use
// NoC0 and GDDR writes use NoC1. The two X relays use opposite NoCs
// for peer reads, each running independently of its local broadcaster.
// Use one local transaction ID and explicitly split
// every request so the NIU never retains a command across initiators.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn copy(tile:u32, local:u32, remote_xy:u32, remote:u32, n:u32, write:bool, noc:u32) {
    let gddr = remote_xy & 63 >= 17;
    let lo = if gddr { 0x4000000 } else { 0x10000 };
    let hi = if gddr { 4_000_000_000 } else { 0x180000 };
    if !valid_link(remote_xy,write,noc) || n == 0 || n > 131072 || (local | remote | n) & 63 != 0 ||
        local < 0x10000 || local > 0x180000-n || remote < lo || remote > hi-n {
        panic!()
    }
    let base = 0xffb20000u32 + (noc << 16);
    let cmd = base + ((write as u32) << 11);
    let set = |off,v| unsafe { crate::tt_bare::dataflow::write_command(cmd,off,v) };
    let read = |a:u32| unsafe { (a as *const u32).read_volatile() };
    if read(base + 0x100) & (1 << 16) != 0 || read(base + 0x244)&255 != 0 {
        panic!()
    }
    let me = xy(tile);
    crate::tt_bare::fence();
    let (src,src_xy,dst,dst_xy,ctrl) = if write {
        let _ = read(local+n-4);
        crate::tt_bare::fence();
        let ctrl = if gddr { 0x92 | (((remote_xy>>6)-12)/3 << 13) } else { 0x12 };
        (local, me, remote, remote_xy, ctrl)
    } else {
        (remote, remote_xy, local, me, 0x10)
    };
    set(4,0);
    set(8,src_xy);
    set(16,0);
    set(20,dst_xy);
    set(24,1<<10);
    set(28,ctrl);
    set(36,0);
    let mut off = 0;
    while off < n {
        set(0,src+off);
        set(12,dst+off);
        set(32,packet(n-off));
        crate::tt_bare::fence();
        set(64,1);
        while read(cmd+64)!=0 {}
        off+=16384;
    }
    while read(base+0x244)&255!=0 {}
    crate::tt_bare::fence();
}

// At the end of each two-panel batch the leader may write the next
// two pages. It may overwrite i-7 and i-6 only after every participant
// has consumed i-6. The first six panels and the last batch need no
// feedback. One return per follower per release, no generation reset.
#[inline(always)]
pub const fn kv_fence(i:u32, total:u32, followers:u32) -> (u32,u32) {
    if i < 7 || i+1 == total {
        (0,0)
    } else {
        (((i+1)/2-3)*followers,i-5)
    }
}

// Each KV head owns a disjoint rectangle of columns on NoC 1 and
// routes Y first. The sender is on the mesh and already has its data.
// All acknowledgments belong to this multicast. Retire ID 15 only
// after the last 16 KiB or tail packet reaches every follower.
#[cfg(target_arch="riscv32")]
#[inline(never)]
pub fn kv_multicast(tile:u32, mesh:super::tt::Mesh, address:u32, n:u32) {
    let base=0xffb30000u32;
    let cmd=base+0x800;
    let read=|a:u32| unsafe { (a as *const u32).read_volatile() };
    let set=|off,v| unsafe { crate::tt_bare::dataflow::write_command(cmd,off,v) };
    if read(base+0x100)&0x15000!=0x4000 {panic!()}
    crate::tt_bare::fence();
    let count=read(base+0x204);
    let _=read(address+n-4);
    crate::tt_bare::fence();
    set(4,0);
    set(8,xy(tile));
    set(16,0);
    set(20,mesh.address(super::tt::Noc::One));
    set(24,15<<10);
    set(28,0x10032);
    set(36,0);
    set(44,0);
    let mut off=0;
    while off<n {
        set(0,address+off);
        set(12,address+off);
        set(32,packet(n-off));
        crate::tt_bare::fence();
        set(64,1);
        while read(cmd+64)!=0 {}
        off+=16384;
    }
    let expected = n.div_ceil(16384)*(mesh.size()-1);
    while read(base+0x204).wrapping_sub(count)<expected {}
    crate::tt_bare::fence();
    unsafe { crate::tt_bare::dataflow::write_command(base,0x60,1<<15) }
    crate::tt_bare::fence();
}

// An intermediate 512-row call has no consumer for the last layer's
// output. K/V remain live for all layers and all future Decode jobs.
#[inline(always)]
pub const fn kv_only(layer:u32, logits:bool, tap:bool, trace:bool)->bool {
    layer==51 && !logits && !tap && !trace
}

#[inline(always)]
pub const fn query_waves(only:bool)->u32 { if only {1} else {3} }
