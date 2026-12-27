// A wave holds one K and one projection (Gate or Up) fixed. Eight
// disjoint slots let the consumer lag up to the end of the wave.
// A ninth slot accepts the next GDDR injection during the seven sends.
pub const fn slot(step:u32,hop:u32)->u32 {
    if hop==0 { (step&1)*8 } else { hop }
}
pub const fn weight(win:u32,row:u32,col:u32,hop:u32)->(u32,u32) {
    let part=(row+8-hop)%8;
    (part,(win*8+part)*15+col)
}
pub const fn w(step:u32,hop:u32)->u32 { 0x20000+slot(step,hop)*34816 }
pub const ACT:u32=0x70000;
pub const OUTPUT:u32=0x90000;
pub const SUM:u32=0xd0000;
pub const OWNER:u32=0x110000;
pub const X:u32=0x130000;
const _:() = assert!(0x20000 + 9*34816 <= ACT && ACT+8*8192<=OUTPUT);
const _:() = assert!(OUTPUT + 4*65536 <= SUM && SUM + 2*8*16384<=OWNER);
const _:() = assert!(OWNER+2*65536<=X && X+2*65536<=0x158000);

// Twelve vertical rings occupy seven full rows with their eighth
// element split among three rows. Each of the three horizontal rings
// can then use a separate physical row. This removes shared wrap links.
pub const fn logical_tile(r:u32,c:u32)->u32 {
    if c<12 {
        if r<7 {r*12+c} else {84+((c/4+1)%3)*12+c}
    } else {
        84+(c-12)*12+((c-12)*4+r)%12
    }
}
pub const fn logical_coords(t:u32)->(u32,u32) {
    if t<84 {(t/12,t%12)} else {
        let b=(t-84)/12;
        let r=(t%12+12-b*4)%12;
        if r<8 {(r,12+b)} else {(7,t%12)}
    }
}
