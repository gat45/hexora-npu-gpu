//! Strict FP32 native kernels, tuned once per matrix geometry and forced mode.
//! The existing Rust implementation remains the numerical oracle and fallback.
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Mode { Legacy, Repack, Direct, Hybrid }
impl Mode {
    fn native(self) -> Option<i32> {
        match self { Self::Legacy=>None, Self::Repack=>Some(0), Self::Direct=>Some(1), Self::Hybrid=>Some(2) }
    }
}
#[cfg(feature="native-q4")]
extern "C" {
    fn hx_q4_matvec(mode:i32,w:*const u8,bytes:usize,cols:usize,rows:usize,x:*const f32,y:*mut f32)->i32;
}
fn same(a:&[f32], b:&[f32])->bool {
    a.len()==b.len() && a.iter().zip(b).all(|(x,y)| x.to_bits()==y.to_bits())
}
fn native(mode:Mode, w:&[u8], cols:usize, rows:usize,x:&[f32])->Option<Vec<f32>> {
    #[cfg(feature="native-q4")]
    {
        if x.len()!=cols { return None; }
        let mode_id=mode.native()?;
        let mut y=vec![0.0;rows];
        let rc=unsafe { hx_q4_matvec(mode_id,w.as_ptr(),w.len(),cols,rows,x.as_ptr(),y.as_mut_ptr()) };
        if rc==0 && y.iter().all(|v|v.is_finite()) { Some(y) } else { None }
    }
    #[cfg(not(feature="native-q4"))]
    { let _=(mode,w,cols,rows,x); None }
}
type Key=(usize,usize,Option<Mode>);
static MODES:OnceLock<Mutex<HashMap<Key,Mode>>>=OnceLock::new();
fn forced()->Option<Mode> {
    match std::env::var("HEXORA_Q4_MODE").ok().as_deref() {
        Some("legacy")=>Some(Mode::Legacy), Some("repack")=>Some(Mode::Repack),
        Some("direct")=>Some(Mode::Direct), Some("hybrid")=>Some(Mode::Hybrid), _=>None,
    }
}
fn verify_every()->bool { std::env::var("HEXORA_Q4_VERIFY").ok().as_deref()!=Some("0") }

pub(crate) fn run<F>(w:&[u8],cols:usize,rows:usize,x:&[f32],oracle:F)->Result<Vec<f32>,String>
where F:Fn()->Result<Vec<f32>,String> {
    let requested=forced();
    if requested==Some(Mode::Legacy)||!cfg!(feature="native-q4")||x.iter().any(|v|!v.is_finite()) {return oracle();}
    let key=(cols,rows,requested);
    let modes=MODES.get_or_init(||Mutex::new(HashMap::new()));
    let mut table=match modes.lock(){Ok(t)=>t,Err(_)=>return oracle()};
    if let Some(&m)=table.get(&key) {
        drop(table);
        if let Some(y)=native(m,w,cols,rows,x) {
            if verify_every() {
                let r=oracle()?;
                if !same(&r,&y) { if let Ok(mut t)=modes.lock(){t.insert(key,Mode::Legacy);} return Ok(r); }
            }
            return Ok(y);
        }
        return oracle();
    }
    let reference=oracle()?;
    let mut baseline=[0u128;3];
    for t in &mut baseline {
        let start=Instant::now();
        let r=oracle()?;
        *t=start.elapsed().as_nanos();
        if !same(&reference,&r) { return Ok(reference); }
    }
    baseline.sort_unstable();
    let oracle_ns=baseline[1];
    if reference.iter().any(|v|!v.is_finite()) {return Ok(reference);}
    let candidates=[Mode::Repack,Mode::Direct,Mode::Hybrid];
    let mut winner=Mode::Legacy;
    let mut best=oracle_ns;
    for m in candidates {
        if requested.is_some() && requested!=Some(m) { continue; }
        let Some(y)=native(m,w,cols,rows,x) else {continue};
        if !same(&reference,&y) {continue;}
        let mut times=[0u128;3];
        let mut valid=true;
        for t in &mut times {
            let start=Instant::now();
            let Some(v)=native(m,w,cols,rows,x) else {valid=false;break;};
            *t=start.elapsed().as_nanos();
            if !same(&reference,&v) {valid=false;break;}
        }
        if !valid {continue;}
        times.sort_unstable();
        if requested==Some(m)||(times[1]<best && times[1].saturating_mul(100)<oracle_ns.saturating_mul(95)) {
            winner=m;best=times[1];
        }
    }
    table.insert(key,winner);
    if std::env::var("HEXORA_Q4_PROFILE").ok().as_deref()==Some("1") {
        eprintln!("hexora_q4,cols={cols},rows={rows},mode={winner:?},legacy_ns={oracle_ns},selected_ns={best}");
    }
    // Always return the oracle on the tuning call itself.
    Ok(reference)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(feature="native-q4")]
    fn all_modes_match_rust_oracle() {
        use crate::quant::{row_dot,GGML_TYPE_Q4_0};
        let mut w=vec![0u8;576];
        let mut rng=45u32;
        for q in &mut w[..512] {rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;*q=rng as u8;}
        for r in 0..32 {w[512+2*r]=0;w[513+2*r]=0x3c;}
        let x:Vec<f32>=(0..32).map(|k|(k as f32-15.)/11.).collect();
        let mut reference=Vec::new();
        for r in 0..32 {
            let mut raw=[0u8;18];raw[1]=0x3c;
            for j in 0..16 {
                let s=4*(j%2);
                raw[j+2]=((w[(j/2)*32+r]>>s)&15)|(((w[(8+j/2)*32+r]>>s)&15)<<4);
            }
            reference.push(0.0+row_dot(GGML_TYPE_Q4_0,&raw,&x).unwrap());
        }
        for m in [Mode::Repack,Mode::Direct,Mode::Hybrid] {
            assert!(same(&reference,&native(m,&w,32,32,&x).unwrap()),"{m:?}");
        }
        assert!(native(Mode::Hybrid,&w[..575],32,32,&x).is_none());
    }
}
