//! Optional planned expert-demand trace, compatible with Inkling load_trace.
use std::{fs::OpenOptions, io::Write, sync::{Mutex,OnceLock}};
static LOCK:OnceLock<Mutex<()>>=OnceLock::new();
pub(crate) fn record(layer:usize,routes:&[(usize,f32)]) {
    let Some(path)=std::env::var_os("HEXORA_EXPERT_TRACE") else {return;};
    let Ok(_guard)=LOCK.get_or_init(||Mutex::new(())).lock() else {return;};
    let result=(||->std::io::Result<()>{
        let mut f=OpenOptions::new().create(true).append(true).open(path)?;
        if f.metadata()?.len()==0 {writeln!(f,"layer,expert")?;}
        for &(expert,_) in routes {writeln!(f,"{layer},{expert}")?;}
        Ok(())
    })();
    if let Err(e)=result {eprintln!("hexora trace: {e}");}
}
