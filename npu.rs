//! Optional NPU (Hexagon HTP, Unsigned PD) backend for the tiled Q4_0 expert FFN.
//!
//! Enabled only when `HEXORA_NPU=1`. On Android it loads `libhexora_npu_client.so`
//! (our skeleton client, see `npu/hexora_npu_client.c`) from `HEXORA_NPU_LIB`
//! or `/data/local/tmp/libhexora_npu_client.so`, opens the unsigned-PD session
//! once and routes `ExpertLayer` FFNs through `hexora_npu_tiled_ffn`.
//! Every fallback is counted and reported; nothing is silently labelled HTP.

use std::sync::atomic::{AtomicU64, Ordering};

static BATCHES: AtomicU64 = AtomicU64::new(0);
static DMA_BATCHES: AtomicU64 = AtomicU64::new(0);
static BATCH_ERRORS: AtomicU64 = AtomicU64::new(0);
static PROTECTED: AtomicU64 = AtomicU64::new(0);
pub fn batch_stats()->(u64,u64,u64,u64) {
    (BATCHES.load(Ordering::Relaxed),DMA_BATCHES.load(Ordering::Relaxed),
     BATCH_ERRORS.load(Ordering::Relaxed),PROTECTED.load(Ordering::Relaxed))
}
pub fn flag(name:&str)->bool { std::env::var(name).as_deref()==Ok("1") }
pub fn note_sensitive(){PROTECTED.fetch_add(1,Ordering::Relaxed);}
pub fn note_batch_error(){BATCH_ERRORS.fetch_add(1,Ordering::Relaxed);}
static GROUPS: AtomicU64 = AtomicU64::new(0);
static GROUP_ERRORS: AtomicU64 = AtomicU64::new(0);
pub fn group_stats() -> (u64,u64) {
    (GROUPS.load(Ordering::Relaxed),GROUP_ERRORS.load(Ordering::Relaxed))
}
pub fn group_requested() -> bool {
    std::env::var("HEXORA_BANK_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0)>0
}
static CALLS: AtomicU64 = AtomicU64::new(0);
static FAILS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DENSE_CALLS: AtomicU64 = AtomicU64::new(0);
static DENSE_FAILS: AtomicU64 = AtomicU64::new(0);
static DENSE_REGS: AtomicU64 = AtomicU64::new(0);

pub fn dense_requested() -> bool {
    if !requested() { return false; }
    match std::env::var("HEXORA_NPU_DENSE") {
        Ok(v) => !(v == "0" || v.eq_ignore_ascii_case("false")),
        Err(_) => true,
    }
}

pub fn dense_stats() -> (u64, u64, u64) {
    (DENSE_REGS.load(Ordering::Relaxed), DENSE_CALLS.load(Ordering::Relaxed), DENSE_FAILS.load(Ordering::Relaxed))
}

pub fn requested() -> bool {
    std::env::var("HEXORA_NPU").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false)
}

pub fn stats() -> (u64, u64, u64) {
    (CALLS.load(Ordering::Relaxed), FAILS.load(Ordering::Relaxed), FALLBACKS.load(Ordering::Relaxed))
}

pub fn note_fallback() { FALLBACKS.fetch_add(1, Ordering::Relaxed); }

#[cfg(target_os = "android")]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::sync::{Mutex, OnceLock};

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: c_int = 2;

    type OpenFn = unsafe extern "C" fn() -> c_int;
    type CloseFn = unsafe extern "C" fn();
    type FfnFn = unsafe extern "C" fn(*const c_void, c_int, *const f32, c_int, c_int, *mut f32) -> c_int;
    type DenseRegFn = unsafe extern "C" fn(c_int, c_int, c_int, *const c_void, c_int) -> c_int;
    type DenseMvFn = unsafe extern "C" fn(c_int, *const f32, *mut f32) -> c_int;
    type ExpFileFn = unsafe extern "C" fn(*const c_char, i64, c_int, *const f32, c_int, c_int, *mut f32) -> c_int;

    type GroupFn = unsafe extern "C" fn(*const c_char,c_int,c_int,*const u32,c_int,c_int,*const f32,c_int,c_int,*mut f32)->c_int;
    type BatchFn=unsafe extern "C" fn(*const i32,i32,*const f32,i32,*mut f32,i32,i32)->i32;
    type ForecastFn=unsafe extern "C" fn(i32,i32,u64,*const f32,i32,*const u32,i32,*const f32,*const c_char,i32)->i32;
    struct Client { forecast: Option<ForecastFn>, batch: Option<BatchFn>, group: Option<GroupFn>, ffn: FfnFn, close: CloseFn, dense_reg: Option<DenseRegFn>, dense_mv: Option<DenseMvFn>, exp_file: Option<ExpFileFn> }
    unsafe impl Send for Client {}
    unsafe impl Sync for Client {}

    static CLIENT: OnceLock<Option<Client>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());

    unsafe fn sym<T>(h: *mut c_void, name: &[u8]) -> Option<T> {
        let p = dlsym(h, name.as_ptr() as *const c_char);
        if p.is_null() { None } else { Some(std::mem::transmute_copy(&p)) }
    }

    fn init() -> Option<&'static Client> {
        CLIENT.get_or_init(|| unsafe {
            let path = std::env::var("HEXORA_NPU_LIB")
                .unwrap_or_else(|_| "/data/local/tmp/libhexora_npu_client.so".to_string());
            let cpath = match CString::new(path.clone()) {
                Ok(c) => c,
                Err(_) => { eprintln!("HEXORA_NPU: chemin lib invalide"); return None; }
            };
            let h = dlopen(cpath.as_ptr(), RTLD_NOW);
            if h.is_null() {
                eprintln!("HEXORA_NPU: dlopen({path}) impossible -> CPU");
                return None;
            }
            let open: OpenFn = match sym(h, b"hexora_client_open\0") { Some(f) => f, None => { eprintln!("HEXORA_NPU: hexora_client_open absent -> CPU"); return None; } };
            let ffn: FfnFn = match sym(h, b"hexora_client_ffn\0") { Some(f) => f, None => { eprintln!("HEXORA_NPU: hexora_client_ffn absent -> CPU"); return None; } };
            let close: CloseFn = match sym(h, b"hexora_client_close\0") { Some(f) => f, None => { eprintln!("HEXORA_NPU: hexora_client_close absent -> CPU"); return None; } };
            let dense_reg: Option<DenseRegFn> = sym(h, b"hexora_client_dense_register\0");
            let dense_mv: Option<DenseMvFn> = sym(h, b"hexora_client_dense_matvec\0");
            let exp_file: Option<ExpFileFn> = sym(h, b"hexora_client_expert_file_ffn\0");
            let rc = open();
            if rc != 0 {
                eprintln!("HEXORA_NPU: ouverture skeleton KO (rc={rc}) -> CPU");
                return None;
            }
            eprintln!("HEXORA_NPU: backend Hexagon pret (skeleton unsigned PD, tiled Q4_0 FFN)");
            Some(Client { forecast:sym(h,b"hexora_client_forecast\0"), batch:sym(h,b"hexora_client_dense_batch\0"), group: sym(h,b"hexora_client_group\0"), ffn, close, dense_reg, dense_mv, exp_file })
        }).as_ref()
    }

    pub fn forecast(layer:usize,layers:usize,pos:usize,actual:&[f32],ids:&[u32],
                    next:Option<(&[f32],&str)>,stride:usize)->Option<i32> {
        let f=init()?.forecast?;
        if layers>128 || layer>=layers || actual.len()>256 || ids.len()>8 || stride>i32::MAX as usize {return None;}
        let path=match next {Some((v,p)) if v.len()==actual.len()=>Some(CString::new(p).ok()?),
                             Some(_)=>return None, None=>None};
        let _guard=LOCK.lock().ok()?;
        Some(unsafe { f(layer as i32,layers as i32,pos as u64,actual.as_ptr(),actual.len() as i32,
            ids.as_ptr(),ids.len() as i32,next.map_or(std::ptr::null(),|(v,_)|v.as_ptr()),
            path.as_ref().map_or(std::ptr::null(),|p|p.as_ptr()),stride as i32) })
    }

    pub fn batch(handles:&[i32], x:&[f32], total:usize, dma:bool)->Option<Vec<f32>> {
        let f=init()?.batch?;
        if !(2..=8).contains(&handles.len()) || total>i32::MAX as usize || x.len()>i32::MAX as usize {return None;}
        let mut out=vec![0.0f32;total];
        let _lock=LOCK.lock().ok()?;
        let rc=unsafe {f(handles.as_ptr(),handles.len() as i32,x.as_ptr(),x.len() as i32,out.as_mut_ptr(),total as i32,dma as i32)};
        if rc!=0 || !out.iter().all(|v|v.is_finite()) {return None;}
        DENSE_CALLS.fetch_add(1,Ordering::Relaxed);
        BATCHES.fetch_add(1,Ordering::Relaxed);
        if dma {DMA_BATCHES.fetch_add(1,Ordering::Relaxed);}
        Some(out)
    }
    pub fn group(path:&str, layer:usize, layers:usize, ids:&[u32], stride:usize, x:&[f32], ff:usize) -> Option<Vec<f32>> {
        let f=init()?.group?;
        let path=CString::new(path).ok()?;
        let len=ids.len().checked_mul(x.len())?;
        if ids.is_empty() || ids.len()>8 || layer>=layers || x.is_empty() ||
            [len, layers, stride, ff].iter().any(|&v| v>i32::MAX as usize) {return None;}
        let mut y=vec![0.0f32;len];
        let _guard=LOCK.lock().ok()?;
        let rc=unsafe {f(path.as_ptr(),layer as i32,layers as i32,ids.as_ptr(),ids.len() as i32,
            stride as i32,x.as_ptr(),x.len() as i32,ff as i32,y.as_mut_ptr())};
        if rc!=0 || !y.iter().all(|v| v.is_finite()) {return None;}
        GROUPS.fetch_add(1,Ordering::Relaxed);
        CALLS.fetch_add(1,Ordering::Relaxed);
        Some(y)
    }

    pub fn available() -> bool {
        if !super::requested() { return false; }
        init().is_some()
    }

    pub fn tiled_ffn(w: &[u8], x: &[f32], embd: usize, ff: usize) -> Result<Vec<f32>, String> {
        let c = match init() { Some(c) => c, None => return Err("NPU indisponible".into()) };
        if embd == 0 || ff == 0 || embd % 32 != 0 || ff % 32 != 0 || x.len() != embd || embd > i32::MAX as usize || ff > i32::MAX as usize || w.len() > i32::MAX as usize { return Err("dimensions expert invalides".into()); }
        let need = embd.checked_mul(ff).and_then(|v| v.checked_div(32)).and_then(|v| v.checked_mul(18)).and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "taille expert overflow".to_string())?;
        if w.len() < need { return Err(format!("poids expert {} < {}", w.len(), need)); }
        let mut y = vec![0.0f32; embd];
        let _g = LOCK.lock().map_err(|_| "verrou NPU empoisonne".to_string())?;
        CALLS.fetch_add(1, Ordering::Relaxed);
        let rc = unsafe {
            (c.ffn)(w.as_ptr() as *const c_void, w.len() as c_int, x.as_ptr(), embd as c_int, ff as c_int, y.as_mut_ptr())
        };
        if rc != 0 {
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(format!("hexora_client_ffn rc={rc}"));
        }
        if y.iter().any(|v| !v.is_finite()) {
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err("sortie NPU non finie".into());
        }
        Ok(y)
    }

    #[allow(dead_code)]
    pub fn shutdown() {
        if let Some(Some(c)) = CLIENT.get() { unsafe { (c.close)(); } }
    }

    /// Tile a GGUF-quantized dense tensor into an rpcmem block and map it
    /// zero-copy into the DSP. Returns a client handle (>= 0).
    pub fn dense_register(ty: u32, rows: usize, cols: usize, src: &[u8]) -> Result<i32, String> {
        let c = match init() { Some(c) => c, None => return Err("NPU indisponible".into()) };
        let f = match c.dense_reg { Some(f) => f, None => return Err("client sans dense_register".into()) };
        if rows == 0 || cols == 0 || rows > i32::MAX as usize || cols > i32::MAX as usize || src.len() > i32::MAX as usize { return Err("dimensions invalides".into()); }
        let _g = LOCK.lock().map_err(|_| "verrou NPU empoisonne".to_string())?;
        let rc = unsafe {
            (f)(ty as c_int, rows as c_int, cols as c_int, src.as_ptr() as *const c_void, src.len() as c_int)
        };
        if rc < 0 { return Err(format!("hexora_client_dense_register rc={rc}")); }
        DENSE_REGS.fetch_add(1, Ordering::Relaxed);
        Ok(rc)
    }

    pub fn tiled_ffn_file(path: &str, off: u64, bytes: usize, x: &[f32], embd: usize, ff: usize) -> Result<Vec<f32>, String> {
        let c = match init() { Some(c) => c, None => return Err("NPU indisponible".into()) };
        let f = match c.exp_file { Some(f) => f, None => return Err("client sans expert_file_ffn".into()) };
        if embd == 0 || ff == 0 || embd % 32 != 0 || ff % 32 != 0 || x.len() != embd || embd > i32::MAX as usize || ff > i32::MAX as usize || bytes > i32::MAX as usize || off > i64::MAX as u64 { return Err("dimensions expert invalides".into()); }
        let need = embd.checked_mul(ff).and_then(|v| (v / 32).checked_mul(54)).ok_or("taille expert overflow")?;
        if bytes != need { return Err("taille expert fichier invalide".into()); }
        let cp = match CString::new(path) { Ok(c) => c, Err(_) => return Err("chemin invalide".into()) };
        let mut y = vec![0.0f32; embd];
        let _g = LOCK.lock().map_err(|_| "verrou NPU empoisonne".to_string())?;
        CALLS.fetch_add(1, Ordering::Relaxed);
        let rc = unsafe {
            (f)(cp.as_ptr(), off as i64, bytes as c_int, x.as_ptr(), embd as c_int, ff as c_int, y.as_mut_ptr())
        };
        if rc != 0 { FAILS.fetch_add(1, Ordering::Relaxed); return Err(format!("hexora_client_expert_file_ffn rc={rc}")); }
        if y.iter().any(|v| !v.is_finite()) {
            FAILS.fetch_add(1, Ordering::Relaxed);
            return Err("sortie NPU non finie".into());
        }
        Ok(y)
    }

    /// Dense matrix-vector product on HTP over a registered (zero-copy) tensor.
    pub fn dense_matvec(handle: i32, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        let c = match init() { Some(c) => c, None => return Err("NPU indisponible".into()) };
        let f = match c.dense_mv { Some(f) => f, None => return Err("client sans dense_matvec".into()) };
        if x.len() != cols { return Err(format!("dense cols {cols} != input {}", x.len())); }
        let mut y = vec![0.0f32; rows];
        let _g = LOCK.lock().map_err(|_| "verrou NPU empoisonne".to_string())?;
        let rc = unsafe { (f)(handle as c_int, x.as_ptr(), y.as_mut_ptr()) };
        if rc != 0 {
            DENSE_FAILS.fetch_add(1, Ordering::Relaxed);
            return Err(format!("hexora_client_dense_matvec rc={rc}"));
        }
        if y.iter().any(|v| !v.is_finite()) {
            DENSE_FAILS.fetch_add(1, Ordering::Relaxed);
            return Err("sortie dense NPU non finie".into());
        }
        DENSE_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(y)
    }
}

#[cfg(not(target_os = "android"))]
mod imp {
    pub fn available() -> bool { false }
    pub fn forecast(_:usize,_:usize,_:usize,_:&[f32],_:&[u32],_:Option<(&[f32],&str)>,_:usize)->Option<i32>{None}
    pub fn batch(_: &[i32],_: &[f32],_: usize,_: bool)->Option<Vec<f32>>{None}
    pub fn group(_: &str,_:usize,_:usize,_:&[u32],_:usize,_:&[f32],_:usize)->Option<Vec<f32>> {None}
    pub fn tiled_ffn(_w: &[u8], _x: &[f32], _embd: usize, _ff: usize) -> Result<Vec<f32>, String> {
        Err("NPU backend uniquement sur Android".into())
    }
    pub fn dense_register(_ty: u32, _rows: usize, _cols: usize, _src: &[u8]) -> Result<i32, String> {
        Err("NPU backend uniquement sur Android".into())
    }
    pub fn tiled_ffn_file(_path: &str, _off: u64, _bytes: usize, _x: &[f32], _embd: usize, _ff: usize) -> Result<Vec<f32>, String> {
        Err("NPU backend uniquement sur Android".into())
    }
    pub fn dense_matvec(_handle: i32, _x: &[f32], _rows: usize, _cols: usize) -> Result<Vec<f32>, String> {
        Err("NPU backend uniquement sur Android".into())
    }
    #[allow(dead_code)]
    pub fn shutdown() {}
}

pub use imp::{available, shutdown, tiled_ffn, dense_register, dense_matvec, tiled_ffn_file};

pub fn routed_group(path:&str, layer:usize, layers:usize, ids:&[u32], stride:usize, x:&[f32], ff:usize) -> Option<Vec<f32>> {
    let v=imp::group(path,layer,layers,ids,stride,x,ff);
    if v.is_none() { GROUP_ERRORS.fetch_add(1,Ordering::Relaxed); }
    v
}

pub use imp::batch;

static FORECASTED:AtomicU64=AtomicU64::new(0);
static FORECAST_ERRORS:AtomicU64=AtomicU64::new(0);
pub fn forecast_stats()->(u64,u64) {
    (FORECASTED.load(Ordering::Relaxed),FORECAST_ERRORS.load(Ordering::Relaxed))
}
pub fn forecast(layer:usize,layers:usize,pos:usize,actual:&[f32],ids:&[u32],
                next:Option<(&[f32],&str)>,stride:usize) {
    match imp::forecast(layer,layers,pos,actual,ids,next,stride) {
        Some(1)=>{FORECASTED.fetch_add(1,Ordering::Relaxed);}
        Some(0) if layer+1==layers=>{}
        _=>{FORECAST_ERRORS.fetch_add(1,Ordering::Relaxed);}
    }
}
