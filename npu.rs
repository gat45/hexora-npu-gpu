//! Optional NPU (Hexagon HTP, Unsigned PD) backend for the tiled Q4_0 expert FFN.
//!
//! Enabled only when `HEXORA_NPU=1`. On Android it loads `libhexora_npu_client.so`
//! (our skeleton client, see `npu/hexora_npu_client.c`) from `HEXORA_NPU_LIB`
//! or `/data/local/tmp/libhexora_npu_client.so`, opens the unsigned-PD session
//! once and routes `ExpertLayer` FFNs through `hexora_npu_tiled_ffn`.
//! Every fallback is counted and reported; nothing is silently labelled HTP.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static BATCHES: AtomicU64 = AtomicU64::new(0);
static DMA_BATCHES: AtomicU64 = AtomicU64::new(0);
static BATCH_ERRORS: AtomicU64 = AtomicU64::new(0);
static PROTECTED: AtomicU64 = AtomicU64::new(0);
pub fn batch_stats()->(u64,u64,u64,u64) {
    (BATCHES.load(Ordering::Relaxed),DMA_BATCHES.load(Ordering::Relaxed),
     BATCH_ERRORS.load(Ordering::Relaxed),PROTECTED.load(Ordering::Relaxed))
}
pub fn env_flag(name:&str, default:bool)->bool {
    match std::env::var(name) {
        Ok(v)=>match v.trim().to_ascii_lowercase().as_str() {
            "1"|"true"|"yes"|"on"=>true,
            "0"|"false"|"no"|"off"=>false,
            _=>default,
        },
        Err(_)=>default,
    }
}
pub fn flag(name:&str)->bool { env_flag(name,false) }
static EPOCH: AtomicU64 = AtomicU64::new(1);
pub fn epoch() -> u64 { EPOCH.load(Ordering::Acquire) }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NpuStats {
    pub calls: u64, pub fails: u64, pub fallbacks: u64,
    pub dense_regs: u64, pub dense_calls: u64, pub dense_fails: u64,
    pub batches: u64, pub dma_batches: u64, pub batch_errors: u64, pub protected: u64,
    pub groups: u64, pub group_errors: u64,
    pub pred_calls: u64, pub pred_errors: u64,
}
impl NpuStats {
    pub fn delta(&self, earlier: &NpuStats) -> NpuStats {
        NpuStats {
            calls: self.calls.saturating_sub(earlier.calls), fails: self.fails.saturating_sub(earlier.fails),
            fallbacks: self.fallbacks.saturating_sub(earlier.fallbacks),
            dense_regs: self.dense_regs.saturating_sub(earlier.dense_regs),
            dense_calls: self.dense_calls.saturating_sub(earlier.dense_calls),
            dense_fails: self.dense_fails.saturating_sub(earlier.dense_fails),
            batches: self.batches.saturating_sub(earlier.batches), dma_batches: self.dma_batches.saturating_sub(earlier.dma_batches),
            batch_errors: self.batch_errors.saturating_sub(earlier.batch_errors), protected: self.protected.saturating_sub(earlier.protected),
            groups: self.groups.saturating_sub(earlier.groups), group_errors: self.group_errors.saturating_sub(earlier.group_errors),
            pred_calls: self.pred_calls.saturating_sub(earlier.pred_calls), pred_errors: self.pred_errors.saturating_sub(earlier.pred_errors),
        }
    }
}
pub fn snapshot() -> NpuStats {
    NpuStats {
        calls: CALLS.load(Ordering::Acquire), fails: FAILS.load(Ordering::Acquire), fallbacks: FALLBACKS.load(Ordering::Acquire),
        dense_regs: DENSE_REGS.load(Ordering::Acquire), dense_calls: DENSE_CALLS.load(Ordering::Acquire), dense_fails: DENSE_FAILS.load(Ordering::Acquire),
        batches: BATCHES.load(Ordering::Acquire), dma_batches: DMA_BATCHES.load(Ordering::Acquire), batch_errors: BATCH_ERRORS.load(Ordering::Acquire), protected: PROTECTED.load(Ordering::Acquire),
        groups: GROUPS.load(Ordering::Acquire), group_errors: GROUP_ERRORS.load(Ordering::Acquire),
        pred_calls: PRED_CALLS.load(Ordering::Acquire), pred_errors: PRED_ERRORS.load(Ordering::Acquire),
    }
}
pub fn reset_stats() {
    for c in [&BATCHES,&DMA_BATCHES,&BATCH_ERRORS,&PROTECTED,&GROUPS,&GROUP_ERRORS,&CALLS,&FAILS,&FALLBACKS,&DENSE_CALLS,&DENSE_FAILS,&DENSE_REGS,&PRED_CALLS,&PRED_ERRORS] {
        c.store(0, Ordering::Release);
    }
}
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
static PRED_CALLS: AtomicU64 = AtomicU64::new(0);
static PRED_ERRORS: AtomicU64 = AtomicU64::new(0);
pub fn pred_stats() -> (u64, u64) {
    (PRED_CALLS.load(Ordering::Relaxed), PRED_ERRORS.load(Ordering::Relaxed))
}

pub fn dense_requested() -> bool {
    if !requested() { return false; }
    env_flag("HEXORA_NPU_DENSE", true)
}

pub fn dense_stats() -> (u64, u64, u64) {
    (DENSE_REGS.load(Ordering::Relaxed), DENSE_CALLS.load(Ordering::Relaxed), DENSE_FAILS.load(Ordering::Relaxed))
}

pub fn requested() -> bool {
    env_flag("HEXORA_NPU", false)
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
    type CloseFn = unsafe extern "C" fn() -> c_int;
    type DenseRelFn = unsafe extern "C" fn(c_int) -> c_int;
    type FfnFn = unsafe extern "C" fn(*const c_void, c_int, *const f32, c_int, c_int, *mut f32) -> c_int;
    type DenseRegFn = unsafe extern "C" fn(c_int, c_int, c_int, *const c_void, c_int) -> c_int;
    type DenseMvFn = unsafe extern "C" fn(c_int, *const f32, *mut f32) -> c_int;
    type ExpFileFn = unsafe extern "C" fn(*const c_char, i64, c_int, *const f32, c_int, c_int, *mut f32) -> c_int;

    type GroupFn = unsafe extern "C" fn(*const c_char,c_int,c_int,*const u32,c_int,c_int,*const f32,c_int,c_int,*mut f32)->c_int;
    type BatchFn=unsafe extern "C" fn(*const i32,i32,*const f32,i32,*mut f32,i32,i32)->i32;
    type AdviseFn=unsafe extern "C" fn(*const c_char,c_int,c_int,*const u32,c_int,c_int)->c_int;
    type HcMixFn=unsafe extern "C" fn(c_int,c_int,*const f32,c_int,c_int,*mut f32)->c_int;
    type HcMixInjFn=unsafe extern "C" fn(c_int,c_int,c_int,*const f32,c_int,c_int,*mut f32,*mut f32)->c_int;
    type MathProbeFn=unsafe extern "C" fn(*const f32,c_int,*mut f32)->c_int;
    type HmxProbeFn=unsafe extern "C" fn(*const f32,c_int,*const f32,c_int,*mut f32)->c_int;
    type HvxProbeFn=unsafe extern "C" fn(*const u8,c_int,u32,*mut u8)->c_int;
    type GroupSharedFn=unsafe extern "C" fn(*const c_char,c_int,c_int,*const u32,c_int,c_int,*const f32,c_int,c_int,c_int,c_int,c_int,*const f32,*mut f32,*mut f32)->c_int;
    type GdnInitFn=unsafe extern "C" fn(c_int,c_int,c_int,c_int,c_int,c_int,c_int,*const f32,*const f32,*const f32,*const f32)->c_int;
    type GdnStepFn=unsafe extern "C" fn(c_int,*const f32,c_int,*const f32,c_int,*const f32,*const f32,c_int,f32,c_int,*mut f32,c_int)->c_int;
    type GdnStepFusedFn=unsafe extern "C" fn(c_int,*const f32,c_int,c_int,c_int,c_int,c_int,c_int,c_int,c_int,c_int,f32,*mut f32)->c_int;
    type GdnResetFn=unsafe extern "C" fn()->c_int;
    type AttnInitFn=unsafe extern "C" fn(c_int,c_int,c_int,c_int,c_int,c_int,*const f32,*const f32)->c_int;
    type AttnStepFn=unsafe extern "C" fn(c_int,*const f32,c_int,c_int,c_int,c_int,c_int,c_int,*const f32,*const f32,c_int,f32,c_int,c_int,c_int,c_int,*mut f32)->c_int;
    type AttnResetFn=unsafe extern "C" fn()->c_int;
    struct Client { open: OpenFn, prefill: Option<BatchFn>, batch: Option<BatchFn>, group: Option<GroupFn>, group_shared: Option<GroupSharedFn>, gdn_init: Option<GdnInitFn>, gdn_step: Option<GdnStepFn>, gdn_step_fused: Option<GdnStepFusedFn>, gdn_reset: Option<GdnResetFn>, attn_init: Option<AttnInitFn>, attn_step_fused: Option<AttnStepFn>, attn_reset: Option<AttnResetFn>, ffn: FfnFn, close: CloseFn, dense_reg: Option<DenseRegFn>, dense_rel: Option<DenseRelFn>, dense_mv: Option<DenseMvFn>, exp_file: Option<ExpFileFn>, advise: Option<AdviseFn>, hc_mix: Option<HcMixFn>, hc_mix_inj: Option<HcMixInjFn>, hc_mix_g: Option<HcMixFn>, hc_mix_inj_g: Option<HcMixInjFn>, math_probe: Option<MathProbeFn>, hmx_probe: Option<HmxProbeFn>, hvx_probe: Option<HvxProbeFn> }
    unsafe impl Send for Client {}
    unsafe impl Sync for Client {}

    static CLIENT: OnceLock<Option<Client>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    static OPENED: AtomicBool = AtomicBool::new(false);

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
            OPENED.store(true, Ordering::Release);
            Some(Client { open, prefill:sym(h,b"hexora_client_prefill\0"), batch:sym(h,b"hexora_client_dense_batch\0"), group: sym(h,b"hexora_client_group\0"), group_shared: sym(h,b"hexora_client_group_shared\0"), gdn_init: sym(h,b"hexora_client_gdn_init\0"), gdn_step: sym(h,b"hexora_client_gdn_step\0"), gdn_step_fused: sym(h,b"hexora_client_gdn_step_fused\0"), gdn_reset: sym(h,b"hexora_client_gdn_reset\0"), attn_init: sym(h,b"hexora_client_attn_init\0"), attn_step_fused: sym(h,b"hexora_client_attn_step_fused\0"), attn_reset: sym(h,b"hexora_client_attn_reset\0"), ffn, close, dense_reg, dense_rel:sym(h,b"hexora_client_dense_release\0"), dense_mv, exp_file, advise:sym(h,b"hexora_client_advise\0"), hc_mix:sym(h,b"hexora_client_hc_mix\0"), hc_mix_inj:sym(h,b"hexora_client_hc_mix_inj\0"), hc_mix_g:sym(h,b"hexora_client_hc_mix_g\0"), hc_mix_inj_g:sym(h,b"hexora_client_hc_mix_inj_g\0"), math_probe:sym(h,b"hexora_client_math_probe\0"), hmx_probe:sym(h,b"hexora_client_hmx_probe\0"), hvx_probe:sym(h,b"hexora_client_hvx_probe\0") })
        }).as_ref()
    }

    fn ensure_open() -> Option<&'static Client> {
        let c = init()?;
        if !OPENED.load(Ordering::Acquire) {
            let _g = LOCK.lock().ok()?;
            if !OPENED.load(Ordering::Acquire) {
                let rc = unsafe { (c.open)() };
                if rc != 0 { eprintln!("HEXORA_NPU: reouverture KO (rc={rc})"); return None; }
                OPENED.store(true, Ordering::Release);
            }
        }
        Some(c)
    }

    pub fn prefill(handles:&[i32;3], xs:&[Vec<f32>], rows:usize, dma:bool)->Option<Vec<f32>> {
        let f=ensure_open()?.prefill?;
        let cols=xs.first()?.len();
        if !(2..=32).contains(&xs.len()) || !(1..=16384).contains(&cols) ||
            !(1..=131072).contains(&rows) || xs.iter().any(|x|x.len()!=cols) { return None; }
        let x:Vec<f32>=xs.iter().flatten().copied().collect();
        let mut y=vec![0.0;xs.len()*rows];
        let _lock=LOCK.lock().ok()?;
        let rc=unsafe {f(handles.as_ptr(),xs.len() as i32,x.as_ptr(),cols as i32,
                         y.as_mut_ptr(),rows as i32,dma as i32)};
        if rc!=0 || !y.iter().all(|v|v.is_finite()) { return None; }
        DENSE_CALLS.fetch_add(1,Ordering::Relaxed);
        BATCHES.fetch_add(1,Ordering::Relaxed);
        if dma {DMA_BATCHES.fetch_add(1,Ordering::Relaxed);}
        Some(y)
    }
    pub fn batch(handles:&[i32], x:&[f32], total:usize, dma:bool)->Option<Vec<f32>> {
        let f=ensure_open()?.batch?;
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
        let f=ensure_open()?.group?;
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
    pub fn group_shared(path:&str, layer:usize, layers:usize, ids:&[u32], stride:usize, x:&[f32], ff:usize,
                        shared_handle:i32, shared_cols:usize, shared_rows:usize, sh_x:&[f32])
        -> Option<(Vec<f32>, Vec<f32>)> {
        let f=ensure_open()?.group_shared?;
        let path=CString::new(path).ok()?;
        let len=ids.len().checked_mul(x.len())?;
        if ids.is_empty() || ids.len()>8 || layer>=layers || x.is_empty() || sh_x.len()!=shared_cols ||
            shared_rows==0 || [len, layers, stride, ff, shared_cols, shared_rows].iter().any(|&v| v>i32::MAX as usize) {
            return None;
        }
        let mut y=vec![0.0f32;len];
        let mut sy=vec![0.0f32;shared_rows];
        let _guard=LOCK.lock().ok()?;
        let rc=unsafe {f(path.as_ptr(),layer as c_int,layers as c_int,ids.as_ptr(),ids.len() as c_int,
            stride as c_int,x.as_ptr(),x.len() as c_int,ff as c_int,shared_handle as c_int,
            shared_cols as c_int,shared_rows as c_int,sh_x.as_ptr(),y.as_mut_ptr(),sy.as_mut_ptr())};
        if rc!=0 || !y.iter().all(|v|v.is_finite()) || !sy.iter().all(|v|v.is_finite()) {return None;}
        GROUPS.fetch_add(1,Ordering::Relaxed);
        CALLS.fetch_add(1,Ordering::Relaxed);
        Some((y,sy))
    }
    pub fn gdn_init(layer:usize,dc:usize,cc:usize,ds:usize,nv:usize,nkh:usize,inner:usize,
                    conv_w:&[f32],norm_w:&[f32],dt_bias:&[f32],a_weight:&[f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.gdn_init else { return false; };
        if layer>=64 || conv_w.len()!=dc*cc || norm_w.len()!=ds || dt_bias.len()!=nv || a_weight.len()!=nv { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(layer as c_int,dc as c_int,cc as c_int,ds as c_int,nv as c_int,nkh as c_int,inner as c_int,
            conv_w.as_ptr(),norm_w.as_ptr(),dt_bias.as_ptr(),a_weight.as_ptr()) == 0 }
    }
    pub fn gdn_step_fused(layer:usize,xn:&[f32],embd:usize,cc:usize,inner:usize,nv:usize,
                          qkv_h:i32,gate_h:i32,beta_h:i32,alpha_h:i32,out_h:i32,eps:f32,out:&mut [f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.gdn_step_fused else { return false; };
        if layer>=64 || xn.len()!=embd || out.len()!=embd { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(layer as c_int,xn.as_ptr(),embd as c_int,cc as c_int,inner as c_int,nv as c_int,
            qkv_h as c_int,gate_h as c_int,beta_h as c_int,alpha_h as c_int,out_h as c_int,eps,out.as_mut_ptr()) == 0 }
    }
    pub fn gdn_step(layer:usize,mixed:&[f32],cc:usize,z:&[f32],inner:usize,beta:&[f32],alpha:&[f32],nv:usize,
                    eps:f32,handle:i32,out:&mut [f32],embd:usize)->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.gdn_step else { return false; };
        if layer>=64 || mixed.len()!=cc || z.len()!=inner || beta.len()!=nv || alpha.len()!=nv || out.len()!=embd { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(layer as c_int,mixed.as_ptr(),cc as c_int,z.as_ptr(),inner as c_int,
            beta.as_ptr(),alpha.as_ptr(),nv as c_int,eps,handle as c_int,out.as_mut_ptr(),embd as c_int) == 0 }
    }
    pub fn gdn_reset()->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.gdn_reset else { return false; };
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f() == 0 }
    }
    pub fn attn_init(layer:usize,nh:usize,nkv:usize,hd:usize,vd:usize,cap:usize,q_norm:&[f32],k_norm:&[f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.attn_init else { return false; };
        if layer>=64 || q_norm.len()!=hd || k_norm.len()!=hd { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(layer as c_int,nh as c_int,nkv as c_int,hd as c_int,vd as c_int,cap as c_int,
            q_norm.as_ptr(),k_norm.as_ptr()) == 0 }
    }
    pub fn attn_step_fused(layer:usize,xn:&[f32],nh:usize,nkv:usize,hd:usize,vd:usize,pos:usize,
                           cosv:&[f32],sinv:&[f32],nrot:usize,eps:f32,
                           q_h:i32,k_h:i32,v_h:i32,o_h:i32,out:&mut [f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.attn_step_fused else { return false; };
        if layer>=64 || out.len()!=xn.len() || cosv.len()*2!=nrot || sinv.len()!=cosv.len() { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(layer as c_int,xn.as_ptr(),xn.len() as c_int,nh as c_int,nkv as c_int,hd as c_int,vd as c_int,
            pos as c_int,cosv.as_ptr(),sinv.as_ptr(),nrot as c_int,eps,
            q_h as c_int,k_h as c_int,v_h as c_int,o_h as c_int,out.as_mut_ptr()) == 0 }
    }
    pub fn attn_reset()->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.attn_reset else { return false; };
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f() == 0 }
    }
    pub fn advise(path:&str, layer:usize, layers:usize, ids:&[u32], stride:usize) -> bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.advise else { return false };
        let Ok(path)=CString::new(path) else { return false };
        if ids.is_empty() || ids.len()>8 || layer>=layers || [layers,stride].iter().any(|&v|v>i32::MAX as usize) { return false; }
        let _guard=LOCK.lock().ok();
        let rc=unsafe { f(path.as_ptr(),layer as i32,layers as i32,ids.as_ptr(),ids.len() as i32,stride as i32) };
        PRED_CALLS.fetch_add(1,Ordering::Relaxed);
        if rc!=0 { PRED_ERRORS.fetch_add(1,Ordering::Relaxed); }
        rc==0
    }

    pub fn hc_mix(down:i32,up:i32,xn:&[f32],dm:usize,hc:usize,mix:&mut [f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.hc_mix else { return false; };
        if xn.len()!=dm*hc || mix.len()!=dm || dm==0 || hc==0 { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(down as c_int, up as c_int, xn.as_ptr(), dm as c_int, hc as c_int, mix.as_mut_ptr()) == 0 }
    }

    pub fn hc_mix_inj(down:i32,up:i32,inj:i32,xn:&[f32],dm:usize,hc:usize,mix:&mut [f32],out_inj:&mut [f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.hc_mix_inj else { return false; };
        if xn.len()!=dm*hc || mix.len()!=dm || out_inj.len()!=hc || dm==0 || hc==0 { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(down as c_int, up as c_int, inj as c_int, xn.as_ptr(), dm as c_int, hc as c_int, mix.as_mut_ptr(), out_inj.as_mut_ptr()) == 0 }
    }

    pub fn hc_mix_g(down:i32,up:i32,xn:&[f32],dm:usize,hc:usize,g:&mut [f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.hc_mix_g else { return false; };
        if xn.len()!=dm*hc || g.len()!=dm*hc || dm==0 || hc==0 { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(down as c_int, up as c_int, xn.as_ptr(), dm as c_int, hc as c_int, g.as_mut_ptr()) == 0 }
    }

    pub fn hc_mix_inj_g(down:i32,up:i32,inj:i32,xn:&[f32],dm:usize,hc:usize,g:&mut [f32],out_inj:&mut [f32])->bool {
        let c=match ensure_open() { Some(c)=>c, None=>return false };
        let Some(f)=c.hc_mix_inj_g else { return false; };
        if xn.len()!=dm*hc || g.len()!=dm*hc || out_inj.len()!=hc || dm==0 || hc==0 { return false; }
        let _g=match LOCK.lock() { Ok(g)=>g, Err(_)=>return false };
        unsafe { f(down as c_int, up as c_int, inj as c_int, xn.as_ptr(), dm as c_int, hc as c_int, g.as_mut_ptr(), out_inj.as_mut_ptr()) == 0 }
    }

    pub fn hmx_probe(x:&[f32], w:&[f32], k:usize, n:usize)->Option<Vec<f32>> {
        let c=ensure_open()?;
        let f=c.hmx_probe?;
        if x.len()!=k || w.len()!=k*n || k<32 || n<32 || k%32!=0 || n%32!=0 { return None; }
        let mut y=vec![0.0f32;n];
        let _g=LOCK.lock().ok()?;
        let rc=unsafe { f(x.as_ptr(),k as c_int,w.as_ptr(),n as c_int,y.as_mut_ptr()) };
        if rc!=0 { return None; }
        Some(y)
    }

    pub fn hvx_probe(inp: &[u8], test: u32) -> Option<Vec<u8>> {
        let c = ensure_open()?;
        let f = c.hvx_probe?;
        if inp.len() < 256 || inp.len() > 1024 { return None; }
        // callers pass 640/256-byte inputs; client copies n bytes to the request
        let mut out = vec![0u8; 2048];
        let _g = LOCK.lock().ok()?;
        let rc = unsafe { f(inp.as_ptr(), inp.len() as c_int, test, out.as_mut_ptr()) };
        if rc != 0 { return None; }
        Some(out)
    }

    pub fn math_probe(inp: &[f32]) -> Option<Vec<f32>> {
        let c = ensure_open()?;
        let f = c.math_probe?;
        if inp.is_empty() || inp.len() > 4096 { return None; }
        let mut out = vec![0.0f32; inp.len() * 4];
        let _g = LOCK.lock().ok()?;
        let rc = unsafe { f(inp.as_ptr(), inp.len() as c_int, out.as_mut_ptr()) };
        if rc != 0 { return None; }
        Some(out)
    }

    pub fn available() -> bool {
        if !super::requested() { return false; }
        ensure_open().is_some()
    }

    pub fn tiled_ffn(w: &[u8], x: &[f32], embd: usize, ff: usize) -> Result<Vec<f32>, String> {
        let c = match ensure_open() { Some(c) => c, None => return Err("NPU indisponible".into()) };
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
        let Ok(_g) = LOCK.lock() else { return };
        let was_open = OPENED.load(Ordering::Acquire);
        if let Some(Some(c)) = CLIENT.get() {
            let rc = unsafe { (c.close)() };
            if rc != 0 {
                eprintln!("HEXORA_NPU: fermeture differee (mapping vivant, rc={rc})");
                return;
            }
        }
        OPENED.store(false, Ordering::Release);
        if was_open { EPOCH.fetch_add(1, Ordering::AcqRel); }
    }

    pub fn dense_release(h: i32) {
        if h < 0 || !OPENED.load(Ordering::Acquire) { return; }
        if let Some(Some(c)) = CLIENT.get() {
            if let Some(f) = c.dense_rel {
                if let Ok(_g) = LOCK.lock() {
                    let rc = unsafe { f(h) };
                    if rc != 0 { eprintln!("HEXORA_DENSE: release handle={h} rc={rc}"); }
                }
            }
        }
    }

    /// Tile a GGUF-quantized dense tensor into an rpcmem block and map it
    /// zero-copy into the DSP. Returns a client handle (>= 0).
    pub fn dense_register(ty: u32, rows: usize, cols: usize, src: &[u8]) -> Result<i32, String> {
        let c = match ensure_open() { Some(c) => c, None => return Err("NPU indisponible".into()) };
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
        let c = match ensure_open() { Some(c) => c, None => return Err("NPU indisponible".into()) };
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
        let c = match ensure_open() { Some(c) => c, None => return Err("NPU indisponible".into()) };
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
    pub fn prefill(_: &[i32;3],_: &[Vec<f32>],_: usize,_:bool)->Option<Vec<f32>>{None}
    pub fn batch(_: &[i32],_: &[f32],_: usize,_: bool)->Option<Vec<f32>>{None}
    pub fn group(_: &str,_:usize,_:usize,_:&[u32],_:usize,_:&[f32],_:usize)->Option<Vec<f32>> {None}
    pub fn advise(_: &str,_:usize,_:usize,_:&[u32],_:usize)->bool {false}
    pub fn tiled_ffn(_w: &[u8], _x: &[f32], _embd: usize, _ff: usize) -> Result<Vec<f32>, String> {
        Err("NPU backend uniquement sur Android".into())
    }
    pub fn dense_release(_: i32) {}
    pub fn hc_mix(_:i32,_:i32,_:&[f32],_:usize,_:usize,_:&mut [f32])->bool { false }
    pub fn hc_mix_g(_:i32,_:i32,_:&[f32],_:usize,_:usize,_:&mut [f32])->bool { false }
    pub fn hc_mix_inj_g(_:i32,_:i32,_:i32,_:&[f32],_:usize,_:usize,_:&mut [f32],_:&mut [f32])->bool { false }
    #[allow(dead_code)]
    pub fn hc_mix_inj(_:i32,_:i32,_:i32,_:&[f32],_:usize,_:usize,_:&mut [f32],_:&mut [f32])->bool { false }
    #[allow(dead_code)]
    pub fn hmx_probe(_:&[f32],_:&[f32],_:usize,_:usize)->Option<Vec<f32>> { None }
    pub fn math_probe(_: &[f32]) -> Option<Vec<f32>> { None }
    pub fn hvx_probe(_: &[u8], _: u32) -> Option<Vec<u8>> { None }
    pub fn group_shared(_: &str,_:usize,_:usize,_:&[u32],_:usize,_:&[f32],_:usize,_:i32,_:usize,_:usize,_:&[f32]) -> Option<(Vec<f32>, Vec<f32>)> { None }
    pub fn gdn_init(_:usize,_:usize,_:usize,_:usize,_:usize,_:usize,_:usize,_:&[f32],_:&[f32],_:&[f32],_:&[f32])->bool { false }
    pub fn gdn_step_fused(_:usize,_:&[f32],_:usize,_:usize,_:usize,_:usize,_:i32,_:i32,_:i32,_:i32,_:i32,_:f32,_:&mut [f32])->bool { false }
    pub fn gdn_step(_:usize,_:&[f32],_:usize,_:&[f32],_:usize,_:&[f32],_:&[f32],_:usize,_:f32,_:i32,_:&mut [f32],_:usize)->bool { false }
    pub fn gdn_reset()->bool { false }
    pub fn attn_init(_:usize,_:usize,_:usize,_:usize,_:usize,_:usize,_:&[f32],_:&[f32])->bool { false }
    pub fn attn_step_fused(_:usize,_:&[f32],_:usize,_:usize,_:usize,_:usize,_:usize,_:&[f32],_:&[f32],_:usize,_:f32,_:i32,_:i32,_:i32,_:i32,_:&mut [f32])->bool { false }
    pub fn attn_reset()->bool { false }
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

pub use imp::{available, shutdown, dense_release, hc_mix, hc_mix_inj, hc_mix_g, hc_mix_inj_g, hmx_probe, hvx_probe, tiled_ffn, dense_register, dense_matvec, tiled_ffn_file, math_probe, gdn_init, gdn_step, gdn_step_fused, gdn_reset, attn_init, attn_step_fused, attn_reset};

pub fn routed_group(path:&str, layer:usize, layers:usize, ids:&[u32], stride:usize, x:&[f32], ff:usize) -> Option<Vec<f32>> {
    let v=imp::group(path,layer,layers,ids,stride,x,ff);
    if v.is_none() { GROUP_ERRORS.fetch_add(1,Ordering::Relaxed); }
    v
}

pub use imp::{advise, prefill, batch, group_shared};

pub fn routed_group_shared(path:&str, layer:usize, layers:usize, ids:&[u32], stride:usize, x:&[f32], ff:usize,
                           shared_handle:i32, shared_cols:usize, shared_rows:usize, sh_x:&[f32])
    -> Option<(Vec<f32>, Vec<f32>)> {
    let v=imp::group_shared(path,layer,layers,ids,stride,x,ff,shared_handle,shared_cols,shared_rows,sh_x);
    if v.is_none() { GROUP_ERRORS.fetch_add(1,Ordering::Relaxed); }
    v
}



