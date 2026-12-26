//! CPU affinity helper: pin the calling thread (and threads spawned after it)
//! to the "non-prime" cores (those whose cpufreq maximum is below the highest
//! cluster maximum), mirroring what the Android app does for its inference
//! workers.  Opt-in on the host via HEXORA_PIN_NONPRIME=1.
use std::fs;

extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
}

fn cores() -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir("/sys/devices/system/cpu") else { return out; };
    for e in rd.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        let Some(rest) = name.strip_prefix("cpu") else { continue; };
        let Ok(cpu) = rest.parse::<u32>() else { continue; };
        let p = e.path().join("cpufreq/cpuinfo_max_freq");
        if let Ok(s) = fs::read_to_string(p) {
            if let Ok(f) = s.trim().parse::<u64>() { out.push((cpu, f)); }
        }
    }
    out.sort_unstable();
    out
}

/// Pin the calling thread to cores whose max frequency is below the top
/// cluster's max.  Returns the selected CPU ids on success.
pub fn pin_current_non_prime() -> Result<Vec<u32>, String> {
    let c = cores();
    if c.is_empty() { return Err("no cpufreq max frequencies".into()); }
    let top = c.iter().map(|x| x.1).max().unwrap_or(0);
    let mut sel: Vec<u32> = c.iter().filter(|x| x.1 < top).map(|x| x.0).collect();
    if sel.is_empty() { sel = c.iter().map(|x| x.0).collect(); }
    let mut mask = [0u8; 128];
    for &cpu in &sel {
        if cpu < 1024 { mask[(cpu / 8) as usize] |= 1u8 << (cpu % 8); }
    }
    let rc = unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) };
    if rc != 0 {
        return Err(format!("sched_setaffinity failed: {}", std::io::Error::last_os_error()));
    }
    Ok(sel)
}

pub fn flag(name: &str) -> bool {
    std::env::var(name).map(|v| {
        let v = v.trim().to_ascii_lowercase();
        v == "1" || v == "true" || v == "yes" || v == "on"
    }).unwrap_or(false)
}
