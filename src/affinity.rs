//! CPU topology discovery and per-CCD thread pinning (Windows & Linux).
//!
//! On dual-CCD Ryzen processors (such as 9950X and 9950X3D), sharing a single
//! neural-network inference pass across both CCDs incurs cross-die Infinity Fabric
//! barrier traffic on every layer. Instead, each inference worker pool pins strictly
//! to the physical cores of a single L3 cache domain (CCD).

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct CcdTopology {
    pub ccd_index: usize,
    pub l3_mb: usize,
    /// Physical core logical-CPU IDs (one SMT sibling per core).
    pub physical_cpus: Vec<usize>,
    /// All logical CPU IDs sharing this L3 cache.
    pub all_cpus: Vec<usize>,
}

/// Parses Linux sysfs CPU list strings like `"0-7,16-23"` or `"16,18"` into sorted CPU IDs.
pub fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for part in spec.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                let (lo, hi) = if start <= end {
                    (start, end)
                } else {
                    (end, start)
                };
                for c in lo..=hi {
                    set.insert(c);
                }
            }
        } else if let Ok(c) = p.parse::<usize>() {
            set.insert(c);
        }
    }
    set.into_iter().collect()
}

/// Parses Linux sysfs cache size strings like `"32768K"` or `"96M"` into megabytes.
pub fn parse_cache_size_mb(spec: &str) -> usize {
    let s = spec.trim();
    if let Some(num) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        return num.trim().parse::<usize>().unwrap_or(0) / 1024;
    }
    if let Some(num) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        return num.trim().parse::<usize>().unwrap_or(0);
    }
    if let Some(num) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
        return num.trim().parse::<usize>().unwrap_or(0) * 1024;
    }
    s.parse::<usize>().unwrap_or(0) / (1024 * 1024)
}

/// Discovers L3 cache domains (CCDs) ordered from lowest to highest first CPU ID.
pub fn discover_ccds() -> Vec<CcdTopology> {
    #[cfg(windows)]
    {
        discover_ccds_windows()
    }
    #[cfg(target_os = "linux")]
    {
        discover_ccds_linux()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let n = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        vec![CcdTopology {
            ccd_index: 0,
            l3_mb: 0,
            physical_cpus: (0..n).collect(),
            all_cpus: (0..n).collect(),
        }]
    }
}

/// Pins the current OS thread to a single logical CPU ID.
pub fn pin_current_thread(cpu_id: usize) -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
        if cpu_id >= usize::BITS as usize {
            return Err(format!("cpu_id {cpu_id} exceeds affinity mask width"));
        }
        let mask: usize = 1usize << cpu_id;
        let prev = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
        if prev == 0 {
            return Err(format!("SetThreadAffinityMask(cpu={cpu_id}) failed"));
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            if cpu_id >= libc::CPU_SETSIZE as usize {
                return Err(format!("cpu_id {cpu_id} exceeds CPU_SETSIZE"));
            }
            libc::CPU_SET(cpu_id, &mut set);
            let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            if rc != 0 {
                return Err(format!("sched_setaffinity(cpu={cpu_id}) failed: {rc}"));
            }
        }
        Ok(())
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = cpu_id;
        Ok(())
    }
}

/// Picks the CCD with the smallest L3 cache when `prefer_non_3d` is true
/// (e.g., CCD1 with 32 MB L3 on 9950X3D, matching a standard 9950X CCD).
pub fn select_ccd(
    ccds: &[CcdTopology],
    ccd_override: Option<usize>,
    prefer_non_3d: bool,
) -> CcdTopology {
    if let Some(idx) = ccd_override {
        if let Some(found) = ccds.iter().find(|c| c.ccd_index == idx) {
            return found.clone();
        }
    }
    if prefer_non_3d && ccds.len() > 1 {
        if let Some(best) = ccds
            .iter()
            .min_by_key(|c| (c.l3_mb, usize::MAX - c.ccd_index))
        {
            return best.clone();
        }
    }
    ccds.first().cloned().unwrap_or(CcdTopology {
        ccd_index: 0,
        l3_mb: 0,
        physical_cpus: vec![0],
        all_cpus: vec![0],
    })
}

#[cfg(windows)]
fn discover_ccds_windows() -> Vec<CcdTopology> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationCache, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    unsafe fn query_info(rel: i32) -> Vec<u8> {
        let mut len: u32 = 0;
        unsafe { GetLogicalProcessorInformationEx(rel, std::ptr::null_mut(), &mut len) };
        if len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; len as usize];
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                rel,
                buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                &mut len,
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        buf.truncate(len as usize);
        buf
    }

    let core_buf = unsafe { query_info(RelationProcessorCore) };
    let mut core_first_cpus = Vec::new();
    let mut off = 0usize;
    while off + 8 <= core_buf.len() {
        let ptr = unsafe {
            &*(core_buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
        };
        let sz = ptr.Size as usize;
        if sz == 0 || off + sz > core_buf.len() {
            break;
        }
        if ptr.Relationship == RelationProcessorCore {
            let proc = unsafe { &ptr.Anonymous.Processor };
            if proc.GroupCount >= 1 {
                let mask = proc.GroupMask[0].Mask;
                if mask != 0 {
                    core_first_cpus.push(mask.trailing_zeros() as usize);
                }
            }
        }
        off += sz;
    }

    let cache_buf = unsafe { query_info(RelationCache) };
    let mut l3_domains: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut off = 0usize;
    while off + 8 <= cache_buf.len() {
        let ptr = unsafe {
            &*(cache_buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
        };
        let sz = ptr.Size as usize;
        if sz == 0 || off + sz > cache_buf.len() {
            break;
        }
        if ptr.Relationship == RelationCache {
            let cache = unsafe { &ptr.Anonymous.Cache };
            if cache.Level == 3 {
                let mask = unsafe { cache.Anonymous.GroupMask.Mask };
                let l3_mb = (cache.CacheSize as usize) / (1024 * 1024);
                let first_cpu = mask.trailing_zeros() as usize;
                let cpus: Vec<usize> = (0..usize::BITS as usize)
                    .filter(|&bit| (mask >> bit) & 1 == 1)
                    .collect();
                l3_domains.insert((first_cpu, l3_mb), cpus);
            }
        }
        off += sz;
    }

    let mut out = Vec::new();
    for (idx, ((_first, l3_mb), all_cpus)) in l3_domains.into_iter().enumerate() {
        let physical_cpus: Vec<usize> = all_cpus
            .iter()
            .copied()
            .filter(|c| core_first_cpus.is_empty() || core_first_cpus.contains(c))
            .collect();
        out.push(CcdTopology {
            ccd_index: idx,
            l3_mb,
            physical_cpus,
            all_cpus,
        });
    }
    out
}

#[cfg(target_os = "linux")]
fn discover_ccds_linux() -> Vec<CcdTopology> {
    use std::fs;
    use std::path::Path;

    let cpu_root = Path::new("/sys/devices/system/cpu");
    let mut online_cpus: Vec<usize> = fs::read_to_string(cpu_root.join("online"))
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();

    // Respect cgroup / taskset allowed CPUs when running inside containers.
    let allowed = allowed_cpus_linux();
    if !allowed.is_empty() {
        if online_cpus.is_empty() {
            online_cpus = allowed.clone();
        } else {
            online_cpus.retain(|c| allowed.contains(c));
        }
    }

    let mut l3_groups: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut physical_set: BTreeSet<usize> = BTreeSet::new();

    for &cpu in &online_cpus {
        let sib_path = cpu_root.join(format!("cpu{cpu}/topology/thread_siblings_list"));
        if let Ok(sib_str) = fs::read_to_string(&sib_path) {
            let sibs = parse_cpu_list(&sib_str);
            if let Some(&first) = sibs.iter().find(|c| online_cpus.contains(c)) {
                physical_set.insert(first);
            }
        } else {
            physical_set.insert(cpu);
        }

        // Scan cache indices for L3 (level == 3)
        let cache_dir = cpu_root.join(format!("cpu{cpu}/cache"));
        if let Ok(entries) = fs::read_dir(&cache_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                let level = fs::read_to_string(p.join("level"))
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok());
                if level == Some(3) {
                    if let Ok(shared) = fs::read_to_string(p.join("shared_cpu_list")) {
                        let mut cpus = parse_cpu_list(&shared);
                        cpus.retain(|c| online_cpus.contains(c));
                        if !cpus.is_empty() {
                            let l3_mb = fs::read_to_string(p.join("size"))
                                .map(|s| parse_cache_size_mb(&s))
                                .unwrap_or(0);
                            l3_groups.entry(cpus).or_insert(l3_mb);
                        }
                    }
                    break;
                }
            }
        }
    }

    if l3_groups.is_empty() {
        let n = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        let fallback = if online_cpus.is_empty() {
            (0..n).collect::<Vec<_>>()
        } else {
            online_cpus
        };
        let phys: Vec<usize> = if physical_set.is_empty() {
            fallback.clone()
        } else {
            fallback
                .iter()
                .copied()
                .filter(|c| physical_set.contains(c))
                .collect()
        };
        return vec![CcdTopology {
            ccd_index: 0,
            l3_mb: 0,
            physical_cpus: phys,
            all_cpus: fallback,
        }];
    }

    let mut ordered: Vec<(Vec<usize>, usize)> = l3_groups.into_iter().collect();
    ordered.sort_by_key(|(cpus, _)| cpus[0]);

    ordered
        .into_iter()
        .enumerate()
        .map(|(idx, (all_cpus, l3_mb))| {
            let physical_cpus: Vec<usize> = all_cpus
                .iter()
                .copied()
                .filter(|c| physical_set.is_empty() || physical_set.contains(c))
                .collect();
            CcdTopology {
                ccd_index: idx,
                l3_mb,
                physical_cpus: if physical_cpus.is_empty() {
                    all_cpus.clone()
                } else {
                    physical_cpus
                },
                all_cpus,
            }
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn allowed_cpus_linux() -> Vec<usize> {
    let mut out = Vec::new();
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            for cpu in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(cpu, &set) {
                    out.push(cpu);
                }
            }
        }
    }
    out
}
