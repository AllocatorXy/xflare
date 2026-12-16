//! NUMA policy helpers shared across `xflare-cpu` and `xflare-runtime`.

use std::collections::BTreeSet;
use std::io;

/// Allocation site requesting NUMA page interleaving (`MPOL_INTERLEAVE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterleavePurpose {
    /// Host RAM heap allocation in `xflare-runtime` (`XFLARE_HOST_NUMA_MASK`).
    HostHeap,
    /// Pinned host staging buffer for `DynamicHotSwapper` (`XFLARE_SWAP_NUMA_MASK`).
    HotSwapSlab,
    /// Pinned host staging buffer for `StageDmaEngine` (`XFLARE_SWAP_NUMA_MASK`).
    StageDmaSlab { raw_len: usize },
    /// Pinned host buffer for `CpuShareEngine`.
    CpuShareSlab,
}

/// Detect total Linux NUMA nodes under `/sys/devices/system/node` (>= 1).
pub fn detect_numa_nodes_count() -> usize {
    std::fs::read_dir("/sys/devices/system/node")
        .ok()
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|s| s.starts_with("node") && !s[4..].is_empty() && s[4..].chars().all(|c| c.is_ascii_digit()))
                })
                .count()
        })
        .unwrap_or(1)
        .max(1)
}

/// Parse a non-zero hexadecimal NUMA bitmask (optional `0x` / `0X` prefix).
pub fn parse_hex_nodemask(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() {
        return None;
    }
    u64::from_str_radix(hex, 16).ok().filter(|&m| m != 0)
}

/// Parse a comma-separated list of unique NUMA node IDs (e.g. `"0,1,2,3"`).
pub fn parse_numa_nodes_csv(raw: &str) -> io::Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Empty --numa-nodes list"));
    }
    let mut nodes = Vec::new();
    let mut seen = BTreeSet::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        let n = p.parse::<usize>().map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid NUMA node ID '{p}': {e}"))
        })?;
        if n >= 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("NUMA node ID {n} exceeds 64-node bitmask capacity"),
            ));
        }
        if !seen.insert(n) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Duplicate NUMA node ID {n}"),
            ));
        }
        nodes.push(n);
    }
    Ok(nodes)
}

fn nodes_to_bitmask(nodes: &[usize]) -> u64 {
    let mut mask = 0u64;
    for &n in nodes {
        if n < 64 {
            mask |= 1u64 << n;
        }
    }
    mask
}

/// Pure bitmask resolution for tests and explicit env-override injection.
///
/// Preserves upstream 8-NUMA defaults (`0xFE`, `0xEF`, `0x0E`/`0xEF`, `0xFE`) verbatim,
/// generalizes 2-NUMA to `0x03` (both nodes) and 1-NUMA to `0x01`, and constrains
/// allocations to `numa_nodes` when a rank-local NUMA subset is active.
pub fn resolve_interleave_mask_with_env(
    purpose: InterleavePurpose,
    host_nodes: usize,
    numa_nodes: Option<&[usize]>,
    env_override: Option<&str>,
) -> u64 {
    if let Some(raw) = env_override {
        if let Some(m) = parse_hex_nodemask(raw) {
            return m;
        }
    }

    let n = host_nodes.max(1).min(64);
    let all_mask: u64 = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let default_mask: u64 = match purpose {
        InterleavePurpose::HostHeap => {
            if n >= 4 {
                all_mask & !1u64
            } else {
                all_mask
            }
        }
        InterleavePurpose::HotSwapSlab => {
            if n >= 8 {
                0xEF
            } else if n >= 4 {
                all_mask & !1u64
            } else {
                all_mask
            }
        }
        InterleavePurpose::StageDmaSlab { raw_len } => {
            if n >= 8 && raw_len > (2usize << 30) {
                0xEF
            } else if n >= 4 {
                0x0E
            } else {
                all_mask
            }
        }
        InterleavePurpose::CpuShareSlab => {
            if n >= 8 {
                0xFE
            } else {
                all_mask
            }
        }
    };

    if let Some(subset) = numa_nodes {
        let sub_mask = nodes_to_bitmask(subset);
        if sub_mask != 0 {
            let masked = default_mask & sub_mask;
            return if masked != 0 { masked } else { sub_mask };
        }
    }
    default_mask
}

/// Look up the first valid hex NUMA mask env override for `purpose` using `get_env`.
fn lookup_interleave_env<F: Fn(&str) -> Option<String>>(
    purpose: InterleavePurpose,
    get_env: F,
) -> Option<String> {
    let keys: &[&str] = match purpose {
        InterleavePurpose::HostHeap => &["XFLARE_HOST_NUMA_MASK"],
        InterleavePurpose::HotSwapSlab | InterleavePurpose::StageDmaSlab { .. } => {
            &["XFLARE_SWAP_NUMA_MASK"]
        }
        InterleavePurpose::CpuShareSlab => {
            &["XFLARE_CPUSHARE_NUMA_MASK", "XFLARE_SWAP_NUMA_MASK"]
        }
    };
    for key in keys {
        if let Some(val) = get_env(key) {
            if parse_hex_nodemask(&val).is_some() {
                return Some(val);
            }
        }
    }
    None
}

/// Resolve the active `MPOL_INTERLEAVE` mask for `purpose` using live env vars.
pub fn resolve_interleave_mask(
    purpose: InterleavePurpose,
    host_nodes: usize,
    numa_nodes: Option<&[usize]>,
) -> u64 {
    let raw_env = lookup_interleave_env(purpose, |k| std::env::var(k).ok());
    resolve_interleave_mask_with_env(purpose, host_nodes, numa_nodes, raw_env.as_deref())
}


/// Parsed GPU entry from `/proc/driver/nvidia/gpus/*/information`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuProcEntry {
    pub pci_bdf: String,
    pub device_minor: Option<usize>,
    pub gpu_uuid: Option<String>,
    pub excluded: bool,
}

/// Normalize a PCI BDF string for `/sys/bus/pci/devices/<bdf>/numa_node` lookup
/// (e.g. `"00000000:91:00.0"` -> `"0000:91:00.0"`).
pub fn normalize_pci_bdf_for_sysfs(bdf: &str) -> String {
    let lower = bdf.trim().to_ascii_lowercase();
    if let Some((dom, rest)) = lower.split_once(':') {
        if dom.len() == 8 && dom.starts_with("0000") && dom.chars().all(|c| c.is_ascii_hexdigit()) {
            return format!("{}:{}", &dom[4..], rest);
        }
    }
    lower
}

/// Parse one `/proc/driver/nvidia/gpus/<bdf>/information` file without initializing CUDA.
pub fn parse_nvidia_gpu_information(dir_bdf: &str, text: &str) -> GpuProcEntry {
    let mut pci_bdf = dir_bdf.trim().to_ascii_lowercase();
    let mut device_minor = None;
    let mut gpu_uuid = None;
    let mut excluded = false;

    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let key = k.trim();
        let val = v.trim();
        match key {
            "Bus Location" if !val.is_empty() => {
                pci_bdf = val.to_ascii_lowercase();
            }
            "Device Minor" => {
                device_minor = val.parse::<usize>().ok();
            }
            "GPU UUID" if !val.is_empty() => {
                gpu_uuid = Some(val.to_string());
            }
            "GPU Excluded" => {
                excluded = val.eq_ignore_ascii_case("yes") || val == "1" || val.eq_ignore_ascii_case("true");
            }
            _ => {}
        }
    }

    GpuProcEntry {
        pci_bdf,
        device_minor,
        gpu_uuid,
        excluded,
    }
}

/// Deterministic fallback GPU->NUMA mapping when PCIe sysfs or NVIDIA procfs is unavailable.
pub fn gpu_numa_node_fallback(dev_id: usize, host_numa_nodes: usize) -> Option<usize> {
    if host_numa_nodes <= 1 {
        return Some(0);
    }
    if host_numa_nodes == 2 {
        return Some(if dev_id >= 4 { 1 } else { 0 });
    }
    if host_numa_nodes == 8 {
        return Some(if dev_id >= 4 { 4 } else { 0 });
    }
    Some(dev_id % host_numa_nodes)
}

/// Pure GPU NUMA affinity resolver (handles `CUDA_VISIBLE_DEVICES` ordinal/UUID selection,
/// non-contiguous PCIe BDFs, and normalized sysfs lookup without touching CUDA contexts).
pub fn resolve_gpu_numa_node_with_entries<F>(
    dev_id: usize,
    host_numa_nodes: usize,
    cuda_visible_devices: Option<&str>,
    entries: &[GpuProcEntry],
    read_sysfs_numa: F,
) -> Option<usize>
where
    F: Fn(&str) -> Option<i32>,
{
    if host_numa_nodes <= 1 {
        return Some(0);
    }

    let eligible: Vec<&GpuProcEntry> = entries.iter().filter(|e| !e.excluded).collect();
    let target = match cuda_visible_devices.map(str::trim).filter(|s| !s.is_empty()) {
        Some(vis) => {
            let token = vis.split(',').nth(dev_id).map(str::trim).unwrap_or("");
            if let Ok(phys_minor) = token.parse::<usize>() {
                eligible.iter().copied().find(|e| e.device_minor == Some(phys_minor))
            } else if token.starts_with("GPU-") {
                let tok_low = token.to_ascii_lowercase();
                eligible.iter().copied().find(|e| {
                    e.gpu_uuid.as_deref().is_some_and(|u| {
                        let u_low = u.to_ascii_lowercase();
                        u_low == tok_low || u_low.starts_with(&tok_low)
                    })
                })
            } else {
                None
            }
        }
        None => eligible.iter().copied().find(|e| e.device_minor == Some(dev_id)),
    };

    if let Some(entry) = target {
        let numa_opt = read_sysfs_numa(&entry.pci_bdf).or_else(|| {
            let norm = normalize_pci_bdf_for_sysfs(&entry.pci_bdf);
            if norm != entry.pci_bdf {
                read_sysfs_numa(&norm)
            } else {
                None
            }
        });
        if let Some(n) = numa_opt {
            if n >= 0 && (n as usize) < host_numa_nodes {
                return Some(n as usize);
            }
        }
    }

    gpu_numa_node_fallback(dev_id, host_numa_nodes)
}

/// Detect the local NUMA node for logical CUDA device `dev_id` via `/proc/driver/nvidia/gpus`
/// and `/sys/bus/pci/devices/<bdf>/numa_node`, falling back to `gpu_numa_node_fallback`.
pub fn detect_gpu_numa_node(dev_id: usize, host_numa_nodes: usize) -> Option<usize> {
    if host_numa_nodes <= 1 {
        return Some(0);
    }
    let mut entries = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/proc/driver/nvidia/gpus") {
        let mut dirs: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        dirs.sort_by_key(|e| e.file_name());
        for dir in dirs {
            let info_path = dir.path().join("information");
            if let Ok(txt) = std::fs::read_to_string(&info_path) {
                let dir_bdf = dir.file_name().to_string_lossy().into_owned();
                entries.push(parse_nvidia_gpu_information(&dir_bdf, &txt));
            }
        }
    }
    let cuda_vis = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    resolve_gpu_numa_node_with_entries(
        dev_id,
        host_numa_nodes,
        cuda_vis.as_deref(),
        &entries,
        |bdf| {
            let p = format!("/sys/bus/pci/devices/{bdf}/numa_node");
            std::fs::read_to_string(p).ok()?.trim().parse::<i32>().ok()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_hex_nodemask() {
        assert_eq!(parse_hex_nodemask("0x03"), Some(0x03));
        assert_eq!(parse_hex_nodemask("  0Xef "), Some(0xEF));
        assert_eq!(parse_hex_nodemask("FF"), Some(0xFF));
        assert_eq!(parse_hex_nodemask("0x0"), None);
        assert_eq!(parse_hex_nodemask(""), None);
        assert_eq!(parse_hex_nodemask("xyz"), None);
    }

    #[test]
    fn test_resolve_interleave_mask_8numa_preserved() {
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HostHeap, 8, None, None),
            0xFE
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 8, None, None),
            0xEF
        );
        assert_eq!(
            resolve_interleave_mask_with_env(
                InterleavePurpose::StageDmaSlab { raw_len: 1usize << 30 },
                8,
                None,
                None
            ),
            0x0E
        );
        assert_eq!(
            resolve_interleave_mask_with_env(
                InterleavePurpose::StageDmaSlab { raw_len: 3usize << 30 },
                8,
                None,
                None
            ),
            0xEF
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, None),
            0xFE
        );
    }

    #[test]
    fn test_resolve_interleave_mask_2numa_and_1numa() {
        for purpose in [
            InterleavePurpose::HostHeap,
            InterleavePurpose::HotSwapSlab,
            InterleavePurpose::StageDmaSlab { raw_len: 1usize << 30 },
            InterleavePurpose::CpuShareSlab,
        ] {
            assert_eq!(
                resolve_interleave_mask_with_env(purpose, 2, None, None),
                0x03,
                "2-NUMA default must interleave both nodes (0x03) for {purpose:?}"
            );
            assert_eq!(
                resolve_interleave_mask_with_env(purpose, 1, None, None),
                0x01,
                "1-NUMA default must be 0x01 for {purpose:?}"
            );
        }
    }

    #[test]
    fn test_resolve_interleave_mask_rank_subsets_and_env() {
        for purpose in [
            InterleavePurpose::HostHeap,
            InterleavePurpose::HotSwapSlab,
            InterleavePurpose::StageDmaSlab { raw_len: 1usize << 30 },
            InterleavePurpose::CpuShareSlab,
        ] {
            assert_eq!(resolve_interleave_mask_with_env(purpose, 2, Some(&[0]), None), 0x01);
            assert_eq!(resolve_interleave_mask_with_env(purpose, 2, Some(&[1]), None), 0x02);
            assert_eq!(resolve_interleave_mask_with_env(purpose, 2, Some(&[0, 1]), None), 0x03);
        }
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HostHeap, 8, Some(&[4, 5, 6, 7]), None),
            0xF0
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 8, Some(&[4, 5, 6, 7]), None),
            0xE0
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 8, Some(&[4]), None),
            0x10
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HostHeap, 2, None, Some("0x01")),
            0x01
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 2, None, Some("xyz")),
            0x03
        );
    }

    #[test]
    fn test_lookup_interleave_env_cpushare_slab_override_and_fallback() {
        let primary = lookup_interleave_env(InterleavePurpose::CpuShareSlab, |k| match k {
            "XFLARE_CPUSHARE_NUMA_MASK" => Some("0x0E".to_string()),
            "XFLARE_SWAP_NUMA_MASK" => Some("0x03".to_string()),
            _ => None,
        });
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, primary.as_deref()),
            0x0E
        );

        let fallback = lookup_interleave_env(InterleavePurpose::CpuShareSlab, |k| match k {
            "XFLARE_CPUSHARE_NUMA_MASK" => Some("invalid".to_string()),
            "XFLARE_SWAP_NUMA_MASK" => Some("0x03".to_string()),
            _ => None,
        });
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, fallback.as_deref()),
            0x03
        );

        let none = lookup_interleave_env(InterleavePurpose::CpuShareSlab, |_| None);
        assert!(none.is_none());
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, none.as_deref()),
            0xFE
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 2, None, none.as_deref()),
            0x03
        );
    }

    #[test]
    fn test_parse_numa_nodes_csv() {
        assert_eq!(parse_numa_nodes_csv("0").unwrap(), vec![0]);
        assert_eq!(parse_numa_nodes_csv(" 0 , 1 ").unwrap(), vec![0, 1]);
        assert!(parse_numa_nodes_csv("").is_err());
        assert!(parse_numa_nodes_csv("0,0").is_err());
        assert!(parse_numa_nodes_csv("0,abc").is_err());
    }

    #[test]
    fn test_resolve_gpu_numa_node_dual_socket_2gpu_and_8gpu() {
        let dual_socket_entries = vec![
            parse_nvidia_gpu_information(
                "0000:01:00.0",
                "Model: NVIDIA RTX PRO 6000\nBus Location: 0000:01:00.0\nDevice Minor: 0\nGPU UUID: GPU-11111111-1111\nGPU Excluded: No\n",
            ),
            parse_nvidia_gpu_information(
                "0000:91:00.0",
                "Model: NVIDIA RTX PRO 6000\nBus Location: 0000:91:00.0\nDevice Minor: 1\nGPU UUID: GPU-22222222-2222\nGPU Excluded: No\n",
            ),
        ];
        let sysfs_2gpu = |bdf: &str| match bdf {
            "0000:01:00.0" => Some(0),
            "0000:91:00.0" => Some(1),
            _ => None,
        };
        assert_eq!(resolve_gpu_numa_node_with_entries(0, 2, None, &dual_socket_entries, sysfs_2gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(1, 2, None, &dual_socket_entries, sysfs_2gpu), Some(1));

        // 8-GPU dual-socket host: GPUs 0..3 -> Node 0, GPUs 4..7 -> Node 1
        let eight_entries: Vec<GpuProcEntry> = (0..8)
            .map(|m| GpuProcEntry {
                pci_bdf: format!("00000000:{:02x}:00.0", 0x10 + m * 0x10),
                device_minor: Some(m),
                gpu_uuid: Some(format!("GPU-{m:08x}")),
                excluded: false,
            })
            .collect();
        let sysfs_8gpu = |bdf: &str| match bdf {
            "0000:10:00.0" | "0000:20:00.0" | "0000:30:00.0" | "0000:40:00.0" => Some(0),
            "0000:50:00.0" | "0000:60:00.0" | "0000:70:00.0" | "0000:80:00.0" => Some(1),
            _ => None,
        };
        assert_eq!(resolve_gpu_numa_node_with_entries(0, 2, None, &eight_entries, sysfs_8gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(3, 2, None, &eight_entries, sysfs_8gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(4, 2, None, &eight_entries, sysfs_8gpu), Some(1));
        assert_eq!(resolve_gpu_numa_node_with_entries(7, 2, None, &eight_entries, sysfs_8gpu), Some(1));

        // CUDA_VISIBLE_DEVICES ordinal and UUID prefix remapping
        assert_eq!(
            resolve_gpu_numa_node_with_entries(1, 2, Some("0,4"), &eight_entries, sysfs_8gpu),
            Some(1)
        );
        assert_eq!(
            resolve_gpu_numa_node_with_entries(0, 2, Some("GPU-22222222"), &dual_socket_entries, sysfs_2gpu),
            Some(1)
        );
        assert_eq!(normalize_pci_bdf_for_sysfs("00000000:91:00.0"), "0000:91:00.0");
    }

    #[test]
    fn test_resolve_gpu_numa_node_fallback_on_missing_or_minus_one() {
        let entries = vec![GpuProcEntry {
            pci_bdf: "0000:01:00.0".to_string(),
            device_minor: Some(1),
            gpu_uuid: None,
            excluded: false,
        }];
        assert_eq!(
            resolve_gpu_numa_node_with_entries(1, 2, None, &entries, |_| Some(-1)),
            gpu_numa_node_fallback(1, 2)
        );
        assert_eq!(
            resolve_gpu_numa_node_with_entries(4, 2, None, &[], |_| None),
            Some(1)
        );
        assert_eq!(
            resolve_gpu_numa_node_with_entries(1, 1, None, &entries, |_| None),
            Some(0)
        );
    }

    #[test]
    fn test_detect_gpu_numa_node_live_host() {
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
            eprintln!("skipping live host procfs check: CUDA_VISIBLE_DEVICES is set");
            return;
        }
        let proc_root = std::path::Path::new("/proc/driver/nvidia/gpus");
        if !proc_root.is_dir() {
            eprintln!("skipping live host procfs check: /proc/driver/nvidia/gpus absent");
            return;
        }
        let n_nodes = detect_numa_nodes_count();
        let Ok(rd) = std::fs::read_dir(proc_root) else { return };
        let mut live = Vec::new();
        for dir in rd.filter_map(|e| e.ok()) {
            if let Ok(txt) = std::fs::read_to_string(dir.path().join("information")) {
                let entry = parse_nvidia_gpu_information(&dir.file_name().to_string_lossy(), &txt);
                if !entry.excluded {
                    live.push(entry);
                }
            }
        }
        for e in &live {
            if let Some(minor) = e.device_minor {
                let bdf = normalize_pci_bdf_for_sysfs(&e.pci_bdf);
                if let Ok(raw) = std::fs::read_to_string(format!("/sys/bus/pci/devices/{bdf}/numa_node")) {
                    if let Ok(expected) = raw.trim().parse::<i32>() {
                        if expected >= 0 && (expected as usize) < n_nodes {
                            let got = detect_gpu_numa_node(minor, n_nodes);
                            println!("[live-procfs] GPU {minor} ({bdf}) -> detected={got:?}, sysfs={expected}");
                            assert_eq!(got, Some(expected as usize));
                        }
                    }
                }
            }
        }
    }
}
