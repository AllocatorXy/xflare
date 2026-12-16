//! Read-only PCIe GPU-to-NUMA affinity detection via NVIDIA procfs and Linux sysfs.
//!
//! Avoids CUDA context initialization and avoids assuming GPUs 0..3 always sit on NUMA 0 and GPUs 4..7 on NUMA 1
//! (for example on dual-socket 2-GPU systems where GPU 1 sits on Socket 1 / NUMA 1).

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

/// Pure GPU NUMA affinity resolver (handles `CUDA_VISIBLE_DEVICES` ordinal/UUID selection,
/// non-contiguous PCIe BDFs, and normalized sysfs lookup without touching CUDA contexts).
/// Returns `Some(phys_node)` only when `phys_node >= 0` and present in `phys_node_ids`.
pub fn resolve_gpu_numa_node_with_entries<F>(
    dev_id: usize,
    phys_node_ids: &[usize],
    cuda_visible_devices: Option<&str>,
    entries: &[GpuProcEntry],
    read_sysfs_numa: F,
) -> Option<usize>
where
    F: Fn(&str) -> Option<i32>,
{
    if phys_node_ids.len() <= 1 {
        return phys_node_ids.first().copied();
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
            if n >= 0 {
                let nu = n as usize;
                if phys_node_ids.contains(&nu) {
                    return Some(nu);
                }
            }
        }
    }

    None
}

/// Detect the local physical NUMA node for logical CUDA device `dev_id` via
/// `/proc/driver/nvidia/gpus/*/information` and `/sys/bus/pci/devices/<bdf>/numa_node`.
pub fn detect_gpu_numa_node(dev_id: usize, phys_node_ids: &[usize]) -> Option<usize> {
    if phys_node_ids.len() <= 1 {
        return phys_node_ids.first().copied();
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
        phys_node_ids,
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
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &[0, 1], None, &dual_socket_entries, sysfs_2gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[0, 1], None, &dual_socket_entries, sysfs_2gpu), Some(1));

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
        let nodes_8 = [0usize, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(3, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(1));
        assert_eq!(resolve_gpu_numa_node_with_entries(7, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(1));

        // CUDA_VISIBLE_DEVICES ordinal and UUID prefix remapping
        assert_eq!(
            resolve_gpu_numa_node_with_entries(1, &nodes_8, Some("0,4"), &eight_entries, sysfs_8gpu),
            Some(1)
        );
        assert_eq!(
            resolve_gpu_numa_node_with_entries(0, &[0, 1], Some("GPU-22222222"), &dual_socket_entries, sysfs_2gpu),
            Some(1)
        );
        assert_eq!(normalize_pci_bdf_for_sysfs("00000000:91:00.0"), "0000:91:00.0");

        // Isolated multi-node slice: allow NUMA nodes present in phys_node_ids and reject outside ones.
        let sysfs_4plus4 = |bdf: &str| match bdf {
            "0000:10:00.0" => Some(0),
            "0000:50:00.0" => Some(4),
            _ => None,
        };
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &[4, 5, 6, 7], None, &eight_entries, sysfs_4plus4), Some(4));
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &[4, 5, 6, 7], None, &eight_entries, sysfs_4plus4), None);
    }

    #[test]
    fn test_resolve_gpu_numa_node_returns_none_on_missing_or_minus_one() {
        let entries = vec![GpuProcEntry {
            pci_bdf: "0000:01:00.0".to_string(),
            device_minor: Some(1),
            gpu_uuid: None,
            excluded: false,
        }];
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[0, 1], None, &entries, |_| Some(-1)), None);
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &[0, 1], None, &[], |_| None), None);
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[4], None, &entries, |_| None), Some(4));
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
        let topo = crate::NumaTopology::detect();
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
                        if expected >= 0 && topo.phys_node_ids.contains(&(expected as usize)) {
                            let got = detect_gpu_numa_node(minor, &topo.phys_node_ids);
                            println!("[live-procfs] GPU {minor} ({bdf}) -> detected={got:?}, sysfs={expected}");
                            assert_eq!(got, Some(expected as usize));
                        }
                    }
                }
            }
        }
    }
}
