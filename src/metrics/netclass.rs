//! Interface classification. Loopback, bridges, veth pairs and VPN tunnels are
//! marked virtual so the aggregate rate does not count the same bytes twice.

/// Prefixes treated as virtual unless the config overrides the list.
pub const DEFAULT_VIRTUAL_PREFIXES: [&str; 14] = [
    "lo", "docker", "br-", "veth", "virbr", "tun", "tap", "wg", "vmnet", "zt", "cni", "flannel",
    "kube", "utun",
];

pub fn is_virtual(name: &str, prefixes: &[String]) -> bool {
    if name == "lo" || name == "lo0" {
        return true;
    }
    prefixes.iter().any(|p| !p.is_empty() && name.starts_with(p.as_str()))
}

/// One counter out of `/sys/class/net/<iface>/statistics/`. `None` off
/// Linux, or for an interface name that would escape the directory.
pub fn sysfs_stat(iface: &str, counter: &str) -> Option<u64> {
    if !cfg!(target_os = "linux") || iface.is_empty() || iface.contains('/') || iface.contains("..")
    {
        return None;
    }
    std::fs::read_to_string(format!("/sys/class/net/{iface}/statistics/{counter}"))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// A link's speed in Mbit/s. `None` where the driver does not know it: Wi-Fi,
/// tunnels, loopback, and any link that is down, which reads as -1.
///
/// A bridge or a `veth` pair answers with a round 10000 that means nothing,
/// so only an interface with a device behind it is asked.
pub fn link_speed(iface: &str) -> Option<u32> {
    if !cfg!(target_os = "linux") || iface.is_empty() || iface.contains('/') || iface.contains("..")
    {
        return None;
    }
    let dir = std::path::Path::new("/sys/class/net").join(iface);
    if !dir.join("device").exists() && !dir.join("bonding").exists() {
        return None;
    }
    std::fs::read_to_string(dir.join("speed")).ok()?.trim().parse().ok().filter(|s| *s > 0)
}

pub fn default_prefixes() -> Vec<String> {
    DEFAULT_VIRTUAL_PREFIXES.iter().map(|s| s.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interfaces_on_this_host_classify_correctly() {
        let p = default_prefixes();
        for name in ["lo", "docker0", "br-ee64cceb3075", "veth3e33b66", "virbr0", "wg0"] {
            assert!(is_virtual(name, &p), "{name} should be virtual");
        }
        for name in ["wlp67s0", "eno0", "enp0s31f6", "eth0"] {
            assert!(!is_virtual(name, &p), "{name} should be physical");
        }
    }

    #[test]
    fn an_empty_prefix_list_marks_only_loopback() {
        assert!(is_virtual("lo", &[]));
        assert!(!is_virtual("docker0", &[]));
    }

    #[test]
    fn empty_prefix_strings_do_not_match_everything() {
        assert!(!is_virtual("wlp67s0", &["".to_string()]));
    }
}
