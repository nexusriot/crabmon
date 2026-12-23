//! Packets lost where TCP's own figures do not show it.
//!
//! A UDP datagram that finds its socket's buffer full is thrown away, and
//! nobody retransmits it: DNS that sometimes fails, metrics with holes, a
//! call that breaks up. Earlier still, a CPU that cannot keep up with its
//! network card's queue drops packets before they reach any protocol.

use serde::{Deserialize, Serialize};

pub const LOSS_SERIES: [&str; 2] = ["udp", "softnet"];

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PacketLoss {
    /// UDP datagrams that arrived and were not delivered, per second: a full
    /// receive buffer nearly always, a bad checksum now and then.
    pub udp_ps: f64,
    /// Packets dropped because a CPU's incoming queue was full, per second.
    pub softnet_ps: f64,
}

impl PacketLoss {
    pub fn get(&self, series: &str) -> Option<f64> {
        match series {
            "" => Some(self.udp_ps + self.softnet_ps),
            "udp" => Some(self.udp_ps),
            "softnet" => Some(self.softnet_ps),
            _ => None,
        }
    }
}

/// `InErrors` for IPv4 from `/proc/net/snmp`, and for IPv6 from `snmp6`.
fn udp_errors(snmp: &str, snmp6: &str) -> Option<u64> {
    let v4 = super::netstat::parse_mib(snmp, "Udp:").get("InErrors").copied()?;
    let v6 = snmp6.lines().find_map(|l| l.strip_prefix("Udp6InErrors"));
    Some(v4 + v6.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0))
}

/// The second column of `/proc/net/softnet_stat`, in hex, one line per CPU.
fn softnet_drops(text: &str) -> Option<u64> {
    let per_cpu = text
        .lines()
        .map(|l| u64::from_str_radix(l.split_whitespace().nth(1)?, 16).ok())
        .collect::<Option<Vec<u64>>>()?;
    (!per_cpu.is_empty()).then(|| per_cpu.iter().sum())
}

#[derive(Debug, Default)]
pub struct LossReader {
    prev: Option<(u64, u64)>,
}

impl LossReader {
    /// `None` on a first sample, and where the counters cannot be read.
    /// `snmp` is `/proc/net/snmp`, which TCP's figures have already read.
    pub fn sample(&mut self, snmp: Option<&str>, secs: f64) -> Option<PacketLoss> {
        let read = |path: &str| super::procfs::read(path).ok();
        // IPv6 can be switched off, and then has no file.
        let snmp6 = read("/proc/net/snmp6").unwrap_or_default();
        let now = (udp_errors(snmp?, &snmp6)?, softnet_drops(&read("/proc/net/softnet_stat")?)?);
        let prev = self.prev.replace(now)?;
        (secs > 0.0).then(|| PacketLoss {
            udp_ps: super::rate(prev.0, now.0, secs),
            softnet_ps: super::rate(prev.1, now.1, secs),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_address_families_and_every_cpu_are_counted() {
        let snmp = "Udp: InDatagrams NoPorts InErrors OutDatagrams RcvbufErrors\n\
                    Udp: 3010894 58 34 706401 34\n\
                    UdpLite: InDatagrams NoPorts InErrors\nUdpLite: 0 0 9\n";
        let snmp6 = "Udp6InDatagrams   \t5\nUdp6InErrors                    \t6\n";
        assert_eq!(udp_errors(snmp, snmp6), Some(40));
        assert_eq!(udp_errors(snmp, ""), Some(34));
        assert_eq!(udp_errors("Tcp: a\nTcp: 1\n", snmp6), None);
        let softnet = "0002e8f0 0000000a 00000000\n00007ee3 00000001 00000000\n";
        assert_eq!(softnet_drops(softnet), Some(11));
        assert_eq!(softnet_drops(""), None, "nothing read is not nothing dropped");
    }
}
