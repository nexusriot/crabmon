//! Delivering what the rules decided: running hooks, posting `[[notify]]`
//! messages, grouping them, and remembering what was said.
//!
//! One of these runs in the interface and one in every headless mode with
//! `--alerts`, so an incident is delivered the same way whoever is watching.

use std::time::{Duration, Instant};

use crate::alerts::{AlertEngine, HookCall};
use crate::alertstate::AlertStore;
use crate::notify::NotifyTarget;

/// How long to wait for the last messages on the way out.
pub const LAST_POSTS: Duration = Duration::from_secs(5);

/// Messages waiting for their target's `group_secs` to pass.
#[derive(Debug)]
struct Group {
    target: NotifyTarget,
    due: Instant,
    calls: Vec<HookCall>,
}

#[derive(Debug, Default)]
pub struct Pager {
    groups: Vec<Group>,
    store: Option<AlertStore>,
}

impl Pager {
    /// Remember what is announced in `store`. Without one nothing is kept,
    /// which is what tests and replays want.
    pub fn with_store(store: AlertStore) -> Pager {
        Pager { groups: Vec::new(), store: Some(store) }
    }

    pub fn restore(&self, host: &str, engine: &mut AlertEngine) {
        if let Some(store) = &self.store {
            store.restore(host, engine);
        }
    }

    pub fn note(&mut self, host: &str, engine: &AlertEngine) {
        if let Some(store) = &mut self.store {
            store.note(host, engine);
        }
    }

    /// Run `commands` and post `notices`, now or once their group is due.
    /// Returns lines about anything that went wrong.
    pub fn send(
        &mut self,
        targets: &[NotifyTarget],
        commands: &[HookCall],
        notices: &[HookCall],
        now: Instant,
    ) -> Vec<String> {
        let mut notes = crate::supervisor::spawn_hooks(commands);
        for target in targets {
            let wanted = notices.iter().filter(|c| target.wants(c)).cloned();
            if target.group_secs == 0 {
                for call in wanted {
                    notes.extend(crate::notify::post(target, &[call]));
                }
                continue;
            }
            let calls: Vec<HookCall> = wanted.collect();
            if calls.is_empty() {
                continue;
            }
            match self.groups.iter_mut().find(|g| g.target == *target) {
                Some(group) => group.calls.extend(calls),
                None => self.groups.push(Group {
                    target: target.clone(),
                    due: now + Duration::from_secs(target.group_secs),
                    calls,
                }),
            }
        }
        notes.extend(self.tick(now));
        notes
    }

    /// Post the groups that are due, retry what failed, and save what has
    /// been said. Cheap, and meant to be called often.
    pub fn tick(&mut self, now: Instant) -> Vec<String> {
        let mut notes = Vec::new();
        self.groups.retain(|g| {
            if now < g.due {
                return true;
            }
            notes.extend(crate::notify::post(&g.target, &g.calls));
            false
        });
        notes.extend(crate::supervisor::reap_hooks());
        // Not while a message is still waiting: a crash now has to leave the
        // state that sends it again, not the one that says it was sent.
        if self.groups.is_empty()
            && let Some(store) = &mut self.store
        {
            notes.extend(store.flush());
        }
        notes
    }

    /// Whether anything is waiting to be sent.
    pub fn is_waiting(&self) -> bool {
        !self.groups.is_empty()
    }

    /// On the way out: send what is waiting and give it a moment to arrive.
    pub fn finish(&mut self) -> Vec<String> {
        for g in &mut self.groups {
            g.due = Instant::now();
        }
        let mut notes = self.tick(Instant::now());
        notes.extend(crate::supervisor::finish_posts(LAST_POSTS));
        notes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(group_secs: u64) -> NotifyTarget {
        NotifyTarget { url: "http://127.0.0.1:9/x".into(), group_secs, ..Default::default() }
    }

    fn call(rule: &str, firing: bool) -> HookCall {
        HookCall { rule: rule.into(), firing, ..Default::default() }
    }

    #[test]
    fn a_group_collects_until_it_is_due_and_drops_nothing() {
        let mut pager = Pager::default();
        let targets = [target(30)];
        let start = Instant::now();
        pager.send(&targets, &[], &[call("a", true)], start);
        pager.send(&targets, &[], &[call("b", true), call("a", false)], start);
        assert_eq!(pager.groups.len(), 1);
        let told: Vec<(&str, bool)> =
            pager.groups[0].calls.iter().map(|c| (c.rule.as_str(), c.firing)).collect();
        assert_eq!(told, [("a", true), ("b", true), ("a", false)]);
        pager.tick(start + Duration::from_secs(29));
        assert!(pager.is_waiting());
        pager.tick(start + Duration::from_secs(30));
        assert!(!pager.is_waiting());
    }

    /// A crash while a message waits must send it again, not lose it.
    #[test]
    fn nothing_is_remembered_as_said_while_it_is_still_waiting() {
        let dir = std::env::temp_dir().join(format!("crabmon-pager-{}", std::process::id()));
        let path = dir.join("s.json");
        let mut pager = Pager::with_store(AlertStore::open(&path).0);
        let mut engine = AlertEngine::new(vec![crate::alerts::AlertRule {
            name: "always".into(),
            ..Default::default()
        }]);
        let snap = crate::metrics::Snapshot { taken_at_unix: 1, ..Default::default() };
        engine.evaluate(&snap, 0);
        pager.note("h", &engine);
        let start = Instant::now();
        pager.send(&[target(30)], &[], &engine.take_notices(), start);
        assert!(!path.exists());
        pager.tick(start + Duration::from_secs(31));
        assert!(path.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
