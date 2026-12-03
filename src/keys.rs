//! `[keys]`: rebinding the main view's keys.
//!
//! A table of the key pressed and the built-in key it acts as:
//!
//! ```toml
//! [keys]
//! "x" = "t"        # x opens the signal menu
//! "F9" = "t"       # and so does F9, as in htop
//! "t" = ""         # while t does nothing
//! "Ctrl-f" = "/"   # filter
//! ```
//!
//! A remap is a translation in front of the built-in bindings rather than a
//! table of named actions: every key crabmon has keeps the name the help,
//! the README and the man page already give it, so `"x" = "t"` reads the
//! way the documentation does, and no binding can exist that the
//! documentation does not describe. It applies to the main view only.
//! Prompts and popups take typed text — a filter, a renice value, a search —
//! and a remapped letter there would type the wrong one.

use std::collections::BTreeMap;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// One key: a code, and whether Ctrl or Alt is held. Shift is part of the
/// character itself (`X` rather than Shift-`x`), so it is not compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub code: KeyCode,
    pub ctrl: bool,
    pub alt: bool,
}

impl Key {
    pub fn of(ev: &KeyEvent) -> Key {
        Key {
            code: ev.code,
            ctrl: ev.modifiers.contains(KeyModifiers::CONTROL),
            alt: ev.modifiers.contains(KeyModifiers::ALT),
        }
    }

    fn event(self) -> KeyEvent {
        let mut m = KeyModifiers::NONE;
        if self.ctrl {
            m |= KeyModifiers::CONTROL;
        }
        if self.alt {
            m |= KeyModifiers::ALT;
        }
        // A shifted letter arrives with Shift held, and the handlers that
        // care (`S-Tab`) look at the code; keep the modifier for them.
        if matches!(self.code, KeyCode::Char(c) if c.is_uppercase())
            || self.code == KeyCode::BackTab
        {
            m |= KeyModifiers::SHIFT;
        }
        KeyEvent::new(self.code, m)
    }
}

/// Parse a key as the config spells it: one character, or a name —
/// `Enter`, `Tab`, `S-Tab`, `Esc`, `Space`, `Backspace`, `Delete`,
/// `Insert`, `Up`, `Down`, `Left`, `Right`, `PgUp`, `PgDn`, `Home`, `End`,
/// `F1`–`F12` — optionally after `Ctrl-` or `Alt-`.
pub fn parse(spec: &str) -> Result<Key, String> {
    let mut rest = spec;
    let (mut ctrl, mut alt) = (false, false);
    loop {
        let lower = rest.to_ascii_lowercase();
        if rest.chars().count() > 1 && (lower.starts_with("ctrl-") || lower.starts_with("c-")) {
            ctrl = true;
            rest = &rest[rest.find('-').unwrap() + 1..];
        } else if rest.chars().count() > 1 && (lower.starts_with("alt-") || lower.starts_with("m-"))
        {
            alt = true;
            rest = &rest[rest.find('-').unwrap() + 1..];
        } else {
            break;
        }
    }
    let mut chars = rest.chars();
    let code = match (chars.next(), chars.next()) {
        (Some(c), None) => KeyCode::Char(if ctrl { c.to_ascii_lowercase() } else { c }),
        (None, _) => return Err(format!("empty key in {spec:?}")),
        _ => match rest.to_ascii_lowercase().as_str() {
            "enter" | "return" => KeyCode::Enter,
            "tab" => KeyCode::Tab,
            "s-tab" | "shift-tab" | "backtab" => KeyCode::BackTab,
            "esc" | "escape" => KeyCode::Esc,
            "space" => KeyCode::Char(' '),
            "backspace" => KeyCode::Backspace,
            "delete" | "del" => KeyCode::Delete,
            "insert" | "ins" => KeyCode::Insert,
            "up" => KeyCode::Up,
            "down" => KeyCode::Down,
            "left" => KeyCode::Left,
            "right" => KeyCode::Right,
            "pgup" | "pageup" => KeyCode::PageUp,
            "pgdn" | "pagedown" => KeyCode::PageDown,
            "home" => KeyCode::Home,
            "end" => KeyCode::End,
            f if f.starts_with('f') => match f[1..].parse::<u8>() {
                Ok(n @ 1..=12) => KeyCode::F(n),
                _ => return Err(format!("unknown key {spec:?}")),
            },
            _ => return Err(format!("unknown key {spec:?}")),
        },
    };
    Ok(Key { code, ctrl, alt })
}

/// The remaps a `[keys]` table asks for, and what was wrong with any it
/// could not use. `None` as the target unbinds the key.
#[derive(Debug, Clone, Default)]
pub struct KeyMap {
    map: Vec<(Key, Option<Key>)>,
}

impl KeyMap {
    pub fn from_config(table: &BTreeMap<String, String>) -> (KeyMap, Vec<String>) {
        let mut map = Vec::new();
        let mut errors = Vec::new();
        for (from, to) in table {
            let from_key = match parse(from) {
                Ok(k) => k,
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            };
            let to_key = match to.trim() {
                "" => None,
                to => match parse(to) {
                    Ok(k) => Some(k),
                    Err(e) => {
                        errors.push(e);
                        continue;
                    }
                },
            };
            map.push((from_key, to_key));
        }
        (KeyMap { map }, errors)
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// What `ev` means in the main view: the key it was remapped to,
    /// `None` when it was unbound, or itself.
    pub fn translate(&self, ev: KeyEvent) -> Option<KeyEvent> {
        let key = Key::of(&ev);
        match self.map.iter().find(|(from, _)| *from == key) {
            Some((_, Some(to))) => Some(to.event()),
            Some((_, None)) => None,
            None => Some(ev),
        }
    }

    /// The remaps as the help popup lists them: `x → t`, `t → (nothing)`.
    pub fn describe(table: &BTreeMap<String, String>) -> Vec<(String, String)> {
        table
            .iter()
            .filter(|(from, to)| parse(from).is_ok() && (to.trim().is_empty() || parse(to).is_ok()))
            .map(|(from, to)| {
                let to = match to.trim() {
                    "" => "does nothing".to_string(),
                    to => format!("acts as {to}"),
                };
                (from.clone(), to)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(code: KeyCode, m: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, m)
    }

    #[test]
    fn keys_parse_as_the_docs_spell_them() {
        assert_eq!(parse("x").unwrap().code, KeyCode::Char('x'));
        assert_eq!(parse("X").unwrap().code, KeyCode::Char('X'));
        assert_eq!(parse("F9").unwrap().code, KeyCode::F(9));
        assert_eq!(parse("pgdn").unwrap().code, KeyCode::PageDown);
        assert_eq!(parse("S-Tab").unwrap().code, KeyCode::BackTab);
        let k = parse("Ctrl-R").unwrap();
        assert!(k.ctrl && k.code == KeyCode::Char('r'), "Ctrl chords are lower case");
        assert!(parse("Alt-x").unwrap().alt);
        assert_eq!(parse("-").unwrap().code, KeyCode::Char('-'), "a bare dash is a key");
        assert_eq!(parse("Space").unwrap().code, KeyCode::Char(' '));
        for bad in ["", "F13", "Hyper", "xy"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_remap_translates_unbinds_and_leaves_the_rest() {
        let table: BTreeMap<String, String> = [
            ("x".to_string(), "t".to_string()),
            ("t".to_string(), String::new()),
            ("F9".to_string(), "Ctrl-r".to_string()),
            ("nonsense".to_string(), "t".to_string()),
        ]
        .into();
        let (map, errors) = KeyMap::from_config(&table);
        assert_eq!(errors.len(), 1, "{errors:?}");
        let none = KeyModifiers::NONE;
        let x = map.translate(ev(KeyCode::Char('x'), none)).unwrap();
        assert_eq!(x.code, KeyCode::Char('t'));
        assert!(map.translate(ev(KeyCode::Char('t'), none)).is_none(), "unbound");
        let f9 = map.translate(ev(KeyCode::F(9), none)).unwrap();
        assert!(f9.code == KeyCode::Char('r') && f9.modifiers.contains(KeyModifiers::CONTROL));
        let q = map.translate(ev(KeyCode::Char('q'), none)).unwrap();
        assert_eq!(q.code, KeyCode::Char('q'), "untouched");
        // Ctrl-x is not x.
        let cx = map.translate(ev(KeyCode::Char('x'), KeyModifiers::CONTROL)).unwrap();
        assert_eq!(cx.code, KeyCode::Char('x'));
        // A shifted letter is matched on the letter, Shift or no Shift.
        let (map, _) = KeyMap::from_config(&[("X".to_string(), "?".to_string())].into());
        let shifted = map.translate(ev(KeyCode::Char('X'), KeyModifiers::SHIFT)).unwrap();
        assert_eq!(shifted.code, KeyCode::Char('?'));
    }
}
