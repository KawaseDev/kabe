//! C macro expansion for shader code (object-like and function-like macros, `##`).

use std::collections::VecDeque;
use std::rc::Rc;

use ahash::{AHashMap, AHashSet};

use crate::typefix::{tokenize, TokKind};

#[derive(Debug, Clone)]
pub struct Macro {
    /// `None` for object-like macros.
    params: Option<Vec<String>>,
    body: Vec<Tok>,
}

/// Names a token must not expand again (Prosser's hide set), as a shared list.
#[derive(Debug)]
struct Hidden {
    name: Rc<str>,
    next: Hide,
}
type Hide = Option<Rc<Hidden>>;

#[derive(Debug, Clone)]
struct Tok {
    text: Rc<str>,
    ident: bool,
    /// Whitespace in front: 0 none, 1 space, 2 newline.
    gap: u8,
    hide: Hide,
}

#[derive(Debug, Clone, Default)]
pub struct MacroTable {
    macros: AHashMap<String, Macro>,
    /// Combos the shader declares without a value. They read as 0 in code but stay undefined for
    /// `#ifdef`.
    pub zero: AHashSet<String>,
}

fn lex(src: &str) -> Vec<Tok> {
    let mut prev = 0;
    tokenize(src)
        .into_iter()
        .map(|t| {
            let ws = &src[prev..t.start];
            prev = t.end;
            let gap = if ws.contains('\n') { 2 } else { u8::from(!ws.is_empty()) };
            Tok { ident: t.kind == TokKind::Ident, text: t.text.into(), gap, hide: None }
        })
        .collect()
}

fn hidden(hide: &Hide, name: &str) -> bool {
    let mut cur = hide;
    while let Some(h) = cur {
        if &*h.name == name {
            return true;
        }
        cur = &h.next;
    }
    false
}

impl MacroTable {
    /// Define from the text after `#define`.
    pub fn define(&mut self, rest: &str) {
        let rest = rest.trim();
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        if end == 0 {
            return;
        }
        let (name, tail) = rest.split_at(end);
        let (params, body) = match tail.strip_prefix('(').and_then(|t| t.split_once(')')) {
            Some((list, body)) => {
                let params = list
                    .split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                (Some(params), body)
            }
            None => (None, tail),
        };
        let mut body = lex(body);
        if let Some(first) = body.first_mut() {
            first.gap = 0;
        }
        self.macros.insert(name.to_string(), Macro { params, body });
    }

    pub fn undef(&mut self, name: &str) {
        self.macros.remove(name);
    }

    pub fn is_defined(&self, name: &str) -> bool {
        self.macros.contains_key(name)
    }

    pub fn expand(&self, src: &str) -> String {
        let toks = self.expand_toks(lex(src).into());
        let mut out = String::with_capacity(src.len() + src.len() / 4);
        for t in &toks {
            match t.gap {
                2 => out.push('\n'),
                1 => out.push(' '),
                _ if glues(&out, &t.text) => out.push(' '),
                _ => {}
            }
            out.push_str(&t.text);
        }
        out
    }

    /// Expansion for `#if`, where a macro defined without a value counts as 1.
    pub fn expand_condition(&self, src: &str) -> String {
        let out: Vec<Tok> = lex(src)
            .into_iter()
            .map(|mut t| {
                if t.ident && self.macros.get(&*t.text).is_some_and(|m| m.params.is_none() && m.body.is_empty()) {
                    t.text = "1".into();
                    t.ident = false;
                }
                t
            })
            .collect();
        self.expand_toks(out.into())
            .iter()
            .map(|t| &*t.text)
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn expand_toks(&self, mut input: VecDeque<Tok>) -> Vec<Tok> {
        let mut out = Vec::with_capacity(input.len());
        while let Some(tok) = input.pop_front() {
            if !tok.ident || hidden(&tok.hide, &tok.text) {
                out.push(tok);
                continue;
            }
            let Some(m) = self.macros.get(&*tok.text) else {
                if self.zero.contains(&*tok.text) {
                    out.push(Tok { text: "0".into(), ident: false, ..tok });
                } else {
                    out.push(tok);
                }
                continue;
            };
            let args = match &m.params {
                None => Vec::new(),
                Some(_) => {
                    if input.front().is_none_or(|t| &*t.text != "(") {
                        out.push(tok);
                        continue;
                    }
                    match take_args(&mut input) {
                        Some(a) => a,
                        None => {
                            out.push(tok);
                            continue;
                        }
                    }
                }
            };
            let hide = Some(Rc::new(Hidden { name: tok.text.clone(), next: tok.hide.clone() }));
            let mut body = self.substitute(m, &args, &hide);
            if let Some(first) = body.first_mut() {
                first.gap = tok.gap;
            } else if tok.gap == 2
                && let Some(next) = input.front_mut()
            {
                next.gap = 2;
            }
            for t in body.into_iter().rev() {
                input.push_front(t);
            }
        }
        out
    }

    fn substitute(&self, m: &Macro, args: &[Vec<Tok>], hide: &Hide) -> Vec<Tok> {
        let params = m.params.as_deref().unwrap_or(&[]);
        let body = &m.body;
        let pastes = |i: usize| {
            body.get(i).is_some_and(|t| &*t.text == "#") && body.get(i + 1).is_some_and(|t| &*t.text == "#")
        };
        let mut out: Vec<Tok> = Vec::with_capacity(body.len());
        let mut paste = false;
        let mut i = 0;
        while i < body.len() {
            if pastes(i) {
                paste = true;
                i += 2;
                continue;
            }
            let t = &body[i];
            let param = if t.ident { params.iter().position(|p| **p == *t.text) } else { None };
            let mut piece = match param {
                Some(p) => {
                    let arg = args.get(p).cloned().unwrap_or_default();
                    // `##` operands are used unexpanded.
                    let mut arg = if paste || pastes(i + 1) { arg } else { self.expand_toks(arg.into()) };
                    if let Some(first) = arg.first_mut() {
                        first.gap = t.gap;
                    }
                    arg
                }
                None => vec![Tok { hide: hide.clone(), ..t.clone() }],
            };
            if paste {
                paste = false;
                if let Some(last) = out.last_mut()
                    && !piece.is_empty()
                {
                    let first = piece.remove(0);
                    last.text = format!("{}{}", last.text, first.text).into();
                    last.ident = last.text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
                }
            }
            out.extend(piece);
            i += 1;
        }
        out
    }
}

/// Take `( a, b )` off the front of `input`. Leaves it untouched when the call never closes.
fn take_args(input: &mut VecDeque<Tok>) -> Option<Vec<Vec<Tok>>> {
    let mut depth = 0i32;
    let close = input.iter().position(|t| {
        match &*t.text {
            "(" => depth += 1,
            ")" => depth -= 1,
            _ => {}
        }
        depth == 0
    })?;
    let mut args = vec![Vec::new()];
    for (i, t) in input.drain(..=close).enumerate() {
        match &*t.text {
            "(" => {
                depth += 1;
                if i == 0 {
                    continue;
                }
            }
            ")" => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            "," if depth == 1 => {
                args.push(Vec::new());
                continue;
            }
            _ => {}
        }
        args.last_mut().unwrap().push(t);
    }
    Some(args)
}

/// Whether printing `next` right after `out` would merge two tokens.
fn glues(out: &str, next: &str) -> bool {
    let (Some(a), Some(b)) = (out.bytes().last(), next.bytes().next()) else {
        return false;
    };
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c == b'.';
    (word(a) && word(b) && !(a == b'.' || b == b'.')) || (matches!(a, b'+' | b'-' | b'&' | b'|' | b'<' | b'>') && a == b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_nested_function_macros() {
        let mut t = MacroTable::default();
        t.define("SQ(x) ((x) * (x))");
        t.define("TWICE(f, x) f(f(x))");
        t.define("JOIN(a, b) a ## b");
        t.define("N 3");
        t.define("self self + 1");
        t.zero.insert("MASK".into());
        assert_eq!(t.expand("a = SQ(b + N);"), "a = ((b + 3) * (b + 3));");
        assert_eq!(t.expand("TWICE(g, 1)"), "g(g(1))");
        assert_eq!(t.expand("JOIN(g_Tex, 0)"), "g_Tex0");
        assert_eq!(t.expand("self"), "self + 1");
        assert_eq!(t.expand("SQ"), "SQ");
        assert_eq!(t.expand("MASK"), "0");
        assert_eq!(t.expand("-N"), "-3");
    }
}
