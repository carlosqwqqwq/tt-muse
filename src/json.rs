use std::{
    collections::HashMap,
    fmt::{self, Write},
    ops::Index,
};
#[derive(Debug, Clone, PartialEq)]
pub enum J {
    S(String),
    N(String),
    Bool(bool),
    Null,
    A(Vec<J>),
    O(HashMap<String, J>, Vec<String>),
}
impl Index<&str> for J {
    type Output = J;
    fn index(&self, k: &str) -> &J {
        self.get(k).unwrap_or(&J::Null)
    }
}
pub fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}
impl fmt::Display for J {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::S(s) => f.write_str(&quote(s)),
            Self::N(s) => f.write_str(s),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Null => f.write_str("null"),
            Self::A(a) => {
                f.write_str("[")?;
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?
                    }
                    write!(f, "{v}")?
                }
                f.write_str("]")
            }
            Self::O(m, keys) => {
                f.write_str("{")?;
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?
                    }
                    write!(f, "{}: {}", quote(k), m[k])?
                }
                f.write_str("}")
            }
        }
    }
}
impl J {
    pub fn get(&self, k: &str) -> Option<&J> {
        if let Self::O(m, _) = self {
            m.get(k)
        } else {
            None
        }
    }
    pub fn obj(&self) -> &HashMap<String, J> {
        if let Self::O(m, _) = self {
            m
        } else {
            panic!("expected object")
        }
    }
    pub fn arr(&self) -> &[J] {
        if let Self::A(v) = self { v } else { &[] }
    }
    pub fn text(&self) -> Option<&str> {
        if let Self::S(s) = self { Some(s) } else { None }
    }
    pub fn s(&self) -> &str {
        match self {
            Self::S(s) | Self::N(s) => s,
            _ => "",
        }
    }
    pub fn n(&self) -> usize {
        self.s().parse().unwrap()
    }
    pub fn parse(s: &str) -> J {
        Self::try_parse(s).expect("invalid JSON")
    }
    pub fn try_parse(s: &str) -> Option<J> {
        let mut p = P(s);
        let v = p.value(0)?;
        p.space();
        p.0.is_empty().then_some(v)
    }
}
struct P<'a>(&'a str);
impl P<'_> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\t', '\r'])
    }
    fn take(&mut self) -> Option<char> {
        let c = self.0.chars().next()?;
        self.0 = &self.0[c.len_utf8()..];
        Some(c)
    }
    fn eat(&mut self, c: char) -> bool {
        if let Some(r) = self.0.strip_prefix(c) {
            self.0 = r;
            true
        } else {
            false
        }
    }
    fn hex(&mut self) -> Option<u32> {
        let s = self.0.get(..4)?;
        if !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.0 = &self.0[4..];
        u32::from_str_radix(s, 16).ok()
    }
    fn string(&mut self) -> Option<String> {
        if !self.eat('"') {
            return None;
        }
        let mut out = String::new();
        loop {
            out.push(match self.take()? {
                '"' => return Some(out),
                '\\' => match self.take()? {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    'b' => '\x08',
                    'f' => '\x0c',
                    'u' => {
                        let mut c = self.hex()?;
                        if (0xd800..0xdc00).contains(&c) {
                            self.0 = self.0.strip_prefix("\\u")?;
                            let d = self.hex()?;
                            if !(0xdc00..0xe000).contains(&d) {
                                return None;
                            }
                            c = 65536 + (c - 0xd800) * 1024 + d - 0xdc00;
                        }
                        char::from_u32(c)?
                    }
                    c @ ('"' | '/' | '\\') => c,
                    _ => return None,
                },
                c if c < ' ' => return None,
                c => c,
            })
        }
    }
    fn digits(&mut self) -> Option<()> {
        let before = self.0.len();
        self.0 = self.0.trim_start_matches(|c: char| c.is_ascii_digit());
        (before > self.0.len()).then_some(())
    }
    fn value(&mut self, d: usize) -> Option<J> {
        if d > 64 {
            return None;
        }
        self.space();
        if self.eat('{') {
            let (mut m, mut keys) = (HashMap::new(), vec![]);
            self.space();
            if !self.eat('}') {
                loop {
                    self.space();
                    let k = self.string()?;
                    self.space();
                    if !self.eat(':') || m.insert(k.clone(), self.value(d + 1)?).is_some() {
                        return None;
                    }
                    keys.push(k);
                    self.space();
                    if self.eat('}') {
                        break;
                    }
                    if !self.eat(',') {
                        return None;
                    }
                }
            }
            return Some(J::O(m, keys));
        }
        if self.eat('[') {
            let mut a = vec![];
            self.space();
            if !self.eat(']') {
                loop {
                    a.push(self.value(d + 1)?);
                    self.space();
                    if self.eat(']') {
                        break;
                    }
                    if !self.eat(',') {
                        return None;
                    }
                }
            }
            return Some(J::A(a));
        }
        if self.0.starts_with('"') {
            return self.string().map(J::S);
        }
        for (k, v) in [
            ("null", J::Null),
            ("true", J::Bool(true)),
            ("false", J::Bool(false)),
        ] {
            if let Some(r) = self.0.strip_prefix(k) {
                self.0 = r;
                return Some(v);
            }
        }
        let s = self.0;
        self.eat('-');
        if !self.eat('0') {
            self.digits()?
        }
        if self.eat('.') {
            self.digits()?
        }
        if self.eat('e') || self.eat('E') {
            if !self.eat('-') {
                self.eat('+');
            }
            self.digits()?
        }
        Some(J::N(s[..s.len() - self.0.len()].into()))
    }
}
#[test]
fn round_trip() {
    let v = J::parse(r#"{"x":[-1.2e+3,true,false,null,"\ud83d\ude80\u0000日"]}"#);
    assert_eq!(J::parse(&v.to_string()), v);
    for s in ["01", "1.", "[1,]", r#""\ud800""#, "{"] {
        assert!(J::try_parse(s).is_none())
    }
}
