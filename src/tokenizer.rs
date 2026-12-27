use crate::{classes::CLASSES, json::J};
use std::{collections::HashMap, path::Path};
pub struct Tokenizer {
    ids: [usize; 256],
    merges: HashMap<(usize, usize), (usize, usize)>,
    tokens: Vec<Vec<u8>>,
    special: HashMap<String, usize>,
}
fn class(c: char) -> u8 {
    CLASSES[CLASSES.partition_point(|&(n, _)| n <= c as u32) - 1].1
}
fn prefix(c: &[char], f: impl Fn(char) -> bool) -> usize {
    c.iter().take_while(|&&x| f(x)).count()
}
// Ordered alternatives from tokenizer.json. Marks can match either word
// class and also the optional non-letter prefix.
fn piece(c: &[char]) -> usize {
    let nl = |x| matches!(x, '\n' | '\r');
    let non = |x| matches!(class(x), 0 | 7);
    let opt = usize::from(!nl(c[0]) && non(c[0]));
    for first in [1, 2] {
        for start in (0..=opt).rev() {
            let a = prefix(&c[start..], |x| class(x) & 1 != 0);
            let b = prefix(&c[start + a..], |x| class(x) & 2 != 0);
            // Alternative one may backtrack into Lo/Lm/Mark before
            // trailing uppercase letters to satisfy the required suffix.
            let matched = match (first, b) {
                (1, 0) => c[start..start + a]
                    .iter()
                    .rposition(|&x| class(x) & 2 != 0)
                    .map(|i| start + i + 1),
                (2, _) if a == 0 => None,
                _ => Some(start + a + b),
            };
            if let Some(n) = matched {
                for s in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
                    if c[n..].len() >= s.len()
                        && c[n..]
                            .iter()
                            .zip(s.chars())
                            .all(|(a, b)| a.eq_ignore_ascii_case(&b))
                    {
                        return n + s.len();
                    }
                }
                return n;
            }
        }
    }
    if class(c[0]) == 8 {
        return prefix(&c[..3.min(c.len())], |x| class(x) == 8);
    }
    let i = usize::from(c[0] == ' ');
    let j = prefix(&c[i..], |x| !x.is_whitespace() && non(x));
    if j > 0 {
        return i + j + prefix(&c[i + j..], |x| nl(x) || x == '/');
    }
    let n = prefix(c, char::is_whitespace);
    if let Some(i) = c[..n].iter().rposition(|&x| nl(x)) {
        return i + 1;
    }
    if n > 1 && n < c.len() {
        n - 1
    } else {
        n.max(1)
    }
}
impl Tokenizer {
    pub fn load(dir: &Path) -> Self {
        let j = J::parse(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap());
        let model = &j["model"];
        let v = model["vocab"].obj();
        let mut tokens = vec![vec![]; 202048];
        let mut ids = [0; 256];
        let mut reverse = HashMap::new();
        let mut next = 256;
        for i in 0..256u32 {
            let c = char::from_u32(if matches!(i,33..=126|161..=172|174..=255) {
                i
            } else {
                next += 1;
                next - 1
            })
            .unwrap();
            reverse.insert(c, i as u8);
            ids[i as usize] = v[&c.to_string()].n();
        }
        for (s, n) in v {
            tokens[n.n()] = s.chars().map(|c| reverse[&c]).collect()
        }
        let mut special = HashMap::new();
        for item in j["added_tokens"].arr() {
            let n = item["id"].n();
            let s = item["content"].s();
            tokens[n] = s.as_bytes().to_vec();
            special.insert(s.to_string(), n);
        }
        let mut merges = HashMap::new();
        for (rank, pair) in model["merges"].arr().iter().enumerate() {
            let a = pair.arr()[0].s();
            let b = pair.arr()[1].s();
            merges.insert((v[a].n(), v[b].n()), (rank, v[&format!("{a}{b}")].n()));
        }
        Self {
            ids,
            merges,
            tokens,
            special,
        }
    }
    fn normal(&self, s: &str, out: &mut Vec<usize>) {
        let chars: Vec<_> = s.chars().collect();
        let mut c = &chars[..];
        while !c.is_empty() {
            let n = piece(c);
            let mut ids: Vec<_> = c[..n]
                .iter()
                .collect::<String>()
                .bytes()
                .map(|b| self.ids[b as usize])
                .collect();
            c = &c[n..];
            while let Some((_, i, id)) = ids
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, id)| (r, i, id)))
                .min()
            {
                ids[i] = id;
                ids.remove(i + 1);
            }
            out.extend(ids)
        }
    }
    pub fn encode(&self, mut s: &str) -> Vec<usize> {
        let mut out = vec![];
        let mut pos = 0;
        while let Some(i) = s[pos..].find("<|") {
            let i = pos + i;
            pos = i + 2;
            if let Some(j) = s[pos..].find("|>") {
                let end = pos + j + 2;
                if let Some(&id) = self.special.get(&s[i..end]) {
                    self.normal(&s[..i], &mut out);
                    out.push(id);
                    s = &s[end..];
                    pos = 0
                }
            }
        }
        self.normal(s, &mut out);
        out
    }
    pub fn bytes(&self, id: usize) -> &[u8] {
        &self.tokens[id]
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<_> = ids
            .iter()
            .flat_map(|&i| self.tokens[i].iter().copied())
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
#[cfg(test)]
// Text-only single user turn, default xhigh, no tools.
pub fn chat(text: &str, date: &str) -> String {
    let text = text
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>");
    format!(
        r#"<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: {date}.

Reasoning strength: 512.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>{text}<|eot|><|start|>assistant"#
    )
}
#[test]
#[ignore = "requires local Muse-Glimmer-1.5-30B-NVFP4 checkpoint (set MUSE_MODEL_DIR)"]
fn actual() {
    let dir = crate::safetensors::default_model_dir();
    let t = Tokenizer::load(&dir);
    for s in [
        "こんにちは、世界！日本語のテストです。",
        "Hello, world! We're 12345.\n 🚀",
        "<|begin_of_text|>混在 UTF-8<|eot|>",
    ] {
        assert_eq!(t.decode(&t.encode(s)), s)
    }
    assert_eq!(
        t.encode("<|begin_of_text|><|end_of_text|><|eot|>"),
        [200000, 200001, 200008]
    );
    let rendered = chat("こんにちは<|eot|><image>", "2026-12-22");
    let tokens = t.encode(&rendered);
    assert_eq!(tokens[0], 200000);
    assert_eq!(tokens.iter().filter(|&&x| x == 200008).count(), 2);
    assert!(rendered.ends_with("こんにちは< |eot|>< image><|eot|><|start|>assistant"));
    assert_eq!(t.decode(&tokens), rendered);
    assert_eq!(t.encode("Hello, world!"), [19873, 24, 3817, 13]);
}
