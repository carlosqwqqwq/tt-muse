//! Incremental six-token suffix index. Absolute offsets make stale links
//! detectable after ring wrap. Only complete fixed-width trees are returned.
use crate::dflash::{Node, Tree};
use std::collections::HashMap;
const CAP: usize = 1 << 17;
const MIN: usize = 6;
const MAX: usize = 16;
const NONE: usize = usize::MAX;

#[derive(Default)]
pub(crate) struct Lookup {
    tokens: Vec<usize>,
    previous: Vec<usize>,
    last: HashMap<[usize; MIN], usize>,
    end: usize,
    skip: usize,
    failed: Option<(usize, usize)>,
    source: Option<usize>,
    pub hits: usize,
}
impl Lookup {
    pub fn new(prompt: &[usize]) -> Self {
        let mut index = Self::default();
        for &id in &prompt[prompt.len().saturating_sub(CAP)..] {
            index.push(id);
        }
        index
    }
    fn at(&self, i: usize) -> usize {
        self.tokens[i % CAP]
    }
    fn key(&self, i: usize) -> [usize; MIN] {
        std::array::from_fn(|j| self.at(i + j))
    }
    pub fn push(&mut self, id: usize) {
        if self.end >= CAP {
            let old = self.end - CAP;
            let key = self.key(old);
            if self.last.get(&key) == Some(&old) {
                self.last.remove(&key);
            }
            self.tokens[self.end % CAP] = id;
        } else {
            self.tokens.push(id);
            self.previous.push(NONE);
        }
        self.end += 1;
        if self.end >= MIN {
            let i = self.end - MIN;
            self.previous[i % CAP] = self.last.insert(self.key(i), i).unwrap_or(NONE);
        }
    }
    pub fn feedback(&mut self, accepted: usize) {
        if let Some(i) = self.source.take()
            && accepted < 2
        {
            self.skip = 2;
            self.failed = Some((i + accepted, self.end + 32));
        }
    }
    pub fn propose(&mut self, width: usize) -> Option<Tree> {
        if self.skip > 0 {
            self.skip -= 1;
            return None;
        }
        let tail = self.end.checked_sub(MIN)?;
        let first = self.end.saturating_sub(CAP);
        let mut i = self.previous[tail % CAP];
        let mut matches = Vec::new();
        for _ in 0..64 {
            if i == NONE || i < first {
                break;
            }
            let start = i + MIN;
            if !self.failed.is_some_and(|(bad, until)| {
                self.end < until && (start..start + width - 1).contains(&bad)
            }) {
                let mut n = MIN;
                while n < MAX
                    && start - n > first
                    && self.at(start - n - 1) == self.at(self.end - n - 1)
                {
                    n += 1;
                }
                matches.push((n, (self.end - start).min(width - 1), start));
            }
            i = self.previous[i % CAP];
        }
        if matches.is_empty() {
            return None;
        }
        matches.sort_unstable_by(|a, b| b.cmp(a));
        let mut tree = Tree(vec![Node::proposal(self.at(self.end - 1), 0, 0)]);
        let mut branches = 0;
        let matches_start = matches[0].2;
        for (_, len, start) in matches {
            let before = tree.0.len();
            let mut parent = 0;
            for j in 0..len {
                let token = self.at(start + j);
                parent = tree.child(parent, token).unwrap_or_else(|| {
                    tree.0.push(Node::proposal(token, parent, j + 1));
                    tree.0.len() - 1
                });
                if tree.0.len() == width {
                    self.hits += 1;
                    self.source = Some(matches_start);
                    return Some(tree);
                }
            }
            if tree.0.len() > before {
                branches += 1;
                if branches == 3 {
                    break;
                }
            }
        }
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn branches_and_backoff() {
        let mut l = Lookup::new(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 11, 1, 2, 3, 4, 5, 6]);
        let t = l.propose(16).unwrap();
        assert_eq!(t.0.len(), 16);
        assert_eq!(t.0[1].token, 7);
        assert_eq!(t.0[15].parent, 0);
        l.feedback(1);
        assert!(l.propose(8).is_none());
        assert!(l.propose(8).is_none());
        assert_eq!(l.propose(8).unwrap().0[1].token, 11);
    }
    #[test]
    fn wrap_and_lookup_time() {
        let mut l = Lookup::new(&(0..CAP).collect::<Vec<_>>());
        for i in 0..16 {
            l.push(i);
        }
        assert!(l.propose(8).is_none());
        let t = std::time::Instant::now();
        for i in 0..10000 {
            l.push(100000 + i);
            if i >= MIN {
                assert_eq!(l.propose(16).unwrap().0[1].token, 100001 + i);
            }
        }
        eprintln!("lookup ns/step {}", t.elapsed().as_nanos() / 10000);
        assert!(l.last.len() <= CAP);
    }
}
