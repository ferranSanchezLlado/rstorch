//! Leftmost-longest matching of a fixed set of tokens, in linear time.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

/// The empty string: where matching starts and falls back to.
const ROOT: usize = 0;

/// An Aho-Corasick automaton over the *reversed* tokens.
///
/// Reading the text backwards, the state after byte `at` is the longest suffix
/// of some token that starts there, so it knows the longest token starting at
/// `at`. Choosing the leftmost-longest matches is then a walk over those
/// positions. A forward automaton would have to restart after every match that
/// a longer candidate had overrun, which is quadratic.
#[derive(Debug, Clone)]
pub(super) struct Matcher {
    nodes: Vec<Node>,
}

/// A suffix of at least one token.
#[derive(Debug, Clone, Default)]
struct Node {
    /// Suffixes one byte longer, by that byte.
    longer: BTreeMap<u8, usize>,
    /// The longest proper prefix of this suffix that is itself a node.
    fallback: usize,
    /// Length and id of the longest token this suffix starts with.
    token: Option<(usize, usize)>,
}

impl Matcher {
    /// Builds a matcher for distinct, non-empty `(token, id)` pairs.
    pub(super) fn new<'a>(tokens: impl IntoIterator<Item = (&'a str, usize)>) -> Self {
        let mut nodes = vec![Node::default()];
        for (token, id) in tokens {
            let mut node = ROOT;
            for &byte in token.as_bytes().iter().rev() {
                let next = nodes.len();
                node = *nodes[node].longer.entry(byte).or_insert(next);
                if node == next {
                    nodes.push(Node::default());
                }
            }
            nodes[node].token = Some((token.len(), id));
        }

        // Shortest first, so that a node's fallback is always finished.
        let mut matcher = Self { nodes };
        let mut pending: VecDeque<usize> = matcher.nodes[ROOT].longer.values().copied().collect();
        while let Some(node) = pending.pop_front() {
            for (byte, child) in matcher.nodes[node].longer.clone() {
                let fallback = matcher.step(matcher.nodes[node].fallback, byte);
                let shorter = matcher.nodes[fallback].token;
                let child_node = &mut matcher.nodes[child];
                child_node.fallback = fallback;
                child_node.token = child_node.token.or(shorter);
                pending.push_back(child);
            }
        }
        matcher
    }

    /// The state after reading `byte` in state `node`.
    fn step(&self, mut node: usize, byte: u8) -> usize {
        loop {
            #[cfg(test)]
            tests::STEPS.with(|steps| steps.set(steps.get() + 1));
            if let Some(&next) = self.nodes[node].longer.get(&byte) {
                return next;
            }
            if node == ROOT {
                return ROOT;
            }
            node = self.nodes[node].fallback;
        }
    }

    /// The non-overlapping matches in `text`, in order, with their token ids.
    pub(super) fn find(&self, text: &str) -> Vec<(Range<usize>, usize)> {
        if self.nodes[ROOT].longer.is_empty() {
            return Vec::new();
        }
        let mut matches = Vec::new();
        let mut node = ROOT;
        for (at, &byte) in text.as_bytes().iter().enumerate().rev() {
            node = self.step(node, byte);
            if let Some((len, id)) = self.nodes[node].token {
                matches.push((at..at + len, id));
            }
        }
        matches.reverse();
        let mut end = 0;
        matches.retain(|(range, _)| {
            let free = range.start >= end;
            if free {
                end = range.end;
            }
            free
        });
        matches
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use std::cell::Cell;

    thread_local! {
        /// Transitions tried by [`Matcher::step`] on this thread.
        pub(super) static STEPS: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn matches_are_leftmost_then_longest() {
        let mut rng = Rng::seed(11);
        let mut word = |max: usize| -> String {
            let len = rng.uniform(1.0, max as f64 + 1.0) as usize;
            (0..len)
                .map(|_| ['a', 'b', 'é'][rng.uniform(0.0, 3.0) as usize])
                .collect()
        };
        for _ in 0..2000 {
            let mut tokens: Vec<String> = (0..4).map(|_| word(5)).collect();
            tokens.sort();
            tokens.dedup();
            let text = word(30);

            let mut expected = Vec::new();
            let mut at = 0;
            while at < text.len() {
                let here = tokens.iter().enumerate();
                let longest = here
                    .filter(|(_, token)| text.as_bytes()[at..].starts_with(token.as_bytes()))
                    .max_by_key(|(_, token)| token.len());
                if let Some((id, token)) = longest {
                    expected.push((at..at + token.len(), id));
                    at += token.len();
                } else {
                    at += 1;
                }
            }
            let matcher = Matcher::new(tokens.iter().enumerate().map(|(id, t)| (t.as_str(), id)));
            assert_eq!(matcher.find(&text), expected, "{tokens:?} in {text:?}");
        }
    }

    /// Near misses of a long token, with and without a short one matching
    /// inside them, must not make the matcher read the text again.
    #[test]
    fn matching_takes_linear_work() {
        const N: usize = 4096;
        let run = "a".repeat(N);
        let (suffixed, prefixed) = (format!("{run}b"), format!("b{run}"));
        for tokens in [
            vec![suffixed.as_str()],
            vec![prefixed.as_str()],
            vec!["a", suffixed.as_str(), prefixed.as_str()],
        ] {
            let matcher = Matcher::new(tokens.iter().enumerate().map(|(id, &t)| (t, id)));
            for text in ["a".repeat(8 * N), format!("{run}c").repeat(8)] {
                STEPS.with(|steps| steps.set(0));
                matcher.find(&text);
                // A byte adds at most one level, and each fallback drops one.
                let steps = STEPS.with(Cell::get);
                assert!(steps <= 2 * text.len(), "{steps} for {}", text.len());
            }
        }
    }
}
