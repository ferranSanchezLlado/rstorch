//! The byte-pair merge engine shared by training and encoding.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Two adjacent token ids.
pub(super) type Pair = (usize, usize);

/// Merge rules in rank order; the lowest rank merges first.
#[derive(Debug, Clone, Default)]
pub(super) struct Merges {
    /// The pair each rank merges, and the id of the token it becomes.
    rules: Vec<(Pair, usize)>,
    ranks: HashMap<Pair, usize>,
}

impl Merges {
    /// Appends a rule, or returns `false` if `pair` already has one.
    pub(super) fn push(&mut self, pair: Pair, merged: usize) -> bool {
        let rank = self.rules.len();
        let new = self.ranks.insert(pair, rank).is_none();
        self.rules.push((pair, merged));
        new
    }
}

/// Marks a cell that is neither the first nor the last byte of a token.
const INTERIOR: usize = usize::MAX;

/// A byte string partitioned into tokens, merged in place.
///
/// There is one cell per byte. The first and the last cell of each token hold
/// its id, so both neighbours of a token are found from the token lengths alone
/// and a merge touches a constant number of cells.
struct Symbols<L> {
    cells: Vec<usize>,
    /// Byte length of a token.
    len_of: L,
}

/// The tokens around a completed merge: the previous token with its position,
/// and the next token.
struct Neighbours {
    before: Option<(usize, usize)>,
    after: Option<usize>,
}

impl<L: Fn(usize) -> usize> Symbols<L> {
    /// Merges the pair starting at byte `at`, or returns `None` when an
    /// overlapping or earlier merge has already consumed it.
    ///
    /// `at` must be a position where `pair` once started. A token that is
    /// swallowed leaves behind either [`INTERIOR`] or the id of a longer token,
    /// never its own id, which is what makes the staleness check sound.
    fn merge(&mut self, at: usize, pair: Pair, merged: usize) -> Option<Neighbours> {
        let middle = at + (self.len_of)(pair.0);
        if self.cells[at] != pair.0 || self.cells.get(middle) != Some(&pair.1) {
            return None;
        }
        let end = middle + (self.len_of)(pair.1);
        self.cells[middle - 1] = INTERIOR;
        self.cells[middle] = INTERIOR;
        self.cells[at] = merged;
        self.cells[end - 1] = merged;
        Some(Neighbours {
            before: at.checked_sub(1).map(|last| {
                let id = self.cells[last];
                (at - (self.len_of)(id), id)
            }),
            after: self.cells.get(end).copied(),
        })
    }
}

/// Applies `merges` to `symbols` (one id per byte), lowest rank first and
/// leftmost first within a rank, until none applies.
pub(super) fn apply(
    symbols: Vec<usize>,
    merges: &Merges,
    len_of: impl Fn(usize) -> usize,
) -> Vec<usize> {
    let candidate = |at: usize, pair: Pair| Some(Reverse((*merges.ranks.get(&pair)?, at)));
    let mut queue: BinaryHeap<_> = symbols
        .windows(2)
        .enumerate()
        .filter_map(|(at, pair)| candidate(at, (pair[0], pair[1])))
        .collect();

    let mut symbols = Symbols {
        cells: symbols,
        len_of,
    };
    while let Some(Reverse((rank, at))) = queue.pop() {
        let (pair, merged) = merges.rules[rank];
        let Some(Neighbours { before, after }) = symbols.merge(at, pair, merged) else {
            continue;
        };
        queue.extend(before.and_then(|(start, id)| candidate(start, (id, merged))));
        queue.extend(after.and_then(|id| candidate(at, (merged, id))));
    }

    let mut out = Vec::new();
    let mut at = 0;
    while let Some(&id) = symbols.cells.get(at) {
        out.push(id);
        at += (symbols.len_of)(id);
    }
    out
}

/// Where a pair occurs in the training corpus.
#[derive(Default)]
struct Occurrences {
    /// Exact number of adjacent positions holding the pair, overlaps included.
    count: usize,
    /// Every position the pair was seen at, ascending. Positions consumed by
    /// other merges stay listed and are skipped when visited.
    positions: Vec<usize>,
}

/// Learns merges over `symbols` (one id per byte) until `token_len` describes
/// `target_vocab` tokens or no pair occurs twice.
///
/// Each round takes the most frequent pair, the smaller pair on a tie.
/// `token_len` holds the byte length of every token and grows with the merges.
pub(super) fn learn(
    symbols: Vec<usize>,
    token_len: &mut Vec<usize>,
    target_vocab: usize,
) -> Vec<Pair> {
    let mut pairs: HashMap<Pair, Occurrences> = HashMap::new();
    for (at, pair) in symbols.windows(2).enumerate() {
        let seen = pairs.entry((pair[0], pair[1])).or_default();
        seen.count += 1;
        seen.positions.push(at);
    }
    // Counts only fall once a pair's round is over, so an entry may overstate
    // its pair but never hide it: a stale one is requeued with the true count.
    let mut queue: BinaryHeap<(usize, Reverse<Pair>)> = pairs
        .iter()
        .filter(|(_, seen)| seen.count >= 2)
        .map(|(&pair, seen)| (seen.count, Reverse(pair)))
        .collect();

    let mut cells = symbols;
    let mut merges = Vec::new();
    while token_len.len() < target_vocab {
        let Some((queued, Reverse(pair))) = queue.pop() else {
            break;
        };
        let count = pairs.get(&pair).map_or(0, |seen| seen.count);
        if count < 2 {
            pairs.remove(&pair);
            continue;
        }
        if count != queued {
            queue.push((count, Reverse(pair)));
            continue;
        }

        let merged = token_len.len();
        token_len.push(token_len[pair.0] + token_len[pair.1]);
        merges.push(pair);

        let positions = pairs.remove(&pair).unwrap_or_default().positions;
        let mut symbols = Symbols {
            cells,
            len_of: |id: usize| token_len[id],
        };
        let mut created = Vec::new();
        for at in positions {
            let Some(Neighbours { before, after }) = symbols.merge(at, pair, merged) else {
                continue;
            };
            let left = before.map(|(start, id)| ((id, pair.0), (id, merged), start));
            let right = after.map(|id| ((pair.1, id), (merged, id), at));
            for (old, new, start) in left.into_iter().chain(right) {
                if let Some(seen) = pairs.get_mut(&old) {
                    seen.count -= 1;
                }
                let seen = pairs.entry(new).or_default();
                if seen.positions.is_empty() {
                    created.push(new);
                }
                seen.count += 1;
                seen.positions.push(start);
            }
        }
        cells = symbols.cells;
        queue.extend(
            created
                .into_iter()
                .map(|new| (pairs[&new].count, Reverse(new))),
        );
    }
    merges
}
