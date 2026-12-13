//! The disk prefix store (engine/glm/prefix_store.py, GLM_PREFIX_DISK=1): a prompt's KV rows
//! saved as a segment [start, end) of positions that extends its parent segment ending at start,
//! and restored by appending the rows of the deepest matching chain. GLM's caches are purely
//! positional rows, so a segment is, per rank, a list of contiguous device row ranges: its own
//! rows of every decoder layer (a split cache's positions 2j + rank), the MTP layer's rows
//! [start - 1, end - 1) (row p was made with token p + 1). Only prompt rows are saved; an
//! answer is saved as part of the next turn's prompt.
//!
//! Rank 0 keeps the index and plans; both ranks write and read their own files through
//! mirrored engine calls, and rank 1 reports each restore's outcome so the pair falls back
//! together. Files are 0600 under 0700 directories, read and written with O_DIRECT through a
//! pinned staging buffer (the page cache would take the GPU's memory on GB10).

use std::collections::BTreeMap;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use sha2::Digest;

use crate::Result;

/// The O_DIRECT block.
pub const ALIGN: usize = 4096;
/// Staging for a segment's rows on their way to or from the file.
pub const STAGE: usize = 64 << 20;

/// The staging buffer's size: STAGE, or TIDELM_PREFIX_STAGE_MB (4..=64) MB. It is pinned host
/// memory, which on GB10's unified memory comes out of MemAvailable like the GPU's own: the
/// GLM-5.3-Flash shared prefix store (TIDELM_SHARED_PREFIX_KDA) can keep it small.
pub fn stage_bytes() -> usize {
    std::env::var("TIDELM_PREFIX_STAGE_MB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(STAGE, |mb| mb.clamp(4, 64) << 20)
}

/// Rows a cut leaves to its prompt's last part at least: the prompt-end snapshot (len - 2) is taken
/// inside that part, and its last row gives the first token.
pub const CUT_TAIL: usize = 2;

/// TIDELM_SHARED_PREFIX_KDA's message-boundary cuts (TensorFold #2176): the positions inside a
/// prompt where its prefill stops to save the prefix [0, cut) - rows and KDA state - so another
/// request (another lane, another conversation) that shares it restores it instead of prefilling.
/// A cut is at a message's first token (boundary: <|system|>, <|user|>, <|assistant|>,
/// <|observation|>), so the prefix ends where a message did: the request-start cut, before the
/// first user message (the system prompt and tool list every request of an agent repeats), then
/// the last message (the history a regenerate, an edit of the last message or a fork of the
/// conversation shares). Each gains at least min_gain over have (the positions the lane already
/// holds) and over the cut before it, and leaves CUT_TAIL rows to the prompt's end, however short
/// the message after it: a 7K-token system prompt and a 13-token user message cut at the
/// <|user|>. (Until 2026-12-13 a cut had to leave min_gain to the end too: that request-start cut,
/// 13 tokens before it, was dropped, and nothing was saved that another request could restore.)
/// The last message's cut is the last boundary min_gain before the end (nearer, the generation
/// prompt's <|assistant|>, the prompt-end snapshot covers it), or the last <|user|> when that is
/// later. At most max_cuts, ascending, none twice, none at the prompt's end.
pub fn cut_points(prompt: &[u32], user: Option<u32>, boundary: &[u32], have: usize, min_gain: usize, max_cuts: usize) -> Vec<usize> {
    let n = prompt.len();
    let ok = |c: usize| c >= have + min_gain && c + CUT_TAIL <= n;
    let mut want = vec![];
    if let Some(u) = user {
        if let Some(c) = prompt.iter().position(|&t| t == u).filter(|&c| ok(c)) {
            want.push(c);
        }
    }
    let far = (1..n).rev().find(|&i| boundary.contains(&prompt[i]) && ok(i) && i + min_gain <= n);
    let last_user = user.and_then(|u| (1..n).rev().find(|&i| prompt[i] == u && ok(i)));
    if let Some(c) = last_user.filter(|&u| far.is_none_or(|f| u > f)).or(far) {
        want.push(c);
    }
    // preference order (the request-start cut first), then spaced and ascending
    let mut out: Vec<usize> = vec![];
    for c in want {
        if out.len() < max_cuts && out.iter().all(|&o| o.abs_diff(c) >= min_gain) {
            out.push(c);
        }
    }
    out.sort_unstable();
    out
}

/// TIDELM_SHARED_PREFIX_KDA: a queued request shares n tokens with a running request's prompt
/// (serve share_running) whose prefill is at pos, its pending cuts (cuts), its prompt other_len
/// long. KDA's state is recurrent: [0, n) can go to the store, KDA state included, only at a cut
/// at n while that prefill passes n, never once it is past (its state is then at its own
/// prompt's end). Where that prefill should stop, then: n, unless it is already past (a part
/// is more than head_rows rows), n leaves it less than CUT_TAIL rows, or one of its cuts ends
/// less than min_gain before n (the store would decline [c, n); [0, c) is what gets restored).
/// (Until 2026-12-13 nothing stopped there: the shared 6917 tokens of a 6930-token prompt were
/// saved as [0, 6930) once its prefill was done, which the queued request could not restore.)
pub fn shared_cut(cuts: &[usize], pos: usize, other_len: usize, n: usize, min_gain: usize, head_rows: usize) -> Option<usize> {
    if n <= pos + head_rows || n + CUT_TAIL > other_len || cuts.iter().any(|&c| c <= n && c + min_gain > n) {
        return None;
    }
    Some(n)
}

/// A cut into a run's ascending cut list, once.
pub fn insert_cut(cuts: &mut Vec<usize>, c: usize) {
    if let Err(i) = cuts.binary_search(&c) {
        cuts.insert(i, c);
    }
}

/// TIDELM_SHARED_PREFIX_KDA: whether a running request's prefill will give the store a prefix a
/// request sharing n tokens with it restores (whole_only: a restore ends at a segment's end): one
/// of its pending cuts at or before n, within share_min of it, or its prompt-end snapshot
/// (other_len - CUT_TAIL) at or before n (a retry of the same prompt).
pub fn prefill_gives(cuts: &[usize], other_len: usize, n: usize, share_min: usize) -> bool {
    cuts.iter().any(|&c| c <= n && n < c + share_min) || other_len.saturating_sub(CUT_TAIL) <= n
}

/// TIDELM_SHARED_PREFIX_KDA, once a running request's prefill is done: the end of the segment a
/// save of its lane gives (its snapshot, snap) when a request sharing n tokens with it can
/// restore that (whole_only: snap <= n); None when its state is past them.
pub fn restorable_end(snap: Option<usize>, n: usize) -> Option<usize> {
    snap.filter(|&p| p <= n)
}
const MAGIC: &[u8; 8] = b"GLMSEG01";

/// sha256 of a token prefix (little-endian u32s): a segment's identity.
pub fn prefix_hash(tokens: &[u32]) -> String {
    let mut h = sha2::Sha256::new();
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

/// A conversation's stable key: the opening `KEY` tokens' prefix hash, as a u64. Every turn of
/// an agent session resubmits the whole conversation, so the opening identifies it across turns,
/// turn 1 included (whose demand is the largest single turn); conversations that share an
/// opening share a key and their votes merge -- conservative: more known demand, never less.
pub fn conv_key(tokens: &[u32]) -> u64 {
    const KEY: usize = 256;
    let h = prefix_hash(&tokens[..tokens.len().min(KEY)]);
    u64::from_str_radix(&h[..16], 16).unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub id: u64,
    pub parent: Option<u64>,
    pub start: usize,
    pub end: usize,
    pub hash: String,
    pub bytes: u64,
    pub used: u64,
}

/// Rank 0's index of a namespace's segments.
#[derive(Default)]
pub struct Index {
    pub segs: BTreeMap<u64, Segment>,
    pub next: u64,
    pub clock: u64,
}

pub struct Store {
    /// a restore ends at a saved segment's end, never inside one: a model with state beside its
    /// positional rows (Inkling 2's rings) has that state at segment ends only
    pub whole_only: bool,
    /// this rank's directory: <root>/<namespace>/rank-<r>
    pub dir: PathBuf,
    pub budget: u64,
    /// at most this many segments (TIDELM_PREFIX_CACHE_MAX_ENTRIES for GLM-5.3-Flash; else no cap):
    /// a save evicts least recently used leaves past it as past the byte budget
    pub max_entries: usize,
    pub min_gain: usize,
    pub index: Index,
}

fn mkdir_private(p: &Path) -> Result<()> {
    std::fs::create_dir_all(p)?;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700))?;
    Ok(())
}

impl Store {
    pub fn open(root: &Path, ns: &str, rank: usize, budget: u64, min_gain: usize) -> Result<Self> {
        mkdir_private(root)?;
        mkdir_private(&root.join(ns))?;
        let dir = root.join(ns).join(format!("rank-{rank}"));
        mkdir_private(&dir)?;
        let mut s = Store { whole_only: false, dir, budget, max_entries: usize::MAX, min_gain, index: Index::default() };
        if rank == 0 {
            s.load_index();
        }
        Ok(s)
    }

    fn index_path(&self) -> PathBuf {
        self.dir.join("index.json")
    }

    fn load_index(&mut self) {
        let Ok(b) = std::fs::read(self.index_path()) else { return };
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b) else { return };
        let mut ix = Index::default();
        if let Some(m) = v.get("segments").and_then(|x| x.as_object()) {
            for (k, s) in m {
                let Ok(id) = k.parse::<u64>() else { continue };
                let g = |f: &str| s.get(f).and_then(|x| x.as_u64());
                let (Some(start), Some(end), Some(bytes)) = (g("start"), g("end"), g("bytes")) else { continue };
                ix.segs.insert(id, Segment { id, parent: g("parent"), start: start as usize, end: end as usize,
                                             hash: s.get("hash").and_then(|x| x.as_str()).unwrap_or("").into(),
                                             bytes, used: g("used").unwrap_or(0) });
                ix.next = ix.next.max(id + 1);
            }
        }
        ix.clock = v.get("clock").and_then(|x| x.as_u64()).unwrap_or(0);
        // a segment whose file is gone, or whose parent is, cannot be restored
        let ids: Vec<u64> = ix.segs.keys().copied().collect();
        for id in ids {
            if !self.dir.join(format!("{id}.seg")).exists() {
                ix.segs.remove(&id);
            }
        }
        loop {
            let orphans: Vec<u64> = ix.segs.values().filter(|s| s.parent.is_some_and(|p| !ix.segs.contains_key(&p))).map(|s| s.id).collect();
            if orphans.is_empty() {
                break;
            }
            for id in orphans {
                ix.segs.remove(&id);
            }
        }
        self.index = ix;
    }

    pub fn save_index(&self) -> Result<()> {
        let mut m = serde_json::Map::new();
        for s in self.index.segs.values() {
            m.insert(s.id.to_string(), serde_json::json!({"parent": s.parent, "start": s.start, "end": s.end, "hash": s.hash,
                                                          "bytes": s.bytes, "used": s.used}));
        }
        let v = serde_json::json!({"version": 1, "segments": m, "clock": self.index.clock});
        let tmp = self.index_path().with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&v)?)?;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        std::fs::rename(&tmp, self.index_path())?;
        Ok(())
    }

    /// The segment chain from the root to `id`.
    pub fn chain(&self, id: u64) -> Vec<Segment> {
        let mut out = vec![];
        let mut cur = Some(id);
        while let Some(c) = cur {
            let Some(s) = self.index.segs.get(&c) else { break };
            out.push(s.clone());
            cur = s.parent;
        }
        out.reverse();
        out
    }

    /// The deepest segment whose prefix is `prompt`'s and that ends at or before `limit`.
    pub fn deepest(&self, prompt: &[u32], limit: usize) -> Option<Segment> {
        let mut best: Option<&Segment> = None;
        for s in self.index.segs.values() {
            if s.end > limit || best.is_some_and(|b| b.end > s.end || (b.end == s.end && b.used >= s.used)) {
                continue;
            }
            if prefix_hash(&prompt[..s.end]) == s.hash {
                best = Some(s);
            }
        }
        best.cloned()
    }

    /// A restore plan for `prompt` past `have` live positions: (the chain to load, the positions
    /// it gives), when that gains at least min_gain (one prompt token stays for its logits, so
    /// at most len - 1). Past the deepest whole match, the longest token match into one of its
    /// children (prefix_store.match's partial extension: an exact re-send's own segment, or a
    /// prompt that diverges inside a saved one); the child loads whole and its rows past the
    /// match are rewritten by the prefill.
    pub fn plan_restore(&self, prompt: &[u32], have: usize) -> Option<(Vec<Segment>, usize)> {
        let limit = prompt.len().saturating_sub(1);
        let full = self.deepest(prompt, limit);
        let base = full.as_ref().map(|s| s.end).unwrap_or(0);
        let mut best: Option<(Segment, usize)> = None;
        for c in self.index.segs.values() {
            if self.whole_only || c.parent != full.as_ref().map(|s| s.id) || c.start != base {
                continue;
            }
            let Some(toks) = self.read_tokens(c.id) else { continue };
            let lcp = toks.iter().zip(&prompt[base..limit]).take_while(|(a, b)| a == b).count();
            let n = base + lcp;
            if n > base && best.as_ref().is_none_or(|b| n > b.1 || (n == b.1 && c.used > b.0.used)) {
                best = Some((c.clone(), n));
            }
        }
        let mut chain = full.as_ref().map(|s| self.chain(s.id)).unwrap_or_default();
        let mut n = base;
        if let Some((c, m)) = best {
            chain.push(c);
            n = m;
        }
        if chain.is_empty() || n < have + self.min_gain {
            return None;
        }
        Some((chain, n))
    }

    /// A segment's tokens [start, end) (rank 0 keeps them next to the index).
    pub fn write_tokens(&self, id: u64, toks: &[u32]) -> Result<()> {
        let p = self.dir.join(format!("{id}.tok"));
        let b: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&p, b)?;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    pub fn read_tokens(&self, id: u64) -> Option<Vec<u32>> {
        let b = std::fs::read(self.dir.join(format!("{id}.tok"))).ok()?;
        Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn touch(&mut self, ids: &[u64]) {
        for id in ids {
            self.index.clock += 1;
            if let Some(s) = self.index.segs.get_mut(id) {
                s.used = self.index.clock;
            }
        }
    }

    /// A save plan: (id, parent, start) for the prompt's rows past its deepest saved prefix, when
    /// at least min_gain new; with the segments to evict first so the store stays in budget.
    pub fn plan_save(&mut self, prompt: &[u32], bytes_per_pos: u64) -> Option<(Segment, Vec<u64>)> {
        let parent = self.deepest(prompt, prompt.len());
        let start = parent.as_ref().map(|p| p.end).unwrap_or(0);
        if prompt.len() < start + self.min_gain {
            return None;
        }
        let bytes = (prompt.len() - start) as u64 * bytes_per_pos;
        let keep: Vec<u64> = parent.as_ref().map(|p| self.chain(p.id).iter().map(|s| s.id).collect()).unwrap_or_default();
        // LRU leaves first, never the new segment's ancestors
        let mut evict = vec![];
        let mut total: u64 = self.index.segs.values().map(|s| s.bytes).sum();
        let mut segs: Vec<Segment> = self.index.segs.values().cloned().collect();
        while total + bytes > self.budget || segs.len() + 1 > self.max_entries {
            let leaves: Vec<&Segment> = segs.iter().filter(|s| !keep.contains(&s.id) && !segs.iter().any(|c| c.parent == Some(s.id))).collect();
            let Some(v) = leaves.into_iter().min_by_key(|s| s.used) else { return None };
            let vid = v.id;
            total -= v.bytes;
            evict.push(vid);
            segs.retain(|s| s.id != vid);
        }
        let id = self.index.next;
        self.index.next += 1;
        let seg = Segment { id, parent: parent.map(|p| p.id), start, end: prompt.len(), hash: prefix_hash(prompt), bytes, used: 0 };
        Some((seg, evict))
    }

    pub fn commit(&mut self, seg: Segment) -> Result<()> {
        self.index.clock += 1;
        let mut s = seg;
        s.used = self.index.clock;
        self.index.segs.insert(s.id, s);
        self.save_index()
    }

    pub fn drop_segments(&mut self, ids: &[u64]) {
        for id in ids {
            let _ = std::fs::remove_file(self.dir.join(format!("{id}.seg")));
            let _ = std::fs::remove_file(self.dir.join(format!("{id}.tok")));
            self.index.segs.remove(id);
        }
    }

    /// Whether a segment ends at end with prompt's prefix there (a cut already saved).
    pub fn has_end(&self, prompt: &[u32], end: usize) -> bool {
        end <= prompt.len() && self.index.segs.values().any(|s| s.end == end && s.hash == prefix_hash(&prompt[..end]))
    }

    pub fn path(&self, id: u64) -> PathBuf {
        self.dir.join(format!("{id}.seg"))
    }
}

/// A segment file: MAGIC, then a 4 KB header (start, end, rank, the ranges' byte counts, the
/// prefix hash), then the ranges' bytes back to back, the total padded to the O_DIRECT block.
pub fn header(start: usize, end: usize, rank: usize, sizes: &[usize], hash: &str) -> Vec<u8> {
    let mut h = vec![0u8; ALIGN];
    let js = serde_json::to_vec(&serde_json::json!({"start": start, "end": end, "rank": rank, "sizes": sizes, "hash": hash}))
        .unwrap_or_default();
    h[..8].copy_from_slice(MAGIC);
    h[8..16].copy_from_slice(&(js.len() as u64).to_le_bytes());
    let n = js.len().min(ALIGN - 16);
    h[16..16 + n].copy_from_slice(&js[..n]);
    h
}

pub fn parse_header(h: &[u8]) -> Option<(usize, usize, usize, Vec<usize>, String)> {
    if &h[..8] != MAGIC {
        return None;
    }
    let n = u64::from_le_bytes(h[8..16].try_into().ok()?) as usize;
    let v: serde_json::Value = serde_json::from_slice(h.get(16..16 + n)?).ok()?;
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
    let sizes = v.get("sizes")?.as_array()?.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect();
    Some((u("start")?, u("end")?, u("rank")?, sizes, v.get("hash")?.as_str()?.to_string()))
}

pub fn open_direct_write(p: &Path) -> Result<std::fs::File> {
    Ok(std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).custom_flags(libc::O_DIRECT).open(p)?)
}

pub fn open_direct_read(p: &Path) -> Result<std::fs::File> {
    Ok(std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p)?)
}

/// posix_fadvise(DONTNEED) on a whole file: O_DIRECT already keeps a segment's bytes out of the
/// page cache; this drops anything the filesystem cached anyway (one that ignores O_DIRECT's
/// hint) so a saved prefix never sits in MemAvailable.
pub fn drop_cache(f: &std::fs::File) {
    use std::os::fd::AsRawFd;
    unsafe {
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_keys_by_its_opening_across_turns() {
        let opening: Vec<u32> = (0..256).collect();
        let mut later = opening.clone();
        later.extend((1000..1400).map(|i| i as u32));
        assert_eq!(conv_key(&opening), conv_key(&later));
        let other: Vec<u32> = (1 << 30..(1 << 30) + 256).collect();
        assert_ne!(conv_key(&opening), conv_key(&other));
        // a short prompt keys itself whole
        assert_ne!(conv_key(&[1, 2, 3]), conv_key(&[1, 2, 4]));
    }

    #[test]
    fn chains_match_restore_and_evict_leaves() {
        let root = std::env::temp_dir().join(format!("glm-prefix-test-{}", std::process::id()));
        let mut st = Store::open(&root, "ns", 0, 1000, 4).unwrap();
        let a: Vec<u32> = (0..10).collect();
        let (s1, ev) = st.plan_save(&a, 10).unwrap();
        assert!(ev.is_empty() && s1.start == 0 && s1.end == 10);
        std::fs::write(st.path(s1.id), b"x").unwrap();
        st.commit(s1.clone()).unwrap();
        let b: Vec<u32> = (0..20).collect();
        let (s2, _) = st.plan_save(&b, 10).unwrap();
        assert_eq!((s2.parent, s2.start, s2.end), (Some(s1.id), 10, 20));
        std::fs::write(st.path(s2.id), b"x").unwrap();
        st.commit(s2.clone()).unwrap();
        // a longer prompt restores the chain; a diverging one only the shared root
        let c: Vec<u32> = (0..30).collect();
        let (plan, n) = st.plan_restore(&c, 0).unwrap();
        assert_eq!((plan.iter().map(|s| s.id).collect::<Vec<_>>(), n), (vec![s1.id, s2.id], 20));
        // a prompt diverging inside s2: s1, then s2 partially (its tokens matched)
        st.write_tokens(s2.id, &b[10..20]).unwrap();
        let mut d: Vec<u32> = (0..30).collect();
        d[15] = 999;
        let (plan, n) = st.plan_restore(&d, 0).unwrap();
        assert_eq!((plan.len(), n), (2, 15));
        // an exact re-send of b: up to its last token
        assert_eq!(st.plan_restore(&b, 0).unwrap().1, 19);
        assert!(st.plan_restore(&d, 12).is_none()); // gains 3 < 4
        // reopened, the index survives
        let st2 = Store::open(&root, "ns", 0, 1000, 4).unwrap();
        assert_eq!(st2.index.segs.len(), 2);
        // a save past the budget evicts the oldest leaf that is not an ancestor
        let e: Vec<u32> = (100..190).collect();
        let (_, ev) = st.plan_save(&e, 10).unwrap();
        assert_eq!(ev, vec![s2.id]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prefix_hash_is_exact_and_order_sensitive() {
        assert_eq!(prefix_hash(&[1, 2, 3]), prefix_hash(&[1, 2, 3]));
        assert_ne!(prefix_hash(&[1, 2, 3]), prefix_hash(&[3, 2, 1]));
        assert_ne!(prefix_hash(&[1, 2]), prefix_hash(&[1, 2, 0]));
        // u32 ids, not bytes: 256 is not [0, 1]
        assert_ne!(prefix_hash(&[256]), prefix_hash(&[0, 1]));
        assert_eq!(prefix_hash(&[]).len(), 64);
    }

    #[test]
    fn cuts_at_the_request_start_and_the_last_message() {
        const SYS: u32 = 900;
        const USER: u32 = 901;
        const ASSIST: u32 = 902;
        let b = [SYS, USER, ASSIST];
        // [sys 0..300) [user 300..700) [assistant 700..1100) [user 1100..1400)
        let mut p: Vec<u32> = (0..1400).map(|i| i % 500).collect();
        p[0] = SYS;
        p[300] = USER;
        p[700] = ASSIST;
        p[1100] = USER;
        assert_eq!(cut_points(&p, Some(USER), &b, 0, 256, 2), vec![300, 1100]);
        // one cut: the request-start one (what other conversations share)
        assert_eq!(cut_points(&p, Some(USER), &b, 0, 256, 1), vec![300]);
        // a lane already holding 200 positions: 300 gains 100 < 256, the last message still counts
        assert_eq!(cut_points(&p, Some(USER), &b, 200, 256, 2), vec![1100]);
        // the last <|user|> 100 tokens before the end: still cut (an edit of that message restores
        // [0, 1100)), rather than the boundary 256 before the end
        assert_eq!(cut_points(&p[..1200], Some(USER), &b, 0, 256, 2), vec![300, 1100]);
        // a boundary nearer than min_gain that is not a <|user|> (a generation prompt's
        // <|assistant|>): the prompt-end snapshot covers it, the boundary before it is cut
        let mut r = p[..1200].to_vec();
        r[1100] = ASSIST;
        assert_eq!(cut_points(&r, Some(USER), &b, 0, 256, 2), vec![300, 700]);
        // no boundary, no cut; no cuts allowed, none
        assert!(cut_points(&(0..2000).map(|i| i % 500).collect::<Vec<u32>>(), Some(USER), &b, 0, 256, 2).is_empty());
        assert!(cut_points(&p, Some(USER), &b, 0, 256, 0).is_empty());
        // two candidates closer than min_gain: the first preferred
        let mut q = p.clone();
        q[1100] = 5;
        q[700] = 5;
        q[400] = ASSIST;
        assert_eq!(cut_points(&q, Some(USER), &b, 0, 256, 2), vec![300]);
    }

    // the Spark bench of 2026-12-13 (prefix_bench.py): a 6917-token system prompt, a <|user|> and a
    // 10-token message, the generation prompt's <|assistant|> and one more token: 6930 tokens
    const B_SYS: u32 = 154826;
    const B_USER: u32 = 154827;
    const B_ASSIST: u32 = 154828;
    const B_OBS: u32 = 154829;
    fn bench_prompt(user_msg: u32) -> Vec<u32> {
        let mut p: Vec<u32> = (0..6917).map(|i| 1000 + i % 9000).collect();
        p[0] = B_SYS;
        p.push(B_USER);
        p.extend((0..10).map(|i| user_msg + i));
        p.push(B_ASSIST);
        p.push(7);
        assert_eq!(p.len(), 6930);
        p
    }

    #[test]
    fn a_long_system_prompt_and_a_short_user_message_cut_at_the_user() {
        let b = [B_SYS, B_USER, B_ASSIST, B_OBS];
        let p = bench_prompt(50_000);
        // the <|user|> at 6917, 13 tokens before the end: the request-start cut, once (the last
        // <|user|> is the same one, the generation prompt's <|assistant|> is the prompt-end save's)
        assert_eq!(cut_points(&p, Some(B_USER), &b, 0, 512, 2), vec![6917]);
        assert_eq!(cut_points(&p, Some(B_USER), &b, 0, 512, 1), vec![6917]);
        // already held (or restored) up to 6500: 417 < 512 gained, no cut
        assert!(cut_points(&p, Some(B_USER), &b, 6500, 512, 2).is_empty());
        // never at the prompt's end nor in its last CUT_TAIL rows
        let mut q: Vec<u32> = p[..6917].to_vec();
        q.push(B_USER);
        assert!(cut_points(&q, Some(B_USER), &b, 0, 512, 2).is_empty());
        q.push(5);
        assert_eq!(cut_points(&q, Some(B_USER), &b, 0, 512, 2), vec![6917]);
        // a system prompt shorter than min_gain: no cut
        let mut s: Vec<u32> = p[..300].to_vec();
        s.extend_from_slice(&p[6917..]);
        assert!(cut_points(&s, Some(B_USER), &b, 0, 512, 2).is_empty());
        // a conversation: the request-start cut and the last user message's, both however short
        let mut c: Vec<u32> = p[..6929].to_vec();
        c.extend((0..900).map(|i| 2000 + i));
        c[6929] = B_ASSIST;
        c.push(B_USER);
        c.extend([1, 2, 3]);
        c.push(B_ASSIST);
        let last = c.len() - 5;
        assert_eq!(cut_points(&c, Some(B_USER), &b, 0, 512, 2), vec![6917, last]);
    }

    #[test]
    fn a_shared_prefix_cut_saves_the_shared_tokens_and_a_different_suffix_restores_them() {
        // request 2 prefilling (at 4096), request 3 sharing 6917 tokens: request 2 stops at 6917
        let len = 6930;
        assert_eq!(shared_cut(&[], 4096, len, 6917, 512, 33), Some(6917));
        // its own cut there (cut_points): nothing to add, and it gives request 3 the prefix
        assert_eq!(shared_cut(&[6917], 4096, len, 6917, 512, 33), None);
        assert!(prefill_gives(&[6917], len, 6917, 1024));
        // a cut of its own 17 tokens before n: [0, 6900) is what request 3 restores
        assert_eq!(shared_cut(&[6900], 4096, len, 6917, 512, 33), None);
        assert!(prefill_gives(&[6900], len, 6917, 1024));
        // past n already (or within one part's minimum of it): too late, KDA's state is beyond
        assert_eq!(shared_cut(&[], 6900, len, 6917, 512, 33), None);
        assert!(!prefill_gives(&[], len, 6917, 1024));
        // the whole prompt shared (a retry): its prompt-end snapshot gives it, no cut
        assert_eq!(shared_cut(&[], 0, len, len - 1, 512, 33), None);
        assert!(prefill_gives(&[], len, len - 1, 1024));
        let mut cuts = vec![3000, 6925];
        insert_cut(&mut cuts, 6917);
        insert_cut(&mut cuts, 6917);
        assert_eq!(cuts, vec![3000, 6917, 6925]);
        // once its prefill is done: a save at its snapshot (6928) is past the shared 6917 tokens,
        // nothing request 3 could restore; a snapshot at or before them is
        assert_eq!(restorable_end(Some(6928), 6917), None);
        assert_eq!(restorable_end(None, 6917), None);
        assert_eq!(restorable_end(Some(6917), 6917), Some(6917));

        // the store (whole_only, as GLM-5.3-Flash's): [0, 6917) saved at the cut, then a prompt with
        // the same 6917 tokens and another suffix restores exactly them
        let root = std::env::temp_dir().join(format!("glm-prefix-shared-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut st = Store::open(&root, "ns", 0, u64::MAX, 512).unwrap();
        st.whole_only = true;
        let p2 = bench_prompt(50_000);
        let p3 = bench_prompt(60_000);
        let n = p2.iter().zip(&p3).take_while(|(a, b)| a == b).count();
        assert_eq!(n, 6918); // the <|user|> too
        // what d0f9f36 saved, [0, 6930): request 3 restores nothing from it
        let (whole, _) = st.plan_save(&p2, 1).unwrap();
        assert_eq!((whole.start, whole.end), (0, 6930));
        std::fs::write(st.path(whole.id), b"x").unwrap();
        st.commit(whole.clone()).unwrap();
        assert!(st.plan_restore(&p3, 0).is_none());
        st.drop_segments(&[whole.id]);
        // the cut's save: [0, 6917)
        let (seg, ev) = st.plan_save(&p2[..6917], 1).unwrap();
        assert!(ev.is_empty());
        assert_eq!((seg.start, seg.end), (0, 6917));
        std::fs::write(st.path(seg.id), b"x").unwrap();
        st.commit(seg).unwrap();
        assert!(st.has_end(&p3, 6917));
        let (plan, end) = st.plan_restore(&p3, 0).unwrap();
        assert_eq!((plan.len(), end), (1, 6917));
        // request 2's prompt-end save after it gains 11 < 512: declined, no duplicate
        assert!(st.plan_save(&p2[..6928], 1).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_entry_cap_evicts_lru_leaves_and_has_end_finds_a_cut() {
        let root = std::env::temp_dir().join(format!("glm-prefix-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut st = Store::open(&root, "ns", 0, u64::MAX, 4).unwrap();
        st.max_entries = 2;
        st.whole_only = true;
        let mut ids = vec![];
        for k in 0..2u32 {
            let p: Vec<u32> = (0..10).map(|i| i + 1000 * k).collect();
            let (s, ev) = st.plan_save(&p, 1).unwrap();
            assert!(ev.is_empty());
            std::fs::write(st.path(s.id), b"x").unwrap();
            ids.push(s.id);
            st.commit(s).unwrap();
        }
        // the first one used again: the second is the LRU leaf
        st.touch(&[ids[0]]);
        let p3: Vec<u32> = (0..10).map(|i| i + 5000).collect();
        let (s3, ev) = st.plan_save(&p3, 1).unwrap();
        assert_eq!(ev, vec![ids[1]]);
        st.drop_segments(&ev);
        std::fs::write(st.path(s3.id), b"x").unwrap();
        st.commit(s3).unwrap();
        assert_eq!(st.index.segs.len(), 2);
        // a child of a saved prefix never evicts its ancestor
        let a: Vec<u32> = (0..10).collect();
        let mut child = a.clone();
        child.extend(100..120);
        let (s4, ev) = st.plan_save(&child, 1).unwrap();
        assert_eq!(s4.parent, Some(ids[0]));
        assert!(!ev.contains(&ids[0]));
        assert!(st.has_end(&child, 10) && !st.has_end(&child, 11));
        // whole_only: a prompt diverging inside the child restores the parent alone, ending there
        std::fs::write(st.path(s4.id), b"x").unwrap();
        st.write_tokens(s4.id, &child[10..]).unwrap();
        st.commit(s4).unwrap();
        let mut d = child.clone();
        d[15] = 7777;
        let (plan, n) = st.plan_restore(&d, 0).unwrap();
        assert_eq!((plan.len(), n), (1, 10));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_segment_header_roundtrips_and_rejects_others() {
        let h = header(10, 4096, 0, &[1 << 20, 4096, 3], &prefix_hash(&[7, 8, 9]));
        assert_eq!(h.len(), ALIGN);
        let (s, e, r, sizes, hash) = parse_header(&h).unwrap();
        assert_eq!((s, e, r, sizes, hash), (10, 4096, 0, vec![1 << 20, 4096, 3], prefix_hash(&[7, 8, 9])));
        let mut bad = h.clone();
        bad[0] ^= 1;
        assert!(parse_header(&bad).is_none());
    }

    #[test]
    fn a_segment_file_roundtrips_through_o_direct() {
        use std::io::{Read, Write};
        // the payload path seg_write / seg_read take, minus the device: header + ranges padded to
        // the block, written and read back with O_DIRECT (skipped where the filesystem refuses it)
        let dir = std::env::temp_dir().join(format!("glm-prefix-odirect-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("0.seg");
        let payload: Vec<u8> = (0..3 * ALIGN + 123).map(|i| (i * 31 % 251) as u8).collect();
        let total = (ALIGN + payload.len()).div_ceil(ALIGN) * ALIGN;
        let layout = std::alloc::Layout::from_size_align(total, ALIGN).unwrap();
        let buf = unsafe { std::slice::from_raw_parts_mut(std::alloc::alloc_zeroed(layout), total) };
        buf[..ALIGN].copy_from_slice(&header(0, 5, 0, &[payload.len()], "h"));
        buf[ALIGN..ALIGN + payload.len()].copy_from_slice(&payload);
        if let Ok(mut f) = open_direct_write(&p) {
            if f.write_all(buf).is_ok() {
                f.sync_all().unwrap();
                drop_cache(&f);
                buf.iter_mut().for_each(|b| *b = 0);
                let mut g = open_direct_read(&p).unwrap();
                g.read_exact(buf).unwrap();
                let (_, _, _, sizes, _) = parse_header(&buf[..ALIGN]).unwrap();
                assert_eq!(&buf[ALIGN..ALIGN + sizes[0]], &payload[..]);
            }
        }
        unsafe { std::alloc::dealloc(buf.as_mut_ptr(), layout) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ------------------------------------------------------------------ the engine's side
use std::io::{Read, Write};
use std::os::raw::c_void;

use crate::forward::Engine;

pub(crate) const OP_DISK_SAVE: u32 = 30;
pub(crate) const OP_DISK_LOAD: u32 = 31;

impl Engine {
    /// This rank's device row ranges holding the selected lane's positions [start, end):
    /// (address, bytes) per cache tensor of every layer.
    pub(crate) fn seg_ranges(&self, start: usize, end: usize) -> Vec<(*mut u8, usize)> {
        let (rank, world) = (self.rank, self.world);
        let mut out = vec![];
        for (l, kv) in self.kv.iter().enumerate() {
            let Some(kv) = kv else { continue };
            let mtp = self.cfg.mtp && l == self.cfg.mtp_layer();
            let (r0, r1) = if mtp && self.cfg.is_flash() {
                // GLM-5.3-Flash: a segment ends at a KDA cut whose prefill already filled the MTP row
                // before it (made with the token at the cut: forward_part's next, or the prompt-end
                // snapshot two rows back), and a restore prefills on from the cut itself, so the
                // segment carries MTP rows [start, end): no row is left to an older sequence
                (start, end)
            } else if mtp {
                (start.saturating_sub(1), end.saturating_sub(1))
            } else if kv.split {
                let first = |p: usize| if p <= rank { 0 } else { (p - rank).div_ceil(world) };
                (first(start), first(end))
            } else {
                (start, end)
            };
            if r1 <= r0 {
                continue;
            }
            for (base, &(row, per)) in kv.lane_bases(self.lane).into_iter().zip(&kv.rows) {
                let (a, b) = (r0 / per, r1.div_ceil(per));
                out.push((unsafe { (base as *mut u8).add(a * row) }, (b - a) * row));
            }
        }
        out
    }

    /// A position's bytes in a segment on this rank (the store's budget estimate).
    pub fn bytes_per_position(&self) -> u64 {
        let r = self.seg_ranges(1000, 1002);
        r.iter().map(|x| x.1 as u64).sum::<u64>() / 2 + 4096 / 1000
    }

    fn ensure_stage(&mut self) -> Result<()> {
        if self.stage.is_none() {
            self.stage = Some(tidelm_cuda::PinnedBuffer::<u8>::uninit(stage_bytes())?);
        }
        Ok(())
    }

    /// Write this rank's rows of [start, end) to `path` (O_DIRECT, staged in 64 MB pieces).
    fn seg_write(&mut self, path: &Path, start: usize, end: usize, hash: &str) -> Result<()> {
        self.ensure_stage()?;
        let mut ranges = self.seg_ranges(start, end);
        if self.cfg.is_inkling() {
            // Inkling 2: the rows are the full-attention layers'; the window layers' rings and the
            // convolutions' inputs as they were at `end` follow them (the lane's snapshot there)
            ranges.extend(self.ink_tail_save(end)?);
        }
        if self.cfg.is_flash() {
            // GLM-5.3-Flash (TIDELM_SHARED_PREFIX_KDA): the KDA layers' state and convolution rows and
            // the sparse layers' rings at end follow the rows (flash_fwd flash_tail_save)
            ranges.extend(self.flash_tail_save(end)?);
        }
        let sizes: Vec<usize> = ranges.iter().map(|r| r.1).collect();
        let mut f = open_direct_write(path)?;
        let stage = self.stage.as_mut().unwrap();
        let stage_n = stage.len();
        stage[..ALIGN].copy_from_slice(&header(start, end, self.rank, &sizes, hash));
        let mut fill = ALIGN;
        let st = &self.st;
        let flush = |stage: &mut tidelm_cuda::PinnedBuffer<u8>, fill: &mut usize, f: &mut std::fs::File, last: bool| -> Result<()> {
            st.synchronize()?;
            let n = if last { fill.div_ceil(ALIGN) * ALIGN } else { *fill / ALIGN * ALIGN };
            if n > 0 {
                stage[*fill..n.max(*fill)].iter_mut().for_each(|b| *b = 0);
                f.write_all(&stage[..n])?;
                let rest = *fill - n.min(*fill);
                stage.copy_within(n..n + rest, 0);
                *fill = rest;
            }
            Ok(())
        };
        for &(src, n) in &ranges {
            let mut off = 0;
            while off < n {
                let take = (stage_n - fill).min(n - off);
                unsafe {
                    tidelm_cuda::memcpy_async(stage[fill..].as_mut_ptr() as *mut c_void, src.add(off) as *const c_void, take,
                                              tidelm_cuda::ffi::MEMCPY_DEVICE_TO_HOST, st)?;
                }
                fill += take;
                off += take;
                if fill == stage_n {
                    flush(stage, &mut fill, &mut f, false)?;
                }
            }
        }
        flush(stage, &mut fill, &mut f, true)?;
        f.sync_all()?;
        drop_cache(&f);
        Ok(())
    }

    /// Read this rank's rows of a segment file back into the caches; Ok(false) when the file is
    /// missing or is not the segment it should be.
    fn seg_read(&mut self, path: &Path, start: usize, end: usize, hash: &str) -> Result<bool> {
        self.ensure_stage()?;
        let mut ranges = self.seg_ranges(start, end);
        if self.cfg.is_inkling() {
            // every segment of a chain brings its tail; the last one read is the chain's end's
            ranges.extend(self.ink_tail_load());
        }
        if self.cfg.is_flash() {
            ranges.extend(self.flash_tail_load());
        }
        let Ok(mut f) = open_direct_read(path) else { return Ok(false) };
        let stage = self.stage.as_mut().unwrap();
        let stage_n = stage.len();
        if f.read_exact(&mut stage[..ALIGN]).is_err() {
            return Ok(false);
        }
        let Some((s0, e0, r0, sizes, h0)) = parse_header(&stage[..ALIGN]) else { return Ok(false) };
        if (s0, e0, r0) != (start, end, self.rank) || h0 != hash || sizes != ranges.iter().map(|r| r.1).collect::<Vec<_>>() {
            return Ok(false);
        }
        let total: usize = sizes.iter().sum();
        let (mut have, mut pos) = (0usize, 0usize); // bytes in the stage, bytes of the payload consumed
        let mut ri = 0usize;
        let mut roff = 0usize;
        let st = &self.st;
        while pos < total {
            // refill: the unread tail moved to the front, then whole blocks read after it
            let want = ((total - pos).min(stage_n / 2)).div_ceil(ALIGN) * ALIGN;
            let mut got = 0;
            while got < want {
                let r = f.read(&mut stage[got..want])?;
                if r == 0 {
                    break;
                }
                got += r;
            }
            have = got.min(total - pos);
            let mut used = 0;
            while used < have && ri < ranges.len() {
                let (dst, n) = ranges[ri];
                let take = (n - roff).min(have - used);
                unsafe {
                    tidelm_cuda::memcpy_async(dst.add(roff) as *mut c_void, stage[used..].as_ptr() as *const c_void, take,
                                              tidelm_cuda::ffi::MEMCPY_HOST_TO_DEVICE, st)?;
                }
                used += take;
                roff += take;
                if roff == n {
                    ri += 1;
                    roff = 0;
                }
            }
            st.synchronize()?;
            pos += used;
            if used == 0 {
                return Ok(false);
            }
        }
        let _ = have;
        drop_cache(&f);
        Ok(true)
    }

    fn pair_status(&mut self, ok: bool) -> Result<bool> {
        if self.world == 1 {
            return Ok(ok);
        }
        let p = self.pair.as_mut().ok_or("no pair")?;
        if self.rank == 1 {
            p.ctl.send(&[ok as u8])?;
            return Ok(ok);
        }
        let r = p.ctl.recv()?;
        Ok(ok && r.first() == Some(&1))
    }

    /// Save the selected lane's positions [start, end) as segment `id` on both ranks (after
    /// dropping `evict`'s files): true when both wrote it.
    pub fn disk_save(&mut self, dir_id: u64, start: usize, end: usize, hash: &str, evict: &[u64]) -> Result<bool> {
        let ev: Vec<u32> = evict.iter().map(|&x| x as u32).collect();
        let h = hash.to_string();
        let lane = self.lane;
        self.mirror_msg(|m| {
            m.u32(OP_DISK_SAVE).u32(lane as u32).u64(dir_id).u32(start as u32).u32(end as u32).u32s(&ev);
            m.u32s(&h.bytes().map(|b| b as u32).collect::<Vec<_>>());
        })?;
        self.disk_save_local(dir_id, start, end, hash, evict)
    }

    fn disk_save_local(&mut self, id: u64, start: usize, end: usize, hash: &str, evict: &[u64]) -> Result<bool> {
        let store_dir = self.prefix_dir.clone().ok_or("no prefix store")?;
        for e in evict {
            let _ = std::fs::remove_file(store_dir.join(format!("{e}.seg")));
        }
        let path = store_dir.join(format!("{id}.seg"));
        let ok = match self.seg_write(&path, start, end, hash) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("[prefix] rank {} save failed: {e}", self.rank);
                let _ = std::fs::remove_file(&path);
                false
            }
        };
        self.pair_status(ok)
    }

    /// Restore a chain of segments [(id, start, end, hash)] into the selected lane on both
    /// ranks: true when both read every row (the lane then holds `tokens` up to the chain's end).
    /// The caller checks the pool can back n positions (kv_room).
    pub fn disk_load(&mut self, chain: &[(u64, usize, usize, String)], tokens: &[u32], n: usize) -> Result<bool> {
        let flat: Vec<u32> = chain.iter().flat_map(|(id, s, e, _)| [*id as u32, (*id >> 32) as u32, *s as u32, *e as u32]).collect();
        let hashes: String = chain.iter().map(|c| c.3.clone()).collect::<Vec<_>>().join(",");
        let lane = self.lane;
        self.mirror_msg(|m| {
            m.u32(OP_DISK_LOAD).u32(lane as u32).u32(n as u32).u32s(&flat).u32s(&hashes.bytes().map(|b| b as u32).collect::<Vec<_>>());
        })?;
        let ok = self.disk_load_local(chain, n)?;
        if ok {
            self.tokens = tokens[..n].to_vec();
        }
        Ok(ok)
    }

    fn disk_load_local(&mut self, chain: &[(u64, usize, usize, String)], n: usize) -> Result<bool> {
        let store_dir = self.prefix_dir.clone().ok_or("no prefix store")?;
        self.kv_ensure(self.lane, n)?;
        let mut ok = true;
        for (id, s, e, h) in chain {
            match self.seg_read(&store_dir.join(format!("{id}.seg")), *s, *e, h) {
                Ok(true) => {}
                Ok(false) => {
                    ok = false;
                    break;
                }
                Err(err) => {
                    eprintln!("[prefix] rank {} restore failed: {err}", self.rank);
                    ok = false;
                    break;
                }
            }
        }
        let ok = self.pair_status(ok)?;
        if ok {
            self.pos = n;
            if self.cfg.is_inkling() {
                self.ink_after_disk_load(n)?;
            }
            if self.cfg.is_flash() {
                self.flash_after_disk_load(n)?;
            }
        }
        Ok(ok)
    }

    pub(crate) fn follow_disk(&mut self, op: u32, r: &mut tidelm_comm::Reader) -> Result<()> {
        self.select(r.u32()? as usize)?;
        if op == OP_DISK_SAVE {
            let id = r.u64()?;
            let (s, e) = (r.u32()? as usize, r.u32()? as usize);
            let ev: Vec<u64> = r.u32s()?.into_iter().map(|x| x as u64).collect();
            let h: String = r.u32s()?.into_iter().map(|b| b as u8 as char).collect();
            self.disk_save_local(id, s, e, &h, &ev)?;
        } else {
            let n = r.u32()? as usize;
            let flat = r.u32s()?;
            let hs: String = r.u32s()?.into_iter().map(|b| b as u8 as char).collect();
            let hs: Vec<String> = hs.split(',').map(|x| x.to_string()).collect();
            let chain: Vec<(u64, usize, usize, String)> = flat.chunks(4).zip(hs)
                .map(|(c, h)| (c[0] as u64 | ((c[1] as u64) << 32), c[2] as usize, c[3] as usize, h)).collect();
            self.disk_load_local(&chain, n)?;
        }
        Ok(())
    }
}

/// Free bytes on the filesystem holding `p`.
pub fn free_bytes(p: &Path) -> u64 {
    let Ok(c) = std::ffi::CString::new(p.as_os_str().to_string_lossy().as_bytes()) else { return 0 };
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return 0;
    }
    s.f_bavail as u64 * s.f_frsize as u64
}
