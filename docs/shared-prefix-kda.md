# GLM-5.3-Flash: shared prefix KDA store (TIDELM_SHARED_PREFIX_KDA)

Opt-in (off unless `TIDELM_SHARED_PREFIX_KDA=1`). Off, nothing changes: the Flash engine builds no
store, `Run.cuts` is empty, prefill parts and snapshots are exactly main's.

Inspired by TensorFold #2176 (KDA cuts at request start / message boundaries) and #2211 (prefix
cache shared across lanes).

## What a segment holds

The existing disk prefix store (`prefix.rs`, used by GLM-5.3 and Inkling 2) is enabled for Flash,
with `whole_only` (a restore always ends at a segment end). A segment file `<root>/<ns>/rank-R/<id>.seg`:

1. 4 KiB header (start, end, rank, range sizes, sha256 of the token prefix);
2. the positional rows of [start, end): every DSA/MLA layer's KV + indexer rows, and the MTP
   layer's rows [start, end) (shifted by one vs GLM-5.3: the MTP row before a cut is already filled);
3. the tail = state at `end`: one KDA slot (34 layers x fp32 128x128 per head) + its conv rows
   (bf16) + the sparse layers' 64x256 rings. At a cut it is the lane's working slot (pos == end);
   at the end of a request it is the lane's prompt-end snapshot (len - 2).

Restore: rows read into the lane's pages, tail read into the lane's pending snapshot slot, then
copied to the working slot (same path as a set_pos to a snapshot); prefill resumes at `end`.

## Cuts (message boundaries)

`prefix::cut_points`: the first `<|user|>` (end of the system + tools preamble shared by every
request of an agent) and the last message marker (`<|system|>`, `<|user|>`, `<|assistant|>`,
`<|observation|>`) before the prompt end; each >= TIDELM_PREFIX_CACHE_MIN past what the lane already
holds and apart from each other; cuts already in the store are skipped. A cut leaves only 2 rows
(the prompt-end snapshot's) to the end, however short the last message: a 7K-token system prompt with
a 13-token user message cuts at its <|user|> (until 2026-12-13 a cut also had to leave MIN to the end,
and that cut was dropped). The last-message cut is the last boundary MIN before the end, or the last
<|user|> when later (never the generation prompt's <|assistant|>: the prompt-end save covers it). A
prompt with cuts prefills in parts; the part stops at the cut and the prefix is saved before continuing.

## Cross-lane sharing (share_running)

A queued request sharing N tokens with a running one waits for its prefill. KDA's state is recurrent:
[0, N) can only be saved while that prefill passes N, so a cut at N is added to the running request's
cuts (prefix::shared_cut) unless it is past N already or one of its cuts ends within MIN before N.
The queued request is admitted as soon as the store holds that prefix (not at the prefill's end), and
does not wait at all when the running prefill will save nothing it can restore. Once a prefill is done,
the lane is saved for it only when its snapshot lies within the N tokens (a retry); before 2026-12-13
it saved [0, prompt_len) there, which a whole_only restore of another suffix could not use.

## Keys, bounds, memory

- Segment identity: sha256 of the exact token ids (images by key). Namespace: config.json sha, pack
  sha, max_seq, kv_split, world + `flash-kda v1` + sha256(running binary) + sorted GLM_* / TIDELM_*
  env (minus store/log/sampling knobs). Older namespaces are deleted at boot.
- LRU over leaves (never an ancestor of the new segment): TIDELM_PREFIX_CACHE_MAX_ENTRIES (8) and
  TIDELM_PREFIX_CACHE_GB (16); no save when the disk has < 10 GB free.
- Files written/read with O_DIRECT through one pinned staging buffer (TIDELM_PREFIX_STAGE_MB,
  16 via rust-up.sh, allocated on first use), plus posix_fadvise(DONTNEED): nothing in the page
  cache, no RAM copy of a segment. Extra resident memory: the staging buffer only.

## Knobs (scripts/rust-up.sh forwards them)

| var | default | |
|---|---|---|
| TIDELM_SHARED_PREFIX_KDA | 0 | 1 = on (Flash only) |
| TIDELM_PREFIX_CACHE_DIR | ~/tidelm-rust-state/glm-flash-prefix | mounted rw |
| TIDELM_PREFIX_CACHE_MAX_ENTRIES | 8 | segments |
| TIDELM_PREFIX_CACHE_GB | 16 | disk budget |
| TIDELM_PREFIX_CACHE_MIN | 512 | min tokens gained to save / restore |
| TIDELM_PREFIX_CUTS | 2 | cuts per prompt (0 = prompt-end segments only) |
| TIDELM_PREFIX_STAGE_MB | 16 | pinned staging |

## Exactness

On-path is not bit-identical to a cold prefill: the prefill resumes at a cut, so chunk boundaries
(and the FP summation order inside KDA chunks / MoE blocks) differ; expert residency at save time
also differs from now (GLM_MISS=substitute), as with the lane's own snapshot reuse.
