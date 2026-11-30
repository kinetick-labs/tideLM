//! Thinking-budget and answer-reserve limits (TensorFold's `--thinking-budget` /
//! `--thinking-reserve`): a pure token-stream state machine, used by the scheduler.
//!
//! When the think block is still open and the next token would be the budget-th, that token
//! is replaced by `think_close[0]` and the rest of `think_close` is forced, one token a
//! step, so each lands in the KV the usual way. A natural `think_end` before the budget is
//! left alone. After the close, `answer_max` (when set) limits tokens past `think_end`;
//! `max_tokens` still limits the whole reply.

/// Per-request thinking / answer limits, mutated as tokens are emitted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ThinkCtrl {
    /// Most reasoning tokens before the close is forced (0: no budget).
    pub budget: usize,
    /// The forced close: typically encode("\n") + [think_end] + encode("\n\n").
    pub close: Vec<u32>,
    pub think_end: Option<u32>,
    /// Reply tokens after `think_end` at most (0: no separate answer limit).
    pub answer_max: usize,
    /// The think block is still open (waiting for a natural close or the budget).
    pub open: bool,
    /// Index in the reply at which the answer starts (the token after `think_end`).
    pub answer_from: Option<usize>,
    /// Remaining forced tokens, emitted one per decode step after a budget cut.
    pub force: Vec<u32>,
}

impl ThinkCtrl {
    /// `open` when a budget can fire or a reserve needs to see `think_end`.
    pub fn new(budget: usize, close: Vec<u32>, think_end: Option<u32>, answer_max: usize) -> Self {
        let can_close = budget > 0 && !close.is_empty();
        let can_limit_answer = answer_max > 0 && think_end.is_some();
        Self {
            budget,
            close,
            think_end,
            answer_max,
            open: can_close || can_limit_answer,
            answer_from: None,
            force: Vec::new(),
        }
    }

    pub fn inactive() -> Self {
        Self::default()
    }

    pub fn forcing(&self) -> bool {
        !self.force.is_empty()
    }

    /// The next token would be the budget-th while the block is still open.
    pub fn cuts_next(&self, already: usize) -> bool {
        self.open
            && self.budget > 0
            && !self.close.is_empty()
            && already + 1 >= self.budget
            && self.force.is_empty()
    }

    /// How many tokens this step may emit before a cut, an answer limit, or `max_tokens`.
    pub fn draft_room(&self, already: usize, max_tokens: usize) -> usize {
        if self.forcing() {
            return 1;
        }
        let mut room = max_tokens.saturating_sub(already);
        if self.open && self.budget > 0 && !self.close.is_empty() {
            room = room.min(self.budget.saturating_sub(already));
        }
        if let (Some(from), am) = (self.answer_from, self.answer_max) {
            if am > 0 {
                room = room.min(am.saturating_sub(already.saturating_sub(from)));
            }
        }
        room
    }

    pub fn pop_force(&mut self) -> Option<u32> {
        if self.force.is_empty() {
            None
        } else {
            Some(self.force.remove(0))
        }
    }

    /// Rewrite `emitted` for a burst that starts at reply index `already`.
    /// Returns true if the reply should end with `Finish::Length` after this burst.
    pub fn apply(&mut self, already: usize, emitted: &mut Vec<u32>, max_tokens: usize) -> bool {
        let room = max_tokens.saturating_sub(already);
        if emitted.len() > room {
            emitted.truncate(room);
        }
        let mut i = 0;
        while i < emitted.len() {
            let pos = already + i;
            let t = emitted[i];
            if self.answer_from.is_none() && self.think_end == Some(t) {
                self.open = false;
                self.answer_from = Some(pos + 1);
                // a natural close: do not force. a forced close still emits the trailing tokens.
                if !self.forcing()
                    && i + 1 < emitted.len()
                    && !self.force.iter().any(|&x| x == emitted[i + 1])
                {
                    // nothing else
                }
                i += 1;
                continue;
            }
            if self.open && self.budget > 0 && !self.close.is_empty() && pos + 1 >= self.budget {
                emitted.truncate(i);
                emitted.push(self.close[0]);
                self.force = self.close[1..].to_vec();
                self.open = false;
                if self.think_end == Some(self.close[0]) {
                    self.answer_from = Some(already + emitted.len());
                }
                if emitted.len() > room {
                    emitted.truncate(room);
                    self.force.clear();
                }
                break;
            }
            if let (Some(from), am) = (self.answer_from, self.answer_max) {
                if am > 0 && pos + 1 > from + am {
                    emitted.truncate(i);
                    return true;
                }
            }
            i += 1;
        }
        if emitted.len() > room {
            emitted.truncate(room);
        }
        let total = already + emitted.len();
        if total >= max_tokens {
            self.force.clear();
            return true;
        }
        if let (Some(from), am) = (self.answer_from, self.answer_max) {
            if am > 0 && total.saturating_sub(from) >= am {
                self.force.clear();
                return true;
            }
        }
        false
    }
}

/// The thinking reserve: keep `max_tokens` for the answer, add `reserve` to the total
/// reply limit, capped by `room` (context left after the prompt).
pub fn apply_reserve(
    max_tokens: usize,
    reserve: usize,
    room: usize,
    think_end: Option<u32>,
) -> (usize, usize) {
    if reserve == 0 || think_end.is_none() {
        return (max_tokens, 0);
    }
    let total = max_tokens.saturating_add(reserve).min(room).max(max_tokens);
    (total, max_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    // close = [newline, think_end, blank]
    const NL: u32 = 10;
    const END: u32 = 99;
    const BLANK: u32 = 11;
    const CLOSE: [u32; 3] = [NL, END, BLANK];

    fn ctrl(budget: usize, answer_max: usize) -> ThinkCtrl {
        ThinkCtrl::new(budget, CLOSE.to_vec(), Some(END), answer_max)
    }

    fn collect(c: &mut ThinkCtrl, tokens: &[u32], max_tokens: usize) -> (Vec<u32>, bool) {
        let mut out = Vec::new();
        let mut ended = false;
        // emit as the scheduler does: at a cut, one token of close, then forced tokens one at a time
        let mut src = tokens.iter().copied().peekable();
        while out.len() < max_tokens {
            let already = out.len();
            let mut emitted = if let Some(t) = c.pop_force() {
                vec![t]
            } else if let Some(t) = src.next() {
                vec![t]
            } else if c.forcing() {
                vec![c.pop_force().unwrap()]
            } else {
                break;
            };
            ended = c.apply(already, &mut emitted, max_tokens);
            out.extend_from_slice(&emitted);
            if ended {
                break;
            }
            // after a cut, apply queued the rest; next loop pops them
            if src.peek().is_none() && !c.forcing() {
                break;
            }
        }
        (out, ended)
    }

    #[test]
    fn off_is_a_no_op() {
        let mut c = ThinkCtrl::inactive();
        let mut em = vec![1, 2, 3];
        assert!(!c.apply(0, &mut em, 8));
        assert_eq!(em, vec![1, 2, 3]);
        assert!(!c.cuts_next(0) && !c.forcing());
        assert_eq!(c.draft_room(0, 8), 8);
    }

    #[test]
    fn budget_replaces_the_nth_token_and_forces_the_close() {
        let mut c = ctrl(4, 0);
        assert!(c.cuts_next(3));
        assert_eq!(c.draft_room(0, 32), 4);
        let (out, ended) = collect(&mut c, &[1, 2, 3, 4, 5, 6, 7], 32);
        assert!(!ended);
        assert_eq!(out, vec![1, 2, 3, NL, END, BLANK, 5, 6, 7]);
        assert_eq!(c.answer_from, Some(5)); // after END
        assert!(!c.open && !c.forcing());
    }

    #[test]
    fn a_natural_close_before_the_budget_is_left_alone() {
        let mut c = ctrl(8, 0);
        let (out, ended) = collect(&mut c, &[1, 2, END, 4, 5], 32);
        assert!(!ended);
        assert_eq!(out, vec![1, 2, END, 4, 5]);
        assert_eq!(c.answer_from, Some(3));
        assert!(!c.open && c.force.is_empty());
    }

    #[test]
    fn a_natural_close_on_the_budget_th_token_is_left_alone() {
        let mut c = ctrl(3, 0);
        let (out, _) = collect(&mut c, &[1, 2, END, 4], 32);
        assert_eq!(out, vec![1, 2, END, 4]);
        assert_eq!(c.answer_from, Some(3));
        assert!(c.force.is_empty());
    }

    #[test]
    fn answer_max_stops_after_the_quota() {
        let mut c = ctrl(0, 2); // reserve-only: no budget, answer_max 2
        assert!(c.open);
        let (out, ended) = collect(&mut c, &[1, 2, END, 4, 5, 6], 32);
        assert!(ended);
        assert_eq!(out, vec![1, 2, END, 4, 5]); // two answer tokens
        assert_eq!(c.answer_from, Some(3));
    }

    #[test]
    fn a_short_reasoning_leaves_the_full_answer_quota() {
        // reserve 8, max_tokens (answer) 3, total 11: reasoning of 2 leaves 3 answer tokens
        let mut c = ctrl(0, 3);
        let (out, ended) = collect(&mut c, &[1, END, 10, 11, 12, 13], 11);
        assert!(ended);
        assert_eq!(out, vec![1, END, 10, 11, 12]);
    }

    #[test]
    fn a_long_reasoning_counts_against_the_total_limit() {
        // answer_max 5, total max_tokens 6: 5 reasoning tokens + END leave no answer
        let mut c = ctrl(0, 5);
        let (out, ended) = collect(&mut c, &[1, 2, 3, 4, 5, END, 7], 6);
        assert!(ended);
        assert_eq!(out, vec![1, 2, 3, 4, 5, END]);
    }

    #[test]
    fn apply_reserve_extends_the_total_and_keeps_the_answer_quota() {
        assert_eq!(apply_reserve(384, 1024, 10000, Some(END)), (1408, 384));
        assert_eq!(apply_reserve(384, 1024, 400, Some(END)), (400, 384));
        assert_eq!(apply_reserve(384, 0, 10000, Some(END)), (384, 0));
        assert_eq!(apply_reserve(384, 1024, 10000, None), (384, 0));
        // room smaller than max_tokens: do not shrink the already-fitted limit
        assert_eq!(apply_reserve(384, 1024, 100, Some(END)), (384, 384));
    }

    #[test]
    fn a_budget_cut_truncates_to_max_tokens() {
        let mut c = ctrl(4, 0);
        let (out, ended) = collect(&mut c, &[1, 2, 3, 4, 5], 5);
        assert!(ended);
        // 1,2,3 + NL + END (BLANK does not fit); no answer
        assert_eq!(out, vec![1, 2, 3, NL, END]);
        assert_eq!(c.answer_from, Some(5));
    }
}
