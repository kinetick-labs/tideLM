//! Mistral Tekken v15 BPE tokenizer and chat template (NemoChonk / Mistral 5).
//!
//! Loads `tekken.json` directly:
//! - Special tokens: IDs `0..num_special_tokens` (default 1000)
//! - BPE vocab: IDs `num_special_tokens..vocab_size`, base64-encoded raw bytes
//! - Pre-tokenizer regex: `config.pattern` executed via `tokenizers`'s Oniguruma (`onig`) Split

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{PreTokenizedString, PreTokenizer, SplitDelimiterBehavior};

use crate::Error;

pub const TOK_BOS: u32 = 1;           // <s>
pub const TOK_EOS: u32 = 2;           // </s>
pub const TOK_INST: u32 = 3;          // [INST]
pub const TOK_INST_END: u32 = 4;      // [/INST]
pub const TOK_AVAIL_TOOLS: u32 = 5;   // [AVAILABLE_TOOLS]
pub const TOK_AVAIL_TOOLS_END: u32 = 6; // [/AVAILABLE_TOOLS]
pub const TOK_TOOL_RES: u32 = 7;      // [TOOL_RESULTS]
pub const TOK_TOOL_RES_END: u32 = 8;  // [/TOOL_RESULTS]
pub const TOK_TOOL_CALLS: u32 = 9;    // [TOOL_CALLS]
pub const TOK_IMG: u32 = 10;          // [IMG]
pub const TOK_IMG_BREAK: u32 = 12;    // [IMG_BREAK]
pub const TOK_IMG_END: u32 = 13;      // [IMG_END]
pub const TOK_SYS: u32 = 17;          // [SYSTEM_PROMPT]
pub const TOK_SYS_END: u32 = 18;      // [/SYSTEM_PROMPT]
pub const TOK_ARGS: u32 = 32;         // [ARGS]
pub const TOK_THINK: u32 = 34;        // [THINK]
pub const TOK_THINK_END: u32 = 35;    // [/THINK]
pub const TOK_MODEL_SETTINGS: u32 = 36; // [MODEL_SETTINGS]
pub const TOK_MODEL_SETTINGS_END: u32 = 37; // [/MODEL_SETTINGS]

pub struct TekkenTokenizer {
    pub num_special: u32,
    pub vocab_size: usize,
    splitter: Split,
    /// BPE token bytes -> rank (token_id = rank + num_special)
    encoder: HashMap<Vec<u8>, u32>,
    /// rank -> raw bytes
    decoder: Vec<Vec<u8>>,
    /// special token id -> (token_str, is_control)
    specials: Vec<(String, bool)>,
}

fn decode_b64(s: &str) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte {b}").into()),
        };
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

impl TekkenTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self, Error> {
        let path = model_dir.join("tekken.json");
        let raw: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let cfg = &raw["config"];
        let pattern = cfg["pattern"]
            .as_str()
            .ok_or("tekken.json: missing config.pattern")?;
        let num_special = cfg["default_num_special_tokens"].as_u64().unwrap_or(1000) as u32;
        let vocab_size = cfg["default_vocab_size"].as_u64().unwrap_or(262144) as usize;

        let splitter = Split::new(
            SplitPattern::Regex(pattern.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )?;

        let mut specials = vec![(String::new(), true); num_special as usize];
        if let Some(arr) = raw["special_tokens"].as_array() {
            for item in arr {
                let rank = item["rank"].as_u64().unwrap_or(u64::MAX) as usize;
                if rank < specials.len() {
                    let s = item["token_str"].as_str().unwrap_or("").to_string();
                    let ctrl = item["is_control"].as_bool().unwrap_or(true);
                    specials[rank] = (s, ctrl);
                }
            }
        }

        let vocab_arr = raw["vocab"].as_array().ok_or("tekken.json: missing vocab array")?;
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); vocab_arr.len()];
        let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_arr.len());
        for item in vocab_arr {
            let rank = item["rank"].as_u64().ok_or("tekken.json: vocab item missing rank")? as usize;
            let b64 = item["token_bytes"].as_str().ok_or("tekken.json: vocab item missing token_bytes")?;
            let bytes = decode_b64(b64)?;
            if rank < decoder.len() {
                decoder[rank] = bytes.clone();
            }
            encoder.insert(bytes, rank as u32);
        }

        Ok(Self { num_special, vocab_size, splitter, encoder, decoder, specials })
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank + self.num_special);
            return;
        }
        if piece.len() == 1 {
            out.push(piece[0] as u32 + self.num_special);
            return;
        }
        // Standard tiktoken byte-pair merge: parts[i] = (start_byte_idx, rank_of_merged_pair_with_next)
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            parts.push((i, u32::MAX));
        }
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 >= parts.len() {
                return u32::MAX;
            }
            let slice = &piece[parts[i].0..parts[i + 2].0];
            self.encoder.get(slice).copied().unwrap_or(u32::MAX)
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts.iter().enumerate().take(parts.len() - 2) {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1]
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(rank + self.num_special);
            } else {
                for &b in slice {
                    out.push(b as u32 + self.num_special);
                }
            }
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut pts = PreTokenizedString::from(text);
        self.splitter.pre_tokenize(&mut pts)?;
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        for (s, _, _) in pts.get_splits(tokenizers::OffsetReferential::Original, tokenizers::OffsetType::Byte) {
            self.bpe_encode_piece(s.as_bytes(), &mut out);
        }
        Ok(out)
    }

    pub fn decode_token_bytes(&self, id: u32, skip_special: bool) -> &[u8] {
        if id < self.num_special {
            if skip_special {
                return &[];
            }
            let (ref s, is_ctrl) = self.specials[id as usize];
            if is_ctrl { &[] } else { s.as_bytes() }
        } else {
            let r = (id - self.num_special) as usize;
            self.decoder.get(r).map(|v| v.as_slice()).unwrap_or(&[])
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.decode_token_bytes(id, skip_special));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental UTF-8 detokenizer for streaming SSE chunks without splitting multi-byte chars.
#[derive(Default)]
pub struct TekkenStreamDecoder {
    pending: Vec<u8>,
}

impl TekkenStreamDecoder {
    pub fn push(&mut self, tok: &TekkenTokenizer, id: u32) -> String {
        self.pending.extend_from_slice(tok.decode_token_bytes(id, true));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let mut out = String::new();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap_or(""));
                    self.pending.drain(..valid);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('�');
                    self.pending.drain(..err_len);
                }
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
