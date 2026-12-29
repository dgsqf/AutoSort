//! Zero-dependency OpenAI CLIP Byte-Pair Encoding (BPE) tokenizer reading `clip_tokenizer.json`.
//! Produces `(input_ids, attention_mask)` of shape `[N, 77]` (`i64`) for `clip_vit_b32_text.onnx`.

use culler_core::{CullerError, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const CLIP_CONTEXT_LENGTH: usize = 77;

pub struct ClipTokenizer {
    vocab: HashMap<String, i64>,
    bpe_ranks: HashMap<(String, String), usize>,
    bos_id: i64,
    eos_id: i64,
}

impl ClipTokenizer {
    pub fn from_file(tokenizer_json_path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(tokenizer_json_path)?;
        let root: Value = serde_json::from_str(&content)?;

        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .ok_or_else(|| CullerError::OnnxInference {
                model: "clip_tokenizer".into(),
                reason: "Missing model.vocab in clip_tokenizer.json".into(),
            })?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            if let Some(id) = id_val.as_i64() {
                vocab.insert(tok.clone(), id);
            }
        }

        let merges_arr = root
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(|m| m.as_array())
            .ok_or_else(|| CullerError::OnnxInference {
                model: "clip_tokenizer".into(),
                reason: "Missing model.merges in clip_tokenizer.json".into(),
            })?;

        let mut bpe_ranks = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                let mut parts = s.splitn(2, ' ');
                if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                    bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(arr) = entry.as_array() {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let bos_id = vocab.get("<|startoftext|>").copied().unwrap_or(49406);
        let eos_id = vocab.get("<|endoftext|>").copied().unwrap_or(49407);

        Ok(Self {
            vocab,
            bpe_ranks,
            bos_id,
            eos_id,
        })
    }

    /// Encodes a batch of English text prompts into `(input_ids, attention_mask)`,
    /// each flattened `[prompts.len() * 77]` in row-major order.
    pub fn encode_batch(&self, prompts: &[&str]) -> (Vec<i64>, Vec<i64>) {
        let n = prompts.len();
        let mut input_ids = vec![self.eos_id; n * CLIP_CONTEXT_LENGTH];
        let mut attention_mask = vec![0_i64; n * CLIP_CONTEXT_LENGTH];

        for (row, prompt) in prompts.iter().enumerate() {
            let mut ids = Vec::with_capacity(CLIP_CONTEXT_LENGTH);
            ids.push(self.bos_id);

            for word in split_clip_words(prompt) {
                for bpe_tok in self.bpe_encode_word(&word) {
                    if let Some(&id) = self.vocab.get(&bpe_tok) {
                        ids.push(id);
                    }
                }
            }

            if ids.len() >= CLIP_CONTEXT_LENGTH {
                ids.truncate(CLIP_CONTEXT_LENGTH - 1);
                ids.push(self.eos_id);
            } else {
                ids.push(self.eos_id);
            }

            let row_offset = row * CLIP_CONTEXT_LENGTH;
            for (col, &id) in ids.iter().enumerate() {
                input_ids[row_offset + col] = id;
                attention_mask[row_offset + col] = 1;
            }
        }

        (input_ids, attention_mask)
    }

    fn bpe_encode_word(&self, word: &str) -> Vec<String> {
        let chars: Vec<char> = word.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }

        let mut symbols: Vec<String> = Vec::with_capacity(chars.len());
        for (idx, &ch) in chars.iter().enumerate() {
            if idx + 1 == chars.len() {
                symbols.push(format!("{ch}</w>"));
            } else {
                symbols.push(ch.to_string());
            }
        }

        while symbols.len() > 1 {
            let mut best_pair: Option<(usize, (String, String))> = None;
            for pair in symbols.windows(2) {
                let candidate = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&candidate) {
                    if best_pair.as_ref().map(|(r, _)| rank < *r).unwrap_or(true) {
                        best_pair = Some((rank, candidate));
                    }
                }
            }

            let Some((_, (first, second))) = best_pair else {
                break;
            };

            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0usize;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                    merged.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
        }

        symbols
    }
}

fn split_clip_words(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch);
        } else {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | '-') {
                tokens.push(ch.to_string());
            }
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}
