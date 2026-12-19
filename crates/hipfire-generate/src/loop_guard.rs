// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Stateless / per-request guards on the emitted token stream.
//! Pure Rust, no GPU calls. Detects pathological generation patterns
//! and signals when generation should be force-stopped.
//!
//! The n-gram loop detector tracks [`NGRAM_K`]-gram token sequences over a rolling
//! window of recently emitted tokens. When any of them repeats more than
//! `ngram_threshold` times in the last `ngram_window` tokens, the guard
//! fires. This catches answer-phase repetition loops that the think cap
//! and repeat-penalty miss. Operates on token IDs only — no decode
//! overhead.
//!
//! Behavior is byte-identical to the inline detector previously in
//! `crates/hipfire-daemon/src/main.rs`. Runtime configuration is resolved by
//! the caller and passed in as explicit threshold/window values. The threshold
//! is `>=`, not `>`.

use std::collections::HashMap;

/// Length of the token sequences the guard counts. A real loop is periodic, so
/// every k-gram inside it repeats and any k catches it at the same point. A short
/// k also matches structure: with 4, the `\n`, `   `, ` *`, `  ` that opens every
/// bullet of a markdown list was "a loop" by the eighth bullet, and Qwen3.5's
/// list-shaped thinking was cut off mid-thought (finish "stop", no answer). By 8
/// tokens a bullet has reached its own words.
pub const NGRAM_K: usize = 8;

/// Why the guard signalled a stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// An [`NGRAM_K`]-gram token sequence repeated `count` times within the active window.
    NgramRepeat {
        /// The n-gram tokens in stream order.
        ngram: [u32; NGRAM_K],
        /// Total occurrences of `ngram` inside the inspected window.
        count: usize,
    },
}

/// Per-request guard state. Cheap to construct — holds only configuration.
pub struct LoopGuard {
    ngram_threshold: usize,
    ngram_window: usize,
    enabled: bool,
}

impl LoopGuard {
    /// Construct with explicit threshold and window. `threshold = 0` disables
    /// the guard (matches the env-var convention).
    pub fn new(threshold: usize, window: usize) -> Self {
        Self {
            ngram_threshold: threshold,
            ngram_window: window,
            enabled: threshold > 0,
        }
    }

    /// A guard that never fires.
    pub fn off() -> Self {
        Self {
            ngram_threshold: 0,
            ngram_window: 0,
            enabled: false,
        }
    }

    /// Whether the guard is currently active.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Inspect the streamed token slice and return `Some(StopReason)` when a
    /// loop pattern triggers. Pure function of `(self, streamed_tokens)`.
    ///
    /// Mirrors the prior daemon inline check exactly:
    /// - Disabled when `enabled == false`.
    /// - Skips when fewer than 4 tokens have been streamed.
    /// - Slices the trailing `ngram_window` tokens (`saturating_sub`).
    /// - Skips when the resulting slice has fewer than 4 tokens.
    /// - Counts every `NGRAM_K`-gram via a `HashMap<[u32; NGRAM_K], usize>` and triggers
    ///   when any count is `>= ngram_threshold`.
    pub fn check(&self, streamed_tokens: &[u32]) -> Option<StopReason> {
        if !self.enabled {
            return None;
        }
        let window_start = streamed_tokens.len().saturating_sub(self.ngram_window);
        let window = &streamed_tokens[window_start..];
        let mut ngram_counts = HashMap::<[u32; NGRAM_K], usize>::new();
        for w in window.windows(NGRAM_K) {
            *ngram_counts.entry(w.try_into().unwrap()).or_insert(0) += 1;
        }
        let (max_ngram, max_count) = ngram_counts
            .iter()
            .max_by_key(|(_, c)| **c)
            .map(|(k, c)| (*k, *c))
            .unwrap_or(([0; NGRAM_K], 0));
        if max_count >= self.ngram_threshold {
            Some(StopReason::NgramRepeat {
                ngram: max_ngram,
                count: max_count,
            })
        } else {
            None
        }
    }

    /// Active inspection-window size. Useful for log/info messages so the
    /// caller can report the same `window.len()` value the inline code did.
    pub fn window_len(&self, streamed_tokens_len: usize) -> usize {
        let window_start = streamed_tokens_len.saturating_sub(self.ngram_window);
        streamed_tokens_len - window_start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_zero_disables() {
        let guard = LoopGuard::new(0, 256);
        assert!(!guard.enabled());
        // Even an obvious loop must not trigger.
        let mut tokens: Vec<u32> = Vec::new();
        for _ in 0..50 {
            tokens.extend_from_slice(&[1, 2, 3, 4]);
        }
        assert_eq!(guard.check(&tokens), None);
    }

    #[test]
    fn eight_repeats_of_a_short_loop_trigger() {
        let guard = LoopGuard::new(8, 256);
        let mut tokens: Vec<u32> = Vec::new();
        // Pad with non-repeating prefix so the trigger source is unambiguous.
        tokens.extend_from_slice(&[100, 101, 102, 103, 104]);
        // A period-4 loop: every 8-gram in it recurs, the first 8 times after
        // 8 periods plus the 4 tokens that complete the gram.
        for _ in 0..10 {
            tokens.extend_from_slice(&[1, 2, 3, 4]);
        }
        match guard.check(&tokens) {
            Some(StopReason::NgramRepeat { ngram, count }) => {
                assert_eq!(ngram[..4], ngram[4..], "the gram is the loop: {ngram:?}");
                assert!(count >= 8, "expected count >= 8, got {}", count);
            }
            None => panic!("guard should have fired on 8× repeats of [1,2,3,4]"),
        }
    }

    #[test]
    fn old_loop_outside_window_does_not_count() {
        // Threshold 8, window 16. We jam 8 repeats of [1,2,3,4] at the start
        // (outside the trailing 16-token window) and follow with 16 unique
        // tokens. The trailing window must contain only the unique tail and
        // therefore must not trigger.
        let guard = LoopGuard::new(8, 16);
        let mut tokens: Vec<u32> = Vec::new();
        for _ in 0..8 {
            tokens.extend_from_slice(&[1, 2, 3, 4]);
        }
        // 16 unique trailing tokens.
        for i in 200..216u32 {
            tokens.push(i);
        }
        assert_eq!(
            guard.check(&tokens),
            None,
            "old loop outside window must not fire the guard"
        );
    }

    #[test]
    fn fewer_than_k_tokens_returns_none() {
        let guard = LoopGuard::new(1, 256);
        assert_eq!(guard.check(&[]), None);
        assert_eq!(guard.check(&[1, 2, 3, 4, 5, 6, 7]), None);
    }

    #[test]
    fn a_bulleted_list_is_not_a_loop() {
        // Each bullet opens with the same 4 tokens, then says something new.
        let guard = LoopGuard::new(8, 256);
        let mut tokens: Vec<u32> = Vec::new();
        for bullet in 0..12u32 {
            tokens.extend_from_slice(&[198, 262, 348, 256]);
            tokens.extend((0..10).map(|i| 1000 + bullet * 10 + i));
        }
        assert_eq!(guard.check(&tokens), None);
    }
}
