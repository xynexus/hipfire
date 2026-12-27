// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire -- see LICENSE and NOTICE in the project root.

//! Stable hashing primitives shared by model identity and evidence contracts.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Lowercase hex SHA-256 of a file, streamed in 1 MiB reads.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// SHA-256 hex of a file, or the FNV fallback when it cannot be read.
pub fn file_hash(path: &Path) -> Option<String> {
    Some(sha256_file(path).unwrap_or_else(|_| stable_hash_file_fallback(path)))
}

pub fn stable_hash_file_fallback(path: &Path) -> String {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return "unavailable".to_string(),
    };
    let mut state = Fnv64::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => state.update(&buf[..n]),
            Err(_) => return "unavailable".to_string(),
        }
    }
    format!("fnv64:{:016x}", state.finish())
}

pub fn stable_hash_bytes(bytes: &[u8]) -> String {
    let mut state = Fnv64::new();
    state.update(bytes);
    format!("fnv64:{:016x}", state.finish())
}

pub fn stable_score(input: &str) -> f64 {
    let mut state = Fnv64::new();
    state.update(input.as_bytes());
    (state.finish() as f64) / (u64::MAX as f64)
}

struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_hash_bytes_is_deterministic() {
        assert_eq!(stable_hash_bytes(b"abc"), "fnv64:e71fa2190541574b");
        assert_eq!(stable_hash_bytes(b"abc"), stable_hash_bytes(b"abc"));
        assert_ne!(stable_hash_bytes(b"abc"), stable_hash_bytes(b"abcd"));
    }

    #[test]
    fn sha256_file_matches_the_known_digest() {
        let path = std::env::temp_dir().join(format!("hipfire-hash-test-{}", std::process::id()));
        std::fs::write(&path, b"abc").unwrap();
        let want = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(sha256_file(&path).unwrap(), want);
        assert_eq!(file_hash(&path).as_deref(), Some(want));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn stable_hash_file_fallback_reports_unavailable() {
        assert_eq!(
            stable_hash_file_fallback(Path::new("/definitely/not/a/hipfire/file")),
            "unavailable"
        );
    }
}
