// SPDX-License-Identifier: Apache-2.0
//! Pull a subset of tensors out of an `.hfa` into ONE safetensors file, payloads
//! verbatim, without restoring the archive.
//!
//!     hfa_extract <archive.hfa> <out.safetensors> --list <substr>
//!     hfa_extract <archive.hfa> <out> --file <archive-relative path>
//!     hfa_extract <archive.hfa> <out.safetensors> <prefix> [<prefix>...]
//!
//! `--list` prints matching names, shapes and dtypes and writes nothing.
use hipfire_quant_format::hfa::HfaArchive;
use std::io::Write;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!(
            "usage: hfa_extract <archive.hfa> <out.safetensors> (--list <substr> | <prefix>...)"
        );
        std::process::exit(2);
    }
    let hfa = HfaArchive::open(Path::new(&a[1])).expect("open archive");
    if a[3] == "--file" {
        std::fs::write(&a[2], hfa.read_small_file(&a[4]).expect("read file")).expect("write");
        return;
    }
    let index = hfa.tensor_index().expect("index");
    let mut names: Vec<&String> = index.keys().collect();
    names.sort();
    if a[3] == "--list" {
        let pat = a.get(4).map(String::as_str).unwrap_or("");
        for n in names.iter().filter(|n| n.contains(pat)) {
            let hdr = hfa.shard_header(&index[*n]).expect("header");
            println!("{n} {}", hdr[n.as_str()]);
        }
        return;
    }
    let pre = &a[3..];
    let pick: Vec<&String> = names
        .into_iter()
        .filter(|n| pre.iter().any(|p| n.starts_with(p.as_str())))
        .collect();
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    let mut blobs = Vec::new();
    for n in &pick {
        let (bytes, dtype, shape) = hfa.tensor_bytes(&index[*n], n).expect("tensor");
        let len = bytes.len() as u64;
        header.insert(
            n.to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + len]}),
        );
        off += len;
        blobs.push(bytes);
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[2]).expect("create"));
    f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&h).unwrap();
    for b in blobs {
        f.write_all(&b).unwrap();
    }
    println!(
        "{} tensors, {:.2} GB -> {}",
        pick.len(),
        off as f64 / 1e9,
        a[2]
    );
}
