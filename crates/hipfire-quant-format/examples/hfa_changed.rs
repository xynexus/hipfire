//! hfa_changed <delta.hfa>: print the tensors a delta archive changes against its base.
fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: hfa_changed <delta.hfa>");
    let a = hipfire_quant_format::hfa::HfaArchive::open(std::path::Path::new(&path)).unwrap();
    for name in a.changed_tensors().unwrap() {
        println!("{name}");
    }
}
