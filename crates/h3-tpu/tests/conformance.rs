//! Every op and the tiny models against the CPU reference
//! (`h3_model::check::run_all`), through whatever executes StableHLO here:
//!
//! ```text
//! # a TPU VM (libtpu.so), bf16 activations:
//! H3_TPU_PLUGIN=/lib/libtpu.so cargo test -p h3-tpu --release
//! # anywhere, on jaxlib's XLA CPU client (pip install jax), f32:
//! H3_TPU_BRIDGE="python3 scripts/tpu/xla_bridge.py" cargo test -p h3-tpu --release
//! ```
//!
//! With neither set the backend does not open and the test skips.

use h3_core::Backend;

fn open() -> Option<h3_tpu::Tpu> {
    if std::env::var("H3_TPU_BRIDGE").is_err()
        && std::env::var("H3_TPU_PLUGIN").is_err()
        && std::env::var("TPU_LIBRARY_PATH").is_err()
    {
        eprintln!("skipping: set H3_TPU_PLUGIN or H3_TPU_BRIDGE");
        return None;
    }
    match h3_tpu::Tpu::new() {
        Ok(b) => Some(b),
        Err(e) => panic!("the TPU backend was asked for and did not open: {e}"),
    }
}

/// f32 activations: the lowering itself, at the reference's tolerance. bf16
/// activations (a TPU's default) round every stored value to ~3 digits, the
/// CUDA backend's band.
fn tolerance(be: &h3_tpu::Tpu) -> f32 {
    if be.name().contains("bf16") {
        3e-2
    } else {
        2e-3
    }
}

#[test]
fn tpu_matches_cpu_reference() {
    let Some(be) = open() else { return };
    eprintln!("{}", be.name());
    let tol = tolerance(&be);
    let results = if std::env::var("H3_TPU_OPS_ONLY").is_ok() {
        h3_model::check::run_ops(&be, tol)
    } else {
        h3_model::check::run_all(&be, tol)
    };
    let mut bad = Vec::new();
    for r in &results {
        eprintln!(
            "{:<56} rel {:.2e} {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
        if !r.ok {
            bad.push(r.name.clone());
        }
    }
    let (n, secs) = be.compile_stats();
    eprintln!(
        "{} checks, {n} programs compiled in {secs:.1} s; host reference ops: {:?}",
        results.len(),
        be.host_ops()
    );
    assert!(bad.is_empty(), "failed: {bad:?}");
}
