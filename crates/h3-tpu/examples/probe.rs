//! What a PJRT plugin says about itself, and whether a client opens:
//!
//! ```text
//! cargo run -p h3-tpu --example probe -- /lib/libtpu.so
//! ```
//!
//! The API version is read before the plugin is initialized, so a plugin /
//! header mismatch shows even where there is no TPU (libtpu's initialization
//! then spends minutes on the GCE metadata server before it gives up).

use h3_tpu::pjrt::{Api, Client};

fn main() {
    let path = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("H3_TPU_PLUGIN").ok())
        .or_else(|| std::env::var("TPU_LIBRARY_PATH").ok())
        .unwrap_or_else(|| "libtpu.so".to_string());
    let api = match Api::open(&path) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let (major, minor) = api.version();
    println!("plugin   {path}");
    println!("pjrt     {major}.{minor}");
    if let Err(e) = api.initialize() {
        println!("init     failed: {e}");
        std::process::exit(1);
    }
    for a in api.attributes() {
        println!("attr     {a}");
    }
    match Client::new(api, 0) {
        Ok(c) => {
            println!(
                "client   {} ({} addressable devices)",
                c.platform,
                c.num_devices()
            );
            match c.memory() {
                Some((used, limit)) => println!(
                    "memory   {:.1} of {:.1} GiB in use on device 0",
                    used as f64 / (1u64 << 30) as f64,
                    limit as f64 / (1u64 << 30) as f64
                ),
                None => println!("memory   not reported"),
            }
        }
        Err(e) => {
            println!("client   did not open: {e}");
            std::process::exit(1);
        }
    }
}
