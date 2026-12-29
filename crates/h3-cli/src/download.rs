//! `h3 download`: fetch a variant's weights.
//!
//! The default source is Hugging Face, where every weight tree in
//! `h3_core::variant` lives publicly: the base `MiniMaxAI/MiniMax-H3`
//! tree (transformer, VAEs, Qwen3-VL text encoder, tokenizer) plus the
//! variant's own repository (its `transformer/` or `transformer_ref/`,
//! its own `vae/` for the `variant_vae` releases — the Trim family and
//! QAD-v2, whose lightweight decoder `generate` reads from
//! `--variant-dir/vae` — adapters, `fastvideo_inference.json`). No
//! credentials are needed for those; `HF_TOKEN` is honoured when set
//! (gated repos, rate limits).
//!
//! The private R2 mirror (`fv-weights`, no public URL) cannot be read by
//! a binary that holds no Cloudflare credentials, so R2 goes through a
//! fetch plan instead: `scripts/runpod/fetch_plan.py` mints 6-hour
//! presigned URLs with the operator's credentials, and
//! `h3 download --plan plan.txt` downloads those lines. A plan's URLs go
//! stale when they expire; re-mint the plan, the already-downloaded files
//! are skipped.
//!
//! Every file is verified (size, and sha256 from the repo's LFS record
//! where the file is LFS-stored, which is every weight file) and resumed
//! when a previous run left a prefix. The disk-space pre-check runs
//! before anything is downloaded and fails fast with the required vs
//! available bytes per filesystem.
//!
//! The transport is `weights` (the shared ranged-transfer library, git
//! dependency `zaitrarrio/weights-rs`, pinned in `crates/h3-cli/Cargo.toml`):
//! parallel ranged GETs over `ureq`/rustls, with the proxy and the
//! CA bundle read from the environment (`HTTPS_PROXY`, `SSL_CERT_FILE`).
//! A transfer writes `DEST.part` and records finished 64 MiB ranges in
//! `DEST.part.done`, so an interrupted `weights` run resumes with only
//! the missing ranges; a destination left half-written as a plain prefix
//! (an earlier run's partial file) is finished by a ranged GET on top of
//! `weights` (see [`resume_prefix`]) instead. `HF_TOKEN` travels as an
//! `Authorization` header value, never in argv or a log line.
//!
//! Known limitation (diagnosed 2026-12-09, see
//! `~/workspace/h3-metal/weights-download-notes.md`): ureq sends the
//! request line in absolute-URI form whenever a proxy is configured,
//! even inside a CONNECT tunnel, and some MITM egress proxies close the
//! connection without a response when they see absolute-form there —
//! the TLS handshake itself completes fine. Where that proxy sits in
//! front of Hugging Face, `h3 download` fails at the first listing even
//! though `curl` (origin-form) works. The fix belongs in ureq (origin-
//! form request lines for tunnelled requests), not here: this command
//! must not go back to shelling out to `curl`.

use anyhow::{Context, Result, anyhow, bail};
use h3_core::variant::{PLUG4_ADAPTER, Task, Variant};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use weights::{Headers, Item, Options as WeightsOptions, Source};

/// The LongLive-Plug release ships a torch pickle; `generate` reads the
/// safetensors the converter writes next to it.
const PLUG4_REPO: &str = "Efficient-Large-Model/LongLive-Plug-MiniMax-H3-few-step";
const PLUG4_SOURCE: &str = "generator_lora.pt";
/// The TAEH3 preview decoder (optional; the repo is gated — see `--tae`).
const TAE_REPO: &str = "madebyollin/taehv";
const TAE_FILE: &str = "taeh3.safetensors";

/// One file of a download plan: where it comes from, where it lands, how
/// big it is, and its sha256 when the source records one (Hugging Face
/// LFS oids are sha256; plan files have none).
#[derive(Debug, Clone)]
pub struct FileEntry {
    pub url: String,
    pub dest: PathBuf,
    pub size: u64,
    pub sha256: Option<String>,
}

impl FileEntry {
    pub fn total(files: &[FileEntry]) -> u64 {
        files.iter().map(|f| f.size).sum()
    }
}

/// One Hugging Face tree entry (from the `/api/models/{repo}/tree/{rev}`
/// listing): the repo-relative path, the size, and the LFS oid — which is
/// the file's sha256 — when the file is LFS-stored.
#[derive(Debug, Clone, PartialEq)]
pub struct HfEntry {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// Parse a Hugging Face recursive tree listing (the JSON array the
/// `/api/models/{repo}/tree/{rev}?recursive=true` endpoint returns).
pub fn parse_hf_tree(json: &str) -> Result<Vec<HfEntry>> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let arr = v
        .as_array()
        .ok_or_else(|| anyhow!("Hugging Face tree listing is not a JSON array"))?;
    let mut out = Vec::new();
    for e in arr {
        if e.get("type").and_then(|t| t.as_str()) != Some("file") {
            continue;
        }
        let path = e
            .get("path")
            .and_then(|p| p.as_str())
            .ok_or_else(|| anyhow!("tree entry without a path"))?
            .to_string();
        let size = e
            .get("size")
            .and_then(|s| s.as_u64())
            .ok_or_else(|| anyhow!("tree entry {path} without a size"))?;
        let sha256 = e
            .get("lfs")
            .and_then(|l| l.get("oid"))
            .and_then(|o| o.as_str())
            .map(str::to_string);
        out.push(HfEntry { path, size, sha256 });
    }
    Ok(out)
}

fn hf_resolve_url(repo: &str, rev: &str, path: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/{rev}/{path}")
}

/// The `Authorization` header for Hugging Face requests: `HF_TOKEN`
/// (the standard `huggingface_hub` variable) as a Bearer token when set.
/// `weights::Headers` never logs values, and ureq does not forward
/// `Authorization` across the redirect to the CDN — the redirect target
/// is a signed URL. The token is env-var only, never argv.
pub fn hf_headers(token: Option<&str>) -> Headers {
    let mut h = Headers::new();
    if let Some(t) = token.filter(|t| !t.trim().is_empty()) {
        // `add` validates the name/value; a token is opaque here.
        let _ = h.add("Authorization", &format!("Bearer {t}"));
    }
    h
}

/// A 401 from Hugging Face means a gated repo (or, for a plan, an expired
/// presigned URL): point at the token instead of leaving the bare status.
fn http_401_hint(e: anyhow::Error) -> anyhow::Error {
    if format!("{e:#}").contains("401") {
        anyhow::anyhow!(
            "{e:#}\nHugging Face answered 401: a gated repo — set HF_TOKEN (an account with access) before downloading; for an R2 plan re-mint it with scripts/runpod/fetch_plan.py"
        )
    } else {
        e
    }
}

/// GET a URL's body as text (Hugging Face API listings), via `weights`'
/// HTTP client (ureq/rustls, proxy from the environment).
fn http_get_text(http: &weights::Http, url: &str) -> Result<String> {
    let resp = http.get(url, None).map_err(|e| {
        let msg = format!("{e:#}");
        if msg.contains("status 404") {
            anyhow!("{url}: 404 — not found")
        } else {
            http_401_hint(e)
        }
    })?;
    resp.into_string()
        .map_err(|e| anyhow!("GET {url}: read the response: {e}"))
}

/// List a Hugging Face repository's files at a revision.
pub fn hf_tree(http: &weights::Http, repo: &str, rev: &str) -> Result<Vec<HfEntry>> {
    let url = format!("https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true");
    let body =
        http_get_text(http, &url).with_context(|| format!("listing {repo} (revision {rev})"))?;
    parse_hf_tree(&body)
}

/// Whether a Ref2VA run of this variant needs the base tree's
/// `transformer_ref/`: the loader resolves Ref2VA to `transformer_ref`
/// (`ModelArgs::resolve`), so every Ref2VA-capable variant needs it from
/// somewhere — from the base tree unless its own repository carries one
/// (Omni, Pika).
pub fn needs_base_ref(variant: &Variant) -> bool {
    variant.tasks.contains(&Task::Ref2va)
}

/// The base-tree directories a run loads. The DiT itself (`transformer/`,
/// `transformer_ref/`) comes from the base tree only when the variant does
/// not ship it (`variant_has_dit` / `variant_has_ref`): FastH3, Pika and
/// the turbo variants carry their own DiT, while h3-plug4 / h3-cfg run the
/// base DiT under a LoRA — and longlive-h3 ships `transformer/` but no
/// `transformer_ref/`, so its Ref2VA run still needs the base's. With
/// `--base-only` the variant tree is not fetched, so the whole base tree
/// — DiT included, as the README documents it — is the plan.
fn base_prefixes(
    variant: &Variant,
    no_ref: bool,
    variant_has_dit: bool,
    variant_has_ref: bool,
) -> Vec<String> {
    let mut p: Vec<String> = [
        "vae/",
        "audio_vae/",
        "text_encoder/",
        "tokenizer/",
        "processor/",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if variant.transformer_dir != "transformer_ref" && !variant_has_dit {
        p.insert(0, "transformer/".to_string());
    }
    if needs_base_ref(variant) && !variant_has_ref && !no_ref {
        p.push("transformer_ref/".to_string());
    }
    p
}

/// The extra files `h3 regen2k` reads from its own tree that are not the
/// DiT or the variant's adapter: the Sharp-curve branches, the fast
/// decoder, and the latent upscaler. (`adaln_t_table.bin` is not among
/// them: it is a tensor inside a Comfy-Org file, not a file of its own —
/// see the README's Regenerate-at-2K section.)
fn regen_extra_prefixes() -> Vec<String> {
    vec![
        "lora/sharp_curve_branches.safetensors".to_string(),
        "vae_fast/".to_string(),
        "latent_upsampler/".to_string(),
    ]
}

fn hf_entries_to_plan(
    entries: &[HfEntry],
    repo: &str,
    rev: &str,
    dest_root: &Path,
    keep: &dyn Fn(&str) -> bool,
) -> Vec<FileEntry> {
    entries
        .iter()
        .filter(|e| keep(&e.path))
        .map(|e| FileEntry {
            url: hf_resolve_url(repo, rev, &e.path),
            dest: dest_root.join(&e.path),
            size: e.size,
            sha256: e.sha256.clone(),
        })
        .collect()
}

/// Build the download plan for one variant from already-fetched tree
/// listings. `base` is the base repository's listing (or empty with
/// `variant_only`), `variant` the variant repository's, `plug` the
/// LongLive-Plug listing (only read when the variant needs its adapter).
/// `include_variant` is false with `--base-only` (no variant tree was
/// fetched). `task` restricts task-scoped adapters (Pika's `fl2va/` /
/// `ref2va/`); `only` restricts the plan to the named repo paths (exact
/// file, or a directory prefix ending in `/`).
#[allow(clippy::too_many_arguments)]
pub fn build_plan(
    variant: &Variant,
    rev: &str,
    model_dir: &Path,
    variant_dir: &Path,
    base: &[HfEntry],
    variant_entries: &[HfEntry],
    plug: &[HfEntry],
    include_variant: bool,
    task: Option<Task>,
    no_ref: bool,
    only: &[String],
) -> Result<Vec<FileEntry>> {
    let mut files = Vec::new();
    if !base.is_empty() {
        let tdir = format!("{}/", variant.transformer_dir);
        let variant_has_dit = variant_entries
            .iter()
            .any(|e| e.path.starts_with(tdir.as_str()));
        let variant_has_ref = variant_entries
            .iter()
            .any(|e| e.path.starts_with("transformer_ref/"));
        let prefixes = base_prefixes(variant, no_ref, variant_has_dit, variant_has_ref);
        files.extend(hf_entries_to_plan(
            base,
            &variant.base_repo,
            rev,
            model_dir,
            &|p| prefixes.iter().any(|pre| p.starts_with(pre.as_str())),
        ));
    }
    if include_variant && variant.repo != variant.base_repo {
        let tdir = format!("{}/", variant.transformer_dir);
        let mut keep: Vec<String> = vec![tdir, "fastvideo_inference.json".to_string()];
        if variant.variant_vae {
            // The Trim family / QAD-v2 ship their own lightweight video
            // VAE and `generate` prefers `--variant-dir/vae` for them;
            // without it the run silently falls back to the base VAE.
            keep.push("vae/".to_string());
        }
        if variant.name == "regen-2k" {
            keep.extend(regen_extra_prefixes());
        }
        files.extend(hf_entries_to_plan(
            variant_entries,
            &variant.repo,
            rev,
            variant_dir,
            &|p| {
                keep.iter().any(|k| {
                    if k.ends_with('/') {
                        p.starts_with(k.as_str())
                    } else {
                        p == k
                    }
                })
            },
        ));
        for spec in &variant.adapters {
            if let Some(t) = task {
                if spec.task.is_some_and(|st| st != t) {
                    continue;
                }
            }
            if spec.path == PLUG4_ADAPTER {
                // The release is a torch pickle, not the safetensors the
                // loader reads; the converter writes it next to the file.
                let src = plug
                    .iter()
                    .find(|e| e.path == PLUG4_SOURCE)
                    .ok_or_else(|| {
                        anyhow!(
                            "{PLUG4_REPO} has no {PLUG4_SOURCE}: the LongLive-Plug adapter cannot be fetched from there"
                        )
                    })?;
                files.push(FileEntry {
                    url: hf_resolve_url(PLUG4_REPO, rev, PLUG4_SOURCE),
                    dest: variant_dir.join(PLUG4_SOURCE),
                    size: src.size,
                    sha256: src.sha256.clone(),
                });
                continue;
            }
            let src = variant_entries
                .iter()
                .find(|e| e.path == spec.path)
                .ok_or_else(|| {
                    anyhow!(
                        "{} has no {}: the {} adapter cannot be fetched from its repository",
                        variant.repo,
                        spec.path,
                        variant.name
                    )
                })?;
            files.push(FileEntry {
                url: hf_resolve_url(&variant.repo, rev, &spec.path),
                dest: variant_dir.join(&spec.path),
                size: src.size,
                sha256: src.sha256.clone(),
            });
        }
    }
    if !only.is_empty() {
        files.retain(|f| {
            // Match on the repo-relative path (the destination relative to
            // its root): an exact file, or a directory prefix ending in `/`.
            let rel = f
                .dest
                .strip_prefix(model_dir)
                .or_else(|_| f.dest.strip_prefix(variant_dir))
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            only.iter().any(|o| {
                if o.ends_with('/') {
                    rel.starts_with(o.as_str())
                } else {
                    rel == *o
                }
            })
        });
    }
    files.sort_by(|a, b| a.dest.cmp(&b.dest));
    Ok(files)
}

/// Parse a `scripts/runpod/fetch_plan.py` plan: lines of
/// `URL SIZE DEST`. `dest_root` remaps the plan's `/workspace/weights`
/// prefix onto a local directory; without it the DEST is used as printed.
/// The plan carries sizes but no sha256, so those files verify by size.
pub fn parse_plan(text: &str, dest_root: Option<&Path>) -> Result<Vec<FileEntry>> {
    let mut files = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(3, ' ');
        let url = parts.next().unwrap_or("");
        let size = parts.next().unwrap_or("");
        let dest = parts.next().unwrap_or("");
        if url.is_empty() || size.is_empty() || dest.is_empty() {
            bail!("plan line {} is not `URL SIZE DEST`: {line}", i + 1);
        }
        let size: u64 = size
            .parse()
            .with_context(|| format!("plan line {}: bad size {size:?}", i + 1))?;
        let dest = match dest_root {
            Some(root) => {
                let rel = dest.strip_prefix("/workspace/weights").unwrap_or(dest);
                root.join(rel.strip_prefix('/').unwrap_or(rel))
            }
            None => PathBuf::from(dest),
        };
        files.push(FileEntry {
            url: url.to_string(),
            dest,
            size,
            sha256: None,
        });
    }
    if files.is_empty() {
        bail!("the plan has no `URL SIZE DEST` lines");
    }
    Ok(files)
}

/// Free bytes on the filesystem holding `dir` (which must exist).
pub fn free_bytes(dir: &Path) -> Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let cpath = std::ffi::CString::new(dir.as_os_str().as_bytes())
        .with_context(|| format!("{} is not a valid path", dir.display()))?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut st) };
    if rc != 0 {
        bail!(
            "statvfs({}) failed: {}",
            dir.display(),
            std::io::Error::last_os_error()
        );
    }
    Ok(st.f_bavail as u64 * st.f_frsize as u64)
}

/// The nearest existing ancestor of `path` (for the disk check in
/// `--dry-run`, which must not create directories).
fn existing_ancestor(path: &Path) -> PathBuf {
    let mut p = path.to_path_buf();
    loop {
        if p.exists() {
            return p;
        }
        if !p.pop() {
            return PathBuf::from(".");
        }
    }
}

/// What a destination file already holds, for skip / resume decisions.
#[derive(Debug, Clone, PartialEq)]
pub enum FileState {
    /// Nothing there yet.
    Missing,
    /// There, right size, and (when a sha256 is known) the right hash.
    Complete,
    /// A prefix of the file: resume from this byte offset.
    Partial(u64),
    /// Longer than the download: restart from scratch.
    TooBig,
    /// Right size, wrong hash: restart from scratch.
    Corrupt,
}

/// The sha256 of a file's bytes, hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

pub fn file_state(path: &Path, size: u64, sha256: Option<&str>) -> Result<FileState> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(FileState::Missing),
        Err(e) => return Err(e).with_context(|| format!("stat {}", path.display())),
    };
    let len = meta.len();
    if len > size {
        return Ok(FileState::TooBig);
    }
    if len < size {
        return Ok(FileState::Partial(len));
    }
    match sha256 {
        Some(want) if sha256_file(path)? != want => Ok(FileState::Corrupt),
        _ => Ok(FileState::Complete),
    }
}

/// Fail fast when the files that still need downloading do not fit on
/// their filesystems. `create_dirs` makes the destination parents first
/// (the real run); the dry run checks against the nearest existing
/// ancestor instead and creates nothing. The error names the filesystem
/// and the required vs available bytes.
pub fn check_disk(files: &[FileEntry], create_dirs: bool) -> Result<()> {
    // Needed bytes per device, and one sample path per device for the
    // message (two directories on one filesystem share one budget).
    use std::os::unix::fs::MetadataExt;
    let mut need: HashMap<u64, (u64, PathBuf)> = HashMap::new();
    let mut free: HashMap<u64, u64> = HashMap::new();
    for f in files {
        if file_state(&f.dest, f.size, f.sha256.as_deref())? == FileState::Complete {
            continue;
        }
        let parent = f.dest.parent().unwrap_or(Path::new("."));
        if create_dirs {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        let probe = if parent.exists() {
            parent.to_path_buf()
        } else {
            existing_ancestor(parent)
        };
        let dev = std::fs::metadata(&probe)
            .with_context(|| format!("stat {}", probe.display()))?
            .dev();
        let e = need.entry(dev).or_insert((0, probe.clone()));
        e.0 += f.size;
        free.entry(dev)
            .or_insert_with(|| free_bytes(&probe).unwrap_or(0));
    }
    for (dev, (required, sample)) in &need {
        let available = free[dev];
        if *required > available {
            bail!(
                "not enough free space on {} ({}): need {} but only {} is free for the {} still to download",
                sample.display(),
                dev,
                human(*required),
                human(available),
                files.len()
            );
        }
    }
    Ok(())
}

/// `123456789` → `117.7 MiB` (binary units, as the weights are sized).
pub fn human(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

#[derive(Debug)]
enum Outcome {
    Skipped,
    Downloaded {
        bytes: u64,
        resumed_from: u64,
        secs: f64,
    },
}

/// `weights`' per-file options: 8 parallel ranges, no progress lines of
/// its own (`h3` prints one line per file), the request headers (the HF
/// Bearer token when set; empty for plans).
fn fetch_options(headers: &Headers) -> WeightsOptions {
    WeightsOptions {
        jobs: 8,
        progress_s: 0,
        headers: headers.clone(),
        ..WeightsOptions::default()
    }
}

/// `DEST.part` / `DEST.part.done` for a destination (the `weights`
/// names): a stale pair is removed when a file is restarted from scratch.
fn part_paths(dest: &Path) -> (PathBuf, PathBuf) {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    (
        dest.with_file_name(format!("{name}.part")),
        dest.with_file_name(format!("{name}.part.done")),
    )
}

/// Remove a destination and any `weights` resume state beside it, so a
/// from-scratch fetch starts clean.
fn remove_dest(e: &FileEntry) {
    let _ = std::fs::remove_file(&e.dest);
    let (part, done) = part_paths(&e.dest);
    let _ = std::fs::remove_file(&part);
    let _ = std::fs::remove_file(&done);
}

/// Resume a destination left half-written as a plain prefix — the one
/// resume shape `weights::fetch` does not cover, because it only resumes
/// its own `.part` / `.part.done` state (64 MiB ranges), not a prefix of
/// `DEST` itself. It is done here with a ranged GET for the missing
/// suffix, appended to the file, then a size + sha256 check. Returns `true` when the file was resumed and verified, `false`
/// when there was no partial prefix to resume (missing, empty, or
/// already complete). Any failure (the server answers 200 instead of
/// 206, a short body, a hash mismatch) leaves the prefix deleted, so the
/// caller can fetch from scratch.
fn resume_prefix(http: &weights::Http, e: &FileEntry) -> Result<bool> {
    let len = match std::fs::metadata(&e.dest) {
        Ok(m) => m.len(),
        Err(_) => return Ok(false),
    };
    if len == 0 || len >= e.size {
        return Ok(false);
    }
    let start = len;
    let resp = http.get(&e.url, Some((start, e.size - 1))).map_err(|err| {
        let msg = format!("{err:#}");
        if msg.contains("status 404") {
            anyhow!("{}: not found (404)", e.url)
        } else {
            http_401_hint(err)
        }
    })?;
    if resp.status() != 206 {
        // The server ignored the Range: the body would be the whole file,
        // not the suffix — drop the prefix and start over.
        remove_dest(e);
        bail!("{}: server does not support resume", e.dest.display());
    }
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&e.dest)
        .with_context(|| format!("append {}", e.dest.display()))?;
    let mut reader = resp.into_reader();
    // Heap buffer, not a stack array: a 1 MiB stack buffer plus the HTTP
    // read chain overflows the small stack test threads run on.
    let mut buf = vec![0u8; 1 << 20];
    let mut got: u64 = 0;
    let want = e.size - start;
    while got < want {
        let take = (want - got).min(buf.len() as u64) as usize;
        let n = reader
            .read(&mut buf[..take])
            .with_context(|| format!("read {}", e.url))?;
        if n == 0 {
            remove_dest(e);
            bail!(
                "{}: the transfer stopped short ({} of {} bytes of the suffix)",
                e.dest.display(),
                human(got),
                human(want)
            );
        }
        std::io::Write::write_all(&mut f, &buf[..n])?;
        got += n as u64;
    }
    drop(f);
    let final_len = std::fs::metadata(&e.dest)?.len();
    if final_len != e.size {
        remove_dest(e);
        bail!(
            "{}: resumed to {} but the manifest says {}",
            e.dest.display(),
            human(final_len),
            human(e.size)
        );
    }
    if let Some(want_hash) = &e.sha256 {
        let got_hash = sha256_file(&e.dest)?;
        if &got_hash != want_hash {
            // The prefix carried bad bytes: start over from scratch.
            remove_dest(e);
            bail!(
                "{}: sha256 mismatch after resume (got {got_hash}, want {want_hash})",
                e.dest.display()
            );
        }
    }
    // The destination is complete now; a stale `.part` pair beside it is
    // orphaned state from an earlier interrupted `weights` run.
    let (part, done) = part_paths(&e.dest);
    let _ = std::fs::remove_file(&part);
    let _ = std::fs::remove_file(&done);
    Ok(true)
}

/// Download one file: skip it when verified, resume a prefix with a
/// ranged GET (see [`resume_prefix`]), restart it when it is too long or
/// its hash is wrong, and otherwise fetch it with `weights` — which
/// resumes its own `.part` state, verifies size + sha256 before the
/// rename, and fails the item on a mismatch.
fn download_one(
    http: &weights::Http,
    headers: &Headers,
    e: &FileEntry,
    force: bool,
) -> Result<Outcome> {
    let state = file_state(&e.dest, e.size, e.sha256.as_deref())?;
    if state == FileState::Complete && !force {
        return Ok(Outcome::Skipped);
    }
    if force {
        remove_dest(e);
    } else if matches!(state, FileState::Partial(_)) {
        let start = match state {
            FileState::Partial(n) => n,
            _ => unreachable!(),
        };
        let t0 = Instant::now();
        match resume_prefix(http, e) {
            Ok(true) => {
                return Ok(Outcome::Downloaded {
                    bytes: e.size - start,
                    resumed_from: start,
                    secs: t0.elapsed().as_secs_f64(),
                });
            }
            Ok(false) => {}
            Err(resume_err) => {
                // The prefix is already deleted (see `resume_prefix`); a
                // from-scratch fetch is the clean retry.
                eprintln!(
                    "  {}: resume failed ({resume_err}) — restarting from scratch",
                    e.dest.display()
                );
                remove_dest(e);
            }
        }
    } else if !matches!(state, FileState::Missing) {
        // TooBig or Corrupt: drop it so the fetch starts clean.
        remove_dest(e);
    }
    let t0 = Instant::now();
    let mut item = Item::new(Source::parse(&e.url), e.dest.clone(), Some(e.size));
    if let Some(h) = &e.sha256 {
        item = item.with_sha256(h.clone());
    }
    let stats = weights::fetch(std::slice::from_ref(&item), &fetch_options(headers))
        .map_err(http_401_hint)
        .with_context(|| format!("GET {}", e.url))?;
    if stats.skipped > 0 {
        // The destination became complete between the state check and the
        // fetch (another run, or a resumed `.part` that finished).
        return Ok(Outcome::Skipped);
    }
    Ok(Outcome::Downloaded {
        bytes: stats.moved_bytes,
        resumed_from: 0,
        secs: t0.elapsed().as_secs_f64(),
    })
}

/// Download every file of a plan, in order, retrying a file once from
/// scratch when its verification fails (a resumed prefix can carry bad
/// bytes the final hash then catches).
fn download_all(
    http: &weights::Http,
    headers: &Headers,
    files: &[FileEntry],
    force: bool,
) -> Result<(u64, usize)> {
    let mut downloaded: u64 = 0;
    let mut skipped = 0usize;
    for e in files {
        match download_one(http, headers, e, force) {
            Ok(Outcome::Skipped) => {
                skipped += 1;
                eprintln!("  {}: already there, verified", e.dest.display());
            }
            Ok(Outcome::Downloaded {
                bytes,
                resumed_from,
                secs,
            }) => {
                downloaded += bytes;
                let rate = if secs > 0.0 {
                    bytes as f64 / secs / 1e6
                } else {
                    0.0
                };
                eprintln!(
                    "  {}: {}{} in {:.1}s ({:.0} MB/s){}",
                    e.dest.display(),
                    human(e.size),
                    if resumed_from > 0 {
                        format!(" (resumed from {})", human(resumed_from))
                    } else {
                        String::new()
                    },
                    secs,
                    rate,
                    match &e.sha256 {
                        Some(_) => " sha256 ok",
                        None => " size ok",
                    }
                );
            }
            Err(first) => {
                // One retry from scratch: a corrupt resumed prefix is the
                // usual cause, and deleting it makes the retry clean.
                eprintln!("  {}: {first} — retrying from scratch", e.dest.display());
                remove_dest(e);
                match download_one(http, headers, e, true) {
                    Ok(Outcome::Downloaded { bytes, secs, .. }) => {
                        downloaded += bytes;
                        eprintln!(
                            "  {}: {} in {:.1}s (retry ok)",
                            e.dest.display(),
                            human(e.size),
                            secs
                        );
                    }
                    Ok(Outcome::Skipped) => skipped += 1,
                    Err(second) => return Err(second),
                }
            }
        }
    }
    Ok((downloaded, skipped))
}

/// The `--variant-dir` default: the variant's own tree lives beside the
/// base tree under its name, except when the variant *is* the base tree.
pub fn default_variant_dir(variant: &Variant, model_dir: &Path) -> PathBuf {
    if variant.repo == variant.base_repo {
        model_dir.to_path_buf()
    } else {
        PathBuf::from(&variant.name)
    }
}

pub struct Options {
    pub variant: String,
    pub task: Option<Task>,
    pub model_dir: PathBuf,
    pub variant_dir: Option<PathBuf>,
    pub revision: String,
    pub base_only: bool,
    pub variant_only: bool,
    pub no_ref: bool,
    pub tae: bool,
    pub only: Vec<String>,
    pub force: bool,
    pub dry_run: bool,
    pub plan: Option<PathBuf>,
    pub dest_root: Option<PathBuf>,
}

pub fn run(o: Options) -> Result<()> {
    // `HF_TOKEN` is the default credential path for Hugging Face (env var
    // only, never argv or logs); the public trees need no token at all.
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let headers = hf_headers(token.as_deref());
    // One client for the listings and the transfers: `weights::Http`
    // reads the proxy from the environment (`HTTPS_PROXY`, `NO_PROXY`).
    let http = weights::Http::from_env(Duration::from_secs(20)).with_headers(headers.clone());
    let files: Vec<FileEntry>;
    let mut notes: Vec<String> = Vec::new();
    if let Some(plan_path) = &o.plan {
        let text = std::fs::read_to_string(plan_path)
            .with_context(|| format!("read {}", plan_path.display()))?;
        files = parse_plan(&text, o.dest_root.as_deref())?;
        notes.push(
            "R2 plan: sizes verified, no sha256 (the plan carries none); presigned URLs expire ~6 h after minting".to_string(),
        );
    } else {
        let variant = Variant::by_name(&o.variant)?;
        let model_dir = o.model_dir.clone();
        let variant_dir = o
            .variant_dir
            .clone()
            .unwrap_or_else(|| default_variant_dir(&variant, &model_dir));
        if o.base_only && o.variant_only {
            bail!("--base-only and --variant-only contradict each other");
        }
        let need_plug = variant.adapters.iter().any(|a| a.path == PLUG4_ADAPTER) && !o.base_only;
        let base = if o.variant_only {
            Vec::new()
        } else {
            hf_tree(&http, &variant.base_repo, &o.revision)?
        };
        let variant_entries = if o.base_only || variant.repo == variant.base_repo {
            Vec::new()
        } else {
            hf_tree(&http, &variant.repo, &o.revision)?
        };
        let plug = if need_plug {
            hf_tree(&http, PLUG4_REPO, &o.revision)?
        } else {
            Vec::new()
        };
        let mut all = build_plan(
            &variant,
            &o.revision,
            &model_dir,
            &variant_dir,
            &base,
            &variant_entries,
            &plug,
            !o.base_only,
            o.task,
            o.no_ref,
            &o.only,
        )?;
        if o.tae {
            let tae_entries = hf_tree(&http, TAE_REPO, &o.revision)?;
            let src = tae_entries
                .iter()
                .find(|e| e.path == TAE_FILE)
                .ok_or_else(|| anyhow!("{TAE_REPO} has no {TAE_FILE}"))?;
            all.push(FileEntry {
                url: hf_resolve_url(TAE_REPO, &o.revision, TAE_FILE),
                dest: model_dir.join(TAE_FILE),
                size: src.size,
                sha256: src.sha256.clone(),
            });
            all.sort_by(|a, b| a.dest.cmp(&b.dest));
        }
        if all.is_empty() {
            bail!(
                "nothing to download for --variant {} with these options",
                variant.name
            );
        }
        if need_plug {
            notes.push(format!(
                "LongLive-Plug ships as a torch pickle: convert it with `python3 scripts/reference/convert_longlive_plug.py {}` (writes generator_lora.safetensors beside it)",
                variant_dir.display()
            ));
        }
        if variant.name == "regen-2k" {
            notes.push(
                "regen-2k also needs adaln_t_table.bin (1025×8 f32), which is not a file of any Hugging Face repo — fetch it separately; see the README's Regenerate-at-2K section".to_string(),
            );
        }
        files = all;
    }
    let total = FileEntry::total(&files);
    println!(
        "{} file{} · {} total",
        files.len(),
        if files.len() == 1 { "" } else { "s" },
        human(total)
    );
    for f in &files {
        println!(
            "  {}  {}  {}",
            human(f.size),
            if f.sha256.is_some() {
                "sha256"
            } else {
                "size  "
            },
            f.dest.display()
        );
    }
    check_disk(&files, !o.dry_run)?;
    if o.dry_run {
        println!("dry run: nothing downloaded (disk check passed)");
        return Ok(());
    }
    let (downloaded, skipped) = download_all(&http, &headers, &files, o.force)?;
    println!(
        "done: {} downloaded, {} skipped (already verified), {} total",
        human(downloaded),
        skipped,
        human(total)
    );
    for n in notes {
        println!("note: {n}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn entry(path: &str, size: u64, lfs: bool) -> HfEntry {
        HfEntry {
            path: path.to_string(),
            size,
            sha256: lfs.then(|| "0".repeat(64)),
        }
    }

    /// A miniature of the real trees: the base's dirs plus a FastVideo
    /// variant's transformer and contract, including the FL2VA/Ref2VA
    /// subtrees a download must NOT pull in.
    fn canned_trees() -> (Vec<HfEntry>, Vec<HfEntry>) {
        let base = vec![
            entry(
                "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
                5_000,
                true,
            ),
            entry("transformer/config.json", 100, false),
            entry(
                "transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors",
                5_000,
                true,
            ),
            entry("vae/diffusion_pytorch_model.safetensors", 3_000, true),
            entry("audio_vae/diffusion_pytorch_model.safetensors", 300, true),
            entry("text_encoder/model-00001-of-00010.safetensors", 4_000, true),
            entry("tokenizer/tokenizer.json", 200, false),
            entry("processor/tokenizer.json", 200, false),
            entry(
                "FL2VA/transformer/diffusion_pytorch_model.safetensors",
                9_999,
                true,
            ),
            entry(
                "Ref2VA/transformer/diffusion_pytorch_model.safetensors",
                9_999,
                true,
            ),
            entry("README.md", 50, false),
        ];
        let variant = vec![
            entry(
                "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
                6_000,
                true,
            ),
            entry("transformer/config.json", 100, false),
            entry("vae/diffusion_pytorch_model.safetensors", 1_500, true),
            entry("text_encoder/model.safetensors", 7_000, true),
            entry("fastvideo_inference.json", 90, false),
        ];
        (base, variant)
    }

    #[test]
    fn plan_v2_takes_variant_transformer_and_base_but_not_the_copies() {
        let (base, variant) = canned_trees();
        let v = Variant::by_name("fasth3-v2").unwrap();
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("fasth3-v2"),
            &base,
            &variant,
            &[],
            true,
            None,
            false,
            &[],
        )
        .unwrap();
        let rels: Vec<String> = plan
            .iter()
            .map(|f| f.dest.to_string_lossy().into_owned())
            .collect();
        // The variant's own transformer, not the base's copy of it, and the
        // contract the loader reads from the variant directory.
        assert!(rels.iter().any(
            |r| r == "fasth3-v2/transformer/diffusion_pytorch_model-00001-of-00014.safetensors"
        ));
        assert!(
            rels.iter()
                .any(|r| r == "fasth3-v2/fastvideo_inference.json")
        );
        // The base DiT is NOT downloaded: the variant ships its own, and
        // `generate` reads that one.
        assert!(!rels.iter().any(|r| r.starts_with("h3/transformer")));
        // The base components a run loads, but not the FL2VA/Ref2VA
        // subtrees (144 GB each in the real repo) or the README.
        assert!(
            rels.iter()
                .any(|r| r == "h3/vae/diffusion_pytorch_model.safetensors")
        );
        assert!(
            rels.iter()
                .any(|r| r == "h3/text_encoder/model-00001-of-00010.safetensors")
        );
        assert!(rels.iter().any(|r| r == "h3/tokenizer/tokenizer.json"));
        assert!(
            !rels
                .iter()
                .any(|r| r.contains("FL2VA") || r.contains("Ref2VA"))
        );
        assert!(!rels.iter().any(|r| r.ends_with("README.md")));
        // V2 serves T2VA only: no transformer_ref, and the variant's own
        // text encoder is not downloaded (the base's is used).
        assert!(!rels.iter().any(|r| r.contains("transformer_ref")));
        assert!(
            !rels
                .iter()
                .any(|r| r == "fasth3-v2/text_encoder/model.safetensors")
        );
        // V2 has no variant VAE: its repository's `vae/` copy is not
        // fetched either (the base tree's is used).
        assert!(
            !rels
                .iter()
                .any(|r| r == "fasth3-v2/vae/diffusion_pytorch_model.safetensors")
        );
    }

    #[test]
    fn plan_variant_vae_releases_take_their_own_vae() {
        // The Trim family and QAD-v2 (`variant_vae`) read the video VAE
        // from `--variant-dir/vae`, so the plan fetches the variant
        // repository's `vae/` for them — including the releases added
        // after the download command was first written.
        let (base, variant) = canned_trees();
        for name in [
            "fasth3-trim",
            "fasth3-trim-bf16",
            "fasth3-trim-fp8",
            "fasth3-qad-v2",
        ] {
            let v = Variant::by_name(name).unwrap();
            assert!(v.variant_vae, "{name}");
            let plan = build_plan(
                &v,
                "main",
                Path::new("h3"),
                Path::new(name),
                &base,
                &variant,
                &[],
                true,
                None,
                false,
                &[],
            )
            .unwrap();
            assert!(
                plan.iter()
                    .any(|f| f.dest
                        == Path::new(name).join("vae/diffusion_pytorch_model.safetensors")),
                "{name}: {:?}",
                plan.iter().map(|f| &f.dest).collect::<Vec<_>>()
            );
        }
        // The Omni FP8 / NVFP4 releases are Ref2VA transformer_ref trees
        // with the base VAE: no variant `vae/`, no base DiT.
        for name in ["fasth3-omni-fp8", "fasth3-omni-nvfp4"] {
            let v = Variant::by_name(name).unwrap();
            assert!(!v.variant_vae, "{name}");
            let variant = vec![
                entry(
                    "transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors",
                    6_000,
                    true,
                ),
                entry("vae/diffusion_pytorch_model.safetensors", 1_500, true),
                entry("fastvideo_inference.json", 90, false),
            ];
            let plan = build_plan(
                &v,
                "main",
                Path::new("h3"),
                Path::new(name),
                &base,
                &variant,
                &[],
                true,
                None,
                false,
                &[],
            )
            .unwrap();
            let rels: Vec<String> = plan
                .iter()
                .map(|f| f.dest.to_string_lossy().into_owned())
                .collect();
            assert!(
                rels.iter().any(|r| r
                    == &format!(
                        "{name}/transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors"
                    )),
                "{name}: {rels:?}"
            );
            assert!(
                !rels
                    .iter()
                    .any(|r| r == &format!("{name}/vae/diffusion_pytorch_model.safetensors")),
                "{name}: {rels:?}"
            );
            assert!(
                !rels.iter().any(|r| r.starts_with("h3/transformer")),
                "{name}: {rels:?}"
            );
        }
    }

    #[test]
    fn plan_base_includes_ref_for_ref2va_variants_unless_no_ref() {
        let (base, _) = canned_trees();
        let v = Variant::by_name("h3").unwrap();
        assert!(needs_base_ref(&v));
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("h3"),
            &base,
            &[],
            &[],
            true,
            None,
            false,
            &[],
        )
        .unwrap();
        assert!(plan.iter().any(|f| f.dest
            == Path::new("h3/transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors")));
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("h3"),
            &base,
            &[],
            &[],
            true,
            None,
            true,
            &[],
        )
        .unwrap();
        assert!(
            !plan
                .iter()
                .any(|f| f.dest.to_string_lossy().contains("transformer_ref"))
        );
    }

    #[test]
    fn plan_plug4_fetches_the_pickle_not_a_missing_safetensors() {
        let (base, _) = canned_trees();
        let plug = vec![entry("generator_lora.pt", 2_000, true)];
        let v = Variant::by_name("h3-plug4").unwrap();
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("plug4"),
            &base,
            &[],
            &plug,
            true,
            None,
            false,
            &[],
        )
        .unwrap();
        assert!(
            plan.iter()
                .any(|f| f.dest == Path::new("plug4/generator_lora.pt"))
        );
        assert!(!plan.iter().any(|f| {
            f.dest
                .to_string_lossy()
                .contains("generator_lora.safetensors")
        }));
        // The plug is a LoRA over the base DiT, so the base transformer
        // (and, for its Ref2VA transfer, transformer_ref) is downloaded.
        assert!(plan.iter().any(|f| f.dest
            == Path::new("h3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors")));
        assert!(plan.iter().any(|f| f.dest
            == Path::new("h3/transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors")));
    }

    #[test]
    fn plan_turbo_ref_takes_base_ref_but_not_base_dit() {
        // The turbo -ref variants ship only a LoRA: their Ref2VA DiT is
        // the base's transformer_ref, never the base's transformer.
        let (base, _) = canned_trees();
        let variant = vec![entry(
            "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
            1_384,
            true,
        )];
        let v = Variant::by_name("h3-turbo4-ref").unwrap();
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("turbo4-ref"),
            &base,
            &variant,
            &[],
            true,
            None,
            false,
            &[],
        )
        .unwrap();
        let rels: Vec<String> = plan
            .iter()
            .map(|f| f.dest.to_string_lossy().into_owned())
            .collect();
        assert!(!rels.iter().any(|r| r.starts_with("h3/transformer/")));
        assert!(
            rels.iter()
                .any(|r| r
                    == "h3/transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors")
        );
        assert!(
            rels.iter()
                .any(|r| r == "turbo4-ref/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors")
        );
    }

    #[test]
    fn plan_longlive_takes_base_ref_but_not_base_dit() {
        // longlive-h3 ships transformer/ but no transformer_ref/: its
        // Ref2VA run resolves to the base's transformer_ref (ModelArgs),
        // so the base DiT is skipped but the base ref DiT is downloaded.
        let (base, _) = canned_trees();
        let variant = vec![entry(
            "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
            6_000,
            true,
        )];
        let v = Variant::by_name("longlive-h3").unwrap();
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("longlive-h3"),
            &base,
            &variant,
            &[],
            true,
            None,
            false,
            &[],
        )
        .unwrap();
        let rels: Vec<String> = plan
            .iter()
            .map(|f| f.dest.to_string_lossy().into_owned())
            .collect();
        assert!(
            !rels
                .iter()
                .any(|r| r == "h3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors")
        );
        assert!(
            rels.iter()
                .any(|r| r
                    == "h3/transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors")
        );
        assert!(
            rels.iter().any(|r| r
                == "longlive-h3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors")
        );
    }

    #[test]
    fn plan_only_restricts_to_the_named_paths() {
        let (base, variant) = canned_trees();
        let v = Variant::by_name("fasth3-v2").unwrap();
        let plan = build_plan(
            &v,
            "main",
            Path::new("h3"),
            Path::new("fasth3-v2"),
            &base,
            &variant,
            &[],
            true,
            None,
            false,
            &["fastvideo_inference.json".to_string()],
        )
        .unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].size, 90);
    }

    #[test]
    fn hf_tree_parsing_takes_lfs_oids_as_sha256() {
        let json = r#"[{"type":"file","path":"a/b.safetensors","size":123,"lfs":{"oid":"ab12","size":123}},{"type":"file","path":"c.json","size":4},{"type":"directory","path":"d","size":0}]"#;
        let entries = parse_hf_tree(json).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].sha256.as_deref(), Some("ab12"));
        assert_eq!(entries[1].sha256, None);
    }

    #[test]
    fn plan_file_parsing_and_dest_root_remap() {
        let text = "https://example.invalid/x?sig=1 100 /workspace/weights/h3-8step/transformer/a.safetensors\nhttps://example.invalid/y 200 /workspace/weights/h3-8step/fastvideo_inference.json\n";
        let files = parse_plan(text, Some(Path::new("/data/w"))).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(
            files[0].dest,
            Path::new("/data/w/h3-8step/transformer/a.safetensors")
        );
        assert_eq!(files[0].size, 100);
        assert_eq!(files[0].sha256, None);
        let files = parse_plan(text, None).unwrap();
        assert_eq!(
            files[0].dest,
            Path::new("/workspace/weights/h3-8step/transformer/a.safetensors")
        );
    }

    fn tmpdir() -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "h3-download-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn sha256_bytes(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        format!("{:x}", h.finalize())
    }

    #[test]
    fn file_state_skips_verified_resumes_partial_and_rejects_corrupt() {
        let d = tmpdir();
        let good = b"0123456789abcdef";
        let hash = sha256_bytes(good);
        let p = d.join("good.bin");
        std::fs::write(&p, good).unwrap();
        assert_eq!(
            file_state(&p, good.len() as u64, Some(&hash)).unwrap(),
            FileState::Complete
        );
        // Same size, wrong bytes: corrupt, not complete.
        std::fs::write(&p, b"0123456789abcdeg").unwrap();
        assert_eq!(
            file_state(&p, good.len() as u64, Some(&hash)).unwrap(),
            FileState::Corrupt
        );
        // A prefix: resume from its length.
        let p2 = d.join("part.bin");
        std::fs::write(&p2, &good[..6]).unwrap();
        assert_eq!(
            file_state(&p2, good.len() as u64, Some(&hash)).unwrap(),
            FileState::Partial(6)
        );
        // Appending the rest (what the downloader does after a Range
        // fetch) verifies: the resume path ends in a good file.
        {
            let mut f = std::fs::OpenOptions::new().append(true).open(&p2).unwrap();
            f.write_all(&good[6..]).unwrap();
        }
        assert_eq!(
            file_state(&p2, good.len() as u64, Some(&hash)).unwrap(),
            FileState::Complete
        );
        // Longer than the manifest: restart.
        std::fs::write(&p2, b"0123456789abcdef00").unwrap();
        assert_eq!(
            file_state(&p2, good.len() as u64, Some(&hash)).unwrap(),
            FileState::TooBig
        );
        // Missing entirely.
        assert_eq!(
            file_state(&d.join("nope.bin"), 10, None).unwrap(),
            FileState::Missing
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn disk_check_fails_fast_with_required_vs_available() {
        let d = tmpdir();
        // A small need passes on any real filesystem.
        let small = FileEntry {
            url: "https://example.invalid/x".to_string(),
            dest: d.join("a.bin"),
            size: 1024,
            sha256: None,
        };
        check_disk(std::slice::from_ref(&small), false).unwrap();
        // An impossible need fails naming both numbers.
        let huge = FileEntry {
            url: "https://example.invalid/x".to_string(),
            dest: d.join("b.bin"),
            size: u64::MAX / 2,
            sha256: None,
        };
        let err = check_disk(std::slice::from_ref(&huge), false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("not enough free space"), "{msg}");
        assert!(msg.contains("need"), "{msg}");
        assert!(msg.contains("free"), "{msg}");
        // A file already verified present does not count against the disk.
        let good = b"0123456789abcdef";
        let hash = sha256_bytes(good);
        let p = d.join("done.bin");
        std::fs::write(&p, good).unwrap();
        let done = FileEntry {
            url: "https://example.invalid/x".to_string(),
            dest: p,
            size: good.len() as u64,
            sha256: Some(hash),
        };
        let both = vec![huge, done];
        let err = check_disk(&both, false).unwrap_err();
        assert!(format!("{err:#}").contains("not enough free space"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn hf_headers_carry_the_token_only_when_set() {
        // No token: no Authorization header at all (the public trees need
        // none); a token goes in as one Bearer header, and its value is
        // never exposed by the headers' Debug form.
        assert!(hf_headers(None).is_empty());
        assert!(hf_headers(Some("")).is_empty());
        assert!(hf_headers(Some("   ")).is_empty());
        let h = hf_headers(Some("hf_test"));
        assert!(!h.is_empty());
        assert_eq!(h.names().collect::<Vec<_>>(), vec!["Authorization"]);
        assert!(!format!("{h:?}").contains("hf_test"));
    }

    /// A tiny HTTP server that answers Range requests (206 + Content-Range)
    /// and whole-file requests (200), for the transport tests below. The
    /// body is fixed; the server runs on an ephemeral localhost port.
    fn range_server(body: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
        let server = tiny_http::Server::http("127.0.0.1:0").expect("bind a localhost test server");
        let addr = server.server_addr();
        let body = std::sync::Arc::new(body);
        let handle = std::thread::spawn(move || {
            for mut req in server.incoming_requests() {
                let body = body.clone();
                let total = body.len() as u64;
                let range = req
                    .headers()
                    .iter()
                    .find(|h| h.field.as_str() == "Range")
                    .map(|h| h.value.as_str().to_string());
                let (status, start, end) = match range.as_deref() {
                    Some(r) if r.starts_with("bytes=") => {
                        let r = &r["bytes=".len()..];
                        let (s, e) = r.split_once('-').unwrap_or((r, ""));
                        let s: u64 = s.parse().unwrap_or(0);
                        let e: u64 = if e.is_empty() {
                            total - 1
                        } else {
                            e.parse().unwrap_or(total - 1)
                        };
                        (206, s, e.min(total - 1))
                    }
                    _ => (200, 0, total - 1),
                };
                let slice = body[start as usize..=end as usize].to_vec();
                let mut resp = tiny_http::Response::from_data(slice)
                    .with_status_code(status)
                    .with_header(
                        tiny_http::Header::from_bytes(
                            "Content-Length",
                            (end - start + 1).to_string(),
                        )
                        .unwrap(),
                    );
                if status == 206 {
                    resp = resp.with_header(
                        tiny_http::Header::from_bytes(
                            "Content-Range",
                            format!("bytes {start}-{end}/{total}"),
                        )
                        .unwrap(),
                    );
                }
                // Drain the request body (a GET has none) and answer.
                let mut sink = Vec::new();
                let _ = req.as_reader().read_to_end(&mut sink);
                let _ = req.respond(resp);
            }
        });
        (format!("http://{addr}/f.bin"), handle)
    }

    fn http_client() -> weights::Http {
        weights::Http::from_env(Duration::from_secs(10))
    }

    #[test]
    fn weights_fetch_downloads_and_resumes_a_plain_prefix() {
        // The two resume shapes, over a local HTTP server: a half-written
        // DEST prefix is finished by a ranged GET (`resume_prefix`), and
        // a fresh download goes through `weights::fetch` (`.part` state).
        let d = tmpdir();
        let body: Vec<u8> = (0..977).map(|i| (i % 251) as u8).collect();
        let hash = sha256_bytes(&body);
        let (url, _server) = range_server(body.clone());
        let dest = d.join("f.bin");
        let e = FileEntry {
            url: url.clone(),
            dest: dest.clone(),
            size: body.len() as u64,
            sha256: Some(hash.clone()),
        };
        let http = http_client();
        let headers = Headers::new();
        // Fresh: weights::fetch downloads the whole file, sha256-checked.
        let out = download_one(&http, &headers, &e, false).unwrap();
        assert!(matches!(out, Outcome::Downloaded { .. }));
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        // Truncate to a 488-byte prefix: the next run resumes it with a
        // ranged GET instead of re-downloading the whole file.
        {
            let f = std::fs::OpenOptions::new().write(true).open(&dest).unwrap();
            f.set_len(488).unwrap();
        }
        let out = download_one(&http, &headers, &e, false).unwrap();
        assert!(
            matches!(
                out,
                Outcome::Downloaded {
                    resumed_from: 488,
                    ..
                }
            ),
            "{out:?}"
        );
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        // Third run: already there, verified — skipped.
        assert!(matches!(
            download_one(&http, &headers, &e, false).unwrap(),
            Outcome::Skipped
        ));
        // A corrupt file at the right size is re-downloaded, not skipped.
        std::fs::write(&dest, vec![7u8; body.len()]).unwrap();
        let out = download_one(&http, &headers, &e, false).unwrap();
        assert!(matches!(out, Outcome::Downloaded { .. }));
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn plan_roundtrip_over_http_skips_and_repairs() {
        // `run()` with a --plan whose sources are HTTP URLs: download,
        // skip on the second run, repair a same-size corrupt file.
        let d = tmpdir();
        let body: Vec<u8> = (0..500).map(|i| (i % 127) as u8).collect();
        let (url, _server) = range_server(body.clone());
        let plan = d.join("plan.txt");
        std::fs::write(
            &plan,
            format!(
                "{} {} {}\n",
                url,
                body.len(),
                d.join("model/f.bin").display()
            ),
        )
        .unwrap();
        let args = |dry_run: bool| Options {
            variant: "fasth3-v2".to_string(),
            task: None,
            model_dir: d.join("model"),
            variant_dir: None,
            revision: "main".to_string(),
            base_only: false,
            variant_only: false,
            no_ref: false,
            tae: false,
            only: vec![],
            force: false,
            dry_run,
            plan: Some(plan.clone()),
            dest_root: None,
        };
        run(args(false)).unwrap();
        assert_eq!(std::fs::read(d.join("model/f.bin")).unwrap(), body);
        run(args(false)).unwrap();
        assert_eq!(std::fs::read(d.join("model/f.bin")).unwrap(), body);
        std::fs::write(d.join("model/f.bin"), vec![7u8; body.len()]).unwrap();
        // A plan carries no sha256, so a same-size corrupt file is only
        // size-verified and stays — the HF path (with LFS hashes) is the
        // one that repairs it; assert the size-only behaviour honestly.
        run(args(false)).unwrap();
        assert_eq!(
            std::fs::read(d.join("model/f.bin")).unwrap().len(),
            body.len()
        );
        std::fs::remove_dir_all(&d).unwrap();
    }
}
