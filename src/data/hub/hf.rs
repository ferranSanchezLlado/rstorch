//! Downloading single files from a Hugging Face Hub repository.
//!
//! [`HfRepo`] names a repository at a revision, and [`get`](HfRepo::get) turns
//! a file name into a local path, downloading the file on the first call:
//!
//! ```no_run
//! use rstorch::data::hub::HfRepo;
//!
//! let repo = HfRepo::new("openai-community/gpt2");
//! let config = repo.get("config.json")?;
//! let weights = repo.get("model.safetensors")?; // 548 MB, streamed to disk
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! # Cache layout
//!
//! Files live in the same cache as the bundled datasets, under
//! `<root>/huggingface/models--<owner>--<name>/<revision>/<file>`, or
//! `datasets--…` for a [dataset repository](HfRepo::dataset). `<root>` is
//! [`DatasetHub::default_cache`] unless [`cache`](HfRepo::cache) says
//! otherwise. A `/` or any other unusual character in the revision is
//! percent-encoded, so a revision is always one directory.
//!
//! # Interrupted downloads
//!
//! A large file (one the Hub stores in LFS, which is where it publishes a
//! SHA-256) is staged next to its destination as `.<name>.<sha256>.partial`.
//! If the download is interrupted, by an error or by the process dying, the
//! next [`get`](HfRepo::get) continues from there. Small files are staged
//! under a unique name and start over.

use super::DatasetHub;
use super::sha256::Sha256;
use crate::error::{Error, Result};
use std::fs;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
/// The Hub answers with one redirect; a mirror may add a few of its own.
const MAX_REDIRECTS: usize = 5;
/// Limits one connect and one read, not the whole transfer, so a slow download
/// can take as long as it needs but a dead connection cannot hang forever.
const TIMEOUT: Duration = Duration::from_secs(30);

/// A Hugging Face Hub repository at one revision, whose files download into
/// the local cache on first use.
///
/// ```no_run
/// use rstorch::data::hub::HfRepo;
///
/// // A commit hash instead of a branch makes the result reproducible.
/// let repo = HfRepo::new("openai-community/gpt2")
///     .revision("607a30d783dfa663caf39e06633721c8d4cfcd7e");
/// let weights = repo.get_with_progress("model.safetensors", |done, total| {
///     eprint!("\r{}%", done * 100 / total.max(1));
/// })?;
/// # Ok::<(), rstorch::Error>(())
/// ```
///
/// # Environment
///
/// [`new`](Self::new) and [`dataset`](Self::dataset) read two variables, both
/// shared with the official clients: `HF_ENDPOINT` replaces
/// `https://huggingface.co` (for a mirror), and `HF_TOKEN` is the access token
/// that private and gated repositories need. The token is sent to the endpoint
/// only, never to the storage host it redirects to, and appears in neither
/// error messages nor the `Debug` output.
#[derive(Clone)]
pub struct HfRepo {
    kind: RepoKind,
    id: String,
    revision: String,
    endpoint: String,
    token: Option<String>,
    cache: DatasetHub,
}

#[derive(Debug, Clone, Copy)]
enum RepoKind {
    Model,
    Dataset,
}

impl HfRepo {
    /// The model repository `id` (`"owner/name"`) at its `main` revision.
    ///
    /// Nothing is checked or fetched here; a malformed `id` is reported by the
    /// first [`get`](Self::get).
    pub fn new(id: impl Into<String>) -> HfRepo {
        HfRepo::with_kind(RepoKind::Model, id.into())
    }

    /// The dataset repository `id` at its `main` revision.
    pub fn dataset(id: impl Into<String>) -> HfRepo {
        HfRepo::with_kind(RepoKind::Dataset, id.into())
    }

    fn with_kind(kind: RepoKind, id: String) -> HfRepo {
        let env = |name| std::env::var(name).ok().filter(|value| !value.is_empty());
        HfRepo {
            kind,
            id,
            revision: "main".to_string(),
            endpoint: env("HF_ENDPOINT").unwrap_or_else(|| DEFAULT_ENDPOINT.to_string()),
            token: env("HF_TOKEN"),
            cache: DatasetHub::default_cache(),
        }
    }

    /// Use the branch, tag, or commit hash `revision` instead of `main`.
    ///
    /// Prefer a commit hash when the result has to be reproducible: a branch
    /// can move, and a cached file is not checked against the Hub again.
    #[must_use]
    pub fn revision(mut self, revision: impl Into<String>) -> HfRepo {
        self.revision = revision.into();
        self
    }

    /// Download from `endpoint` instead of `HF_ENDPOINT` or
    /// `https://huggingface.co`.
    #[must_use]
    pub fn endpoint(mut self, endpoint: impl Into<String>) -> HfRepo {
        self.endpoint = endpoint.into();
        self
    }

    /// Authenticate with `token` instead of `HF_TOKEN`.
    #[must_use]
    pub fn token(mut self, token: impl Into<String>) -> HfRepo {
        self.token = Some(token.into());
        self
    }

    /// Store files under `cache` instead of [`DatasetHub::default_cache`].
    #[must_use]
    pub fn cache(mut self, cache: DatasetHub) -> HfRepo {
        self.cache = cache;
        self
    }

    /// Where [`get`](Self::get) puts `file`, whether or not it is there yet.
    ///
    /// Delete that path to make the next `get` fetch a fresh copy.
    ///
    /// # Errors
    ///
    /// [`Error::Data`] if the repository id, the revision, or `file` is
    /// malformed. `file` may name a subdirectory (`"onnx/model.onnx"`) but
    /// must be relative and must not contain `.` or `..` components.
    pub fn path(&self, file: &str) -> Result<PathBuf> {
        let mut segments = self.id.split('/');
        let valid_id = segments.by_ref().take(2).all(|segment| {
            is_file_name(segment)
                && !segment.contains("--")
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
        }) && segments.next().is_none();
        if !valid_id {
            return Err(Error::data(format!(
                "`{}` is not a Hugging Face repository id (expected `owner/name`)",
                self.id
            )));
        }
        if matches!(self.revision.as_str(), "" | "." | "..") {
            return Err(Error::data(format!(
                "`{}` is not a revision of `{}`",
                self.revision, self.id
            )));
        }
        if !file.split('/').all(is_file_name) {
            return Err(Error::data(format!(
                "`{file}` must be a relative path inside `{}` (no `.`, `..`, or empty components)",
                self.id
            )));
        }
        let kind = match self.kind {
            RepoKind::Model => "models",
            RepoKind::Dataset => "datasets",
        };
        Ok(self
            .cache
            .root()
            .join("huggingface")
            .join(format!("{kind}--{}", self.id.replace('/', "--")))
            .join(percent_encode(&self.revision))
            .join(file))
    }

    /// The local path of `file`, downloading it first if it is not cached.
    ///
    /// The body is streamed to disk, checked, and only then moved to its final
    /// name, so a file at that path is always complete. Its size must match
    /// what the server announced, and its SHA-256 must match when the Hub
    /// publishes one, which it does for LFS files (weights, in practice).
    ///
    /// A cached file is returned as it is, without network access and without
    /// hashing it again.
    ///
    /// # Errors
    ///
    /// [`Error::Data`] for a malformed name (see [`path`](Self::path)), an
    /// HTTP or connection failure, or a body with the wrong size or hash, and
    /// [`Error::Io`] if the cache cannot be written. After an interrupted
    /// download, calling `get` again resumes it.
    pub fn get(&self, file: &str) -> Result<PathBuf> {
        self.get_with_progress(file, |_, _| {})
    }

    /// [`get`](Self::get), calling `progress(done, total)` with byte counts as
    /// the download advances.
    ///
    /// A resumed download starts counting at the bytes it already has. Nothing
    /// is reported for a cached file.
    ///
    /// # Errors
    ///
    /// As [`get`](Self::get).
    pub fn get_with_progress(
        &self,
        file: &str,
        mut progress: impl FnMut(u64, u64),
    ) -> Result<PathBuf> {
        let path = self.path(file)?;
        if path.is_file() {
            return Ok(path);
        }
        let remote = self.locate(file)?;
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }

        let staged = staging_path(&path, remote.sha256.as_deref());
        if let Err(error) = self.stage(&remote, &staged, &mut progress) {
            // Without a digest in its name a partial file cannot be matched to
            // a later version of the remote one, so it is never resumed.
            if remote.sha256.is_none() {
                let _ = fs::remove_file(&staged);
            }
            return Err(error);
        }
        match fs::rename(&staged, &path) {
            // Another process finished the same download first.
            Err(_) if path.is_file() => Ok(path),
            Err(error) => Err(error.into()),
            Ok(()) => Ok(path),
        }
    }

    /// Asks the endpoint for the size and digest of `file`.
    fn locate(&self, file: &str) -> Result<Remote> {
        let kind = match self.kind {
            RepoKind::Model => "",
            RepoKind::Dataset => "datasets/",
        };
        let segments: Vec<String> = file.split('/').map(percent_encode).collect();
        let url = format!(
            "{}/{kind}{}/resolve/{}/{}",
            self.endpoint.trim_end_matches('/'),
            self.id,
            percent_encode(&self.revision),
            segments.join("/"),
        );
        let label = format!("{}/{file}", self.id);
        let (_, size, sha256) = self.send("HEAD", &url, &label, 0)?;
        let size = size.ok_or_else(|| {
            Error::data(format!(
                "the server did not say how large `{label}` is, so a download could not be checked"
            ))
        })?;
        Ok(Remote {
            url,
            label,
            size,
            sha256,
        })
    }

    /// Brings `staged` to the complete, verified contents of `remote`.
    ///
    /// Two processes may do this to one digest-named file at the same time.
    /// That is safe because neither ever truncates it below a valid prefix:
    /// both write the same bytes at the same offsets.
    fn stage(
        &self,
        remote: &Remote,
        staged: &Path,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<()> {
        let Remote { label, size, .. } = remote;
        let size = *size;
        let mut out = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(staged)?;
        if out.metadata()?.len() > size {
            out.set_len(0)?;
        }

        let mut buffer = vec![0u8; 64 * 1024];
        let mut hasher = Sha256::new();
        let mut done = 0u64;
        loop {
            let n = out.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            done += n as u64;
        }

        if done < size {
            let (response, ..) = self.send("GET", &remote.url, label, done)?;
            if response.status() == 206 {
                let expected = format!("bytes {done}-");
                if !response
                    .header("Content-Range")
                    .is_some_and(|range| range.starts_with(&expected))
                {
                    return Err(Error::data(format!(
                        "the server sent a different part of `{label}` than the one asked for"
                    )));
                }
            } else {
                // The whole file: either all of it was asked for, or the
                // server does not support ranges.
                out.seek(SeekFrom::Start(0))?;
                hasher = Sha256::new();
                done = 0;
            }
            let mut body = response.into_reader();
            while done <= size {
                let n = match body.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                    Err(error) => {
                        return Err(Error::data_with(
                            format!("download of `{label}` stopped at {done} of {size} bytes"),
                            error,
                        ));
                    }
                };
                done += n as u64;
                if done > size {
                    break;
                }
                out.write_all(&buffer[..n])?;
                hasher.update(&buffer[..n]);
                progress(done, size);
            }
        }

        if done < size {
            return Err(Error::data(format!(
                "download of `{label}` ended at {done} of {size} bytes"
            )));
        }
        let problem = if done > size {
            Some(format!("is longer than the announced {size} bytes"))
        } else {
            let found = hasher.finish_hex();
            remote
                .sha256
                .as_ref()
                .filter(|expected| **expected != found)
                .map(|expected| format!("has SHA-256 {found}, expected {expected}"))
        };
        if let Some(problem) = problem {
            // These bytes are wrong, so resuming from them could never succeed.
            drop(out);
            let _ = fs::remove_file(staged);
            return Err(Error::data(format!("downloaded `{label}` {problem}")));
        }
        out.sync_all()?;
        Ok(())
    }

    /// Sends one request, following redirects by hand, and returns the final
    /// response with the size and SHA-256 the *endpoint* gave for the file.
    ///
    /// By hand for two reasons. The Hub puts that metadata on the redirect
    /// itself, while the storage host behind it reports an `ETag` that looks
    /// like a SHA-256 of the file and is not one. And the token must go to the
    /// endpoint alone. A `HEAD` therefore stops at the redirect that leaves
    /// the endpoint.
    fn send(
        &self,
        method: &str,
        url: &str,
        label: &str,
        offset: u64,
    ) -> Result<(ureq::Response, Option<u64>, Option<String>)> {
        // Checked here because the HTTP client quotes a header it rejects.
        if let Some(token) = &self.token
            && !token.bytes().all(|byte| byte.is_ascii_graphic())
        {
            return Err(Error::data(
                "the Hugging Face token contains characters that cannot be sent in a header",
            ));
        }
        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(TIMEOUT)
            .timeout_read(TIMEOUT)
            .user_agent(concat!("rstorch/", env!("CARGO_PKG_VERSION")))
            .build();

        let home = origin(url).to_string();
        let mut url = url.to_string();
        let (mut size, mut sha256) = (None, None);
        for _ in 0..=MAX_REDIRECTS {
            let at_home = origin(&url) == home;
            // `identity`: a compressed body has neither the announced size nor
            // the announced digest.
            let mut request = agent
                .request(method, &url)
                .set("Accept-Encoding", "identity");
            if offset > 0 {
                request = request.set("Range", &format!("bytes={offset}-"));
            }
            if at_home && let Some(token) = &self.token {
                request = request.set("Authorization", &format!("Bearer {token}"));
            }
            let response = request.call().map_err(|error| match error {
                ureq::Error::Status(status, response) => {
                    status_error(label, &self.revision, status, &response)
                }
                // Rebuilt without the URL, which past a redirect is signed and
                // grants access to the file.
                ureq::Error::Transport(transport) => {
                    let detail = transport.message().unwrap_or_default();
                    let cause = std::error::Error::source(&transport)
                        .map(|source| format!(" ({source})"))
                        .unwrap_or_default();
                    Error::data(format!(
                        "failed to fetch `{label}`: {} {detail}{cause}",
                        transport.kind()
                    ))
                }
            })?;

            let redirected = (300..400).contains(&response.status());
            if at_home {
                let header = |name| response.header(name);
                size = size.or_else(|| header("X-Linked-Size")?.parse().ok());
                if !redirected && response.status() == 200 {
                    size = size.or_else(|| header("Content-Length")?.parse().ok());
                }
                sha256 = sha256.or_else(|| {
                    header("X-Linked-Etag")
                        .or_else(|| header("ETag"))
                        .and_then(sha256_from_etag)
                });
            }
            if !redirected {
                return Ok((response, size, sha256));
            }
            let next = response
                .header("Location")
                .and_then(|location| join_url(&url, location))
                .ok_or_else(|| {
                    Error::data(format!(
                        "fetching `{label}` led to a missing, malformed, or insecure redirect"
                    ))
                })?;
            if method == "HEAD" && origin(&next) != home {
                return Ok((response, size, sha256));
            }
            url = next;
        }
        Err(Error::data(format!(
            "fetching `{label}` took more than {MAX_REDIRECTS} redirects"
        )))
    }
}

impl std::fmt::Debug for HfRepo {
    /// Reports only whether a token is set.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfRepo")
            .field("kind", &self.kind)
            .field("id", &self.id)
            .field("revision", &self.revision)
            .field("endpoint", &self.endpoint)
            .field("token", &self.token.as_ref().map(|_| "<redacted>"))
            .field("cache", &self.cache)
            .finish()
    }
}

/// One remote file, as the endpoint describes it.
struct Remote {
    url: String,
    /// `owner/name/file`, for messages.
    label: String,
    size: u64,
    sha256: Option<String>,
}

fn status_error(label: &str, revision: &str, status: u16, response: &ureq::Response) -> Error {
    let hint = match status {
        401 | 403 => "; a private or gated repository needs a token with access (`HF_TOKEN`)",
        404 => "; no such repository, revision, or file",
        _ => "",
    };
    let code = response
        .header("X-Error-Code")
        .map(|code| format!(" {code}"))
        .unwrap_or_default();
    Error::data(format!(
        "failed to fetch `{label}` at revision `{revision}`: HTTP {status}{code}{hint}"
    ))
}

/// The file a download of `path` is written to before it is complete.
fn staging_path(path: &Path, sha256: Option<&str>) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(match sha256 {
        Some(sha256) => format!(".{name}.{sha256}.partial"),
        None => format!(
            ".{name}.tmp-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ),
    })
}

/// The digest in an `ETag` that is a quoted SHA-256. For a file outside LFS it
/// is a git object id instead, which this does not mistake for one.
fn sha256_from_etag(etag: &str) -> Option<String> {
    let digest = etag.trim().trim_matches('"');
    (digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then(|| digest.to_ascii_lowercase())
}

/// Whether `name` is one ordinary path component on every platform.
fn is_file_name(name: &str) -> bool {
    !matches!(name, "" | "." | "..")
        && !name
            .chars()
            .any(|c| matches!(c, '/' | '\\' | ':') || c.is_control())
}

/// Escapes everything but the characters RFC 3986 never requires escaping.
fn percent_encode(text: &str) -> String {
    use std::fmt::Write as _;
    text.bytes()
        .fold(String::with_capacity(text.len()), |mut out, byte| {
            if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
                out.push(char::from(byte));
            } else {
                let _ = write!(out, "%{byte:02X}");
            }
            out
        })
}

/// The `scheme://host:port` prefix of `url`.
fn origin(url: &str) -> &str {
    let host = url.find("://").map_or(0, |scheme| scheme + 3);
    let end = url[host..]
        .find(['/', '?', '#'])
        .map_or(url.len(), |path| host + path);
    &url[..end]
}

/// Resolves a `Location` header against the URL that sent it. `None` for
/// anything but an absolute URL or an absolute path, and for a step down from
/// HTTPS to HTTP.
fn join_url(base: &str, location: &str) -> Option<String> {
    let secure = base.starts_with("https://");
    if location.starts_with("https://") || (location.starts_with("http://") && !secure) {
        Some(location.to_string())
    } else if location.starts_with("//") {
        Some(format!(
            "{}{location}",
            if secure { "https:" } else { "http:" }
        ))
    } else if location.starts_with('/') {
        Some(format!("{}{location}", origin(base)))
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
