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
//! [`DatasetHub::default_cache`] unless [`with_cache`](HfRepo::with_cache) says
//! otherwise. A `/` or any other unusual character in the revision is
//! percent-encoded, so a revision is always one directory.
//!
//! # Freshness
//!
//! A cached file is never looked up again, so it stays what the revision was on
//! the day of the download. `main`, the default, can move: files fetched months
//! apart may come from different commits. Pin a commit hash with
//! [`with_revision`](HfRepo::with_revision) for reproducible results, and delete
//! [`path`](HfRepo::path) to refresh one file.
//!
//! # Interrupted and concurrent downloads
//!
//! Every download writes to a temporary file of its own in
//! `<root>/huggingface/.staging`, checks it, and only then puts it in place, so a
//! file at the final path is always complete however many processes fetch it at
//! once. No cached file is ever in that directory, whatever its name.
//!
//! For a large file (one the Hub stores in LFS, which is where it publishes a
//! SHA-256) the next [`get`](HfRepo::get) continues from what an interrupted
//! one left, even one that was killed. Small files start over.

use super::DatasetHub;
use super::sha::{Sha, sha256_hex};
use crate::error::{Error, Result};
use std::fs;
use std::hash::{BuildHasher as _, RandomState};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
/// The Hub answers with one redirect; a mirror may add a few of its own.
const MAX_REDIRECTS: usize = 5;
/// Limits one connect and one read, not the whole transfer, so a slow download
/// can take as long as it needs but a dead connection cannot hang forever.
const TIMEOUT: Duration = Duration::from_secs(30);
/// How long a temporary file must have gone unwritten before another download
/// of the same contents, which has taken over what it could use, deletes it.
/// Long, because a live file can go unwritten for a while: when resuming, all
/// that is already there is hashed first, and a network drive's clock may be
/// off. A wrong guess costs the other download a retry, nothing worse.
const ABANDONED_AFTER: Duration = Duration::from_secs(6 * 60 * 60);
/// The same for the temporary files of any other download, which may still be
/// worth resuming some days later.
const EXPIRED_AFTER: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// A Hugging Face Hub repository at one revision, whose files download into
/// the local cache on first use.
///
/// ```no_run
/// use rstorch::data::hub::HfRepo;
///
/// // A commit hash instead of a branch makes the result reproducible.
/// let repo = HfRepo::new("openai-community/gpt2")
///     .with_revision("607a30d783dfa663caf39e06633721c8d4cfcd7e");
/// let weights = repo.get_with_progress("model.safetensors", |done, total| {
///     eprint!("\r{}%", done * 100 / total.max(1));
/// })?;
/// # Ok::<(), rstorch::Error>(())
/// ```
///
/// # Freshness
///
/// The default revision, `main`, is a branch and can move, but a cached file is
/// never compared with the Hub again. Two files fetched at different times can
/// therefore come from different commits. Pin a commit hash, as above, for
/// reproducible results, and delete [`path`](Self::path) to refresh a file.
///
/// # Environment
///
/// [`new`](Self::new) and [`dataset`](Self::dataset) read two variables, both
/// shared with the official clients: `HF_ENDPOINT` replaces
/// `https://huggingface.co` (for a mirror), and `HF_TOKEN` is the access token
/// that private and gated repositories need. The token is sent to the endpoint
/// only, never to the storage host it redirects to, and appears in neither
/// error messages nor the `Debug` output. Passing an empty
/// one to [`with_token`](Self::with_token) opts out of an inherited `HF_TOKEN`.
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
    pub fn with_revision(mut self, revision: impl Into<String>) -> HfRepo {
        self.revision = revision.into();
        self
    }

    /// Download from `endpoint` instead of `HF_ENDPOINT` or
    /// `https://huggingface.co`.
    #[must_use]
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> HfRepo {
        self.endpoint = endpoint.into();
        self
    }

    /// Authenticate with `token` instead of `HF_TOKEN`, or, if it is empty,
    /// not at all.
    #[must_use]
    pub fn with_token(mut self, token: impl Into<String>) -> HfRepo {
        self.token = Some(token.into()).filter(|token| !token.is_empty());
        self
    }

    /// Store files under `cache` instead of [`DatasetHub::default_cache`].
    #[must_use]
    pub fn with_cache(mut self, cache: DatasetHub) -> HfRepo {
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
    /// what the server announced, and its content must match the hash the Hub
    /// publishes: a SHA-256 for LFS files (weights, in practice) and the git
    /// object id for the rest (or, from a mirror, a plain SHA-1). Only a mirror that passes on neither leaves the
    /// size as the sole check.
    ///
    /// A cached file is returned as it is, without network access. It is not
    /// compared with the Hub, where a branch such as the default `main` may
    /// have moved on, and unlike the files of
    /// [`DatasetHub::ensure_resource`] it is not hashed again. Pin a commit
    /// hash with [`with_revision`](Self::with_revision) for reproducibility, and
    /// delete [`path`](Self::path) to refresh the file.
    ///
    /// # Errors
    ///
    /// [`Error::Data`] for a malformed name (see [`path`](Self::path)), an
    /// HTTP or connection failure, or a body with the wrong size or hash. After
    /// an interrupted download, calling `get` again resumes it.
    ///
    /// Also [`Error::Data`] if the cache's file system ignores case, as is
    /// usual on macOS and Windows, and already holds a file or revision whose
    /// name differs only in that: the two would share one path. Names that a
    /// file system equates for another reason, such as a composed and a
    /// decomposed `é`, `ς` and `σ`, or `ß` and `ss`, are *not* detected, and one
    /// is served as the other.
    ///
    /// [`Error::Io`] if the cache cannot be written.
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
        self.check_case(file)?;
        if path.is_file() {
            return Ok(path);
        }
        let remote = self.locate(file)?;
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }

        let staging = Staging::new(self.cache.root(), &path, remote.digest.as_ref());
        fs::create_dir_all(&staging.dir)?;
        staging.resume(remote.size);
        let result = self
            .stage(&remote, &staging.own, &mut progress)
            .and_then(|()| staging.install(&path, &|| self.check_case(file)));
        if result.is_err() {
            staging.abandon();
        }
        result.map(|()| path)
    }

    /// Rejects a `file` whose path is taken by one that differs only in case,
    /// on a file system that does not tell them apart. Without this one would
    /// be served as the other.
    fn check_case(&self, file: &str) -> Result<()> {
        let revision = percent_encode(&self.revision);
        // The path without its file and revision: the repository's directory,
        // whose name the Hub itself does not distinguish by case.
        let path = self.path(file)?;
        let depth = file.split('/').count() + 1;
        let mut dir = path
            .ancestors()
            .nth(depth)
            .unwrap_or(Path::new(""))
            .to_path_buf();
        for name in std::iter::once(revision.as_str()).chain(file.split('/')) {
            let next = dir.join(name);
            if !next.exists() {
                break;
            }
            let entries: Vec<String> = fs::read_dir(&dir)?
                .flatten()
                .filter_map(|entry| entry.file_name().into_string().ok())
                .collect();
            // Only a name that differs in case is a clash. Some file systems
            // also list a name in another Unicode form than it was given.
            if !entries.iter().any(|entry| entry == name)
                && let Some(taken) = entries
                    .iter()
                    .find(|entry| entry.to_lowercase() == name.to_lowercase())
            {
                return Err(Error::data(format!(
                    "`{}/{file}` cannot be cached: `{name}` and the existing `{taken}` differ \
                     only in case, which the file system of {} ignores; use another cache \
                     directory for one of them",
                    self.id,
                    dir.display()
                )));
            }
            dir = next;
        }
        Ok(())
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
        let answer = self.send("HEAD", &url, &label, 0)?;
        let size = answer.size.ok_or_else(|| {
            Error::data(match answer.left_for {
                Some(elsewhere) => format!(
                    "the endpoint {} redirects `{label}` to {elsewhere} without describing it; \
                     if that is where the Hub is served, use it as the endpoint",
                    public_origin(&url)
                ),
                None => format!(
                    "the server did not say how large `{label}` is, so a download could not be \
                     checked"
                ),
            })
        })?;
        Ok(Remote {
            url,
            label,
            size,
            digest: answer.digest,
        })
    }

    /// Brings `staged`, which nobody else writes, to the complete and verified
    /// contents of `remote`. On an error it is left holding what can be resumed
    /// from, which is nothing if its bytes turned out to be wrong.
    fn stage(
        &self,
        remote: &Remote,
        staged: &Path,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<()> {
        let mut out = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(staged)?;
        if out.metadata()?.len() > remote.size {
            out.set_len(0)?;
        }
        let resumed = out.metadata()?.len() > 0;
        let mut problem = self.fill(&mut out, remote, progress)?;
        if problem.is_some() && resumed {
            // The fault may lie in the part that was already there.
            out.set_len(0)?;
            problem = self.fill(&mut out, remote, progress)?;
        }
        if let Some(problem) = problem {
            out.set_len(0)?;
            return Err(Error::data(format!(
                "downloaded `{}` {problem}",
                remote.label
            )));
        }
        out.sync_all()?;
        Ok(())
    }

    /// Appends to `out` whatever it lacks of `remote`, and says what is wrong
    /// with the result, if anything. An interruption is an error instead.
    fn fill(
        &self,
        out: &mut fs::File,
        remote: &Remote,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<Option<String>> {
        let Remote { label, size, .. } = remote;
        let size = *size;
        let mut digest = remote.digest.clone();
        let mut buffer = vec![0u8; 64 * 1024];
        let mut check = Check::new(digest.as_ref(), size);
        let mut done = 0u64;
        out.seek(SeekFrom::Start(0))?;
        loop {
            let n = out.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            check.update(&buffer[..n]);
            done += n as u64;
        }

        // Nothing to ask for if a SHA-256 is about to vouch for what is there.
        // Otherwise even an empty file is requested, not taken on trust.
        if done < size || !matches!(digest, Some(Digest::Sha256(_))) {
            let answer = self.send("GET", &remote.url, label, done)?;
            // Some servers only describe the file when it is really asked for.
            digest = digest.or(answer.digest);
            let response = answer.response;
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
                out.set_len(0)?;
                out.seek(SeekFrom::Start(0))?;
                check = Check::new(digest.as_ref(), size);
                done = 0;
            }
            let mut body = response.into_reader();
            loop {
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
                if n as u64 > size - done {
                    return Ok(Some(format!("is longer than the announced {size} bytes")));
                }
                out.write_all(&buffer[..n])?;
                check.update(&buffer[..n]);
                done += n as u64;
                progress(done, size);
            }
        }

        if done < size {
            return Err(Error::data(format!(
                "download of `{label}` ended at {done} of {size} bytes"
            )));
        }
        Ok(check.problem())
    }

    /// Sends one request, following redirects by hand, and returns the final
    /// response with the size and digest the *endpoint* gave for the file.
    ///
    /// By hand for two reasons. The Hub puts that metadata on the redirect
    /// itself, while the storage host behind it reports an `ETag` that looks
    /// like a SHA-256 of the file and is not one. And the token must go to the
    /// endpoint alone. A `HEAD` therefore stops at the redirect that leaves
    /// the endpoint.
    fn send(&self, method: &str, url: &str, label: &str, offset: u64) -> Result<Answer> {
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
        let (mut size, mut digest) = (None, None);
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
                digest = digest.or_else(|| {
                    ["X-Linked-Etag", "ETag"]
                        .into_iter()
                        .find_map(|name| Digest::from_etag(header(name)?))
                });
            }
            if !redirected {
                return Ok(Answer {
                    response,
                    size,
                    digest,
                    left_for: None,
                });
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
                return Ok(Answer {
                    response,
                    size,
                    digest,
                    left_for: Some(public_origin(&next)),
                });
            }
            url = next;
        }
        Err(Error::data(format!(
            "fetching `{label}` took more than {MAX_REDIRECTS} redirects"
        )))
    }
}

impl std::fmt::Debug for HfRepo {
    /// Reports whether a token is set, and only the origin of the endpoint: a
    /// URL can carry credentials too.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfRepo")
            .field("kind", &self.kind)
            .field("id", &self.id)
            .field("revision", &self.revision)
            .field("endpoint", &public_origin(&self.endpoint))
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
    digest: Option<Digest>,
}

/// What [`HfRepo::send`] came back with.
struct Answer {
    response: ureq::Response,
    size: Option<u64>,
    digest: Option<Digest>,
    /// The other origin a `HEAD` was redirected to, where it stopped.
    left_for: Option<String>,
}

/// The lowercase hex hash the Hub publishes for a file's contents.
#[derive(Clone)]
enum Digest {
    /// Of an LFS file.
    Sha256(String),
    /// Of a file in the git repository itself: its object id, the SHA-1 of a
    /// short header and the contents. A mirror that is not a git server may mean
    /// the contents alone, and nothing in the digest tells which.
    Sha1(String),
}

impl Digest {
    /// The digest in an `ETag` that is one, told apart by its length. A weak
    /// tag counts: a proxy weakens one because it may compress the body, which
    /// requests here rule out.
    fn from_etag(etag: &str) -> Option<Digest> {
        let etag = etag.trim();
        let etag = etag.strip_prefix("W/").unwrap_or(etag);
        let hex = etag.trim_matches('"').to_ascii_lowercase();
        if !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        match hex.len() {
            64 => Some(Digest::Sha256(hex)),
            40 => Some(Digest::Sha1(hex)),
            _ => None,
        }
    }
}

/// Compares contents, fed in chunks, with a [`Digest`].
struct Check {
    expected: Option<Digest>,
    /// One for each thing the digest can be of; one of them has to match.
    hashers: Vec<Sha>,
}

impl Check {
    /// For contents that are `size` bytes in all.
    fn new(expected: Option<&Digest>, size: u64) -> Check {
        let hashers = match expected {
            Some(Digest::Sha256(_)) => vec![Sha::sha256()],
            Some(Digest::Sha1(_)) => {
                let mut git = Sha::sha1();
                git.update(format!("blob {size}\0").as_bytes());
                vec![git, Sha::sha1()]
            }
            None => Vec::new(),
        };
        Check {
            expected: expected.cloned(),
            hashers,
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        for hasher in &mut self.hashers {
            hasher.update(bytes);
        }
    }

    /// What is wrong with the contents, if anything.
    fn problem(self) -> Option<String> {
        let (kind, expected) = match self.expected? {
            Digest::Sha256(hex) => ("SHA-256", hex),
            Digest::Sha1(hex) => ("git object id", hex),
        };
        let found: Vec<String> = self.hashers.into_iter().map(Sha::finish_hex).collect();
        (!found.contains(&expected)).then(|| {
            format!(
                "has {kind} {}, expected {expected}; if the revision is a branch, it may have \
                 moved during the download",
                found[0]
            )
        })
    }
}

/// The temporary files of one download, in a directory that holds nothing else.
///
/// No two downloads ever write to the same file. Each works on a randomly named
/// one of its [`own`](Self::own), and takes over what others left behind either
/// by renaming a [`parked`](Self::parked) file, which its writer has closed and
/// only one claimant can win, or by *copying* a file whose writer may still be
/// alive.
///
/// A file that is in use always has a recent modification time, from before
/// another download can see it as its own, or it would be taken for abandoned.
struct Staging {
    /// Apart from the cached files, which can have any name, but in the same
    /// cache, so that a finished file can be linked or renamed into place.
    dir: PathBuf,
    /// What the names of all temporary files for this destination and these
    /// contents start with.
    prefix: String,
    own: PathBuf,
    /// Where an interrupted download leaves its file for the next one. `None`
    /// without a SHA-256: what a later remote file has in common with this one
    /// is then unknown, so it cannot be resumed.
    parked: Option<PathBuf>,
}

impl Staging {
    fn new(root: &Path, path: &Path, digest: Option<&Digest>) -> Staging {
        let dir = root.join("huggingface").join(".staging");
        let destination = path.strip_prefix(root).unwrap_or(path).to_string_lossy();
        let sha256 = match digest {
            Some(Digest::Sha256(hex)) => Some(hex.as_str()),
            _ => None,
        };
        let key = sha256_hex(format!("{destination}\n{}", sha256.unwrap_or("")).as_bytes());
        let prefix = format!("{key}.tmp-");
        Staging {
            own: dir.join(format!("{prefix}{}", unique())),
            parked: sha256.map(|_| dir.join(format!("{key}.partial"))),
            prefix,
            dir,
        }
    }

    /// Everybody else's files, dead or alive, and whether they are for the same
    /// destination and contents.
    fn others(&self) -> Vec<(PathBuf, fs::Metadata, bool)> {
        fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| entry.path() != self.own)
            .filter_map(|entry| {
                let related = entry.file_name().to_str()?.starts_with(&self.prefix);
                Some((entry.path(), entry.metadata().ok()?, related))
            })
            .collect()
    }

    /// Starts [`own`](Self::own) off with as much of the file as an earlier
    /// download got, and clears abandoned files away. Best effort: whatever
    /// fails here only means downloading more.
    fn resume(&self, size: u64) {
        let others = self.others();
        if let Some(parked) = &self.parked {
            // A rename keeps the modification time, so refresh it beforehand.
            if let Ok(file) = fs::File::options().write(true).open(parked) {
                let _ = file.set_modified(SystemTime::now());
            }
            if fs::rename(parked, &self.own).is_err()
                && let Some((furthest, ..)) = others
                    .iter()
                    .filter(|(_, metadata, related)| {
                        *related && (1..=size).contains(&metadata.len())
                    })
                    .max_by_key(|(_, metadata, _)| metadata.len())
            {
                let _ = copy_new(furthest, &self.own);
            }
        }
        for (path, metadata, related) in others {
            let idle = metadata.modified().ok().and_then(|at| at.elapsed().ok());
            let limit = if related {
                ABANDONED_AFTER
            } else {
                EXPIRED_AFTER
            };
            if idle.is_some_and(|idle| idle > limit) {
                let _ = fs::remove_file(path);
            }
        }
    }

    /// Puts the verified [`own`](Self::own) file at `path`, unless another
    /// download was faster, and removes what is left for the same contents. A
    /// download that is still writing to one of those files ends up here too,
    /// finds it gone, and settles for `path`.
    ///
    /// `check` tells whether `path` goes by its own name. On an error the
    /// verified file is still there.
    fn install(&self, path: &Path, check: &dyn Fn() -> Result<()>) -> Result<()> {
        // Finds a directory of another spelling, which is there by now.
        check()?;
        match place(&self.own, path, check) {
            Err(Error::Io(error)) if error.kind() == ErrorKind::CrossesDevices => {
                // The destination is a mount or a link to one, so the last step
                // has to start from beside it.
                let near = path.with_file_name(format!(".{}.tmp", unique()));
                let result = copy_new(&self.own, &near)
                    .and_then(|file| file.sync_all())
                    .map_err(Error::from)
                    .and_then(|()| place(&near, path, check));
                let _ = fs::remove_file(near);
                result?;
            }
            Err(Error::Io(_)) if !self.own.exists() => {
                if !path.is_file() {
                    return Err(Error::data(format!(
                        "the temporary file for {} was removed during the download; try again",
                        path.display()
                    )));
                }
                check()?;
            }
            result => result?,
        }
        let _ = fs::remove_file(&self.own);
        for (other, _, related) in self.others() {
            if related {
                let _ = fs::remove_file(other);
            }
        }
        if let Some(parked) = &self.parked {
            let _ = fs::remove_file(parked);
        }
        Ok(())
    }

    /// Parks the unfinished file for the next download, unless there is nothing
    /// to resume or another one got further.
    fn abandon(&self) {
        let len = |path: &Path| fs::metadata(path).map_or(0, |metadata| metadata.len());
        match &self.parked {
            Some(parked) if len(&self.own) > len(parked) => {
                let _ = fs::rename(&self.own, parked);
            }
            _ => {
                let _ = fs::remove_file(&self.own);
            }
        }
    }
}

/// Makes `from` available at `path`, on the same file system, if nothing is
/// there yet. `from` itself may or may not remain.
fn place(from: &Path, path: &Path, check: &dyn Fn() -> Result<()>) -> Result<()> {
    // Unlike a rename a link never replaces a file. That matters if two
    // downloads finish together whose names the file system does not tell apart:
    // the second would replace the contents under the first one's name.
    match fs::hard_link(from, path) {
        Ok(()) => return Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists && path.is_file() => {
            return check();
        }
        // Not every file system has links. Without them two such names can
        // still clash for a moment, until the second download withdraws the
        // file for both.
        Err(_) => {}
    }
    fs::rename(from, path)?;
    check().inspect_err(|_| {
        let _ = fs::remove_file(path);
    })
}

/// Copies `from` to the new file `to`, which gets a modification time of now;
/// `fs::copy` can preserve the old one.
fn copy_new(from: &Path, to: &Path) -> std::io::Result<fs::File> {
    let mut source = fs::File::open(from)?;
    let mut copy = fs::File::options().write(true).create_new(true).open(to)?;
    std::io::copy(&mut source, &mut copy)?;
    Ok(copy)
}

/// A part for a file name that no other process comes up with. Random and not
/// the process id, which containers that share a cache volume have in common.
fn unique() -> String {
    format!("{:016x}", RandomState::new().hash_one(SystemTime::now()))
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

/// [`origin`] without the credentials a URL can carry, fit to be printed.
fn public_origin(url: &str) -> String {
    let origin = origin(url);
    match (origin.split_once("://"), origin.rsplit_once('@')) {
        (Some((scheme, _)), Some((_, host))) => format!("{scheme}://{host}"),
        (None, Some((_, host))) => host.to_string(),
        (_, None) => origin.to_string(),
    }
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
