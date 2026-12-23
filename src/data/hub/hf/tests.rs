use super::*;
use crate::data::hub::sha::sha256_hex;
use std::io::{BufRead as _, BufReader};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};

/// One request as the server saw it: the start line and lower-cased headers.
#[derive(Debug, Clone)]
struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn offset(&self) -> usize {
        self.header("range").map_or(0, |range| {
            let range = range.strip_prefix("bytes=").unwrap();
            range.strip_suffix('-').unwrap().parse().unwrap()
        })
    }
}

/// An HTTP server on a free local port, with a thread for each connection,
/// which it closes after one answer.
struct Server {
    url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    /// Answers with the raw bytes `respond` returns.
    fn start(respond: impl Fn(&Request) -> Vec<u8> + Send + Sync + 'static) -> Server {
        Server::streaming(move |request, stream| {
            let _ = stream.write_all(&respond(request));
        })
    }

    /// Lets `answer` write to the connection at its own pace.
    fn streaming(answer: impl Fn(&Request, &mut TcpStream) + Send + Sync + 'static) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        let answer = Arc::new(answer);
        // Runs until the test process exits; `accept` has no other end.
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (log, answer) = (Arc::clone(&log), Arc::clone(&answer));
                std::thread::spawn(move || {
                    let mut stream = stream.unwrap();
                    let request = read_request(&stream);
                    log.lock().unwrap().push(request.clone());
                    answer(&request, &mut stream);
                });
            }
        });
        Server { url, requests }
    }

    fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}

fn read_request(stream: &TcpStream) -> Request {
    let mut lines = BufReader::new(stream).lines().map(Result::unwrap);
    let start = lines.next().unwrap();
    let mut words = start.split(' ').map(str::to_string);
    Request {
        method: words.next().unwrap(),
        path: words.next().unwrap(),
        headers: lines
            .take_while(|line| !line.is_empty())
            .map(|line| {
                let (name, value) = line.split_once(": ").unwrap();
                (name.to_ascii_lowercase(), value.to_string())
            })
            .collect(),
    }
}

/// A response whose `Content-Length` is `announced`, whatever `body` holds.
fn reply(status: &str, headers: &[(&str, &str)], announced: usize, body: &[u8]) -> Vec<u8> {
    let mut out = format!("HTTP/1.1 {status}\r\nContent-Length: {announced}\r\n");
    for (name, value) in headers {
        out += &format!("{name}: {value}\r\n");
    }
    out += "Connection: close\r\n\r\n";
    let mut out = out.into_bytes();
    out.extend(body);
    out
}

fn reply_to(request: &Request, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let sent = if request.method == "HEAD" { &[] } else { body };
    reply("200 OK", headers, body.len(), sent)
}

/// A server that behaves like the Hub for one LFS file: a redirect carrying
/// the metadata, to storage that supports ranges and whose own `ETag` looks
/// like a SHA-256 but is not the file's. Each storage response is cut off
/// after `limits[n]` bytes of what it announced.
fn lfs_server(body: &'static [u8], sha256: &str, limits: &'static [usize]) -> (Server, Server) {
    let served = Mutex::new(0);
    let storage = Server::start(move |request| {
        let rest = &body[request.offset()..];
        let mut served = served.lock().unwrap();
        let sent = rest.len().min(*limits.get(*served).unwrap_or(&usize::MAX));
        *served += 1;
        let etag = format!("\"{}\"", "ab".repeat(32));
        let range = format!(
            "bytes {}-{}/{}",
            request.offset(),
            body.len() - 1,
            body.len()
        );
        let (status, headers) = if request.offset() > 0 {
            (
                "206 Partial Content",
                vec![("ETag", etag.as_str()), ("Content-Range", range.as_str())],
            )
        } else {
            ("200 OK", vec![("ETag", etag.as_str())])
        };
        reply(status, &headers, rest.len(), &rest[..sent])
    });
    let location = format!("{}/blob?signature=secret", storage.url);
    let etag = format!("\"{sha256}\"");
    let hub = Server::start(move |_| {
        let headers = [
            ("Location", location.as_str()),
            ("X-Linked-Size", &body.len().to_string()),
            ("X-Linked-Etag", &etag),
        ];
        reply("302 Found", &headers, 5, b"Found")
    });
    (hub, storage)
}

/// A cache directory removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let root = std::env::temp_dir().join(format!("rstorch-hf-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        Scratch(root)
    }

    fn repo(&self, server: &Server) -> HfRepo {
        HfRepo::new("owner/name")
            .with_endpoint(&server.url)
            .with_token("hf_secret")
            .with_cache(DatasetHub::new(&self.0))
    }

    /// The temporary files, of any download.
    fn staged(&self) -> Vec<PathBuf> {
        list(&self.0.join("huggingface/.staging"))
    }
}

/// What is in `dir`, if it exists, but for the `._` files in which macOS keeps
/// attributes on a file system that has none.
fn list(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap())
        .filter(|entry| !entry.file_name().to_string_lossy().starts_with("._"))
        .map(|entry| entry.path())
        .collect()
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// 200 kB, so a body takes several reads of the 64 KiB buffer.
fn weights() -> &'static [u8] {
    static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    BYTES.get_or_init(|| (0..200_000u32).map(|i| ((i * 7) >> 3) as u8).collect())
}

#[test]
fn a_small_file_downloads_once_and_is_then_served_from_the_cache() {
    let scratch = Scratch::new("small");
    let server = Server::start(|request| reply_to(request, &[("ETag", "\"10c6\"")], b"{}"));
    let repo = scratch.repo(&server).with_revision("refs/pr/1");

    let path = repo.get("sub dir/config.json").unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"{}");
    assert_eq!(
        path,
        scratch
            .0
            .join("huggingface/models--owner--name/refs%2Fpr%2F1/sub dir/config.json")
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 2); // HEAD, then GET
    for request in &requests {
        assert_eq!(
            request.path,
            "/owner/name/resolve/refs%2Fpr%2F1/sub%20dir/config.json"
        );
        assert_eq!(request.header("authorization"), Some("Bearer hf_secret"));
        assert_eq!(request.header("accept-encoding"), Some("identity"));
    }

    assert_eq!(repo.get("sub dir/config.json").unwrap(), path);
    assert_eq!(
        server.requests().len(),
        2,
        "a cache hit must stay off the network"
    );
    assert!(scratch.staged().is_empty());
}

#[test]
fn a_dataset_repository_has_its_own_url_and_directory() {
    let scratch = Scratch::new("dataset");
    let server = Server::start(|request| reply_to(request, &[], b"a,b"));
    let path = HfRepo::dataset("owner/name")
        .with_endpoint(format!("{}/", server.url))
        .with_token("")
        .with_cache(DatasetHub::new(&scratch.0))
        .get("train.csv")
        .unwrap();
    assert!(path.ends_with("huggingface/datasets--owner--name/main/train.csv"));
    let request = &server.requests()[0];
    assert_eq!(request.path, "/datasets/owner/name/resolve/main/train.csv");
    assert_eq!(
        request.header("authorization"),
        None,
        "an empty token is none"
    );
}

/// The digest comes from the Hub's redirect and not from the storage host's
/// `ETag`, and the token never leaves the Hub.
#[test]
fn an_lfs_file_is_verified_against_the_hub_and_the_token_stays_there() {
    let scratch = Scratch::new("lfs");
    let (hub, storage) = lfs_server(weights(), &sha256_hex(weights()), &[]);
    let mut seen = Vec::new();
    let path = scratch
        .repo(&hub)
        .get_with_progress("model.safetensors", |done, total| seen.push((done, total)))
        .unwrap();

    assert_eq!(fs::read(path).unwrap(), weights());
    let total = weights().len() as u64;
    assert_eq!(seen.last(), Some(&(total, total)));
    assert!(seen.is_sorted() && seen.len() > 1, "{seen:?}");

    assert!(
        hub.requests()
            .iter()
            .all(|request| request.header("authorization").is_some())
    );
    let stored = storage.requests();
    assert_eq!(stored.len(), 1, "HEAD must stop at the Hub");
    assert_eq!(stored[0].header("authorization"), None);
}

#[test]
fn an_interrupted_download_resumes_where_it_stopped() {
    let scratch = Scratch::new("resume");
    let (hub, storage) = lfs_server(weights(), &sha256_hex(weights()), &[70_000, 50_000]);
    let repo = scratch.repo(&hub);
    for _ in 0..2 {
        let error = repo.get("model.safetensors").unwrap_err();
        assert!(matches!(error, Error::Data { .. }), "{error:?}");
        assert!(!repo.path("model.safetensors").unwrap().exists());
        assert_eq!(scratch.staged().len(), 1);
    }

    let mut first = None;
    let path = repo
        .get_with_progress("model.safetensors", |done, _| {
            first.get_or_insert(done);
        })
        .unwrap();
    assert_eq!(fs::read(path).unwrap(), weights());
    assert!(first.unwrap() > 120_000);
    let offsets: Vec<usize> = storage.requests().iter().map(Request::offset).collect();
    assert_eq!(offsets, [0, 70_000, 120_000]);
    assert!(scratch.staged().is_empty());
}

/// Writes `bytes` where a download of `file` would have left them: parked, or
/// in the working file of a process that was killed.
fn leave_behind(repo: &HfRepo, file: &str, digest: &str, killed: bool, bytes: &[u8]) -> PathBuf {
    let digest = Digest::Sha256(digest.to_string());
    let path = repo.path(file).unwrap();
    let staging = Staging::new(repo.cache.root(), &path, Some(&digest));
    fs::create_dir_all(&staging.dir).unwrap();
    let left = if killed {
        staging.own
    } else {
        staging.parked.unwrap()
    };
    fs::write(&left, bytes).unwrap();
    left
}

#[test]
fn a_killed_download_is_resumed_from_its_temporary_file() {
    let scratch = Scratch::new("killed");
    let digest = sha256_hex(weights());
    let (hub, storage) = lfs_server(weights(), &digest, &[10, usize::MAX]);
    let repo = scratch.repo(&hub);
    let left = leave_behind(&repo, "m.bin", &digest, true, &weights()[..5000]);

    // Its writer may still be alive, so the file is copied and left alone
    // until it has been idle for long enough.
    repo.get("m.bin").unwrap_err();
    assert_eq!(fs::read(&left).unwrap(), &weights()[..5000]);
    set_age(&left, 2 * ABANDONED_AFTER);

    assert_eq!(fs::read(repo.get("m.bin").unwrap()).unwrap(), weights());
    let offsets: Vec<usize> = storage.requests().iter().map(Request::offset).collect();
    assert_eq!(offsets, [5000, 5010]);
    assert!(scratch.staged().is_empty());
}

fn set_age(path: &Path, age: Duration) {
    let file = fs::File::options().write(true).open(path).unwrap();
    file.set_modified(SystemTime::now() - age).unwrap();
}

/// Restarting several processes a day after they were stopped: whichever takes
/// the old file over must not look abandoned to the others.
#[test]
fn simultaneous_downloads_resume_an_old_leftover() {
    let scratch = Scratch::new("aged");
    let digest = sha256_hex(weights());
    let (hub, _storage) = lfs_server(weights(), &digest, &[]);
    let repo = scratch.repo(&hub);
    for round in 0..40 {
        let left = leave_behind(
            &repo,
            "m.bin",
            &digest,
            round % 2 == 0,
            &weights()[..150_000],
        );
        set_age(&left, 2 * ABANDONED_AFTER);
        let downloads: Vec<_> = (0..2 + round % 3)
            .map(|_| get_in_background(&repo))
            .collect();
        for download in downloads {
            let path = download.join().unwrap().unwrap();
            assert_eq!(fs::read(path).unwrap(), weights());
        }
        assert!(scratch.staged().is_empty());
        fs::remove_file(repo.path("m.bin").unwrap()).unwrap();
    }
}

/// The same with the second download starting while the first, which took the
/// old file over, still waits for the network.
#[test]
fn a_resumed_old_leftover_is_not_abandoned() {
    for killed in [false, true] {
        let scratch = Scratch::new(&format!("aged-{killed}"));
        let gated = Gated::start(0, vec![weights().to_vec(), weights().to_vec()]);
        let repo = scratch.repo(&gated.server);
        let digest = sha256_hex(weights());
        let left = leave_behind(&repo, "m.bin", &digest, killed, &weights()[..5000]);
        set_age(&left, 2 * ABANDONED_AFTER);
        let first = get_in_background(&repo);
        gated.until("GET", 1);
        let second = get_in_background(&repo);
        gated.until("GET", 2);
        gated.transfers[0].open();
        let path = first.join().unwrap().unwrap();
        gated.transfers[1].open();
        assert_eq!(second.join().unwrap().unwrap(), path);
        assert_eq!(fs::read(&path).unwrap(), weights());
    }
}

/// What a branch pointed to before it moved is never asked for again.
#[test]
fn leftovers_of_other_contents_expire() {
    let scratch = Scratch::new("expire");
    let server = Server::start(|request| reply_to(request, &[], b"{}"));
    let repo = scratch.repo(&server);
    let old = "0".repeat(64);
    let expired = leave_behind(&repo, "m.bin", &old, false, b"old");
    set_age(&expired, 2 * EXPIRED_AFTER);
    let recent = leave_behind(&repo, "n.bin", &old, true, b"recent");
    set_age(&recent, 2 * ABANDONED_AFTER);
    repo.get("config.json").unwrap();
    assert_eq!(scratch.staged(), [recent]);
}

#[test]
fn a_download_whose_temporary_file_vanishes_says_so() {
    let scratch = Scratch::new("vanish");
    let gated = Gated::start(1000, vec![weights().to_vec()]);
    let repo = scratch.repo(&gated.server);
    let download = get_in_background(&repo);
    gated.until("GET", 1);
    for file in scratch.staged() {
        fs::remove_file(file).unwrap();
    }
    gated.transfers[0].open();
    let error = download.join().unwrap().unwrap_err().to_string();
    assert!(error.contains("removed during the download"), "{error}");
}

/// The first of two downloads that finish together keeps its place.
#[test]
fn placing_a_file_never_replaces_one() {
    let scratch = Scratch::new("place");
    fs::create_dir_all(&scratch.0).unwrap();
    let [from, to] = ["from", "to"].map(|name| scratch.0.join(name));
    fs::write(&from, "new").unwrap();
    place(&from, &to, &|| Ok(())).unwrap();
    assert_eq!(fs::read(&to).unwrap(), b"new");
    fs::write(scratch.0.join("late"), "late").unwrap();
    place(&scratch.0.join("late"), &to, &|| Ok(())).unwrap();
    assert_eq!(fs::read(&to).unwrap(), b"new");
}

/// Runs where a second file system is at hand: `/dev/shm` on Linux, elsewhere
/// the directory in `RSTORCH_OTHER_FILE_SYSTEM`.
#[cfg(unix)]
#[test]
fn a_repository_directory_can_be_on_another_file_system() {
    use std::os::unix::fs::MetadataExt as _;
    let elsewhere = std::env::var_os("RSTORCH_OTHER_FILE_SYSTEM")
        .map_or_else(|| PathBuf::from("/dev/shm"), PathBuf::from);
    let scratch = Scratch::new("cross-device");
    fs::create_dir_all(scratch.0.join("huggingface")).unwrap();
    let device = |path: &Path| fs::metadata(path).map(|metadata| metadata.dev()).ok();
    if !elsewhere.is_dir() || device(&elsewhere) == device(&scratch.0) {
        return;
    }
    let target = Scratch(elsewhere.join(format!("rstorch-hf-{}", std::process::id())));
    fs::create_dir_all(&target.0).unwrap();
    let link = scratch.0.join("huggingface/models--owner--name");
    std::os::unix::fs::symlink(&target.0, link).unwrap();

    let (hub, _storage) = lfs_server(weights(), &sha256_hex(weights()), &[]);
    let path = scratch.repo(&hub).get("m.bin").unwrap();
    assert_eq!(fs::read(path).unwrap(), weights());
    assert!(scratch.staged().is_empty());
    assert_eq!(list(&target.0.join("main")), [target.0.join("main/m.bin")]);
}

/// Damage in what an earlier download left must not fail every later one.
#[test]
fn a_damaged_partial_file_costs_a_restart_and_nothing_else() {
    let scratch = Scratch::new("damaged");
    let digest = sha256_hex(weights());
    let (hub, storage) = lfs_server(weights(), &digest, &[]);
    let repo = scratch.repo(&hub);
    leave_behind(&repo, "m.bin", &digest, false, &[0xEE; 5000]);
    assert_eq!(fs::read(repo.get("m.bin").unwrap()).unwrap(), weights());
    let offsets: Vec<usize> = storage.requests().iter().map(Request::offset).collect();
    assert_eq!(offsets, [5000, 0]);
}

/// A latch the server waits on in the middle of a transfer.
#[derive(Default)]
struct Gate(Mutex<bool>, Condvar);

impl Gate {
    fn open(&self) {
        *self.0.lock().unwrap() = true;
        self.1.notify_all();
    }

    fn wait(&self) {
        drop(self.1.wait_while(self.0.lock().unwrap(), |open| !*open));
    }
}

/// A server of one LFS file whose `n`th transfer sends `bodies[n]`, stops after
/// `upfront` bytes until gate `n` opens, and then sends the rest, or for a body
/// shorter than announced nothing more. The third `HEAD` waits for `late`.
struct Gated {
    server: Server,
    transfers: Arc<Vec<Gate>>,
    late: Arc<Gate>,
}

impl Gated {
    fn start(upfront: usize, bodies: Vec<Vec<u8>>) -> Gated {
        let transfers: Arc<Vec<Gate>> = Arc::new(bodies.iter().map(|_| Gate::default()).collect());
        let late = Arc::new(Gate::default());
        let (gates, late_head) = (Arc::clone(&transfers), Arc::clone(&late));
        let counts = Mutex::new((0, 0));
        let etag = format!("\"{}\"", sha256_hex(weights()));
        let server = Server::streaming(move |request, stream| {
            let total = weights().len();
            let size = total.to_string();
            let range = format!("bytes {}-{}/{total}", request.offset(), total - 1);
            let headers = [
                ("X-Linked-Etag", etag.as_str()),
                ("X-Linked-Size", &size),
                ("Content-Range", &range),
            ];
            let number = {
                let mut counts = counts.lock().unwrap();
                let count = if request.method == "HEAD" {
                    &mut counts.0
                } else {
                    &mut counts.1
                };
                *count += 1;
                *count - 1
            };
            if request.method == "HEAD" {
                if number == 2 {
                    late_head.wait();
                }
                let _ = stream.write_all(&reply("200 OK", &headers, total, b""));
                return;
            }
            let status = if request.offset() > 0 {
                "206 Partial Content"
            } else {
                "200 OK"
            };
            let rest = &bodies[number][request.offset().min(bodies[number].len())..];
            let (first, last) = rest.split_at(rest.len().min(upfront));
            let announced = total - request.offset();
            let _ = stream.write_all(&reply(status, &headers, announced, first));
            gates[number].wait();
            let _ = stream.write_all(last);
        });
        Gated {
            server,
            transfers,
            late,
        }
    }

    /// Waits until `count` requests with `method` have come in, and then until
    /// the download has probably written what they were answered with.
    fn until(&self, method: &str, count: usize) {
        let seen = |request: &&Request| request.method == method;
        while self.server.requests().iter().filter(seen).count() < count {
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn get_in_background(repo: &HfRepo) -> std::thread::JoinHandle<Result<PathBuf>> {
    let repo = repo.clone();
    std::thread::spawn(move || repo.get("m.bin"))
}

/// `first` and `second` download together. `third` found nothing cached before
/// `first` finished, and starts its own transfer after. When `second` then
/// finishes, it must install the file it verified and not `third`'s beginnings.
#[test]
fn a_finishing_download_never_installs_the_file_of_another() {
    let scratch = Scratch::new("race-rename");
    let gated = Gated::start(
        1000,
        vec![
            weights().to_vec(),
            weights().to_vec(),
            weights()[..1000].to_vec(),
        ],
    );
    let repo = scratch.repo(&gated.server);
    let first = get_in_background(&repo);
    gated.until("GET", 1);
    let second = get_in_background(&repo);
    gated.until("GET", 2);
    let third = get_in_background(&repo);
    gated.until("HEAD", 3);

    gated.transfers[0].open();
    let path = first.join().unwrap().unwrap();
    assert_eq!(fs::read(&path).unwrap(), weights());
    gated.late.open();
    gated.until("GET", 3);
    gated.transfers[1].open();
    assert_eq!(second.join().unwrap().unwrap(), path);
    assert_eq!(fs::read(&path).unwrap(), weights());
    gated.transfers[2].open();
    third.join().unwrap().unwrap_err();
    assert_eq!(fs::read(&path).unwrap(), weights());
}

/// Repository files can have any name, including ones that look like a
/// temporary file of a download, and stay cached whatever happens around them.
#[test]
fn cached_files_are_never_mistaken_for_temporary_ones() {
    let scratch = Scratch::new("lookalike");
    let digest = sha256_hex(weights());
    let etag = format!("\"{digest}\"");
    let server = Server::start(move |request| {
        if request.path.ends_with("m.bin") {
            reply_to(request, &[("ETag", &etag)], weights())
        } else {
            reply_to(request, &[], b"precious")
        }
    });
    let repo = scratch.repo(&server);
    let lookalikes = [
        format!(".m.bin.{digest}.partial"),
        format!(".m.bin.{digest}.tmp-0123456789abcdef"),
        ".config.json.tmp-0123456789abcdef".to_string(),
        ".staging/0123.partial".to_string(),
    ];
    for name in &lookalikes {
        set_age(&repo.get(name).unwrap(), 2 * EXPIRED_AFTER);
    }
    repo.get("m.bin").unwrap();
    repo.get("config.json").unwrap();
    for name in &lookalikes {
        let path = repo.path(name).unwrap();
        assert_eq!(
            fs::read(path).ok().as_deref(),
            Some(&b"precious"[..]),
            "{name}"
        );
    }
}

/// A server need not describe the file to a `HEAD`, only to the `GET`.
#[test]
fn a_digest_that_only_the_get_response_carries_is_checked() {
    // `printf '{}' | git hash-object --stdin`, and as SHA-256.
    let git = "\"9e26dfeeb6e641a33dae4961196235bdb965b21b\"";
    let sha = format!("\"{}\"", sha256_hex(b"{}"));
    let storage = Server::start(|request| {
        let body = if request.path.contains("good") {
            b"{}"
        } else {
            b"[]"
        };
        reply_to(
            request,
            &[("ETag", &format!("\"{}\"", "ab".repeat(32)))],
            body,
        )
    });
    let blob = storage.url.clone();
    let server = Server::start(move |request| {
        let good = request.path.contains("good");
        if request.method == "HEAD" {
            return reply("200 OK", &[], 2, b"");
        }
        if request.path.contains("lfs") {
            let location = format!("{blob}/{}", if good { "good" } else { "bad" });
            let headers = [("Location", location.as_str()), ("X-Linked-Etag", &sha)];
            return reply("302 Found", &headers, 0, b"");
        }
        let tag = if request.path.contains("weak") {
            format!("W/{git}")
        } else {
            git.to_string()
        };
        reply_to(request, &[("ETag", &tag)], if good { b"{}" } else { b"[]" })
    });
    let scratch = Scratch::new("get-digest");
    let repo = scratch.repo(&server);
    for kind in ["git", "weak", "lfs"] {
        let path = repo.get(&format!("{kind}-good")).unwrap();
        assert_eq!(fs::read(path).unwrap(), b"{}", "{kind}");
        let bad = format!("{kind}-bad");
        let error = repo.get(&bad).map_err(|error| error.to_string());
        assert!(
            error.as_ref().is_err_and(|e| e.contains("expected")),
            "{kind}: {error:?}"
        );
        assert!(!repo.path(&bad).unwrap().exists(), "{kind}");
    }
}

/// On a file system that ignores case these are one path, and on others two.
/// Either way nobody is handed the contents of the other file.
#[test]
fn names_that_differ_only_in_case_are_never_confused() {
    let server = Server::start(|request| reply_to(request, &[], request.path.as_bytes()));
    for (case, first, second) in [
        ("file", ("main", "VEC1"), ("main", "vec1")),
        ("directory", ("main", "Sub/x"), ("main", "sub/x")),
        ("revision", ("Dev", "x"), ("dev", "x")),
    ] {
        let scratch = Scratch::new(&format!("case-{case}"));
        let get = |(revision, file): (&str, &str)| {
            let repo = scratch.repo(&server).with_revision(revision);
            repo.get(file).map(|path| fs::read_to_string(path).unwrap())
        };
        let expected = |(revision, file)| format!("/owner/name/resolve/{revision}/{file}");
        assert_eq!(get(first).unwrap(), expected(first));
        let ignores_case = scratch
            .repo(&server)
            .with_revision(second.0)
            .path(second.1)
            .unwrap()
            .exists();
        match get(second) {
            Ok(contents) => assert_eq!(contents, expected(second), "{case}"),
            Err(error) => {
                assert!(ignores_case, "{case}: {error}");
                let error = error.to_string();
                for name in [first, second] {
                    let differing = if case == "revision" { name.0 } else { name.1 };
                    let component = differing.split('/').next().unwrap();
                    assert!(error.contains(&format!("`{component}`")), "{error}");
                }
            }
        }
        assert_eq!(get(first).unwrap(), expected(first), "{case}");
    }
}

/// As above, but with nothing in place yet when either of them looks.
#[test]
fn names_that_differ_only_in_case_are_never_confused_when_downloaded_together() {
    let scratch = Scratch::new("case-together");
    let server = Server::start(|request| reply_to(request, &[], request.path.as_bytes()));
    for round in 0..100 {
        let repo = scratch.repo(&server).with_revision(format!("r{round}"));
        let names = ["VEC1", "vec1"];
        let own = |name| format!("/owner/name/resolve/r{round}/{name}");
        let read = |path: PathBuf| fs::read_to_string(path).unwrap();
        let start = std::sync::Barrier::new(2);
        let results = std::thread::scope(|scope| {
            names
                .map(|name| {
                    let (repo, start) = (&repo, &start);
                    scope.spawn(move || {
                        start.wait();
                        repo.get(name).map(read)
                    })
                })
                .map(|download| download.join().unwrap())
        });
        assert!(results.iter().any(Result::is_ok), "{results:?}");
        for (name, result) in names.into_iter().zip(results) {
            // Whoever got a file got the right one, and still does.
            if let Ok(contents) = result {
                assert_eq!(contents, own(name));
                assert_eq!(read(repo.get(name).unwrap()), own(name));
            } else {
                repo.get(name).unwrap_err();
            }
        }
    }
}

/// Two transfers of one digest, one of which carries other bytes.
#[test]
fn a_download_that_goes_wrong_does_not_damage_an_installed_file() {
    let scratch = Scratch::new("race-corrupt");
    let wrong = vec![0xEE; weights().len()];
    let gated = Gated::start(1000, vec![weights().to_vec(), wrong.clone(), wrong]);
    let repo = scratch.repo(&gated.server);
    let good = get_in_background(&repo);
    gated.until("GET", 1);
    let bad = get_in_background(&repo);
    gated.until("GET", 2);

    gated.transfers[0].open();
    let path = good.join().unwrap().unwrap();
    gated.transfers[1].open();
    gated.transfers[2].open();
    let error = bad.join().unwrap().unwrap_err().to_string();
    assert!(error.contains("SHA-256"), "{error}");
    assert_eq!(fs::read(&path).unwrap(), weights());
    assert!(scratch.staged().is_empty());
}

/// The two files have the same contents, and so the same digest, but clearing up
/// after one must not take the other's temporary files away.
#[test]
fn many_downloads_of_two_equal_files_all_succeed() {
    let scratch = Scratch::new("many");
    let (hub, _storage) = lfs_server(weights(), &sha256_hex(weights()), &[]);
    let repo = scratch.repo(&hub);
    for _ in 0..5 {
        std::thread::scope(|scope| {
            for file in ["m.bin", "n.bin"].repeat(4) {
                let repo = &repo;
                scope.spawn(move || {
                    assert_eq!(fs::read(repo.get(file).unwrap()).unwrap(), weights());
                });
            }
        });
        assert!(scratch.staged().is_empty());
        for file in ["m.bin", "n.bin"] {
            fs::remove_file(repo.path(file).unwrap()).unwrap();
        }
    }
}

/// A process that died between the last byte and the rename leaves a complete
/// partial file, which needs no further transfer.
#[test]
fn a_complete_partial_file_is_verified_and_installed_without_a_transfer() {
    let scratch = Scratch::new("complete");
    let digest = sha256_hex(weights());
    let (hub, storage) = lfs_server(weights(), &digest, &[]);
    let repo = scratch.repo(&hub);
    leave_behind(&repo, "m.bin", &digest, false, weights());

    assert_eq!(fs::read(repo.get("m.bin").unwrap()).unwrap(), weights());
    assert!(storage.requests().is_empty());
}

#[test]
fn a_server_without_range_support_restarts_the_file() {
    let scratch = Scratch::new("no-range");
    let digest = sha256_hex(weights());
    let etag = format!("\"{digest}\"");
    let server = Server::start(move |request| {
        reply_to(request, &[("X-Linked-Etag", etag.as_str())], weights())
    });
    let repo = scratch.repo(&server);
    leave_behind(&repo, "m.bin", &digest, false, &weights()[..1000]);

    assert_eq!(fs::read(repo.get("m.bin").unwrap()).unwrap(), weights());
    assert_eq!(server.requests()[1].offset(), 1000);
}

#[test]
fn a_wrong_hash_is_rejected_and_not_resumed_from() {
    let scratch = Scratch::new("hash");
    let (hub, _storage) = lfs_server(weights(), &"0".repeat(64), &[]);
    let repo = scratch.repo(&hub);
    let error = repo.get("m.bin").unwrap_err().to_string();
    assert!(error.contains("SHA-256"), "{error}");
    assert!(!repo.path("m.bin").unwrap().exists());
    assert!(scratch.staged().is_empty());
}

/// Without a digest the size is the only check, so it has to catch a body that
/// falls short of it and one that runs past it.
#[test]
fn a_body_of_the_wrong_size_is_rejected_and_leaves_nothing_behind() {
    for body in [&b"{\"a\""[..], &b"{\"a\": 1}  "[..]] {
        let scratch = Scratch::new(&format!("size-{}", body.len()));
        let server = Server::start(|request| match request.method.as_str() {
            "HEAD" => reply("200 OK", &[], 8, b""),
            _ => reply("200 OK", &[], body.len(), body),
        });
        let repo = scratch.repo(&server);
        assert!(matches!(repo.get("c.json"), Err(Error::Data { .. })));
        assert!(!repo.path("c.json").unwrap().exists());
        assert!(scratch.staged().is_empty());
    }
}

/// The size cannot catch these: one is as long as announced, and the other is
/// announced as empty by a server that miscounts its `HEAD` answers.
#[test]
fn a_file_outside_lfs_is_checked_by_its_git_object_id_and_always_requested() {
    let scratch = Scratch::new("git-id");
    // `printf '{}' | git hash-object --stdin`
    let etag = ("ETag", "\"9e26dfeeb6e641a33dae4961196235bdb965b21b\"");
    let server = Server::start(move |request| match request.path.as_str() {
        path if path.ends_with("good") => reply_to(request, &[etag], b"{}"),
        path if path.ends_with("bad") => reply_to(request, &[etag], b"[]"),
        // The SHA-1 of `{}` without git's header.
        path if path.ends_with("plain") => reply_to(
            request,
            &[("ETag", "\"bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f\"")],
            b"{}",
        ),
        _ if request.method == "HEAD" => reply("200 OK", &[], 0, b""),
        _ => reply_to(request, &[], b"{}"),
    });
    let repo = scratch.repo(&server);
    assert_eq!(fs::read(repo.get("good").unwrap()).unwrap(), b"{}");
    assert_eq!(fs::read(repo.get("plain").unwrap()).unwrap(), b"{}");
    let error = repo.get("bad").unwrap_err().to_string();
    assert!(error.contains("git object id"), "{error}");
    let error = repo.get("empty").unwrap_err().to_string();
    assert!(error.contains("longer than the announced 0"), "{error}");
    assert!(scratch.staged().is_empty());
}

/// An alias, or `http://` for a Hub that insists on HTTPS.
#[test]
fn an_endpoint_that_redirects_elsewhere_is_named_in_the_error() {
    let scratch = Scratch::new("alias");
    let server = Server::start(|request| {
        let location = format!("http://user:pw@hub.example:81{}", request.path);
        reply("301 Moved Permanently", &[("Location", &location)], 0, b"")
    });
    let error = scratch.repo(&server).get("f").unwrap_err().to_string();
    assert!(error.contains("to http://hub.example:81 "), "{error}");
    assert!(!error.contains("pw"), "{error}");
}

#[test]
fn debug_output_hides_credentials_in_the_endpoint() {
    let repo = HfRepo::new("a/b").with_token("");
    for endpoint in [
        "https://user:pw@mirror.example/hf",
        "user:pw@mirror.example",
    ] {
        let text = format!("{:?}", repo.clone().with_endpoint(endpoint));
        assert!(text.contains("mirror.example"), "{text}");
        assert!(!text.contains("pw"), "{text}");
    }
}

#[test]
fn http_errors_name_the_file_and_never_the_token() {
    for (status, expected) in [("404 Not Found", "no such"), ("401 Unauthorized", "token")] {
        let scratch = Scratch::new(&status[..3]);
        let server = Server::start(move |_| reply(status, &[], 0, b""));
        let repo = scratch.repo(&server);
        let error = repo.get("config.json").unwrap_err();
        let text = format!("{error} {error:?} {repo:?}");
        assert!(text.contains("owner/name/config.json"), "{text}");
        assert!(text.contains(expected), "{text}");
        assert!(!text.contains("hf_secret"), "{text}");
    }

    let scratch = Scratch::new("token");
    let server = Server::start(|_| unreachable!("a bad token must not be sent"));
    let error = scratch
        .repo(&server)
        .with_token("hf_secret\n")
        .get("config.json")
        .unwrap_err();
    assert!(!format!("{error:?}").contains("hf_secret"), "{error:?}");
}

/// Storage URLs are signed, so an error past the redirect must not print one.
#[test]
fn a_failure_at_the_storage_host_does_not_print_its_signed_url() {
    let scratch = Scratch::new("signed");
    let (hub, _storage) = lfs_server(weights(), &sha256_hex(weights()), &[10]);
    let error = scratch.repo(&hub).get("m.bin").unwrap_err();
    assert!(!format!("{error:?}").contains("signature"), "{error:?}");

    let gone = TcpListener::bind("127.0.0.1:0").unwrap();
    let location = format!("http://{}/?signature=s", gone.local_addr().unwrap());
    drop(gone);
    let hub = Server::start(move |_| {
        let headers = [("Location", location.as_str()), ("X-Linked-Size", "3")];
        reply("302 Found", &headers, 0, b"")
    });
    let error = scratch.repo(&hub).get("n.bin").unwrap_err();
    assert!(!format!("{error:?}").contains("signature"), "{error:?}");
}

#[test]
fn redirects_are_followed_within_limits() {
    let scratch = Scratch::new("redirect");
    let server = Server::start(|request| match request.path.as_str() {
        "/moved" => reply_to(request, &[], b"ok"),
        path if path.ends_with("loop") => reply("302 Found", &[("Location", path)], 0, b""),
        _ => reply("307 Temporary Redirect", &[("Location", "/moved")], 0, b""),
    });
    let repo = scratch.repo(&server);
    assert_eq!(fs::read(repo.get("file").unwrap()).unwrap(), b"ok");

    let before = server.requests().len();
    let error = repo.get("loop").unwrap_err().to_string();
    assert!(error.contains("redirects"), "{error}");
    assert_eq!(server.requests().len() - before, MAX_REDIRECTS + 1);
}

#[test]
fn redirect_targets_resolve_and_never_drop_https() {
    let base = "https://hub.example/a/b?c";
    let join = |location| join_url(base, location);
    assert_eq!(join("/x").as_deref(), Some("https://hub.example/x"));
    assert_eq!(
        join("//cdn.example/x").as_deref(),
        Some("https://cdn.example/x")
    );
    assert_eq!(join("https://cdn/x").as_deref(), Some("https://cdn/x"));
    assert_eq!(join("http://cdn/x"), None);
    assert_eq!(join("file:///etc/passwd"), None);
    // Credentials in a URL must not make another host look like the Hub.
    assert_ne!(origin("https://hub.example@evil.example/x"), origin(base));
}

#[test]
fn names_that_leave_the_cache_are_rejected_before_any_request() {
    let scratch = Scratch::new("traversal");
    let server = Server::start(|_| unreachable!("nothing may be requested"));
    let repo = scratch.repo(&server);
    for file in [
        "",
        "..",
        "../x",
        "a/../../x",
        "/etc/passwd",
        "a//b",
        "./a",
        "a/",
        "..\\x",
        "C:\\x",
        "a\0b",
    ] {
        assert!(
            matches!(repo.get(file), Err(Error::Data { .. })),
            "{file:?}"
        );
    }
    for id in [
        "", "..", "../x", "a/..", "a/b/c", "a/", "a--b", "a b", "a?b",
    ] {
        let repo = HfRepo::new(id)
            .with_token("")
            .with_cache(DatasetHub::new(&scratch.0));
        assert!(matches!(repo.get("f"), Err(Error::Data { .. })), "{id:?}");
    }
    for revision in ["", ".", ".."] {
        let repo = repo.clone().with_revision(revision);
        assert!(
            matches!(repo.get("f"), Err(Error::Data { .. })),
            "{revision:?}"
        );
    }
    let escaped = repo.with_revision("../../x").path("f").unwrap();
    assert!(escaped.ends_with("models--owner--name/..%2F..%2Fx/f"));
}

/// `cargo test --features hub -- --ignored hugging_face`
#[test]
#[ignore = "needs network access to huggingface.co"]
fn a_real_file_downloads_from_hugging_face() {
    let scratch = Scratch::new("network");
    // The first file is stored in git and the second, 1 MB, in LFS.
    let repo = HfRepo::new("hf-internal-testing/tiny-random-gpt2")
        .with_token("")
        .with_cache(DatasetHub::new(&scratch.0));
    let config = fs::read_to_string(repo.get("config.json").unwrap()).unwrap();
    assert!(config.contains("\"gpt2\""), "{config}");
    let weights = repo.get("pytorch_model.bin").unwrap();
    assert!(fs::metadata(weights).unwrap().len() > 100_000);
}
