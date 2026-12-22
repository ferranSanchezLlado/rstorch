use super::*;
use crate::data::hub::sha256::sha256_hex;
use std::io::{BufRead as _, BufReader};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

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

/// An HTTP server on a free local port that answers every request with the
/// raw bytes `respond` returns and then closes the connection.
struct Server {
    url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    fn start(respond: impl Fn(&Request) -> Vec<u8> + Send + 'static) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        // Runs until the test process exits; `accept` has no other end.
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let request = read_request(&stream);
                log.lock().unwrap().push(request.clone());
                let _ = stream.write_all(&respond(&request));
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
            .endpoint(&server.url)
            .token("hf_secret")
            .cache(DatasetHub::new(&self.0))
    }

    /// The files next to where `file` would be, relative names only.
    fn siblings(&self, repo: &HfRepo, file: &str) -> Vec<String> {
        let path = repo.path(file).unwrap();
        fs::read_dir(path.parent().unwrap())
            .into_iter()
            .flatten()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }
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
    let repo = scratch.repo(&server).revision("refs/pr/1");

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
    assert_eq!(
        scratch.siblings(&repo, "sub dir/config.json"),
        ["config.json"]
    );
}

#[test]
fn a_dataset_repository_has_its_own_url_and_directory() {
    let scratch = Scratch::new("dataset");
    let server = Server::start(|request| reply_to(request, &[], b"a,b"));
    let path = HfRepo::dataset("owner/name")
        .endpoint(format!("{}/", server.url))
        .cache(DatasetHub::new(&scratch.0))
        .get("train.csv")
        .unwrap();
    assert!(path.ends_with("huggingface/datasets--owner--name/main/train.csv"));
    assert_eq!(
        server.requests()[0].path,
        "/datasets/owner/name/resolve/main/train.csv"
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
        assert_eq!(scratch.siblings(&repo, "model.safetensors").len(), 1);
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
    assert_eq!(
        scratch.siblings(&repo, "model.safetensors"),
        ["model.safetensors"]
    );
}

/// A process that died between the last byte and the rename leaves a complete
/// partial file, which needs no further transfer.
#[test]
fn a_complete_partial_file_is_verified_and_installed_without_a_transfer() {
    let scratch = Scratch::new("complete");
    let digest = sha256_hex(weights());
    let (hub, storage) = lfs_server(weights(), &digest, &[]);
    let repo = scratch.repo(&hub);
    let path = repo.path("m.bin").unwrap();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(staging_path(&path, Some(&digest)), weights()).unwrap();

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
    let path = repo.path("m.bin").unwrap();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(staging_path(&path, Some(&digest)), &weights()[..1000]).unwrap();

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
    assert!(scratch.siblings(&repo, "m.bin").is_empty());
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
        assert!(scratch.siblings(&repo, "c.json").is_empty());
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
        .token("hf_secret\n")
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
        let repo = HfRepo::new(id).cache(DatasetHub::new(&scratch.0));
        assert!(matches!(repo.get("f"), Err(Error::Data { .. })), "{id:?}");
    }
    for revision in ["", ".", ".."] {
        let repo = repo.clone().revision(revision);
        assert!(
            matches!(repo.get("f"), Err(Error::Data { .. })),
            "{revision:?}"
        );
    }
    let escaped = repo.revision("../../x").path("f").unwrap();
    assert!(escaped.ends_with("models--owner--name/..%2F..%2Fx/f"));
}

/// `cargo test --features hub -- --ignored hugging_face`
#[test]
#[ignore = "needs network access to huggingface.co"]
fn a_real_file_downloads_from_hugging_face() {
    let scratch = Scratch::new("network");
    // The first file is stored in git and the second, 1 MB, in LFS.
    let repo =
        HfRepo::new("hf-internal-testing/tiny-random-gpt2").cache(DatasetHub::new(&scratch.0));
    let config = fs::read_to_string(repo.get("config.json").unwrap()).unwrap();
    assert!(config.contains("\"gpt2\""), "{config}");
    let weights = repo.get("pytorch_model.bin").unwrap();
    assert!(fs::metadata(weights).unwrap().len() > 100_000);
}
