// SPDX-License-Identifier: Apache-2.0

//! U-31: `ftgsxr_io::sources` (§1.5 Library and Sources, D-31, D-49; `cpu` lane): `LocalDir`
//! lists one level with kinds; `info` reads the header only; `HttpIndex` with the three
//! flavors over the local server; `DocumentSource` over a stub provider; `open_ref` for every
//! `ModelRef`. D-50 and D-51 (`ModelBytes`; checkpoints travel by path, each route's
//! directory read by `read_checkpoint` equal to the fixture checkpoint, U-5), Q-42 and
//! Q-56 to Q-61 (a checkpoint's cache entry, its pruning, digest, accessor and progress),
//! Q-47 (the module's signatures and rules), Q-48 (`Auto`), over the fixture server of Q-39
//! with the listing choice of Q-6.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ftgsxr_core::{Model, ModelInfo, ModelKind, read_checkpoint, read_exchange};
use ftgsxr_io::{
    DocumentProvider, DocumentSource, Entry, EntryKind, HttpClient, HttpIndex, IoError,
    ListingFlavor, LocalDir, ModelBytes, ModelRef, ModelSource, Progress, SourceSpec, TlsRoots,
    open_ref, open_source, parse_html_listing,
};
use ftgsxr_testkit::{
    LocalServer, ServedListing, fixtures_dir, process_dir, scratch_dir, serve_fixtures,
};
use url::Url;

/// This test file's per-process folder under Cargo's temporary directory (#94, #413, Q-62).
fn file_dir() -> PathBuf {
    process_dir(env!("CARGO_TARGET_TMPDIR"), crate::test_file_stem())
}

/// A fresh, empty directory in this test file's folder.
fn fresh_dir(name: &str) -> PathBuf {
    scratch_dir(env!("CARGO_TARGET_TMPDIR"), crate::test_file_stem(), name)
}

/// The listing fixture's models directory (tests/fixtures/README.md, Layout).
fn listing_models() -> PathBuf {
    fixtures_dir().join("listing/models")
}

/// A copy of the listing fixture's models, a stray file and a plain subdirectory holding a
/// model one level too deep, in a fresh directory.
fn local_models(name: &str) -> PathBuf {
    let models = listing_models();
    let dir = fresh_dir(name);
    for file in ["probe p1.safetensors", "snapshot.ply", "notes.txt"] {
        fs::copy(models.join(file), dir.join(file)).unwrap();
    }
    fs::create_dir(dir.join("tiny")).unwrap();
    for file in ["manifest.json", "params.safetensors"] {
        fs::copy(models.join("tiny").join(file), dir.join("tiny").join(file)).unwrap();
    }
    fs::create_dir(dir.join("deeper")).unwrap();
    fs::copy(
        models.join("probe p1.safetensors"),
        dir.join("deeper/p1.safetensors"),
    )
    .unwrap();
    dir
}

/// What the test expects of an entry: its name, kind and location.
fn summary(entries: &[Entry]) -> Vec<(String, EntryKind, String)> {
    entries
        .iter()
        .map(|e| (e.name.clone(), e.kind, e.location.clone()))
        .collect()
}

/// The header-only information `read_exchange` agrees with: every field the header gives,
/// read here through the whole-file reader.
fn assert_info_matches_file(info: &ModelInfo, bytes: &[u8]) {
    let model = read_exchange(bytes).expect("the fixture model reads");
    assert_eq!(info.n, model.len() as u64);
    assert_eq!(info.sh_degree, model.sh_degree);
    assert_eq!(info.time, model.time);
    assert_eq!(info.producer, model.producer);
    assert_eq!(info.conventions, model.conventions);
    assert_eq!(info.kind, ModelKind::ExchangeFile);
    assert_eq!(info.file_bytes, bytes.len() as u64);
}

/// `fetch` with the progress reports collected and no cancel.
fn fetch_all(source: &dyn ModelSource, entry: &Entry) -> (ModelRef, ModelBytes, Vec<Progress>) {
    let mut reports = Vec::new();
    let cancel = AtomicBool::new(false);
    let (r, bytes) = source
        .fetch(entry, &mut |p| reports.push(p), &cancel)
        .expect("the entry fetches");
    (r, bytes, reports)
}

#[test]
fn u31_local_dir_lists_one_level_with_kinds() {
    let dir = local_models("u31_local_dir_lists_one_level_with_kinds");
    let source = LocalDir { root: dir.clone() };
    let at = |file: &str| dir.join(file).to_str().unwrap().to_owned();
    let expected = vec![
        (
            "probe p1".to_owned(),
            EntryKind::Exchange,
            at("probe p1.safetensors"),
        ),
        ("snapshot".to_owned(), EntryKind::Ply, at("snapshot.ply")),
        ("tiny".to_owned(), EntryKind::Checkpoint, at("tiny")),
    ];
    assert_eq!(summary(&source.list("").unwrap()), expected);
    assert_eq!(source.name(), dir.to_str().unwrap());

    // The same source through its settings spec (§1.11 `kind` `dir`).
    let spec = SourceSpec {
        kind: "dir".into(),
        location: dir.to_str().unwrap().into(),
        name: "models".into(),
        flavor: None,
    };
    let opened = open_source(&spec, None, None).unwrap();
    assert_eq!(summary(&opened.list("").unwrap()), expected);

    // A subdirectory lists on demand; one outside the root is refused (Q-47).
    let deeper = source.list("deeper").unwrap();
    assert_eq!(
        summary(&deeper),
        vec![(
            "p1".to_owned(),
            EntryKind::Exchange,
            dir.join("deeper")
                .join("p1.safetensors")
                .to_str()
                .unwrap()
                .to_owned()
        )]
    );
    assert_eq!(source.list("../x").unwrap_err().code(), "E-IO");
    assert_eq!(source.list("/").unwrap_err().code(), "E-IO");
}

#[test]
fn u31_local_dir_info_reads_the_header_only() {
    let dir = fresh_dir("u31_local_dir_info_reads_the_header_only");
    let probe = fs::read(listing_models().join("probe p1.safetensors")).unwrap();
    // The same file with every data byte set to 0xFF: the floats become NaN, so the whole
    // file is refused while its header is unchanged.
    let n = u64::from_le_bytes(probe[..8].try_into().unwrap()) as usize;
    let mut garbled = probe.clone();
    garbled[8 + n..].fill(0xFF);
    fs::write(dir.join("p1.safetensors"), &probe).unwrap();
    fs::write(dir.join("garbled.safetensors"), &garbled).unwrap();
    assert!(
        read_exchange(&garbled).is_err(),
        "the garbled file is refused"
    );

    let source = LocalDir { root: dir.clone() };
    let entries = source.list("").unwrap();
    assert_eq!(entries.len(), 2);
    for entry in &entries {
        let info = source.info(entry).expect("the header-only information");
        assert_info_matches_file(&info, &probe);
    }
}

#[test]
fn u31_local_dir_info_reports_a_listed_broken_file() {
    // A broken `ftgs-if` file is listed by its format alone; `info` gives its E-FILE code
    // (Q-38, #84): the probe cut short, and the probe with major version 2.
    let dir = fresh_dir("u31_local_dir_info_reports_a_listed_broken_file");
    let probe = fs::read(listing_models().join("probe p1.safetensors")).unwrap();
    fs::write(dir.join("cut.safetensors"), &probe[..probe.len() - 4]).unwrap();
    let from = br#""version":"1""#;
    let at = probe
        .windows(from.len())
        .position(|w| w == from)
        .expect("the probe's version");
    let mut v2 = probe.clone();
    v2[at + from.len() - 2] = b'2';
    fs::write(dir.join("v2.safetensors"), &v2).unwrap();

    let source = LocalDir { root: dir };
    let entries = source.list("").unwrap();
    let codes: Vec<(&str, &str)> = entries
        .iter()
        .map(|e| (e.name.as_str(), source.info(e).unwrap_err().code()))
        .collect();
    assert_eq!(
        codes,
        vec![("cut", "E-FILE-FORMAT"), ("v2", "E-FILE-VERSION")]
    );
}

#[test]
fn u31_local_dir_info_of_a_kind_without_a_header_read_is_e_io() {
    let dir = local_models("u31_local_dir_info_of_a_kind_without_a_header_read");
    let source = LocalDir { root: dir };
    for entry in source.list("").unwrap() {
        if entry.kind != EntryKind::Exchange {
            assert_eq!(source.info(&entry).unwrap_err().code(), "E-IO", "{entry:?}");
        }
    }
}

/// A fetched file's bytes; panics on a checkpoint, which carries none (Q-58).
fn owned(bytes: &ModelBytes) -> &[u8] {
    match bytes {
        ModelBytes::Owned(bytes) => bytes,
        ModelBytes::Checkpoint(dir) => panic!("a file's bytes, not the checkpoint {dir:?}"),
    }
}

/// A fetched checkpoint's directory; panics on a file's bytes (Q-58).
fn checkpoint(bytes: &ModelBytes) -> &Path {
    match bytes {
        ModelBytes::Checkpoint(dir) => dir,
        ModelBytes::Owned(bytes) => panic!("a checkpoint, not {} bytes", bytes.len()),
    }
}

#[test]
fn u31_local_dir_fetch_reads_the_file_with_progress() {
    let dir = local_models("u31_local_dir_fetch_reads_the_file_with_progress");
    let source = LocalDir { root: dir.clone() };
    let entries = source.list("").unwrap();
    for entry in entries.iter().filter(|e| e.kind != EntryKind::Checkpoint) {
        let path = PathBuf::from(&entry.location);
        let whole = fs::read(&path).unwrap();
        let (r, bytes, reports) = fetch_all(&source, entry);
        assert_eq!(r, ModelRef::File(path));
        assert_eq!(owned(&bytes), whole.as_slice());
        let size = whole.len() as u64;
        assert_eq!(
            reports.last(),
            Some(&Progress {
                done: size,
                total: Some(size)
            })
        );
    }
    // A cancelled fetch reads nothing (Q-47).
    let cancel = AtomicBool::new(true);
    let err = source.fetch(&entries[0], &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-IO");
    assert!(cancel.load(Ordering::Relaxed));
}

/// The fixture checkpoint read directly from its committed directory (U-5's reader).
fn fixture_checkpoint() -> Model {
    read_checkpoint(&fixtures_dir().join("checkpoint/tiny")).expect("the fixture checkpoint")
}

/// The model a fetched checkpoint names: its directory read by `read_checkpoint` (D-51).
fn read_fetched(bytes: &ModelBytes) -> Model {
    read_checkpoint(checkpoint(bytes)).expect("the fetched checkpoint reads")
}

#[test]
fn u31_open_ref_of_a_checkpoint_directory_returns_it() {
    // D-51: a `File` naming a directory is a checkpoint, loaded by path.
    let dir = local_models("u31_open_ref_of_a_checkpoint_directory_returns_it").join("tiny");
    let bytes = open_ref(&ModelRef::File(dir.clone()), None, None).unwrap();
    assert_eq!(bytes, ModelBytes::Checkpoint(dir.clone()));
    assert_eq!(checkpoint(&bytes), dir.as_path());
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
}

// Q-260
#[test]
fn u31_open_ref_of_a_checkpoints_manifest_returns_its_directory() {
    // Q-260: a `File` of a checkpoint's `manifest.json` names the checkpoint directory
    // that holds it, loaded by path as the directory is (D-51).
    let dir =
        local_models("u31_open_ref_of_a_checkpoints_manifest_returns_its_directory").join("tiny");
    let bytes = open_ref(&ModelRef::File(dir.join("manifest.json")), None, None).unwrap();
    assert_eq!(bytes, ModelBytes::Checkpoint(dir.clone()));
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    // Only the manifest names the directory: its parameters file is read as a file.
    let params = open_ref(&ModelRef::File(dir.join("params.safetensors")), None, None).unwrap();
    assert!(matches!(params, ModelBytes::Owned(_)));
}

#[test]
fn u31_local_dir_fetch_of_a_checkpoint_returns_its_directory() {
    // D-51: a local checkpoint loads from its directory; one progress report of the two
    // files' size (Q-38, Q-59).
    let dir = local_models("u31_local_dir_fetch_of_a_checkpoint_returns_its_directory");
    let source = LocalDir { root: dir.clone() };
    let entries = source.list("").unwrap();
    let tiny = entries
        .iter()
        .find(|e| e.kind == EntryKind::Checkpoint)
        .unwrap();
    let (r, bytes, reports) = fetch_all(&source, tiny);
    let tiny_dir = dir.join("tiny");
    assert_eq!(r, ModelRef::File(tiny_dir.clone()));
    assert_eq!(bytes, ModelBytes::Checkpoint(tiny_dir.clone()));
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    let size = ["manifest.json", "params.safetensors"]
        .iter()
        .map(|f| fs::metadata(tiny_dir.join(f)).unwrap().len())
        .sum::<u64>();
    assert_eq!(
        reports,
        vec![Progress {
            done: size,
            total: Some(size)
        }]
    );
    // A cancelled fetch is E-IO, as for a file (Q-47).
    let cancel = AtomicBool::new(true);
    assert_eq!(
        source.fetch(tiny, &mut |_| {}, &cancel).unwrap_err().code(),
        "E-IO"
    );
}

/// The cache directory of `test`'s client in this test file's folder, its `cache-` prefix keeping it
/// apart from the directories of `fresh_dir`.
fn cache_dir(test: &str) -> PathBuf {
    file_dir().join(format!("cache-{test}"))
}

/// A client over a fresh cache directory for one test.
fn client(test: &str) -> Arc<HttpClient> {
    let dir = cache_dir(test);
    let _ = fs::remove_dir_all(&dir);
    Arc::new(HttpClient::new(dir, TlsRoots::WebPki, 1 << 40).expect("a client"))
}

/// The listing base the committed bodies describe (Q-39).
fn listing_base(server: &LocalServer) -> Url {
    Url::parse(&server.url_of("listing/models/")).unwrap()
}

/// The served body each explicit flavor reads (Q-6: the test maps them itself).
const FLAVORS: [(ListingFlavor, ServedListing); 3] = [
    (ListingFlavor::Index, ServedListing::Index),
    (ListingFlavor::NginxJson, ServedListing::NginxJson),
    (ListingFlavor::Html, ServedListing::Html),
];

/// The entries each listing of `listing/models/` gives (§1.5, D-31; names, kinds and
/// locations per Q-36): the index names the checkpoint, the other two list `tiny/` as a
/// directory; dot-names, `notes.txt`, the parent and column-sort links are skipped.
fn expected_entries(base: &Url, served: ServedListing) -> Vec<(String, EntryKind, String)> {
    let at = |path: &str| format!("{base}{path}");
    let probe = (
        "probe p1".to_owned(),
        EntryKind::Exchange,
        at("probe%20p1.safetensors"),
    );
    let snapshot = ("snapshot".to_owned(), EntryKind::Ply, at("snapshot.ply"));
    match served {
        ServedListing::Index => vec![
            probe,
            snapshot,
            ("tiny".to_owned(), EntryKind::Checkpoint, at("tiny/")),
        ],
        ServedListing::NginxJson => vec![
            ("tiny".to_owned(), EntryKind::Dir, at("tiny/")),
            probe,
            snapshot,
        ],
        ServedListing::Html => vec![
            probe,
            snapshot,
            ("tiny".to_owned(), EntryKind::Dir, at("tiny/")),
        ],
    }
}

/// The request targets the server saw, in order.
fn paths(server: &LocalServer) -> Vec<String> {
    server.requests().into_iter().map(|r| r.path).collect()
}

#[test]
fn u31_http_index_lists_each_flavor_explicitly() {
    let server = serve_fixtures();
    let base = listing_base(&server);
    let http = client("explicit");
    for (flavor, served) in FLAVORS {
        server.serve_listing(served);
        let source = HttpIndex::new(base.clone(), flavor, http.clone());
        assert_eq!(source.name(), base.as_str());
        let entries = source
            .list("")
            .unwrap_or_else(|e| panic!("{flavor:?}: {e}"));
        assert_eq!(
            summary(&entries),
            expected_entries(&base, served),
            "{flavor:?}"
        );
    }
    // One request per listing: the index at `<base>index.json`, the other two at the base.
    let base_path = "/listing/models/";
    assert_eq!(
        paths(&server),
        vec![
            format!("{base_path}index.json"),
            base_path.to_owned(),
            base_path.to_owned()
        ]
    );
    // An explicit flavor whose body is not served fails as its request does (Q-48).
    server.serve_listing(ServedListing::Html);
    let index = HttpIndex::new(base.clone(), ListingFlavor::Index, http.clone());
    assert_eq!(index.list("").unwrap_err().code(), "E-NET-FETCH");
    let nginx = HttpIndex::new(base.clone(), ListingFlavor::NginxJson, http);
    assert_eq!(nginx.list("").unwrap_err().code(), "E-NET-LISTING");
}

#[test]
fn u31_http_index_auto_detects_in_d31_order() {
    let server = serve_fixtures();
    let base = listing_base(&server);
    let http = client("auto");
    let base_path = "/listing/models/";
    let index_path = format!("{base_path}index.json");
    for (_, served) in FLAVORS {
        server.serve_listing(served);
        let before = server.requests().len();
        let spec = SourceSpec {
            kind: "http".into(),
            location: base.to_string(),
            name: "fixtures".into(),
            flavor: None,
        };
        let source = open_source(&spec, Some(http.clone()), None).unwrap();
        let entries = source
            .list("")
            .unwrap_or_else(|e| panic!("{served:?}: {e}"));
        assert_eq!(
            summary(&entries),
            expected_entries(&base, served),
            "{served:?}"
        );
        // D-31's order: `index.json` first; the base only when there is none, and once.
        let seen: Vec<String> = paths(&server)[before..].to_vec();
        let expected = match served {
            ServedListing::Index => vec![index_path.clone()],
            _ => vec![index_path.clone(), base_path.to_owned()],
        };
        assert_eq!(seen, expected, "{served:?}");
    }
}

#[test]
fn u31_http_index_auto_without_a_listing_is_e_net_listing() {
    let server = serve_fixtures();
    let http = client("no-listing");
    server.serve_listing(ServedListing::NginxJson);
    // A base answering a body that is neither nginx JSON nor HTML anchors (Q-48).
    let notes = Url::parse(&server.url_of("listing/models/notes.txt")).unwrap();
    let source = HttpIndex::new(notes, ListingFlavor::Auto, http.clone());
    assert_eq!(source.list("").unwrap_err().code(), "E-NET-LISTING");
    // A base that answers 404 (a directory the server lists nowhere, Q-39).
    let probes = Url::parse(&server.url_of("probes/")).unwrap();
    let source = HttpIndex::new(probes, ListingFlavor::Auto, http.clone());
    assert_eq!(source.list("").unwrap_err().code(), "E-NET-LISTING");
    // A server that cannot be reached is E-NET-FETCH (port 1: nothing listens there).
    let gone = Url::parse("http://127.0.0.1:1/models/").unwrap();
    let source = HttpIndex::new(gone, ListingFlavor::Auto, http);
    assert_eq!(source.list("").unwrap_err().code(), "E-NET-FETCH");
}

#[test]
fn u31_http_index_auto_tells_a_server_failure_from_no_listing() {
    // Q-48: past a missing `index.json`, a base answering 403 has no listing
    // (E-NET-LISTING, as a 404 does), and any other failure status is the server's,
    // E-NET-FETCH naming the status (§1.15: "HTTP status").
    let server = serve_fixtures();
    let base = listing_base(&server);
    let http = client("auto-status");
    server.serve_listing(ServedListing::NginxJson);
    let source = HttpIndex::new(base.clone(), ListingFlavor::Auto, http);
    server.status_for("/listing/models/", 403);
    assert_eq!(source.list("").unwrap_err().code(), "E-NET-LISTING");
    server.status_for("/listing/models/", 503);
    let error = source.list("").unwrap_err();
    assert_eq!(error.code(), "E-NET-FETCH");
    assert!(error.to_string().contains("503"), "{error}");
    // Each answer took the index, then the base, once.
    assert_eq!(
        paths(&server),
        ["/listing/models/index.json", "/listing/models/"].repeat(2)
    );
    // A 2xx body that is neither nginx JSON nor HTML anchors (here an empty one) has no
    // listing either.
    server.status_for("/listing/models/", 200);
    assert_eq!(source.list("").unwrap_err().code(), "E-NET-LISTING");
    assert_eq!(server.requests().last().map(|r| r.status), Some(200));
}

#[test]
fn u31_http_index_base_without_a_trailing_slash_is_the_directory() {
    // Q-48: a base is a directory, so `listing/models` lists as `listing/models/` does,
    // through the same requests, and `name` is the base with its `/`.
    let server = serve_fixtures();
    let base = listing_base(&server);
    let bare = Url::parse(&server.url_of("listing/models")).unwrap();
    let http = client("bare-base");
    for flavor in [FLAVORS.map(|(f, _)| f).to_vec(), vec![ListingFlavor::Auto]].concat() {
        for (_, served) in FLAVORS {
            server.serve_listing(served);
            let listed = |url: &Url| {
                let before = server.requests().len();
                let source = HttpIndex::new(url.clone(), flavor, http.clone());
                let name = source.name().to_owned();
                let entries = source.list("").map(|e| summary(&e)).map_err(|e| e.code());
                (name, entries, paths(&server)[before..].to_vec())
            };
            let (bare_name, bare_entries, bare_seen) = listed(&bare);
            let (_, slashed_entries, slashed_seen) = listed(&base);
            assert_eq!(bare_name, server.url_of("listing/models/"));
            assert_eq!(
                (bare_entries, bare_seen),
                (slashed_entries, slashed_seen),
                "{flavor:?} over {served:?}"
            );
        }
    }
    // A listed entry and a subdirectory resolve under the directory, not its parent.
    server.serve_listing(ServedListing::NginxJson);
    let source = HttpIndex::new(bare, ListingFlavor::NginxJson, http);
    assert_eq!(
        summary(&source.list("").unwrap()),
        expected_entries(&base, ServedListing::NginxJson)
    );
    let _ = source.list("tiny/");
    assert_eq!(
        paths(&server).last().map(String::as_str),
        Some("/listing/models/tiny/")
    );
}

#[test]
fn u31_http_index_lists_a_subdirectory_on_demand() {
    let server = serve_fixtures();
    let base = listing_base(&server);
    server.serve_listing(ServedListing::NginxJson);
    let source = HttpIndex::new(base.clone(), ListingFlavor::NginxJson, client("subdir"));
    let tiny = source
        .list("")
        .unwrap()
        .into_iter()
        .find(|e| e.kind == EntryKind::Dir)
        .unwrap();
    // The fixture server lists only the base, so the subdirectory's request is a 404; the
    // request shows where the listing was looked for.
    assert!(source.list(&tiny.location).is_err());
    assert_eq!(
        paths(&server).last().map(String::as_str),
        Some("/listing/models/tiny/")
    );
    assert!(source.list("tiny/").is_err());
    assert_eq!(
        paths(&server).last().map(String::as_str),
        Some("/listing/models/tiny/")
    );
    // Outside the base is refused before any request.
    let count = server.requests().len();
    assert_eq!(source.list("../").unwrap_err().code(), "E-IO");
    assert_eq!(server.requests().len(), count);
}

#[test]
fn u31_http_index_info_reads_8_plus_header_length_bytes() {
    let server = serve_fixtures();
    let base = listing_base(&server);
    let http = client("info");
    let whole = fs::read(listing_models().join("probe p1.safetensors")).unwrap();
    let n = u64::from_le_bytes(whole[..8].try_into().unwrap());
    // The index gives the size, the HTML listing does not (Q-36): both read the same bytes.
    for (flavor, served) in [FLAVORS[0], FLAVORS[2]] {
        server.serve_listing(served);
        let source = HttpIndex::new(base.clone(), flavor, http.clone());
        let entries = source.list("").unwrap();
        let probe = entries.iter().find(|e| e.name == "probe p1").unwrap();
        let before = server.requests().len();
        let info = source.info(probe).expect("the header-only information");
        assert_info_matches_file(&info, &whole);
        let records = server.requests()[before..].to_vec();
        assert_eq!(records.len(), 2, "{flavor:?}: the prefix, then the header");
        assert_eq!(records[0].header("Range"), Some("bytes=0-7"));
        assert_eq!(
            records[1].header("Range"),
            Some(format!("bytes=8-{}", 8 + n - 1).as_str())
        );
        assert!(records.iter().all(|r| r.status == 206));
        let fetched: u64 = records.iter().map(|r| r.body_bytes).sum();
        assert_eq!(fetched, 8 + n, "8 + header-length bytes on the wire");
        assert!(fetched < whole.len() as u64);
    }
}

/// §1.5, Q-477: a clip on the wire. Its name says an exchange model; its header-only read,
/// two range requests as for any model, says a clip, with its frames and duration; the whole
/// file is fetched by either kind.
#[test]
fn u31_http_index_info_of_a_clip_uses_range_requests_alone() {
    let server = serve_fixtures();
    let base = Url::parse(&server.url_of("clip/")).unwrap();
    let source = HttpIndex::new(base.clone(), ListingFlavor::Html, client("clip"));
    let listed = parse_html_listing(r#"<a href="two.safetensors">two</a>"#, &base).unwrap();
    assert_eq!(listed[0].kind, EntryKind::Exchange);
    let whole = fs::read(fixtures_dir().join("clip/two.safetensors")).unwrap();
    let n = u64::from_le_bytes(whole[..8].try_into().unwrap());
    let as_clip = Entry {
        kind: EntryKind::Clip,
        ..listed[0].clone()
    };
    for entry in [&listed[0], &as_clip] {
        let before = server.requests().len();
        let info = source.info(entry).expect("the header-only information");
        let kind = ModelKind::Clip {
            frame_rate: 8.0,
            frames: 9,
        };
        assert_eq!((info.kind, info.n, info.sh_degree), (kind, 400, 0));
        assert_eq!((info.time.tau0, info.time.tau1), (1.5, 2.5));
        assert_eq!(info.file_bytes, whole.len() as u64);
        let records = server.requests()[before..].to_vec();
        assert!(records.iter().all(|r| r.status == 206));
        let ranges: Vec<_> = records.iter().map(|r| r.header("Range")).collect();
        let header = format!("bytes=8-{}", 8 + n - 1);
        assert_eq!(ranges, [Some("bytes=0-7"), Some(header.as_str())]);
        let (_, bytes, _) = fetch_all(&source, entry);
        assert!(owned(&bytes) == whole, "the whole file");
    }
}

/// Q-44 (changed, #87): the header-only read of an empty model file (`http/empty.safetensors`,
/// tests/fixtures/README.md) is the server's 416, an empty prefix, so it fails as a broken
/// file (E-FILE-FORMAT), like a file shorter than its prefix, not as an unreachable URL.
#[test]
fn u31_http_index_info_of_an_empty_file_is_e_file_format() {
    let server = serve_fixtures();
    let source = HttpIndex::new(listing_base(&server), ListingFlavor::Index, client("empty"));
    let entry = Entry {
        name: "empty".into(),
        location: server.url_of("http/empty.safetensors"),
        kind: EntryKind::Exchange,
        size: None,
        mtime: None,
        sha256: None,
        thumbnail: None,
        audio: None,
        scene: None,
    };
    let err = source.info(&entry).unwrap_err();
    assert_eq!(err.code(), "E-FILE-FORMAT");
    assert!(
        err.to_string().contains("shorter than its length prefix"),
        "{err}"
    );
    let records = server.requests();
    assert_eq!(records.len(), 1, "the prefix's request only");
    assert_eq!(records[0].header("Range"), Some("bytes=0-7"));
    assert_eq!(records[0].status, 416);
}

#[test]
fn u31_http_index_fetch_downloads_and_checks_the_index_digest() {
    let server = serve_fixtures();
    let base = listing_base(&server);
    let source = HttpIndex::new(base.clone(), ListingFlavor::Index, client("fetch"));
    let entries = source.list("").unwrap();
    for entry in entries.iter().filter(|e| e.kind != EntryKind::Checkpoint) {
        assert!(entry.sha256.is_some(), "the index gives the digest");
        let file = if entry.kind == EntryKind::Ply {
            "snapshot.ply"
        } else {
            "probe p1.safetensors"
        };
        let whole = fs::read(listing_models().join(file)).unwrap();
        let (r, bytes, reports) = fetch_all(&source, entry);
        assert_eq!(r, ModelRef::Http(Url::parse(&entry.location).unwrap()));
        assert_eq!(owned(&bytes), whole.as_slice());
        assert_eq!(reports.last().map(|p| p.done), Some(whole.len() as u64));
    }
    // A digest that disagrees is E-NET-CHECKSUM (§1.5).
    let mut wrong = entries[0].clone();
    wrong.sha256 = Some("0".repeat(64));
    let cancel = AtomicBool::new(false);
    let err = source.fetch(&wrong, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-NET-CHECKSUM");
}

/// The index's checkpoint entry `tiny` over the fixture server.
fn http_checkpoint(source: &HttpIndex) -> Entry {
    source
        .list("")
        .unwrap()
        .into_iter()
        .find(|e| e.kind == EntryKind::Checkpoint)
        .expect("the index names the checkpoint")
}

#[test]
fn u31_http_index_fetch_of_a_checkpoint_fills_one_cache_entry() {
    // D-51: `manifest.json` and `params.safetensors` download into one cache entry, keyed by
    // the directory's URL and holding each under its own name (Q-42), which `fetch` returns
    // as `File(<entry dir>)` and `Checkpoint(<entry dir>)`.
    let server = serve_fixtures();
    let base = listing_base(&server);
    let source = HttpIndex::new(base.clone(), ListingFlavor::Index, client("checkpoint"));
    let tiny = http_checkpoint(&source);
    let before = server.requests().len();
    let (r, bytes, reports) = fetch_all(&source, &tiny);
    let dir = checkpoint(&bytes).to_path_buf();
    assert_eq!(r, ModelRef::File(dir.clone()));
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    // The entry of the directory URL, trailing slash included (Q-42).
    let key = ftgsxr_core::hex(&ftgsxr_core::sha256(format!("{base}tiny/").as_bytes()));
    assert_eq!(
        dir.canonicalize().unwrap(),
        cache_dir("checkpoint")
            .join("http")
            .join(key)
            .canonicalize()
            .unwrap()
    );
    for name in ["manifest.json", "params.safetensors"] {
        let served = fs::read(listing_models().join("tiny").join(name)).unwrap();
        assert_eq!(fs::read(dir.join(name)).unwrap(), served, "{name}");
        assert!(dir.join(format!("{name}.meta.json")).is_file(), "{name}");
    }
    // The manifest first, then the params, each once.
    let base_path = "/listing/models/tiny/";
    assert_eq!(
        paths(&server)[before..].to_vec(),
        vec![
            format!("{base_path}manifest.json"),
            format!("{base_path}params.safetensors")
        ]
    );
    // Progress is cumulative over both files and ends at their sum (Q-59).
    let size = tiny.size.expect("the index gives the checkpoint's size");
    assert_eq!(
        reports.last(),
        Some(&Progress {
            done: size,
            total: Some(size)
        })
    );
    assert!(reports.windows(2).all(|w| w[0].done <= w[1].done));

    // A second fetch reuses the entry: the manifest is revalidated (a 304), and the params,
    // whose recorded digest equals the manifest's, are reused without a request (Q-43).
    let before = server.requests().len();
    let (again, bytes, reports) = fetch_all(&source, &tiny);
    assert_eq!(again, ModelRef::File(dir.clone()));
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    let seen: Vec<(String, u16)> = server.requests()[before..]
        .iter()
        .map(|r| (r.path.clone(), r.status))
        .collect();
    assert_eq!(seen, vec![(format!("{base_path}manifest.json"), 304)]);
    assert_eq!(reports.last().map(|p| p.done), Some(size));
}

#[test]
fn u31_http_checkpoint_params_against_the_manifest_digest() {
    // Q-57: `params.safetensors` downloads against the manifest's digest for it. The
    // fixture server serves the committed files as they are, so the cached manifest's
    // digest is doctored instead (its size kept, so the server's 304 keeps it, Q-42): the
    // params then disagree with it, which is E-NET-CHECKSUM, the download discarded.
    let server = serve_fixtures();
    let source = HttpIndex::new(
        listing_base(&server),
        ListingFlavor::Index,
        client("checkpoint-digest"),
    );
    let tiny = http_checkpoint(&source);
    let (_, bytes, _) = fetch_all(&source, &tiny);
    let dir = checkpoint(&bytes).to_path_buf();
    let manifest = dir.join("manifest.json");
    let text = fs::read_to_string(&manifest).unwrap();
    let digest = "5456b847ca9238c2c9f915e0ab034014ffe052842f0581c4e9c6e103ada2ed87";
    assert!(text.contains(digest), "the manifest's params digest");
    fs::write(&manifest, text.replace(digest, &"0".repeat(64))).unwrap();

    let before = server.requests().len();
    let cancel = AtomicBool::new(false);
    let err = source.fetch(&tiny, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-NET-CHECKSUM");
    let seen: Vec<(String, u16)> = server.requests()[before..]
        .iter()
        .map(|r| (r.path.clone(), r.status))
        .collect();
    assert_eq!(
        seen,
        vec![
            ("/listing/models/tiny/manifest.json".to_owned(), 304),
            ("/listing/models/tiny/params.safetensors".to_owned(), 200),
        ]
    );
    assert!(!dir.join("params.safetensors.part").exists());
    assert!(!dir.join("params.safetensors.meta.part.json").exists());

    // The manifest the params disagreed with is discarded too (owner, #97), so the retry
    // fetches it whole, without validators, and the checkpoint loads.
    assert!(!manifest.exists());
    assert!(!dir.join("manifest.json.meta.json").exists());
    let before = server.requests().len();
    let (_, bytes, _) = fetch_all(&source, &tiny);
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    let retry = &server.requests()[before..];
    assert_eq!(retry[0].path, "/listing/models/tiny/manifest.json");
    assert_eq!(retry[0].status, 200);
    assert!(
        retry[0]
            .headers
            .iter()
            .all(|(name, _)| !name.eq_ignore_ascii_case("if-none-match")
                && !name.eq_ignore_ascii_case("if-modified-since")),
        "no validators"
    );
}

#[test]
fn u31_http_checkpoint_params_against_the_index_digest() {
    // Q-57: an index `sha256` on a checkpoint entry is the params digest (§1.5: the
    // downloaded file must match it) and wins over the manifest's. The committed index
    // gives none, so the entry is given one here.
    let server = serve_fixtures();
    let source = HttpIndex::new(
        listing_base(&server),
        ListingFlavor::Index,
        client("checkpoint-index-digest"),
    );
    let mut tiny = http_checkpoint(&source);
    let cancel = AtomicBool::new(false);
    tiny.sha256 = Some("0".repeat(64));
    let err = source.fetch(&tiny, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-NET-CHECKSUM");
    let params = fs::read(listing_models().join("tiny/params.safetensors")).unwrap();
    tiny.sha256 = Some(ftgsxr_core::hex(&ftgsxr_core::sha256(&params)).to_uppercase());
    let (_, bytes, _) = fetch_all(&source, &tiny);
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
}

/// The bytes of every file in a cache entry.
fn entry_bytes(entry: &Path) -> u64 {
    fs::read_dir(entry)
        .unwrap()
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum()
}

#[test]
fn u31_prune_never_evicts_a_checkpoint_in_use() {
    // U-28's "never a loaded one" for a checkpoint's entry (Q-4, Q-56): the entry is kept
    // while its directory, or a file in it, is in use, and it is ordered by the latest
    // `fetched_at` of its members (Q-42).
    let server = serve_fixtures();
    let test = "checkpoint-prune";
    let http = client(test);
    let source = HttpIndex::new(listing_base(&server), ListingFlavor::Index, http.clone());
    let entries = source.list("").unwrap();
    let tiny = http_checkpoint(&source);
    let probe = entries.iter().find(|e| e.name == "probe p1").unwrap();
    let (_, bytes, _) = fetch_all(&source, &tiny);
    let dir = checkpoint(&bytes).to_path_buf();
    let probe_url = Url::parse(&probe.location).unwrap();
    let cancel = AtomicBool::new(false);
    let probe_file = http
        .download(&probe_url, None, &mut |_| {}, &cancel)
        .unwrap();
    let probe_dir = probe_file.parent().unwrap().to_path_buf();
    // The checkpoint is used again (both members' fetch times refreshed, Q-42, Q-43), so the
    // probe is now the least recently used.
    fetch_all(&source, &tiny);
    let (dir_bytes, probe_bytes) = (entry_bytes(&dir), entry_bytes(&probe_dir));

    // Room for the checkpoint alone: the probe goes, the checkpoint stays.
    let roomy = HttpClient::new(cache_dir(test), TlsRoots::WebPki, dir_bytes).unwrap();
    assert_eq!(roomy.prune().unwrap(), probe_bytes);
    assert!(dir.join("params.safetensors").exists() && !probe_file.exists());

    // No room at all: kept while the entry directory, or one of its files, is in use.
    let none = HttpClient::new(cache_dir(test), TlsRoots::WebPki, 0).unwrap();
    none.set_in_use(std::slice::from_ref(&dir));
    assert_eq!(none.prune().unwrap(), 0, "the directory in use");
    none.set_in_use(&[dir.join("params.safetensors")]);
    assert_eq!(none.prune().unwrap(), 0, "a member in use");
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    none.set_in_use(&[]);
    assert_eq!(none.prune().unwrap(), dir_bytes);
    assert!(!dir.exists());
}

/// The request targets of `fetch`ing `entry` from `source`, which must succeed; the bytes
/// must be the fixture `file`'s.
fn fetch_paths(
    server: &LocalServer,
    source: &HttpIndex,
    entry: &Entry,
    file: &Path,
) -> Vec<String> {
    let before = server.requests().len();
    let (_, bytes, _) = fetch_all(source, entry);
    assert_eq!(owned(&bytes), fs::read(file).unwrap().as_slice());
    paths(server)[before..].to_vec()
}

#[test]
fn u31_http_index_fetch_checks_a_sha256_sidecar() {
    // §1.5 Download cache, Q-47: an nginx entry carries no digest; `probe p1.sha256` beside
    // the model gives the right one, asked for before the model.
    let server = serve_fixtures();
    let base = listing_base(&server);
    server.serve_listing(ServedListing::NginxJson);
    let source = HttpIndex::new(base, ListingFlavor::NginxJson, client("sidecar-sha256"));
    let entries = source.list("").unwrap();
    let probe = entries.iter().find(|e| e.name == "probe p1").unwrap();
    assert_eq!(probe.sha256, None);
    let seen = fetch_paths(
        &server,
        &source,
        probe,
        &listing_models().join("probe p1.safetensors"),
    );
    assert_eq!(
        seen,
        vec![
            "/listing/models/probe%20p1.sha256".to_owned(),
            "/listing/models/probe%20p1.safetensors".to_owned(),
        ]
    );
}

#[test]
fn u31_http_index_fetch_refuses_a_wrong_sha256sums_digest() {
    // Q-47: no `snapshot.sha256`, so `SHA256SUMS` beside the model is read; its line for
    // `snapshot.ply` is wrong, so the download is E-NET-CHECKSUM and leaves no cached file.
    let server = serve_fixtures();
    let base = listing_base(&server);
    server.serve_listing(ServedListing::NginxJson);
    let test = "sidecar-sums";
    let source = HttpIndex::new(base, ListingFlavor::NginxJson, client(test));
    let entries = source.list("").unwrap();
    let snapshot = entries.iter().find(|e| e.name == "snapshot").unwrap();
    let before = server.requests().len();
    let cancel = AtomicBool::new(false);
    let err = source.fetch(snapshot, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-NET-CHECKSUM");
    assert_eq!(
        paths(&server)[before..].to_vec(),
        vec![
            "/listing/models/snapshot.sha256".to_owned(),
            "/listing/models/SHA256SUMS".to_owned(),
            "/listing/models/snapshot.ply".to_owned(),
        ]
    );
    // Q-43: the file that failed its digest is discarded; no cache entry holds a file.
    let held: Vec<PathBuf> = walk(&cache_dir(test))
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n == "file"))
        .collect();
    assert_eq!(held, Vec::<PathBuf>::new());
}

#[test]
fn u31_http_index_fetch_stops_on_a_sidecar_failure() {
    // Q-47: a sidecar answering neither 2xx nor 404 is E-NET-FETCH, and the model is not
    // asked for (the fixture server's chosen status, Q-55).
    let server = serve_fixtures();
    let base = listing_base(&server);
    server.serve_listing(ServedListing::NginxJson);
    let source = HttpIndex::new(base, ListingFlavor::NginxJson, client("sidecar-failure"));
    let entries = source.list("").unwrap();
    let snapshot = entries.iter().find(|e| e.name == "snapshot").unwrap();
    server.status_for("/listing/models/snapshot.sha256", 500);
    let before = server.requests().len();
    let cancel = AtomicBool::new(false);
    let err = source.fetch(snapshot, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-NET-FETCH");
    assert_eq!(
        paths(&server)[before..].to_vec(),
        vec!["/listing/models/snapshot.sha256".to_owned()]
    );
}

/// Every file under `dir`, at any depth; none when `dir` does not exist.
fn walk(dir: &Path) -> Vec<PathBuf> {
    let Ok(read) = fs::read_dir(dir) else {
        return Vec::new();
    };
    read.flat_map(|e| {
        let path = e.unwrap().path();
        if path.is_dir() {
            walk(&path)
        } else {
            vec![path]
        }
    })
    .collect()
}

#[test]
fn u31_http_index_fetch_without_a_sidecar_downloads_without_a_digest() {
    // Q-47: beside `probes/P1.safetensors` both sidecars answer 404, so the model downloads
    // with no digest to check.
    let server = serve_fixtures();
    let base = listing_base(&server);
    let source = HttpIndex::new(base, ListingFlavor::NginxJson, client("sidecar-none"));
    let entry = Entry {
        name: "P1".to_owned(),
        location: server.url_of("probes/P1.safetensors"),
        kind: EntryKind::Exchange,
        size: None,
        mtime: None,
        sha256: None,
        thumbnail: None,
        audio: None,
        scene: None,
    };
    let seen = fetch_paths(
        &server,
        &source,
        &entry,
        &fixtures_dir().join("probes/P1.safetensors"),
    );
    assert_eq!(
        seen,
        vec![
            "/probes/P1.sha256".to_owned(),
            "/probes/SHA256SUMS".to_owned(),
            "/probes/P1.safetensors".to_owned(),
        ]
    );
    let records = server.requests();
    let statuses: Vec<u16> = records[records.len() - 3..]
        .iter()
        .map(|r| r.status)
        .collect();
    assert_eq!(statuses, vec![404, 404, 200]);
}

#[test]
fn u31_http_index_fetch_with_an_index_digest_asks_for_no_sidecar() {
    // Q-47: an entry whose `sha256` is set fetches no `.sha256` or `SHA256SUMS`, though
    // `probe p1.sha256` and `SHA256SUMS` sit beside the models.
    let server = serve_fixtures();
    let base = listing_base(&server);
    let source = HttpIndex::new(base, ListingFlavor::Index, client("sidecar-index"));
    let entries = source.list("").unwrap();
    let before = server.requests().len();
    for entry in entries.iter().filter(|e| e.kind != EntryKind::Checkpoint) {
        assert!(entry.sha256.is_some());
        fetch_all(&source, entry);
    }
    assert_eq!(
        paths(&server)[before..].to_vec(),
        vec![
            "/listing/models/probe%20p1.safetensors".to_owned(),
            "/listing/models/snapshot.ply".to_owned(),
        ]
    );
}

/// A stub of the Android document provider (§2.5, D-49): one tree, `content://stub/tree`,
/// whose documents are the listing fixture's two model files; every call is recorded.
struct StubProvider {
    calls: Mutex<Vec<String>>,
}

const TREE: &str = "content://stub/tree";
const PROBE_URI: &str = "content://stub/doc/probe";
const PLY_URI: &str = "content://stub/doc/snapshot";

impl StubProvider {
    fn new() -> Arc<StubProvider> {
        Arc::new(StubProvider {
            calls: Mutex::new(Vec::new()),
        })
    }

    fn file_of(uri: &str) -> Option<PathBuf> {
        match uri {
            PROBE_URI => Some(listing_models().join("probe p1.safetensors")),
            PLY_URI => Some(listing_models().join("snapshot.ply")),
            _ => None,
        }
    }

    fn entries() -> Vec<Entry> {
        let entry = |name: &str, uri: &str, kind| Entry {
            name: name.to_owned(),
            location: uri.to_owned(),
            kind,
            size: Some(
                fs::metadata(StubProvider::file_of(uri).unwrap())
                    .unwrap()
                    .len(),
            ),
            mtime: None,
            sha256: None,
            thumbnail: None,
            audio: None,
            scene: None,
        };
        vec![
            entry("probe p1", PROBE_URI, EntryKind::Exchange),
            entry("snapshot", PLY_URI, EntryKind::Ply),
        ]
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

impl DocumentProvider for StubProvider {
    fn list_tree(&self, tree_uri: &str) -> Result<Vec<Entry>, IoError> {
        self.calls.lock().unwrap().push(format!("list {tree_uri}"));
        if tree_uri == TREE {
            Ok(StubProvider::entries())
        } else {
            Err(IoError::Io(std::io::ErrorKind::NotFound.into()))
        }
    }

    fn open(&self, uri: &str) -> Result<fs::File, IoError> {
        self.calls.lock().unwrap().push(format!("open {uri}"));
        let path = StubProvider::file_of(uri)
            .ok_or_else(|| IoError::Io(std::io::ErrorKind::NotFound.into()))?;
        Ok(fs::File::open(path)?)
    }
}

#[test]
fn u31_document_source_over_a_stub_provider() {
    let stub = StubProvider::new();
    let provider: Arc<dyn DocumentProvider> = stub.clone();
    let spec = SourceSpec {
        kind: "documents".into(),
        location: TREE.into(),
        name: "picked".into(),
        flavor: None,
    };
    let source = open_source(&spec, None, Some(provider.clone())).unwrap();
    assert_eq!(source.name(), TREE);
    let direct = DocumentSource::new(TREE.into(), provider);
    assert_eq!(direct.tree_uri, TREE);

    // The provider's entries, as it gives them (Q-47).
    let entries = source.list("").unwrap();
    assert_eq!(entries, StubProvider::entries());
    assert_eq!(direct.list("").unwrap(), entries);
    assert_eq!(
        stub.calls(),
        vec![format!("list {TREE}"), format!("list {TREE}")]
    );

    let whole = fs::read(listing_models().join("probe p1.safetensors")).unwrap();
    let info = source
        .info(&entries[0])
        .expect("the header-only information");
    assert_info_matches_file(&info, &whole);
    assert_eq!(source.info(&entries[1]).unwrap_err().code(), "E-IO");

    for entry in &entries {
        let file = StubProvider::file_of(&entry.location).unwrap();
        let (r, bytes, reports) = fetch_all(source.as_ref(), entry);
        assert_eq!(r, ModelRef::Document(entry.location.clone()));
        assert_eq!(owned(&bytes), fs::read(file).unwrap().as_slice());
        assert_eq!(
            reports.last().map(|p| p.done),
            Some(owned(&bytes).len() as u64)
        );
    }
    // A subdirectory is a tree URI the provider is asked for (Q-47).
    assert!(source.list("content://stub/other").is_err());
    assert_eq!(
        stub.calls().last().map(String::as_str),
        Some("list content://stub/other")
    );
}

#[test]
fn u31_open_ref_reads_every_model_ref() {
    let server = serve_fixtures();
    let http = client("open-ref");
    let provider = StubProvider::new();
    let whole = fs::read(listing_models().join("probe p1.safetensors")).unwrap();

    let file = ModelRef::File(listing_models().join("probe p1.safetensors"));
    let url = Url::parse(&server.url_of("listing/models/probe p1.safetensors")).unwrap();
    let web = ModelRef::Http(url);
    let document = ModelRef::Document(PROBE_URI.into());
    for r in [&file, &web, &document] {
        let bytes = open_ref(
            r,
            Some(&http),
            Some(provider.as_ref() as &dyn DocumentProvider),
        )
        .unwrap_or_else(|e| panic!("{r:?}: {e}"));
        assert_eq!(bytes, ModelBytes::Owned(whole.clone()), "{r:?}");
    }
    // Each reference needs only its own reader.
    assert_eq!(
        open_ref(&file, None, None).unwrap(),
        ModelBytes::Owned(whole.clone())
    );
    assert_eq!(open_ref(&web, None, None).unwrap_err().code(), "E-IO");
    assert_eq!(
        open_ref(&document, Some(&http), None).unwrap_err().code(),
        "E-IO"
    );
    // A missing file is E-IO; an unreachable URL E-NET-FETCH.
    let missing = ModelRef::File(listing_models().join("absent.safetensors"));
    assert_eq!(open_ref(&missing, None, None).unwrap_err().code(), "E-IO");
    let absent = Url::parse(&server.url_of("listing/models/absent.safetensors")).unwrap();
    assert_eq!(
        open_ref(&ModelRef::Http(absent), Some(&http), None)
            .unwrap_err()
            .code(),
        "E-NET-FETCH"
    );
}

#[test]
fn u31_open_ref_of_an_http_checkpoint_directory_downloads_it() {
    // Q-60: an `Http` URL whose path ends in `/` is a checkpoint directory: its two files
    // download into the cache entry keyed by that URL (§1.11, D-51), which `open_ref`
    // returns as `Checkpoint(<entry dir>)`.
    let server = serve_fixtures();
    let url = Url::parse(&server.url_of("listing/models/tiny/")).unwrap();
    let http = client("open-ref-checkpoint");
    let bytes = open_ref(&ModelRef::Http(url.clone()), Some(&http), None).unwrap();
    let dir = checkpoint(&bytes).to_path_buf();
    for name in ["manifest.json", "params.safetensors"] {
        assert!(dir.join(name).is_file(), "{name}");
    }
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    let key = ftgsxr_core::hex(&ftgsxr_core::sha256(url.as_str().as_bytes()));
    assert_eq!(
        dir.canonicalize().unwrap(),
        cache_dir("open-ref-checkpoint")
            .join("http")
            .join(key)
            .canonicalize()
            .unwrap()
    );
    // Without a client, as for a file, E-IO.
    assert_eq!(
        open_ref(&ModelRef::Http(url), None, None)
            .unwrap_err()
            .code(),
        "E-IO"
    );
}

#[test]
fn u31_open_ref_and_http_index_share_a_checkpoint_entry() {
    // Q-60: the checkpoint an `index.json` entry names and the same directory URL given to
    // `open_ref` land in one cache entry (§1.11, D-51), so the second only revalidates the
    // manifest (a 304) and reuses the params (Q-43).
    let server = serve_fixtures();
    let base = listing_base(&server);
    let http = client("open-ref-shared");
    let source = HttpIndex::new(base.clone(), ListingFlavor::Index, http.clone());
    let tiny = http_checkpoint(&source);
    let (_, fetched, _) = fetch_all(&source, &tiny);
    let before = server.requests().len();
    let url = base.join("tiny/").unwrap();
    let opened = open_ref(&ModelRef::Http(url), Some(&http), None).unwrap();
    assert_eq!(opened, fetched);
    assert_eq!(read_fetched(&opened), fixture_checkpoint());
    let seen: Vec<(String, u16)> = server.requests()[before..]
        .iter()
        .map(|r| (r.path.clone(), r.status))
        .collect();
    assert_eq!(
        seen,
        vec![("/listing/models/tiny/manifest.json".to_owned(), 304)]
    );
}

#[test]
fn u31_open_ref_of_an_http_directory_without_a_manifest_is_e_net_fetch() {
    // Q-60: a URL ending in `/` is tried as a checkpoint; where no `manifest.json` answers,
    // here a directory whose server answers an HTML listing, that is E-NET-FETCH (§1.15),
    // and the listing is not cached as a model file.
    let server = serve_fixtures();
    server.serve_listing(ServedListing::Html);
    let base = listing_base(&server);
    let http = client("open-ref-not-checkpoint");
    let err = open_ref(&ModelRef::Http(base.clone()), Some(&http), None).unwrap_err();
    assert_eq!(err.code(), "E-NET-FETCH", "{err}");
    assert_eq!(paths(&server), vec!["/listing/models/manifest.json"]);
    let cached = walk(&cache_dir("open-ref-not-checkpoint"));
    assert!(
        cached.iter().all(|p| p.file_name().unwrap() != "file"),
        "{cached:?}"
    );
}

#[test]
fn u31_open_source_refuses_what_it_cannot_serve() {
    let spec = |kind: &str, location: &str| SourceSpec {
        kind: kind.into(),
        location: location.into(),
        name: String::new(),
        flavor: Some(ListingFlavor::Html),
    };
    let code = |s: &SourceSpec, client: Option<Arc<HttpClient>>| {
        open_source(s, client, None).err().map(|e| e.code())
    };
    // §1.11 spells the kinds exactly (Q-47).
    assert_eq!(code(&spec("ftp", "x"), None), Some("E-IO"));
    assert_eq!(code(&spec("Dir", "x"), None), Some("E-IO"));
    assert_eq!(code(&spec("http", "http://127.0.0.1/"), None), Some("E-IO"));
    assert_eq!(code(&spec("documents", TREE), None), Some("E-IO"));
    // A location that is not a URL is a setting to fix, not a fetch to retry (Q-47).
    let http = client("open-source");
    match open_source(&spec("http", "not a url"), Some(http.clone()), None) {
        Err(IoError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput),
        other => panic!("not E-IO InvalidInput: {:?}", other.err()),
    }
    assert_eq!(code(&spec("http", "http://127.0.0.1/m/"), Some(http)), None);
}

/// A stub document provider holding one picked tree, `content://stub/ckpt-tree`, whose one
/// entry is a checkpoint directory; its two documents are copies of the listing fixture's
/// `tiny` checkpoint in a fresh directory (so a test may change them). The provider
/// classifies as Q-297 says: the directory as `Checkpoint`, `manifest.json` as `Other`,
/// `params.safetensors` as `Exchange` named by its stem (Q-47). Every call is recorded.
struct CheckpointProvider {
    dir: PathBuf,
    /// Added to the size the listing gives for `params.safetensors`.
    params_size_delta: Mutex<u64>,
    calls: Mutex<Vec<String>>,
}

const CKPT_TREE: &str = "content://stub/ckpt-tree";
const CKPT_DIR: &str = "content://stub/ckpt-tree/document/tiny";
const CKPT_MANIFEST: &str = "content://stub/ckpt-tree/document/tiny%2Fmanifest.json";
const CKPT_PARAMS: &str = "content://stub/ckpt-tree/document/tiny%2Fparams.safetensors";

impl CheckpointProvider {
    fn new(test: &str) -> Arc<CheckpointProvider> {
        let dir = fresh_dir(test);
        for name in ["manifest.json", "params.safetensors"] {
            fs::copy(listing_models().join("tiny").join(name), dir.join(name)).unwrap();
        }
        Arc::new(CheckpointProvider {
            dir,
            params_size_delta: Mutex::new(0),
            calls: Mutex::new(Vec::new()),
        })
    }

    fn file_of(&self, uri: &str) -> Option<PathBuf> {
        match uri {
            CKPT_MANIFEST => Some(self.dir.join("manifest.json")),
            CKPT_PARAMS => Some(self.dir.join("params.safetensors")),
            _ => None,
        }
    }

    fn size(&self, uri: &str) -> u64 {
        fs::metadata(self.file_of(uri).unwrap()).unwrap().len()
    }

    fn entry(name: &str, uri: &str, kind: EntryKind, size: u64) -> Entry {
        Entry {
            name: name.to_owned(),
            location: uri.to_owned(),
            kind,
            size: Some(size),
            mtime: None,
            sha256: None,
            thumbnail: None,
            audio: None,
            scene: None,
        }
    }

    fn checkpoint_entry(&self) -> Entry {
        let size = self.size(CKPT_MANIFEST) + self.size(CKPT_PARAMS);
        CheckpointProvider::entry("tiny", CKPT_DIR, EntryKind::Checkpoint, size)
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }

    fn opens(&self) -> Vec<String> {
        self.calls()
            .into_iter()
            .filter(|c| c.starts_with("open "))
            .collect()
    }
}

impl DocumentProvider for CheckpointProvider {
    fn list_tree(&self, tree_uri: &str) -> Result<Vec<Entry>, IoError> {
        self.calls.lock().unwrap().push(format!("list {tree_uri}"));
        match tree_uri {
            CKPT_TREE => Ok(vec![self.checkpoint_entry()]),
            CKPT_DIR => {
                let delta = *self.params_size_delta.lock().unwrap();
                Ok(vec![
                    CheckpointProvider::entry(
                        "manifest.json",
                        CKPT_MANIFEST,
                        EntryKind::Other,
                        self.size(CKPT_MANIFEST),
                    ),
                    CheckpointProvider::entry(
                        "params",
                        CKPT_PARAMS,
                        EntryKind::Exchange,
                        self.size(CKPT_PARAMS) + delta,
                    ),
                ])
            }
            _ => Err(IoError::Io(std::io::ErrorKind::NotFound.into())),
        }
    }

    fn open(&self, uri: &str) -> Result<fs::File, IoError> {
        self.calls.lock().unwrap().push(format!("open {uri}"));
        let path = self
            .file_of(uri)
            .ok_or_else(|| IoError::Io(std::io::ErrorKind::NotFound.into()))?;
        Ok(fs::File::open(path)?)
    }
}

/// A `documents` source over `provider`'s tree, opened as the library opens one, with the
/// client whose cache holds the checkpoint's entry (Q-61, Q-295).
fn checkpoint_source(
    provider: &Arc<CheckpointProvider>,
    http: Arc<HttpClient>,
) -> Arc<dyn ModelSource> {
    let spec = SourceSpec {
        kind: "documents".into(),
        location: CKPT_TREE.into(),
        name: "picked".into(),
        flavor: None,
    };
    let provider: Arc<dyn DocumentProvider> = provider.clone();
    open_source(&spec, Some(http), Some(provider)).unwrap()
}

#[test]
fn u31_document_source_fetch_of_a_checkpoint_fills_one_cache_entry() {
    // Q-61's direction (D-51): both files copied into one cache entry keyed by the
    // checkpoint directory's document URI, each under its own name with its
    // `<name>.meta.json`, returned as `File(<entry dir>)` and `Checkpoint(<entry dir>)`.
    let test = "doc-checkpoint";
    let provider = CheckpointProvider::new(test);
    let source = checkpoint_source(&provider, client(test));
    let entries = source.list("").unwrap();
    assert_eq!(entries, vec![provider.checkpoint_entry()]);
    let tiny = &entries[0];

    let (r, bytes, reports) = fetch_all(source.as_ref(), tiny);
    let dir = checkpoint(&bytes).to_path_buf();
    assert_eq!(r, ModelRef::File(dir.clone()));
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    let key = ftgsxr_core::hex(&ftgsxr_core::sha256(CKPT_DIR.as_bytes()));
    assert_eq!(
        dir.canonicalize().unwrap(),
        cache_dir(test)
            .join("http")
            .join(key)
            .canonicalize()
            .unwrap()
    );
    for name in ["manifest.json", "params.safetensors"] {
        let picked = fs::read(provider.dir.join(name)).unwrap();
        assert_eq!(fs::read(dir.join(name)).unwrap(), picked, "{name}");
        assert!(dir.join(format!("{name}.meta.json")).is_file(), "{name}");
    }
    // The directory listed, then the manifest read first, then the params (Q-57).
    assert_eq!(
        provider.calls(),
        vec![
            format!("list {CKPT_TREE}"),
            format!("list {CKPT_DIR}"),
            format!("open {CKPT_MANIFEST}"),
            format!("open {CKPT_PARAMS}"),
        ]
    );
    // Progress is cumulative over both files and ends at their sum (Q-59).
    let size = tiny.size.unwrap();
    assert_eq!(
        reports.last(),
        Some(&Progress {
            done: size,
            total: Some(size)
        })
    );
    assert!(reports.windows(2).all(|w| w[0].done <= w[1].done));

    // A second fetch, the sizes unchanged, reuses the entry and reads no document
    // (Q-295).
    let opened = provider.opens().len();
    let (again, bytes, reports) = fetch_all(source.as_ref(), tiny);
    assert_eq!(again, ModelRef::File(dir.clone()));
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    assert_eq!(provider.opens().len(), opened);
    assert_eq!(reports.last().map(|p| p.done), Some(size));

    // A member whose listed size changed is copied again; the other is kept (Q-295).
    *provider.params_size_delta.lock().unwrap() = 1;
    let opened = provider.opens().len();
    let (_, bytes, _) = fetch_all(source.as_ref(), tiny);
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    assert_eq!(provider.opens()[opened..], [format!("open {CKPT_PARAMS}")]);
}

#[test]
fn u31_document_checkpoint_params_against_the_manifest_digest() {
    // Q-57 as Q-61 applies it: with no index entry, the params are checked against the
    // manifest's digest; a mismatch is E-NET-CHECKSUM and discards both members, so a
    // retry copies both.
    let test = "doc-checkpoint-digest";
    let provider = CheckpointProvider::new(test);
    let manifest = provider.dir.join("manifest.json");
    let text = fs::read_to_string(&manifest).unwrap();
    let digest = "5456b847ca9238c2c9f915e0ab034014ffe052842f0581c4e9c6e103ada2ed87";
    assert!(text.contains(digest), "the manifest's params digest");
    fs::write(&manifest, text.replace(digest, &"0".repeat(64))).unwrap();
    let source = checkpoint_source(&provider, client(test));
    let tiny = provider.checkpoint_entry();

    let cancel = AtomicBool::new(false);
    let err = source.fetch(&tiny, &mut |_| {}, &cancel).unwrap_err();
    assert_eq!(err.code(), "E-NET-CHECKSUM");
    let key = ftgsxr_core::hex(&ftgsxr_core::sha256(CKPT_DIR.as_bytes()));
    let dir = cache_dir(test).join("http").join(key);
    for name in [
        "manifest.json",
        "manifest.json.meta.json",
        "params.safetensors",
        "params.safetensors.meta.json",
        "params.safetensors.part",
    ] {
        assert!(!dir.join(name).exists(), "{name} discarded");
    }

    // The picked manifest repaired, the retry copies both and the checkpoint loads.
    fs::write(&manifest, &text).unwrap();
    let opened = provider.opens().len();
    let (_, bytes, _) = fetch_all(source.as_ref(), &tiny);
    assert_eq!(read_fetched(&bytes), fixture_checkpoint());
    assert_eq!(
        provider.opens()[opened..],
        [
            format!("open {CKPT_MANIFEST}"),
            format!("open {CKPT_PARAMS}")
        ]
    );
}

#[test]
fn u31_document_checkpoint_cancel_and_no_cache_are_e_io() {
    // A cancel set before the copy is E-IO `Interrupted` (Q-47); a document source
    // without a cache (`DocumentSource::new`, or `open_source` with no client) refuses a
    // checkpoint with E-IO `Unsupported` (Q-295).
    let test = "doc-checkpoint-cancel";
    let provider = CheckpointProvider::new(test);
    let source = checkpoint_source(&provider, client(test));
    let tiny = provider.checkpoint_entry();
    let cancel = AtomicBool::new(true);
    match source.fetch(&tiny, &mut |_| {}, &cancel) {
        Err(IoError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::Interrupted),
        other => panic!("a cancel is E-IO Interrupted: {other:?}"),
    }

    let dyn_provider: Arc<dyn DocumentProvider> = provider.clone();
    let spec = SourceSpec {
        kind: "documents".into(),
        location: CKPT_TREE.into(),
        name: "picked".into(),
        flavor: None,
    };
    let without = [
        Arc::new(DocumentSource::new(CKPT_TREE.into(), dyn_provider.clone()))
            as Arc<dyn ModelSource>,
        open_source(&spec, None, Some(dyn_provider)).unwrap(),
    ];
    for source in without {
        let cancel = AtomicBool::new(false);
        match source.fetch(&tiny, &mut |_| {}, &cancel) {
            Err(IoError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::Unsupported),
            other => panic!("no cache is E-IO Unsupported: {other:?}"),
        }
    }
}
