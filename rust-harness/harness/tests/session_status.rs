/*
 * session_status — the startup line a run prints when the directory it
 * starts in already holds a transcript.
 *
 * It exists because RH.37 (docs/verification/rust-harness/rust-harness.md)
 * re-prefilled a prior run's transcript with nothing on the terminal to say
 * so. The harness reads `session.jsonl` from the working directory silently,
 * which is the right behaviour for a session and the wrong one for an
 * operator who did not know a session was there.
 *
 * Spawned as a process, like `status_streams.rs`, because the line is
 * `main.rs`'s and not the library's.
 */

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures")
        .join(name)
}

/// One prompt run over the fixture in `cwd`, records under a scratch log root.
fn run_a_prompt(cwd: &Path, logs: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_harness"))
        .args([
            "--model".as_ref(),
            fixture("tiny-gemma4").as_os_str(),
            "--tokenizer".as_ref(),
            fixture("tiny-gemma4.tokenizer.json").as_os_str(),
            "--max-tokens".as_ref(),
            "4".as_ref(),
            "hi".as_ref(),
        ])
        .env("OBS_LOG_DIR", logs)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()
        .expect("the harness builds as a test binary")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_second_run_in_the_same_directory_says_what_it_resumed() {
    let cwd = tempfile::tempdir().unwrap();
    let logs = tempfile::tempdir().unwrap();
    let first = stderr(&run_a_prompt(cwd.path(), logs.path()));
    assert!(
        !first.contains("Session: resumed"),
        "a fresh directory reported a resume: {first}"
    );
    let entries = std::fs::read_to_string(cwd.path().join("session.jsonl"))
        .expect("the first run left a transcript")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    assert!(
        entries >= 2,
        "the first run wrote {entries} transcript entries"
    );

    let second = stderr(&run_a_prompt(cwd.path(), logs.path()));
    let want = format!(
        "[INFO] Session: resumed {entries} entries from {}",
        cwd.path().join("session.jsonl").display()
    );
    assert!(second.contains(&want), "wanted {want:?} in\n{second}");
}
