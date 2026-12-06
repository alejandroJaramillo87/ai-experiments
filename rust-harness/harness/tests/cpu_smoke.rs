/*
 * cpu_smoke — phase 3 sandbox acceptance: the full harness stack (prompt
 * turn, chat template, tokenizer, session, sampler) runs end to end over
 * the real CPU backend with synthetic weights. Output is gibberish by
 * construction; the assertion is that the real code path completes and is
 * deterministic, not that the text means anything.
 */

use harness::generator::SessionGenerator;
use harness::transcript::Transcript;
use runtime::model::cpu::CpuModel;
use runtime::sampler::SamplingParams;
use runtime::session::Session;
use runtime::synth::{build_tiny_config_json, build_tiny_safetensors, TinySpec};
use runtime::tokenizer::Tokenizer;

/// The synthetic checkpoint, in memory. Built once per test and borrowed by
/// each generator, since two generators over the same weights is what the
/// determinism assertion below compares.
fn tiny_checkpoint() -> runtime::checkpoint::CheckpointFiles {
    let spec = TinySpec::default();
    runtime::checkpoint::CheckpointFiles::in_memory(
        build_tiny_config_json(&spec).unwrap(),
        build_tiny_safetensors(&spec).unwrap(),
        std::path::PathBuf::from("<memory>"),
    )
    .unwrap()
}

fn generator(files: &runtime::checkpoint::CheckpointFiles) -> SessionGenerator {
    let ck = runtime::checkpoint::parse(files).unwrap();
    let cpu = CpuModel::from_checkpoint(&ck).unwrap();
    let max_context = cpu.config().context_length;
    let session = Session::new(Box::new(cpu), max_context).unwrap();
    let tokenizer = Tokenizer::from_json(
        &runtime::synth::build_tiny_tokenizer_json(&TinySpec::default()).unwrap(),
    )
    .unwrap();
    // Short generation bound: random weights rarely emit EOS, and the
    // context budget must hold prompt + output.
    SessionGenerator::new(session, tokenizer, SamplingParams::default(), 48).unwrap()
}

#[test]
fn harness_answers_a_prompt_end_to_end_on_the_cpu_backend() {
    let image = tiny_checkpoint();
    let dir = tempfile::tempdir().unwrap();
    let mut transcript = Transcript::open(&dir.path().join("session.jsonl")).unwrap();
    let answer = harness::chat::run_prompt(
        &mut generator(&image),
        &mut transcript,
        None,
        0.8,
        "say hello",
    )
    .unwrap();
    // Random weights produce arbitrary but non-empty deterministic text.
    assert!(!answer.is_empty());

    // Determinism: an identical fresh stack yields the identical answer.
    let dir2 = tempfile::tempdir().unwrap();
    let mut transcript2 = Transcript::open(&dir2.path().join("session.jsonl")).unwrap();
    let answer2 = harness::chat::run_prompt(
        &mut generator(&image),
        &mut transcript2,
        None,
        0.8,
        "say hello",
    )
    .unwrap();
    assert_eq!(answer, answer2);
}
