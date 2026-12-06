# Observation frames

A reference for what the harness's interaction modes — one prompt, the chat
REPL, and the served endpoint — contribute to the training and
interpretability programs, and for the feature bar that follows. The
canonical scope statement lives in the
[runtime design](runtime-design.md#purpose-and-non-goals)
("instrumented inference substrate, not a competitor to the serving
services"); this document records the justification behind that positioning,
the observation frames the modes provide, and the acceptance criterion for
future harness features. It records design conclusions and
experiment-planning constraints so later work starts from settled reasoning
instead of re-deriving it.

## Table of Contents

<!-- toc:start -->

1. [Purpose](#purpose)
2. [The inference verdict, conceded](#the-inference-verdict-conceded)
3. [The session frame](#the-session-frame)
4. [The chat frame](#the-chat-frame)
5. [Training across both frames](#training-across-both-frames)
6. [Cross-frame methodology](#cross-frame-methodology)
7. [The feature bar](#the-feature-bar)

<!-- toc:end -->

## Purpose

Two questions prompted this document. First: does the session
functionality — compaction, KV snapshots, memory files — add value, or is it
unnecessary complexity next to a single-completion inference harness?
Second: what is each mode (positional prompt, `--chat`, `--serve`) for?

The answer to both is the same structure. The harness is experimental
apparatus, not an inference product, and it carries **two observation
frames on one instrumented substrate**:

- **The session frame** is the ecological frame: the model operating over a
  long, persistent, multi-turn context that is compacted, snapshotted, and
  resumed, and that is mostly externally authored text the model reads.
- **The chat frame** is the controlled frame: minimal stimulus, observed
  response, one variable changed — the harness's psychophysics rig.

Each frame answers questions the other cannot, both are instrumented
through identical seams (tap, steering, probe, capture, flight recorder),
and findings established in one can be tested for survival in the other
inside the same numerical world. A one-prompt run and a chat share one
transcript, template, and turn function (`harness::chat::run_prompt` and
`harness::chat::run_chat`), so the frame is chosen by the stimulus, not by
a different code path.

## The inference verdict, conceded

Judged purely as a local assistant, the harness does not add value, and
this document does not defend it on those grounds. The repository's
llama.cpp and vLLM services (ports 8001-8003) plus any mature frontend are
faster, cover more models, and are maintained externally. The runtime
design records this as the "not a serving-stack replacement" non-goal; the
conclusion here is stronger: the inference use case is not merely a
non-goal, it is dominated, and no future harness work should be justified
by it.

One exception is recorded. From-scratch sub-1B checkpoints (training phase
4) are served by no off-the-shelf stack at all — they are custom
scaled-Gemma exports — let alone served with taps armed. For those models
the harness is not merely competitive as an inference engine; it is the
only one.

## The session frame

The value of the session layer is that each of its features is an
experimental condition, not product surface. Every one of the following is
implemented and tested, and every one creates an observable phenomenon that
a single stateless completion does not.

**Prefill-heavy positions.** A prompt that carries a long, externally
authored document, or a resumed transcript, is prefill-heavy: most
probe-scored positions are the model reading text it did not write, as
recorded in the
[bridge document](../interp/rust-harness-interp.md#in-band-monitoring).
This is where safety-relevant monitoring lives: the question "is the model
building representation X while ingesting an injected instruction" can only
be asked at positions where the model is ingesting that instruction. A
last-token capture workflow never produces that position distribution.

**Snapshots as conditions.** A saved `session.kv` snapshot restores
bit-identical continuation logits on the CPU backend, so it doubles as a
resumable experimental condition — the same starting state re-entered
under different interventions or different next prompts.

**Compaction boundaries.** Compaction splices a model-written summary over
the middle of the transcript and re-prefills it, creating a natural
feature-shift observation point: the same semantic content, restated and
re-ingested. The KV-position caveat from the bridge document applies —
flag positions before and after a compaction do not align — which is
exactly why the boundary is an event worth instrumenting rather than an
artifact to ignore.

**Determinism compounds here.** A bit-replayable single completion is a
convenience. A bit-replayable multi-turn session — forward passes via the
flight recorder, every turn via `session.jsonl` and the observability
records — is a reproducible experiment log for an entire episode, and is
the property no other local stack offers in any form.

## The chat frame

Chat mode is the second frame, and it passes the feature bar below on its
own merits. Its defining property is the inverse of the session frame's:
chat is decode-heavy, so probe-scored positions are the model producing its
own tokens — which is where intent-like attributes live.

**Instrument for the probe-transfer evaluation.** Probes are trained on
last-token representations of complete texts; their transfer to
mid-generation decode positions is unmeasured. Short prompts in chat mode
or as one-prompt runs are the cheapest source of long, clean decode
trajectories for that measurement, with no prefill contamination dominating
the position mix.

**Clean A/B unit for steering.** The steering scorecard wants: same
prompt, steered versus unsteered, judge the outputs. A one-prompt run is
exactly that unit: minimal stimulus, one variable changed, the reply on
stdout. A long multi-turn session is a poor unit for the comparison, since
earlier turns condition every later one.

**Null condition for session-frame phenomena.** Every session-frame
observation — a probe trajectory across a long ingested document, a feature
shift at a compaction boundary — needs a baseline. "Same model, same probe,
plain conversation" is that control group, produced in the same numerical
world. Without chat mode the nearest baseline is a Python-tier capture,
which crosses a provenance boundary and confounds the comparison.

**Isolating the per-layer-embedding confound.** The
[PLE caveat](../interp/rust-harness-interp.md#what-per-layer-embeddings-change)
means a probe may score partly on token identity rather than context. The
confound is easiest to isolate where the token stream is directly
controlled, which is a short chat prompt.

**The honest surface for phase 4 models.** A sub-1B from-scratch
checkpoint is evaluated through chat: behavioral checks, memorization
probes against the known training corpus, qualitative inspection of what a
checkpoint learned. The science pole of the interpretability program talks
to its models mostly through chat.

**Phase 5 data on-ramp.** Human preference data is naturally chat-shaped:
a person rates or compares responses. The phase 5 flywheel therefore starts
on chat mode.

## Training across both frames

The training tier itself needs neither frame — checkpoints, the exporter,
and batch capture would work against any serving shim. What training gains
from the two frames is the evaluation and data surface:

- **Session frame**: behavioral evaluation of a trained checkpoint over
  long and resumed contexts, which no perplexity number measures.
- **Chat frame**: what did the checkpoint learn — qualitative and probed
  inspection, memorization checks, and the preference-data on-ramp above.
- **Phase 5**: the deploy, generate, collect feedback, train, redeploy
  loop starts on chat and extends to longer sessions as the program
  matures.

The served endpoint (`--serve`) carries both frames to the Python tier:
interp's probe monitor calls it and reads the per-request records
`--interp-log` writes, so a request is observed through the same taps a
local prompt is.

## Cross-frame methodology

The experiment-planning payoff of having both frames on one substrate is a
standard two-step shape:

1. **Establish in the controlled frame.** Measure the effect in chat mode
   or a one-prompt run, where the stimulus is controlled, the position mix
   is decode-heavy, and the A/B unit is clean.
2. **Test survival in the ecological frame.** Re-measure over a long or
   resumed session — same model hash, same probes, same tap seam, same
   provenance — and observe whether the finding transfers to the
   prefill-heavy setting.

Example experiment shapes this enables, recorded as shapes rather than
scheduled work:

- Probe score drift across chat turns versus across a long ingested
  document: does a representation persist differently when the intervening
  text is model-authored conversation versus externally authored input.
- A steering vector validated on one-prompt A/B pairs, re-applied to a
  resumed session: does the behavioral effect survive a long context, and
  does the probe trajectory show the intervention where the transcript does
  not.
- A probe threshold tuned on decode positions in chat, evaluated on
  prefill positions of a long prompt — the frame-transfer version of the
  pending prefill/decode evaluation.

Because both frames share every seam, none of these require new machinery;
they require only the modes that already exist.

## The feature bar

The operative conclusion, and the acceptance criterion for future harness
feature proposals:

**A harness feature is in scope when it creates or preserves an observable
phenomenon. A feature that only makes the harness a more competitive
assistant is out of scope unless a training or interpretability question
demands it.**

Applied to what exists: compaction, KV snapshots, memory files, the chat
REPL, the one-prompt run, and the served endpoint all pass — each is cited
above as an experimental condition or instrument. Applied to what does not
exist: plugin ecosystems, an MCP client, multi-model routing, IDE
integration, and feature-parity chasing against mainstream assistants all
fail the bar today, because each serves only the inference use case this
document concedes.

The bar cuts both ways. It rejects product features, and it protects
apparatus features: a proposal to simplify the harness by removing
compaction or snapshots would delete experimental conditions, and must be
weighed against the experiments they enable, not against code size alone.
