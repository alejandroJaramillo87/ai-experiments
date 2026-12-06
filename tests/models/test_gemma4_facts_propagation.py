"""Asserts live Gemma 4 consumers against ``schemas/gemma4_facts.json``.

``test_gemma4_facts_contract.py`` checks the committed *artifacts* -- the
reference document and the two header transcripts. This module checks the
*consumers*: the source that acts on the geometry. Both read the
same contract, so a value can be wrong in exactly one place at a time.

The defect this exists to prevent is a real one. ``Gemma4TextConfig`` carries
class defaults of 30 layers at hidden 2304; those were read as E2B's resolved
``text_config``, recorded as confirmed, and copied into recipes, comments, and
fixtures. Real E2B is 35 layers at hidden 1536. Nothing in the tree contradicted
it, so it survived until a document was written that could be checked.

Scope is deliberately code and recipes, not prose. Dated investigation
documents under ``docs/**/investigations/`` are historical records and keep
their original numbers; correcting them would rewrite what was believed at the
time. The conformance investigation's GC-011 entry is where that history is
tracked.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = REPO_ROOT / "schemas" / "gemma4_facts.json"

# Directories whose Gemma 4 constants must agree with the contract. Prose is
# excluded on purpose; see the module docstring. tests/ is included because
# that is where several copies of the wrong width actually lived.
CODE_ROOTS = ("training", "interp", "tests", "rust-harness")

# This module names the retired width in order to forbid it.
RETIRED_WIDTH_ALLOWLIST = {Path(__file__).name}

# A width of 2304 is Gemma-2-2B's. Every occurrence in a Gemma 4 file is the
# class-default misread.
GEMMA2_WIDTH = 2304

# ``gemma-4-E2B``, ``Gemma 4 E4B``, ``gemma4 E2B`` -- however a file names it.
VARIANT_RE = re.compile(r"gemma[-\s]?4[-\s]?(E2B|E4B)", re.IGNORECASE)


@pytest.fixture(scope="module")
def contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text())


# --------------------------------------------------------------------------
# The retired constant does not reappear in code
# --------------------------------------------------------------------------


def test_gemma2_width_absent_from_gemma4_code(contract):
    """2304 matches no Gemma 4 variant, so it must not sit in a Gemma 4 file.

    Kept to source trees rather than prose: an allowlist long enough to cover
    the documentation would stop being a guard.
    """
    assert all(
        v["hidden_size"] != GEMMA2_WIDTH for v in contract["variants"].values()
    ), "2304 is now a real variant width; this guard needs rewriting"

    offenders = []
    for root in CODE_ROOTS:
        for path in (REPO_ROOT / root).rglob("*"):
            if path.suffix not in {".py", ".yaml", ".yml", ".rs"}:
                continue
            if not path.is_file() or path.name in RETIRED_WIDTH_ALLOWLIST:
                continue
            if "target" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text()
            if not VARIANT_RE.search(text) and "gemma4" not in text.lower():
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                if str(GEMMA2_WIDTH) in line:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}")
    assert not offenders, (
        f"{GEMMA2_WIDTH} is Gemma-2-2B's width and matches no Gemma 4 variant, "
        f"but appears in Gemma 4 sources: {offenders}"
    )


def test_architecture_models_the_double_wide_mlp(contract):
    """intermediate_size is not the per-layer truth on E2B.

    Twenty of its 35 layers carry a doubled MLP, which a flat
    3*hidden*ffn*layers understates by 0.57B parameters.
    """
    from training.models.architecture import ArchitectureSpec

    for variant, expected in (("E2B", 20), ("E4B", 0)):
        v = contract["variants"][variant]
        spec = ArchitectureSpec(
            layers=v["num_hidden_layers"],
            hidden=v["hidden_size"],
            heads=v["num_attention_heads"],
            kv_heads=v["num_key_value_heads"],
            ffn=v["intermediate_size"],
            vocab=contract["invariants"]["vocab_size"],
            tie_embeddings=True,
            use_double_wide_mlp=v["use_double_wide_mlp"],
            num_kv_shared_layers=v["num_kv_shared_layers"],
        )
        assert spec.double_wide_layers == expected, variant
        flat = 3 * spec.hidden * spec.ffn * spec.layers
        assert spec.mlp_param_count() == flat + 3 * spec.hidden * spec.ffn * expected


# --------------------------------------------------------------------------
# The support matrix matches the refusals it describes
# --------------------------------------------------------------------------

CPU_RS = REPO_ROOT / "rust-harness" / "runtime" / "src" / "model" / "cpu.rs"
DOC = REPO_ROOT / "docs" / "models" / "gemma-4.md"

# The CPU backend refuses none of the E-series architecture any more. This
# table ran the other way while it did: each entry named a refusal the support
# matrix depended on, and implementing one deleted its bail and failed the
# test, which is what forced the doc update.
#
# It is inverted rather than deleted, because the drift it guards against did
# not go away -- it reversed. The table now claims these features work, so the
# tripwire is that the code implementing them is still there.
IMPLEMENTED = {
    "cross-layer KV sharing": "kv_source",
    "per-layer input embeddings": "ple_dim",
    "final logit softcapping": "logit_softcap",
    "per-layer output scale": "output_scale",
}


@pytest.mark.parametrize("feature", sorted(IMPLEMENTED))
def test_support_matrix_features_are_still_in_the_backend(feature):
    """A feature the table claims works must still be implemented."""
    assert IMPLEMENTED[feature] in CPU_RS.read_text(), (
        f"cpu.rs no longer implements {feature}; the 'Per-tier support' table "
        f"in docs/models/gemma-4.md says it does, so one of the two is now wrong"
    )


def test_the_support_table_does_not_claim_the_cpu_backend_refuses():
    """The CPU row and the prose below it have to agree.

    They disagreed once already: the table said "Refused" against a feature
    list that had been implemented one stage at a time.
    """
    section = DOC.read_text().split("## Per-tier support", 1)[1].split("\n## ", 1)[0]
    cpu_row = next(line for line in section.splitlines() if "CPU backend" in line)
    assert "Refused" not in cpu_row, (
        "the CPU backend row still reads 'Refused', but cpu.rs implements every "
        f"feature the E-series declares: {cpu_row.strip()}"
    )


def test_support_matrix_exists_and_covers_both_variants():
    doc = DOC.read_text()
    assert "## Per-tier support" in doc
    section = doc.split("## Per-tier support", 1)[1].split("\n## ", 1)[0]
    for tier in ("rust-harness", "training", "interp"):
        assert tier in section, f"the support table does not mention {tier}"


def test_contract_names_this_module(contract):
    """A guard the contract does not list is a guard nobody knows to keep."""
    assert Path(__file__).name in " ".join(contract["guarded_by"])
