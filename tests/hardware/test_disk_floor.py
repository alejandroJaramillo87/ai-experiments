"""FT.train-resume's checkpoint writes under the watchdog's disk floor, as one test the hw_full tier runs.

`watchdog.disk_free_floor_gb` alerted and blocked nothing until 2026-12-11:
the watchdog raised its `checkpoint_writes_blocked` flag and no code read it.
The checkpoint callback (training/tune/sft_callbacks.py) reads it now, and
tests/training/test_watchdog.py holds the callback to that against a fake
trainer state. What a fake cannot show is the real Trainer's control flow:
that the flag is up before the first save boundary, that cancelling a save on
`control.should_save` leaves no directory behind, and that the run's last
save still lands. That is what this module adds.

The floor is set above any disk, so the watchdog's first sample raises the
flag, one second after the sampler starts and well before step 10. The run is
20 steps with a save boundary at 10: checkpoint-10 is skipped with its
warning, and checkpoint-20 is written with its warning, because a run that
ends with no checkpoint has nothing to export or resume from.

The run is in-process, as tests/hardware/test_train_resume.py's is, so the
callbacks are the real ones. It skips when the prepared dataset
(FT.smoke-dataset) or the pinned base (FT.preconditions) is absent, and fails
when the prepared directory is stale (conftest's sft_smoke_recipe).
"""

from __future__ import annotations

import os

import pytest

from tests.hardware.conftest import sft_smoke_recipe

pytestmark = [
    pytest.mark.hw_full,
    pytest.mark.gpu,
    pytest.mark.ssd,
    pytest.mark.training,
]

TOTAL_STEPS = 20
SAVE_AT = 10
# Gibibytes. No filesystem here has this much free, so the floor always holds.
UNREACHABLE_FLOOR_GB = 100_000_000


def test_periodic_saves_wait_and_the_final_checkpoint_lands(cuda, tmp_path, capfd):
    from training.tune.sft import train_sft

    recipe, _base = sft_smoke_recipe(
        [
            "run.name=disk-floor-hw",
            f"run.output_root={tmp_path / 'runs'}",
            f"schedule.total_steps={TOTAL_STEPS}",
            "schedule.warmup_steps=2",
            f"checkpoint.interval_steps={SAVE_AT}",
            "checkpoint.retain_last=2",
            "sft.eval_steps=0",
            f"watchdog.disk_free_floor_gb={UNREACHABLE_FLOOR_GB}",
            # One second, so the flag is up long before step 10; the default
            # ten could land either side of it.
            "watchdog.interval_s=1",
        ]
    )
    result = train_sft(recipe)
    err = capfd.readouterr().err

    assert result.final_step == TOTAL_STEPS
    assert "disk_floor" in err, err
    skipped = os.path.join(result.checkpoint_root, f"checkpoint-{SAVE_AT}")
    assert not os.path.exists(skipped), (
        f"the save at step {SAVE_AT} was written under the disk floor"
    )
    assert (
        f"[sft] WARN: checkpoint at step {SAVE_AT} skipped: disk free is under "
        "watchdog.disk_free_floor_gb"
    ) in err, err
    final = os.path.join(result.checkpoint_root, f"checkpoint-{TOTAL_STEPS}")
    assert os.path.isfile(os.path.join(final, "meta.json")), (
        "the run ended with no final checkpoint"
    )
    assert (
        "[sft] WARN: disk free is under watchdog.disk_free_floor_gb; writing "
        f"the final checkpoint at step {TOTAL_STEPS} anyway"
    ) in err, err
