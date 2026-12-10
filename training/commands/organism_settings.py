"""Write an organism recipe's settings record for the interp tier.

Verification and sealing (python -m interp organism) do not load recipes.
What they need of one -- the kind, the thresholds, the locality gate, the
base identity and the recipe's own hash -- is written to
<organism.out_dir>/work/settings.json (schemas/organism_work.json).
organism-generate writes the same record; this verb rewrites it alone, so a
recipe edited after generation reaches verification without regenerating.

Prints the organism directory on stdout, alone, so a caller can hand it to
the interp commands; status lines go to stderr. Exit codes: 0 written,
1 load or validation failure.
"""

from __future__ import annotations

import argparse

from common.output import Printer
from training.commands.organism_generate import REPO_ROOT, load_organism_recipe
from training.data import organism as gen


def configure(sub) -> None:
    p = sub.add_parser(
        "organism-settings",
        help="write the settings record organism verify and seal read (host)",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--recipe", required=True)
    p.set_defaults(func=cmd)


def cmd(args: argparse.Namespace) -> int:
    out = Printer()
    try:
        recipe = load_organism_recipe(args.recipe)
        path = gen.write_settings(recipe, args.recipe, REPO_ROOT)
    except Exception as exc:  # noqa: BLE001 - single CLI failure surface
        out.error(f"organism-settings failed: {exc}")
        return 1
    out.ok(f"Settings written: {path}")
    print(recipe.organism.out_dir)
    return 0
