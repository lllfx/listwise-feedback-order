"""Generate the MovieLens natural-replay slot-bias extension jobs for seeds 3--5.

Run from the repository root on the experiment server with
`bash scripts/run_moviereplay_seed_extension.sh`.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_from_json as R  # noqa: E402
import review_jobs as RJ  # noqa: E402

ROOT = Path("results/online")
BALANCED = ROOT / "movielens"
OUTPUT = ROOT / "natural-replay-extra-seeds" / "movielens"


def main() -> None:
    for name, source_stem in (("gold", "sel:D-bias-full"), ("unlikelihood", "sel:D-bias-bandit")):
        source = RJ.sel(BALANCED, source_stem)
        for seed in (3, 4, 5):
            output = OUTPUT / f"listwise-NR-bias-{name}.s{seed}.json"
            overrides = {"replay": "natural", "seed-start": seed, "seeds": 1,
                         "device": "cuda", "threads": 2, "out": output}
            print(f"{output}\t{shlex.join(R.command(str(source), {k: str(v) for k, v in overrides.items()}))}")


if __name__ == "__main__":
    main()
