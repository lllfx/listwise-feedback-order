"""Job lists for the checks asked for by the pre-submission review of the paper (scripts/run_review_checks.sh runs them).

    python3 scripts/review_jobs.py replay    # natural-frequency replay: OneJev on AndroidControl and MovieLens
    python3 scripts/review_jobs.py seeds     # seeds 3-5 for the runs behind the section-marked cells of tab:families

Each line is "<out json><TAB><command>": the stored run's own arguments (scripts/rerun_from_json.py) with one seed per
job.  replay: gold answers, the unlikelihood loss, the flat target and marginal slot reweighting (MSR) for the slot bias
and the readout, at the rates validation selected for the balanced runs, three seeds, --replay natural; right-only
learning has only right decisions in its buffer, so its balanced runs serve unchanged.  seeds: the two runs of every
comparison marked with a section sign in tab:families, seeds 3, 4 and 5, balanced replay as in the paper.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_listwise as B  # noqa: E402
import rerun_from_json as R  # noqa: E402

ROOT = Path("results/online")


def sel(results: Path, stem: str) -> Path:
    """The result file of a run name, resolving a validation-selected rate ('sel:<prefix>')."""
    if stem.startswith("sel:"):
        B.RESULTS = results; lr = B.selected_lr(stem[4:])
        stem = f"{stem[4:]}-lr{lr}"
    return results / f"listwise-{stem}.json"


def jobs(mode: str):
    out = []
    if mode == "replay":
        spec = [("ac", ROOT, [("bias-full", "L-bias-full-lr1e-3", {}), ("bias-bandit", "L-bias-bandit-lr1e-3", {}),
                              ("bias-flat", "L-bias-flat-lr1e-3", {}), ("bias-msr", "L-bias-bandit-lr1e-3", {"ips": "True"}),
                              ("readout-full", "B-readout-full", {}), ("readout-bandit", "B-readout-bandit", {}),
                              ("readout-flat", "B-readout-flat", {}), ("readout-msr", "B-readout-ips", {})]),
                ("movielens", ROOT / "movielens", [("bias-full", "sel:D-bias-full", {}), ("bias-bandit", "sel:D-bias-bandit", {}),
                              ("bias-flat", "sel:D-bias-flat", {}), ("bias-msr", "sel:D-bias-bandit", {"ips": "True"}),
                              ("readout-full", "sel:D-readout-full", {}), ("readout-bandit", "sel:D-readout-bandit", {}),
                              ("readout-flat", "sel:D-readout-flat", {}), ("readout-msr", "sel:D-readout-ips", {})])]
        for dom, res, runs in spec:
            for name, stem, extra in runs:
                src = sel(res, stem)
                for s in range(3):
                    o = ROOT / "natural-replay" / dom / f"listwise-NR-{name}.s{s}.json"
                    out.append((o, src, {**extra, "replay": "natural", "seed-start": s, "seeds": 1, "out": o, "device": "cuda", "threads": 2}))
    else:
        spec = [("ac", ROOT, ["B-readout-bandit", "B-readout-ips"]),
                ("decider", ROOT / "ac-decider", ["sel:D-readout-bandit", "sel:D-readout-ips"]),
                ("mistral", ROOT / "movielens-mistral", ["sel:D-mlp-full", "sel:D-mlp-bandit", "sel:D-mlp-ips", "sel:P-mlp"]),
                ("movielens", ROOT / "movielens", ["sel:D-mlp-bandit", "sel:D-mlp-ips"]),
                ("llama", ROOT / "movielens-llama", ["sel:D-mlp-full", "sel:D-mlp-bandit", "sel:D-mlp-flat", "sel:D-mlp-ips"])]
        for dom, res, stems in spec:
            for stem in stems:
                src = sel(res, stem)
                for s in (3, 4, 5):
                    o = ROOT / "extra-seeds" / dom / src.name.replace(".json", f".s{s}.json")
                    out.append((o, src, {"seed-start": s, "seeds": 1, "out": o, "device": "cuda", "threads": 2}))
    return out


def main() -> None:
    for o, src, ov in jobs(sys.argv[1]):
        print(f"{o}\t{shlex.join(R.command(str(src), {k: str(v) for k, v in ov.items()}))}")


if __name__ == "__main__":
    main()
