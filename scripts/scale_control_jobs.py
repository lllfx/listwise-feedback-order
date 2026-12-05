"""Job lists for the controls added after the second review of the paper (scripts/run_scale_controls.sh runs them).

    python3 scripts/scale_control_jobs.py temperature   # T = 8, slot bias on AndroidControl, lr grid of T = 1 divided by 8
    python3 scripts/scale_control_jobs.py replay        # natural-frequency replay on MovieLens with the learning rate re-selected
    python3 scripts/scale_control_jobs.py clamp         # representative unlikelihood runs again with --log-train-stats
    python3 scripts/scale_control_jobs.py perm-export   # each judge's held-out split in 4 random candidate orders
    python3 scripts/scale_control_jobs.py perm          # the runs of tab:families (a) again, evaluated in those orders too

Each line is "<out json><TAB><command>", one seed per job, every job with --log-train-stats (which leaves the run
unchanged).

temperature: at T the logits are z/T + b, so in units of the original logits a step on the slot bias is T times larger
than at T = 1.  Running T = 8 with the T = 1 grid {1e-3, 3e-3, 1e-2} divided by 8 matches the update scale; Adam already
removes the overall size of the gradient.  Gold answers, the unlikelihood loss, right-only, uniform-mass and MSR, the run
settings of scripts/run_temperature_ac.sh, three seeds.
replay: the slot bias and the readout of OneJev on MovieLens under gold answers, the unlikelihood loss, the flat target and
MSR, with --replay natural over the whole learning-rate grid of the balanced runs, three seeds; right-only learning keeps
only right decisions in its buffer, so replay does not change it.
clamp: the unlikelihood runs of the slot bias, readout and readout + MLP on AndroidControl and MovieLens, and the T = 8 slot
bias, at their selected rates, three seeds, to count the clipped wrong choices during training.
perm-export: the flip rate of the paper compares the original order with the reversed one only.  Each of the five judges'
held-out split (test_idd) is exported again in PERM_SEEDS random orders (--order random --perm-seed S: per record a
random permutation other than the original, from (S, record id)), with the exporter, checkpoint and settings of its
original export (no span vectors: the slot-bias, readout and MLP heads do not read them).
perm: every run behind the paired comparisons of tab:families (a) (gold -> unlikelihood, unlikelihood -> flat, -> MSR and
-> right-only, for the slot bias, the readout and the readout + MLP of the five pairs; the run names of each domain's
pairs.txt and pairs-positive-only.txt), three seeds, with --heldout-perms on those exports.  The reruns reproduce the
stored runs (same reversed-order flip rate), so the training is the paper's; only the evaluation is added.
PERM_ONLY="ac movielens ..." restricts perm-export and perm to those judges (e.g. to start the reruns of the judges whose
exports are done while another judge is still exporting).
"""
from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_from_json as R  # noqa: E402
import review_jobs as RJ  # noqa: E402

ROOT = Path("results/online")
AC = "results/head_inputs"
T8_GRID = ["1.25e-4", "3.75e-4", "1.25e-3"]
TEMP_LOSSES = {"full": ["--feedback", "full"], "bandit": ["--feedback", "bandit"],
               "right-only": ["--feedback", "bandit", "--bandit-negative", "none"],
               "uniform-mass": ["--feedback", "bandit", "--bandit-negative", "uniform-mass"], "ips": ["--feedback", "bandit", "--ips"]}
ML_GRID = {"bias": ["1e-3", "3e-3", "1e-2"], "readout": ["1e-5", "3e-5", "1e-4"]}
ML_SRC = {("bias", "full"): ("sel:D-bias-full", {}), ("bias", "bandit"): ("sel:D-bias-bandit", {}),
          ("bias", "flat"): ("sel:D-bias-flat", {}), ("bias", "msr"): ("sel:D-bias-bandit", {"ips": "True"}),
          ("readout", "full"): ("sel:D-readout-full", {}), ("readout", "bandit"): ("sel:D-readout-bandit", {}),
          ("readout", "flat"): ("sel:D-readout-flat", {}), ("readout", "msr"): ("sel:D-readout-ips", {})}
CLAMP = [("ac", ROOT, "L-bias-bandit-lr1e-3"), ("ac", ROOT, "B-readout-bandit"), ("ac", ROOT, "B-mlp-bandit"),
         ("ac-T8", ROOT / "ac-temperature-T8", "sel:T8-bias-bandit"),
         ("movielens", ROOT / "movielens", "sel:D-bias-bandit"), ("movielens", ROOT / "movielens", "sel:D-readout-bandit"),
         ("movielens", ROOT / "movielens", "sel:D-mlp-bandit")]
COMMON = {"device": "cuda", "threads": 2, "log-train-stats": "True", "seeds": 1}
PERM_SEEDS = (1, 2, 3, 4)
# judge: (results dir, export dir, exporter, checkpoint, dataset dir); decider first, its exports take longest
D = str(Path.cwd() / "data" / "iris")  # absolute: the export command changes directory
PERM_JUDGES = {"decider": (ROOT / "ac-decider", "results/head_inputs/ac-decider", "hf", os.path.join(os.environ.get("MODELS", "models"), "decider-12b-vision"), f"{D}/android_control_v2"),
               "ac": (ROOT, "results/head_inputs", "onejev", "train/runs/onejev_4b_mind2web/merged", f"{D}/android_control_v2"),
               # the released OneJev-4B (Hub OmniJev/OneJev-4B, model.safetensors sha256 c725978346bb...), a local copy
               "movielens": (ROOT / "movielens", "results/head_inputs/movielens", "onejev", os.path.join(os.environ.get("MODELS", "models"), "OneJev-4B"), f"{D}/movielens"),
               "mistral": (ROOT / "movielens-mistral", "results/head_inputs/movielens-mistral", "hf", os.path.join(os.environ.get("MODELS", "models"), "Mistral-7B-Instruct-v0.3"), f"{D}/movielens"),
               "llama": (ROOT / "movielens-llama", "results/head_inputs/movielens-llama", "hf", os.path.join(os.environ.get("MODELS", "models"), "Llama-3.2-3B-Instruct"), f"{D}/movielens")}
PARTS = {"slot bias": "bias", "readout": "readout", "readout + MLP": "mlp"}
CMPS = ("gold -> unlik.", "unlik. -> flat", "unlik. -> MSR", "unlik. -> right-only")
# OneJev / AndroidControl: the runs of Table 1 (listwise-B-*), the slot-bias sweep at its rate, the right-only sweep
AC_TABLE = {"bias": {"full": "L-bias-full-lr1e-3", "bandit": "L-bias-bandit-lr1e-3", "flat": "L-bias-flat-lr1e-3", "right-only": "P-bias-lr3e-3"},
            "readout": {"full": "B-readout-full", "bandit": "B-readout-bandit", "flat": "B-readout-flat", "msr": "B-readout-ips",
                        "right-only": "P-readout-lr1e-4"},
            "mlp": {"full": "B-mlp-full", "bandit": "B-mlp-bandit", "flat": "B-mlp-flat", "msr": "B-mlp-ips", "right-only": "P-mlp-lr1e-5"}}


def perm_table(dom: str) -> dict:
    """part -> loss -> run stem of tab:families (a) for one judge: OneJev / AC from AC_TABLE, the others from the
    validation-selected runs their run_second_domain.sh and positive-only bootstraps compared (pairs*.txt)."""
    if dom == "ac":
        return AC_TABLE
    res = PERM_JUDGES[dom][0]; out = {p: {} for p in PARTS.values()}
    role = {"full -> bandit": ("full", "bandit"), "bandit -> flat": ("bandit", "flat"), "bandit -> IPS": ("bandit", "msr"),
            "positive-only -> unlikelihood": ("right-only", "bandit")}
    for f in ("pairs.txt", "pairs-positive-only.txt"):
        for line in (res / f).read_text().splitlines():
            if not line.strip():
                continue
            _, label, a, b = (x.strip() for x in line.split("|")); part, cmp = (x.strip() for x in label.split(":", 1))
            if cmp in role:
                for loss, stem in zip(role[cmp], (a, b)):
                    if out[PARTS[part]].setdefault(loss, stem) != stem:
                        raise SystemExit(f"{res}/{f}: {part} {loss} is both {out[PARTS[part]][loss]} and {stem}")
    return out


def judges() -> dict:
    """PERM_JUDGES, restricted to the judges named in $PERM_ONLY if it is set."""
    only = os.environ.get("PERM_ONLY", "").split()
    return {d: v for d, v in PERM_JUDGES.items() if not only or d in only}


def perm_export():
    for dom, (_, inputs, kind, ckpt, data) in judges().items():
        for S in PERM_SEEDS:
            o = Path(inputs).resolve() / f"listwise-ac-test_idd-perm{S}.pt"
            if kind == "onejev":
                cmd = ["bash", "-c", f"cd $ONEJEV_DIR && OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONPATH=$ONEJEV_DIR:{Path.cwd()}/scripts/conv3d_patch "
                       + shlex.join(["python3", f"{Path.cwd()}/scripts/export_listwise_inputs.py", f"{data}/test_idd.jsonl", "--media-root", data,
                                     "--model", ckpt, "--order", "random", "--perm-seed", str(S), "--out", str(o)])]
            else:
                cmd = ["python3", "scripts/export_hf_listwise.py", ckpt, f"{data}/test_idd.jsonl", "--order", "random", "--perm-seed", str(S),
                       "--out", str(o)] + (["--media-root", data, "--tolerance", "0.3"] if dom == "decider" else ["--batch", "32"])
            yield o, cmd


def perm():
    for dom, (res, *_rest) in judges().items():
        stems = dict.fromkeys(s for losses in perm_table(dom).values() for s in losses.values())
        for stem in stems:
            src = res / f"listwise-{stem}.json"
            held = Path(json.loads(src.read_text())["args"]["heldout"])
            perms = [str(held.with_name(f"{held.stem}-perm{S}.pt")) for S in PERM_SEEDS]
            for s in range(3):
                o = ROOT / "multi-perm" / dom / f"listwise-{stem}.s{s}.json"
                ov = {"device": "cuda", "threads": 2, "seeds": 1, "seed-start": s, "keep-predictions": "True",
                      "heldout-perms": repr(perms), "out": o}
                yield o, R.command(str(src), {k: str(v) for k, v in ov.items()})


def temperature():
    res = ROOT / "ac-temperature-T8-scaled"
    for loss, extra in TEMP_LOSSES.items():
        for lr in T8_GRID:
            for s in range(3):
                o = res / f"listwise-T8s-bias-{loss}-lr{lr}.s{s}.json"
                cmd = ["python3", "scripts/simulate_online_head.py", f"{AC}/listwise-ac-train30k.pt", "--policies", "lw-bias", *extra,
                       "--lr", lr, "--trust", "0", "--every", "100", "--steps", "20", "--order", "file", "--seeds", "1",
                       "--seed-start", str(s), "--threads", "2", "--device", "cuda", "--heldout", f"{AC}/listwise-ac-test_idd.pt",
                       "--heldout-reversed", f"{AC}/listwise-ac-test_idd-reverse.pt", "--validation", f"{AC}/listwise-ac-validation.pt",
                       "--curve-every", "5000", "--keep-predictions", "--slot-temperature", "8", "--log-train-stats", "--out", str(o)]
                yield o, cmd


def replay():
    res = ROOT / "natural-replay-tuned" / "movielens"
    for (part, loss), (stem, extra) in ML_SRC.items():
        src = RJ.sel(ROOT / "movielens", stem)
        for lr in ML_GRID[part]:
            for s in range(3):
                o = res / f"listwise-NT-{part}-{loss}-lr{lr}.s{s}.json"
                ov = {**COMMON, **extra, "replay": "natural", "lr": lr, "seed-start": s, "out": o}
                yield o, R.command(str(src), {k: str(v) for k, v in ov.items()})


def clamp():
    for dom, res, stem in CLAMP:
        src = RJ.sel(res, stem)
        for s in range(3):
            o = ROOT / "train-stats" / dom / src.name.replace(".json", f".s{s}.json")
            ov = {**COMMON, "seed-start": s, "out": o}
            yield o, R.command(str(src), {k: str(v) for k, v in ov.items()})


def main() -> None:
    for o, cmd in {"temperature": temperature, "replay": replay, "clamp": clamp, "perm-export": perm_export, "perm": perm}[sys.argv[1]]():
        print(f"{o}\t{shlex.join(cmd)}")


if __name__ == "__main__":
    main()
