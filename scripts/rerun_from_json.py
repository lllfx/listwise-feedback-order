"""Print the simulate_online_head.py command line that reproduces a stored run, with some options overridden (the paper).

    python3 scripts/rerun_from_json.py results/online/listwise-B-readout-bandit.json --set seed-start=3 seeds=1 \
        out=results/online/extra-seeds/ac/listwise-B-readout-bandit.s3.json [replay=natural]

The run's arguments are read from the result file's "args" (stored as strings); only options that the simulator's
parser defines are kept, booleans become flags, None is dropped.  Options not stored with older runs take the
simulator's defaults, which are those the runs used.
"""
from __future__ import annotations

import ast
import json
import re
import shlex
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parent / "simulate_online_head.py"


def options() -> dict:
    """option name (dest) -> 'flag' for store_true, 'list' for nargs, 'value' otherwise."""
    out = {}
    for m in re.finditer(r'add_argument\("--([\w-]+)"([^)]*)', SIM.read_text()):
        name, rest = m.group(1), m.group(2)
        out[name.replace("-", "_")] = "flag" if "store_true" in rest else ("list" if "nargs" in rest else "value")
    return out


def command(path: str, overrides: dict) -> list[str]:
    args = json.loads(Path(path).read_text())["args"]
    opts = options(); cmd = ["python3", "scripts/simulate_online_head.py"]
    inputs = args["inputs"]
    cmd += [str(p).replace("PosixPath(", "").rstrip(")").strip("'") for p in re.findall(r"PosixPath\('([^']+)'\)", inputs)] or [inputs]
    merged = {**{k: v for k, v in args.items() if k in opts}, **{k.replace("-", "_"): v for k, v in overrides.items()}}
    for k, v in merged.items():
        kind = opts.get(k)
        if kind is None or v in ("None", None):
            continue
        flag = "--" + k.replace("_", "-")
        if kind == "flag":
            if str(v) == "True":
                cmd.append(flag)
        elif kind == "list":
            vals = ast.literal_eval(v) if isinstance(v, str) and v.startswith("[") else [v]
            cmd += [flag, *[str(x) for x in vals]]
        else:
            cmd += [flag, str(v)]
    return cmd


def main() -> None:
    path = sys.argv[1]; overrides = {}
    if "--set" in sys.argv:
        for kv in sys.argv[sys.argv.index("--set") + 1:]:
            k, v = kv.split("=", 1); overrides[k] = v
    print(shlex.join(command(path, overrides)))


if __name__ == "__main__":
    main()
