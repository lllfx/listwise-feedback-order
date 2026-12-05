# Partial Feedback, Replay Composition, and Order Dependence in Listwise Judges

Code for the paper by Fengxin Li and Xiaofeng Zhang (Harbin Institute of Technology, Shenzhen), submitted to the
Machine Learning journal (ECML PKDD 2027 Journal Track).

A listwise judge reads a request and all candidates in one sequence and picks one.  The paper studies what happens to
its candidate-order dependence when it keeps learning from partial feedback on its own decisions (whether the chosen
candidate was right), compared with learning from gold answers, and how the comparison depends on the replay
composition (balanced versus natural-frequency replay of right and wrong decisions).

Everything is learned above frozen backbones on cached vectors: the judges are run once to export the hidden state and
slot logits of every record, after which each online simulation (30k decisions) takes seconds to minutes on one GPU.

## Setup

    pip install -e .            # Python 3.12, torch 2.9.1, transformers 5.17.0 (pyproject.toml)
    pip install scipy matplotlib

Environment variables used by the export and launch scripts:

| Variable | Meaning |
|---|---|
| `MODELS` | directory holding the judge checkpoints (default `models`): `OneJev-4B`, `decider-12b-vision`, `Mistral-7B-Instruct-v0.3`, `Llama-3.2-3B-Instruct` |
| `ONEJEV_DIR` | a checkout of the OneJev code (github.com/OmniJev/OneJev), needed for the OneJev exports and the LoRA cache |
| `ANDROIDCONTROL` | the AndroidControl release, from which `scripts/build_android_control.py` builds the crop benchmark |
| `MOVIELENS` | MovieLens-1M (`ml-1m`) |
| `REPO` | this repository (set automatically by the shell scripts) |
| `SIM_GPU` / `GPUS`, `MAX_JOBS` | GPU selection and parallelism of the launch scripts |

Models: OneJev-4B (huggingface.co/OmniJev/OneJev-4B), decider-12b-vision (huggingface.co/Mapika/decider-12b-vision,
whose prompt construction is reused from a checkout of github.com/Mapika/decider at `third_party/decider`),
Mistral-7B-Instruct-v0.3 and Llama-3.2-3B-Instruct.  The candidate-memory control uses the judge of the companion paper
(F. Li, *Seeing the Options: Typed Decisions over Visual Candidates with Reusable Option Memory*, arXiv:2610.33702),
whose package is included as `src/iris`; the paper's findings do not depend on it.

## Cached inputs and results

The exported judge inputs (`results/head_inputs/`) and every run's result file (`results/online/`) are released as a
Zenodo record (https://doi.org/10.5281/zenodo.24868813); extract the archives in the repository root.  With them, every table can be recomputed without running a judge
(skip the export rows below).

## Pipeline

| Paper | Command |
|---|---|
| AndroidControl crop benchmark | `python3 scripts/build_android_control.py build $ANDROIDCONTROL --out data/iris/android_control_v2 --k 16 --allow-null` |
| exports of the listwise judge (AndroidControl) | `bash scripts/run_listwise_control.sh export` |
| main AndroidControl runs, paired tests, IPS split, runner-up, alternatives | `bash scripts/run_listwise_control.sh simulate ips neg boot iris-lr bias-only ips-split runnerup baselines` (one mode per call) |
| noisy and delayed feedback | `bash scripts/run_listwise_control.sh noise` |
| mean field, toy model, replicas, optimiser test | `python3 scripts/meanfield_bias.py` (`--toy`, `--replica`, `--noise-test`, `--regularisers`, `--positive-only`) |
| MovieLens data | `python3 scripts/build_movielens.py $MOVIELENS/ml-1m --out data/iris/movielens --negatives popular` |
| MovieLens runs (OneJev) | `OUT=results/head_inputs/movielens RESULTS=results/online/movielens bash scripts/run_second_domain.sh` |
| MovieLens alternatives | `bash scripts/run_movielens_baselines.sh` |
| right-only control (all judges) | `bash scripts/run_positive_only.sh`, `bash scripts/run_positive_only_halflr.sh` |
| Llama / Mistral on MovieLens | `bash scripts/run_hf_movielens.sh llama:$MODELS/Llama-3.2-3B-Instruct mistral:$MODELS/Mistral-7B-Instruct-v0.3` |
| decider on AndroidControl | `TRAIN_N=30000 TEST_N=0 bash scripts/run_decider_ac.sh` |
| the backbone with LoRA (OneJev, MovieLens) | `bash scripts/run_lora_movielens.sh` (needs `ONEJEV_DIR` on `PYTHONPATH` for the cache step) |
| start intervention, response at b*, content noise, temperature, one action log | `python3 scripts/start_bias_intervention.py`; `python3 scripts/stability_analysis.py`; `python3 scripts/stability_checks.py {decompose,noise-nonull,budget,temperature,temperature-mf}`; `python3 scripts/content_noise_sweep.py`; `python3 scripts/shared_log_diagnostic.py`; `python3 scripts/review_evidence.py` |
| online runs from a debiased start, at a temperature | `bash scripts/run_debiased_start_ml.sh`; `T=8 bash scripts/run_temperature_ac.sh` (and `T=1`) |
| clipped wrong choices, ties | `python3 scripts/clamp_and_ties.py`; `bash scripts/run_scale_controls.sh clamp` |
| temperature at matched update scale | `bash scripts/run_scale_controls.sh temperature`; `bash scripts/run_scale_controls.sh mf` |
| flip rate under random candidate orders | `bash scripts/run_scale_controls.sh perm-export`; `bash scripts/run_scale_controls.sh perm` |
| natural-frequency replay (first version) | `bash scripts/run_review_checks.sh replay`; `bash scripts/run_scale_controls.sh replay`; `bash scripts/run_moviereplay_seed_extension.sh` |
| natural-frequency replay, all judges and parts, six seeds, random orders | `bash scripts/run_replay_extension.sh` (plan: `docs/replay-extension-preregistration.md`); tables: `python3 scripts/replay_extension_tables.py --out figures` |
| six seeds for the balanced-replay gold vs unlikelihood comparisons | `python3 scripts/balanced_seed_extension.py jobs` (run each line), then `analyze` and `table` |
| gold vs unlikelihood at matched learning rates (post hoc) | `python3 scripts/matched_rate_analysis.py jobs` (reruns, run each line), then `analyze` and `table` |
| extra seeds for the balanced comparisons | `bash scripts/run_review_checks.sh seeds`; `python3 scripts/seed_level_check.py` |
| figures | `python3 scripts/make_figures.py --only curves trade --out figures` (`trade` reads `results/online/stability-spectrum/*.json` from `stability_analysis.py`) |

Every simulation writes `results/online/**/listwise-*.json` with its arguments and per-seed held-out decisions; the
paired bootstrap (`scripts/bootstrap_listwise.py`) and the analysis scripts read these files, and
`scripts/rerun_from_json.py` prints the command that reproduces any stored run.

## License

Apache License 2.0 (`LICENSE`); see `NOTICE` for attribution.
