"""MovieLens-1M as a listwise next-item decision (the paper, the recommendation domain).

    python3 scripts/build_movielens.py $MOVIELENS/ml-1m --out data/iris/movielens

Each record is one decision of a recommender that shows K candidate movies and learns which one the user watches
next: the state is the user's most recent --history movies (title, year, genres) in viewing order; the K candidates
are the movie the user actually rated next and K-1 negatives retrieved for that history by item-to-item co-occurrence
(ItemKNN over the stream users' histories, cosine), the movies a simple first-stage recommender would put next to it.
The gold is always among the candidates (allow_null false); the candidate order is shuffled with a seed derived from
the record id, so the gold's slot is uniform.  Decision points are taken every --stride ratings along each user's
timeline after the first --history.  Users are split, not time: --val-users and --test-users users (seeded) give the
validation and test decisions, the rest the stream; the co-occurrence statistics come from the stream users only.
Ratings with the same timestamp keep the file order.  Writes train.jsonl (the stream, users interleaved by the time of
the decision), validation.jsonl, test.jsonl and build_stats.json.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_ml1m(root: Path):
    movies = {}
    for line in (root / "movies.dat").read_text(encoding="latin-1").splitlines():
        mid, title, genres = line.split("::")
        movies[int(mid)] = (title, genres.replace("|", ", "))
    ratings = defaultdict(list)
    for line in (root / "ratings.dat").read_text(encoding="latin-1").splitlines():
        u, m, r, t = line.split("::")
        ratings[int(u)].append((int(t), int(m)))
    for u in ratings:
        ratings[u].sort(key=lambda x: x[0])  # stable: equal timestamps keep the file order
    return movies, ratings


def item_knn(histories, n_items, index):
    """Cosine item-item co-occurrence over user histories (sets)."""
    rows, cols = [], []
    for u, items in enumerate(histories):
        for m in set(items):
            rows.append(u); cols.append(index[m])
    X = np.zeros((len(histories), n_items), dtype=np.float32)
    X[rows, cols] = 1.0
    co = X.T @ X
    norm = np.sqrt(np.diag(co)) + 1e-6
    sim = co / norm[:, None] / norm[None, :]
    np.fill_diagonal(sim, 0.0)
    return sim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--history", type=int, default=10)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--val-users", type=int, default=150)
    ap.add_argument("--test-users", type=int, default=600)
    ap.add_argument("--max-per-user", type=int, default=12, help="decision points per user at most (spread over the timeline)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--negatives", choices=["knn", "popular", "mixed"], default="knn",
                    help="knn: the K-1 movies ItemKNN ranks highest for the history; popular: K-1 movies drawn by popularity "
                         "(rating count on the stream users); mixed: half of each")
    args = ap.parse_args()

    movies, ratings = read_ml1m(args.root)
    users = sorted(ratings)
    rng = random.Random(args.seed); shuffled = users[:]; rng.shuffle(shuffled)
    test_u = set(shuffled[:args.test_users]); val_u = set(shuffled[args.test_users:args.test_users + args.val_users])
    stream_u = [u for u in users if u not in test_u and u not in val_u]
    ids = sorted(movies); index = {m: i for i, m in enumerate(ids)}
    sim = item_knn([[m for _, m in ratings[u]] for u in stream_u], len(ids), index)
    pop = np.zeros(len(ids))
    for u in stream_u:
        for _, m in ratings[u]:
            pop[index[m]] += 1
    pop = pop / pop.sum()

    def describe(m):
        title, genres = movies[m]
        return f"{title} [{genres}]"

    def records(u):
        seq = ratings[u]
        points = list(range(args.history, len(seq), args.stride))
        if len(points) > args.max_per_user:  # evenly spread over the user's timeline
            points = [points[round(i * (len(points) - 1) / (args.max_per_user - 1))] for i in range(args.max_per_user)]
        for p in points:
            hist = [m for _, m in seq[p - args.history:p]]; seen = {m for _, m in seq[:p]}
            gold = seq[p][1]
            score = sim[[index[m] for m in hist]].sum(0)
            order = np.argsort(-score)
            negs = []
            n_knn = {"knn": args.k - 1, "popular": 0, "mixed": (args.k - 1) // 2}[args.negatives]
            for j in order:
                if len(negs) == n_knn:
                    break
                m = ids[j]
                if m != gold and m not in seen:
                    negs.append(m)
            draw = np.random.default_rng([args.seed, u, p])
            while len(negs) < args.k - 1:  # popularity-sampled, distinct, unseen
                m = ids[int(draw.choice(len(ids), p=pop))]
                if m != gold and m not in seen and m not in negs:
                    negs.append(m)
            cands = negs + [gold]
            rid = f"{u}:{p}"
            random.Random(f"{args.seed}:{rid}").shuffle(cands)
            state = "Movies this user watched most recently, oldest first:\n" + "\n".join(f"- {describe(m)}" for m in hist)
            yield {"id": rid, "decision_type": "choice", "user": u, "time": seq[p][0],
                   "question": "Which of these movies will the user watch next?", "state": state,
                   "options": [{"text": describe(m)} for m in cands], "allow_null": False,
                   "target_index": cands.index(gold), "gold_movie": gold,
                   "gold_knn_rank": int(np.where(order == index[gold])[0][0]) + 1}

    args.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, us in (("train", stream_u), ("validation", sorted(val_u)), ("test", sorted(test_u))):
        rows = [r for u in us for r in records(u)]
        if name == "train":
            rows.sort(key=lambda r: (r["time"], r["id"]))  # the stream: decisions in the order they happen
        with (args.out / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ranks = [r["gold_knn_rank"] for r in rows]
        stats[name] = {"records": len(rows), "users": len(us), "gold_in_knn_top_k": sum(x <= args.k for x in ranks) / len(rows)}
        print(name, stats[name])
    (args.out / "build_stats.json").write_text(json.dumps({"stats": stats, "args": {k: str(v) for k, v in vars(args).items()}}, indent=1))


if __name__ == "__main__":
    main()
