"""Aggregate per-line rows into mean CER per (method, param) and best param per method."""
from collections import defaultdict
from statistics import mean


def mean_by_param(rows: list[dict]) -> dict[tuple[str, str], float]:
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        acc[(r["method"], r["param"])].append(r["cer"])
    return {k: mean(v) for k, v in acc.items()}


def best_per_method(means: dict[tuple[str, str], float]) -> dict[str, tuple[str, float]]:
    best: dict[str, tuple[str, float]] = {}
    for (m, p), v in means.items():
        if m not in best or v < best[m][1]:
            best[m] = (p, v)
    return best


def print_table(rows: list[dict], order: list[str], title: str) -> None:
    means = mean_by_param(rows)
    best = best_per_method(means)
    n = len({r["line_id"] for r in rows})
    print(f"\n== {title} (n={n}) ==\n{'method':18}{'best param':20}{'mean CER':>9}")
    for m in order:
        if m in best:
            print(f"{m:18}{best[m][0]:20}{best[m][1]:9.4f}")
