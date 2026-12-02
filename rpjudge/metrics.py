"""Metrics for a yes/no judge: accuracy, macro-F1, false-sufficient rate, Cohen's kappa,
McNemar's exact test, bootstrap CIs and source-ID precision/recall. Pure Python, no SciPy."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence


def binary_counts(gold: Sequence[bool], pred: Sequence[bool]) -> dict:
    tp = sum(g and p for g, p in zip(gold, pred))
    tn = sum((not g) and (not p) for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))  # judge says sufficient, evidence is not
    fn = sum(g and (not p) for g, p in zip(gold, pred))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def macro_f1(gold: Sequence[bool], pred: Sequence[bool]) -> float:
    c = binary_counts(gold, pred)
    f1_pos = _f1(c["tp"], c["fp"], c["fn"])
    f1_neg = _f1(c["tn"], c["fn"], c["fp"])  # "insufficient" as the positive class
    return (f1_pos + f1_neg) / 2


def false_sufficient_rate(gold: Sequence[bool], pred: Sequence[bool]) -> float:
    """Share of truly insufficient items the judge called sufficient (the costly error)."""
    c = binary_counts(gold, pred)
    neg = c["tn"] + c["fp"]
    return c["fp"] / neg if neg else float("nan")


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    # Both raters used a single class: chance agreement is 1 and kappa is undefined (not perfect).
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Exact (binomial) McNemar test on paired correctness. Only discordant pairs count."""
    b = sum(x and not y for x, y in zip(correct_a, correct_b))  # A right, B wrong
    c = sum(y and not x for x, y in zip(correct_a, correct_b))  # B right, A wrong
    n = b + c
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p_value": min(1.0, 2 * tail)}


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    vals = list(values)
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return statistics.fmean(vals), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def source_prf(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]) -> dict:
    """Micro-averaged precision / recall / F1 of relevant_source_ids against gold IDs."""
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        gs, ps = set(g), set(p)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(values)
    if not vals:
        return float("nan")
    idx = (len(vals) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def fmt_count(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"
