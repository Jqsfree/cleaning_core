"""Existing random sampling and sample-size calculations, without QC routing."""
import math
import random
from statistics import NormalDist

Z_TABLE = {
    0.80: 1.2815515655446004,
    0.85: 1.4395314709384563,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


def sample_frame(frame,n,seed=42):return frame.sample(n=min(n,len(frame)),random_state=seed)

def z_for(confidence: float) -> float:
    """Two-sided Z. Same convention as scripts/sample_qc.py."""
    if confidence in Z_TABLE:
        return Z_TABLE[confidence]
    return NormalDist().inv_cdf(1 - (1 - confidence) / 2)

def proportion_sample_size(N: int, confidence: float, margin: float, p: float = 0.5) -> int:
    """Repo-standard QC sample size (proportion, most conservative p=0.5).

        n0 = Z^2 * p * (1 - p) / E^2
        n  = n0 / (1 + (n0 - 1) / N)      <- finite population correction
    """
    z = z_for(confidence)
    n0 = z * z * p * (1 - p) / (margin * margin)
    n = n0 / (1 + (n0 - 1) / N) if N else n0
    return max(1, int(math.ceil(n)))

def largest_remainder_alloc(sizes: dict, total: int, rng: random.Random) -> dict:
    """Proportional allocation by the largest-remainder method (repo convention)."""
    keys = list(sizes.keys())
    n_total = sum(sizes.values())
    if n_total == 0 or total <= 0:
        return {k: 0 for k in keys}
    alloc, frac = {}, {}
    for k in keys:
        q = total * sizes[k] / n_total
        alloc[k] = int(q)
        frac[k] = q - alloc[k]
    leftover = total - sum(alloc.values())
    order = sorted(keys, key=lambda k: (-frac[k], rng.random()))
    for i in range(leftover):
        alloc[order[i]] += 1
    return alloc

def solve_srs_size(N: int, cv: float, z: float, rel_margin: float) -> float:
    """SRS sample size for a target relative margin of error on a total, with FPC.

    rel_margin = z * cv * sqrt((1 - n/N) / n)
      ->  1/n = 1/N + (rel_margin / (z * cv))^2
    """
    if cv <= 0 or rel_margin <= 0:
        return float(N)
    return 1.0 / (1.0 / N + (rel_margin / (z * cv)) ** 2)


def population_rate_allocation(sizes, confidence=0.90, margin=0.05, seed=42):
    """Allocate for a pool-wide row proportion, covering every stratum.

    At least two units per non-census stratum permit variance estimation.
    The conservative design variance uses S_h^2 <= N_h/(4*(N_h-1)).
    Increase the budget until the normal-approximation planning margin is met.
    This is a planning bound, not a guarantee about an observed interval.
    """
    if not 0 < confidence < 1 or not 0 < margin < 1:
        raise ValueError("confidence and margin must be between zero and one")
    if not sizes or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                        for v in sizes.values()):
        raise ValueError("stratum sizes must be positive integers")
    population = sum(sizes.values())
    minimum = {k: min(2, v) for k, v in sizes.items()}
    budget = max(sum(minimum.values()), proportion_sample_size(population, confidence, margin))
    while True:
        capacity = {k: sizes[k] - minimum[k] for k in sizes}
        extra = largest_remainder_alloc(capacity, budget - sum(minimum.values()), random.Random(seed))
        alloc = {k: minimum[k] + extra[k] for k in sizes}
        variance = sum((N / population) ** 2 * (1 - alloc[k] / N)
                       * N / (4 * (N - 1)) / alloc[k]
                       for k, N in sizes.items() if N > 1)
        half = z_for(confidence) * math.sqrt(variance)
        if half <= margin or budget == population:
            return alloc, half
        budget = min(population, max(budget + 1, math.ceil(budget * 1.05)))

def stratum_rate_allocation(sizes, confidence=0.90, margin=0.05, p=0.5):
    """Allocate so every stratum's own rate estimate meets the margin (with FPC).

    Each stratum gets proportion_sample_size(N_h, ...) but at least
    min(2, N_h) so per-stratum variance stays estimable.
    """
    if not 0 < confidence < 1 or not 0 < margin < 1:
        raise ValueError("confidence and margin must be between zero and one")
    if not sizes or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                        for v in sizes.values()):
        raise ValueError("stratum sizes must be positive integers")
    return {k: max(min(2, v), proportion_sample_size(v, confidence, margin, p))
            for k, v in sizes.items()}


def stratified_sample(pool_csv, *, stratum, id_column="id", where=None,
                      confidence=0.90, margin=0.05, stratum_margin=None, p=0.5, seed=42,
                      owner=None):
    """Draw a deterministic stratified sample and bind it to its population.

    ``pool_csv`` is read as exact strings (leading zeros, NA strings and case
    preserved). ``stratum`` is an explicit column; empty values form a retained
    stratum. ``where`` is an optional rule expression (cleaning_core.rules
    format) applied to the exact pool columns; a filtered population is recorded
    in the plan and can never be re-derived from the whole pool file. The
    returned plan binds the exact population IDs, the filter and the chosen IDs.
    """
    import csv as _csv
    import hashlib
    from pathlib import Path

    from cleaning_core.common.hashing import file_hash
    from cleaning_core.data_io.validation import sample_rows

    pool_csv = Path(pool_csv)
    rows = []
    population = []
    for key, row in sample_rows(pool_csv, id_column, (id_column, stratum)):
        population.append(key)
        rows.append(row)
    if where is not None:
        import pandas as pd
        from cleaning_core.pipeline.rules import evaluate_series, validate_rules
        frame = pd.DataFrame(rows, dtype=object)
        validate_rules(frame.columns, {"rules": [{"id": "filter", "when": where}]})
        mask = evaluate_series(frame, where).to_numpy(dtype=bool)
        rows = [row for row, keep in zip(rows, mask) if keep]
        population = [row[id_column] for row in rows]
    if not rows:
        raise ValueError("no valid population rows after the filter")
    strata = {}
    for row in rows:
        strata.setdefault(row[stratum].strip() if isinstance(row[stratum], str) else str(row[stratum]), []).append(row)
    sizes = {key: len(value) for key, value in strata.items()}
    if stratum_margin is not None:
        alloc = stratum_rate_allocation(sizes, confidence, stratum_margin, p)
        planning_half_width = None
    else:
        alloc, planning_half_width = population_rate_allocation(sizes, confidence, margin, seed)
    def rank(row):
        return hashlib.md5((row[id_column] + str(seed)).encode("utf-8")).hexdigest()
    selected = []
    for key, members in strata.items():
        members = sorted(members, key=rank)
        selected.extend(members[:alloc[key]])
    selected.sort(key=lambda row: (row[stratum].strip() if isinstance(row[stratum], str) else str(row[stratum]), row[id_column]))
    plan = {
        "schema_version": 1,
        "owner": owner,
        "population": {"path": str(pool_csv.resolve()), "sha256": file_hash(pool_csv),
                       "N": len(population), "ids": sorted(population)},
        "filter": where,
        "stratum": stratum, "id_column": id_column,
        "stratum_sizes": sizes, "stratum_allocation": alloc,
        "confidence": confidence, "margin": margin, "stratum_margin": stratum_margin,
        "p": p, "seed": seed,
        "within_stratum": f"md5(id || '{seed}'), ascending",
        "N": len(population), "n": len(selected),
        "selected_ids": [row[id_column] for row in selected],
        "planning_half_width": planning_half_width,
        "sample_role": "NOT_RECORDED",
    }
    return selected, plan
