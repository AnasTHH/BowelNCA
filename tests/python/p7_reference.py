"""Independent pure-Python reference for P7 (split ranking and allocation).

Standard library only, and nothing imported from ``bowelnca``. It
re-implements, from docs/SPLIT_TOOLING.md, the stratum key, pooling, the
SHA-256 rank keys, largest-remainder (Hamilton) quotas and the nested
partition levels, written plainly and without sharing code with
src/bowelnca/splits.py. Input: a list of (case_id, (spacing_a, spacing_b))
pairs for the canonical cases.
"""

import hashlib
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, localcontext


def sha_int(text):
    return int(hashlib.sha256(text.encode("ascii")).hexdigest(), 16)


def case_rank(seed, level, case_id):
    return sha_int("bowelnca.splits/1|seed=" + str(seed) + "|level=" + level + "|case=" + case_id)


def stratum_rank(seed, level, stratum):
    return sha_int("bowelnca.splits/1|seed=" + str(seed) + "|level=" + level
                   + "|stratum=" + stratum)


def spacing_key(pair, rounding="0.01", mode="ROUND_HALF_UP"):
    step = Decimal(rounding)
    rnd = ROUND_HALF_UP if mode == "ROUND_HALF_UP" else ROUND_HALF_EVEN
    with localcontext() as ctx:
        ctx.prec = 28
        out = []
        for v in pair:
            units = (Decimal(v) / step).quantize(Decimal(1), rounding=rnd)
            out.append((units * step).quantize(step))
    out.sort()
    text = [str(v) for v in out]
    assert all("E" not in t for t in text)
    return "ip" + text[0] + "x" + text[1]


def strata_of(cases, rounding="0.01", mode="ROUND_HALF_UP", min_size=3, pooled="other"):
    keys = {cid: spacing_key(sp, rounding, mode) for cid, sp in cases}
    sizes = {}
    for k in keys.values():
        sizes[k] = sizes.get(k, 0) + 1
    return {cid: (pooled if sizes[k] < min_size else k) for cid, k in keys.items()}


def quotas(sizes, k, seed, level):
    """sizes: dict stratum -> n. Largest remainder, ties by stratum rank then key."""
    total = 0
    for n in sizes.values():
        total += n
    assert 0 <= k <= total
    if total == 0:
        return dict((s, 0) for s in sizes)
    out, rems = {}, []
    given = 0
    for s in sizes:
        out[s] = sizes[s] * k // total
        given += out[s]
        rems.append((-(sizes[s] * k - out[s] * total), stratum_rank(seed, level, s), s))
    rems.sort()
    for i in range(k - given):
        out[rems[i][2]] += 1
    return out


def pick(pool, strata, k, seed, level):
    groups = {}
    for cid in pool:
        groups.setdefault(strata[cid], []).append(cid)
    q = quotas(dict((s, len(v)) for s, v in groups.items()), k, seed, level)
    chosen = []
    for s, members in groups.items():
        members = sorted(members, key=lambda c: (case_rank(seed, level, c), c))
        chosen.extend(members[:q[s]])
    return sorted(chosen)


def partitions(cases, seed=42, **policy):
    strata = strata_of(cases, **policy)
    ids = sorted(cid for cid, _ in cases)
    test = pick(ids, strata, 52, seed, "test")
    dev = [c for c in ids if c not in test]
    val = pick(dev, strata, 10, seed, "validation")
    t40 = [c for c in dev if c not in val]
    t30 = pick(t40, strata, 30, seed, "train30")
    t20 = pick(t30, strata, 20, seed, "train20")
    sel = sorted(set(val) | (set(t40) - set(t20)))
    return {"test52": test, "development50": dev, "validation10": val, "train40": t40,
            "train30": t30, "train20": t20, "selection30": sel}
