"""Golden digest tool for the P1 synthetic presets (synthetic data only).

  python tests/python/p1_digests.py generate
      Print the golden JSON computed by bowelnca.synthetic (NumPy path).
  python tests/python/p1_digests.py check [GOLDEN]
      Regenerate every preset with the NumPy path and compare with GOLDEN.
  python tests/python/p1_digests.py check-independent [GOLDEN]
      Regenerate every preset and its digests with the pure-Python scalar
      reference (no NumPy rasterisation or digest code) and compare.

Run from the repository root. Output contains preset names and SHA-256
digests of synthetic phantoms only. Exit 0 on match, 1 on any mismatch.
"""

import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from bowelnca import synthetic  # noqa: E402
import scalar_reference  # noqa: E402

GOLDEN = os.path.join(HERE, "golden", "p1_digests.json")
SEED = 0


def golden_payload():
    digests = {}
    for name in synthetic.PRESET_NAMES:
        vol = synthetic.preset(name, SEED)
        digests[name] = synthetic.canonical_digest(vol)
        digests[name + ".labels"] = synthetic.labels_digest(vol)
    return {
        "digests": digests,
        "generator": "%s; %s; presets at seed %d" % (synthetic.GENERATOR_VERSION, synthetic.DIGEST_VERSION, SEED),
        "schema_version": 1,
        "synthetic": True,
    }


def dumps(payload):
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def environment():
    import numpy
    return "python %s, numpy %s, %s %s" % (
        platform.python_version(), numpy.__version__, platform.system(), platform.machine())


def compare(golden, computed, label):
    bad = 0
    for name in sorted(set(golden) | set(computed)):
        g, c = golden.get(name), computed.get(name)
        ok = g is not None and g == c
        bad += not ok
        print("%-4s %-32s %s" % ("ok" if ok else "FAIL", name, c if c else "(not regenerated)"))
    matched = sum(1 for n in golden if golden[n] == computed.get(n))
    print("%s: %d of %d golden digests match, %d mismatched or extra (%s)" % (
        label, matched, len(golden), bad, environment()))
    return 1 if bad else 0


def main(argv):
    if not argv or argv[0] not in ("generate", "check", "check-independent"):
        print(__doc__)
        return 2
    path = argv[1] if len(argv) > 1 else GOLDEN
    if argv[0] == "generate":
        sys.stdout.write(dumps(golden_payload()))
        return 0
    with open(path) as handle:
        golden = json.load(handle)["digests"]
    if argv[0] == "check":
        return compare(golden, golden_payload()["digests"], "NumPy regeneration")
    start = time.time()
    computed = {}
    for name in synthetic.PRESET_NAMES:
        p = scalar_reference.plain_spec(synthetic.preset_spec(name))
        full, labels = scalar_reference.full_digests(p, SEED, synthetic.GENERATOR_VERSION)
        computed[name] = full
        computed[name + ".labels"] = labels
    rc = compare(golden, computed, "independent pure-Python regeneration")
    print("elapsed %.1f s" % (time.time() - start))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
