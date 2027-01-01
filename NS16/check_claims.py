"""Recompute the main counts from six CSVs with standard Python.

Run python -B check_claims.py or add --json for machine-readable output.
This checks arithmetic and cross-table consistency. To start from individual
records run run.py audit. Neither command trains networks.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

TABLES = Path(__file__).resolve().parent / "manuscript" / "numbers"
RUNS = ("S02", "S03", "S04")
FITS = ("A", "J", "B", "G")
SAMPLES = 524_288
TOTAL = len(RUNS) * SAMPLES


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def read(name, **where):
    with (TABLES / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return [r for r in csv.DictReader(handle)
                if all(r[k] == v for k, v in where.items())]


def index(rows, *keys):
    keyed = {tuple(row[k] for k in keys): row for row in rows}
    check(f"Unique rows by {keys}", len(keyed), len(rows))
    return keyed


def total(rows, key):
    return sum(int(row[key]) for row in rows)


def summary():
    raw = index(read("replication", arm="raw"), "tag", "fit")
    local = index(read("orders"), "run", "fit", "removed")
    paired = index(read("paired"), "tag", "metric")
    check("Raw fits", set(raw), set(itertools.product(RUNS, FITS)))
    check("Paired rows", set(paired), set(itertools.product(RUNS, "KZ")))
    for row in raw.values():
        check("Fresh panel", int(row["N"]), SAMPLES)

    results = {"fields_per_method": TOTAL}
    for run in RUNS:
        for fit, metric in itertools.product(("A", "J"), "KZ"):
            parent = raw[run, fit]
            pair = paired[run, metric]
            check("Paired panel", int(pair["N"]), SAMPLES)
            check("Overlap accounting", int(pair[f"only_{fit}"]) + int(pair["both"]),
                  int(parent[metric]))
            for arm in ("P", "C", "T", "CT"):
                row = local[run, fit, arm]
                check("Intervention panel", int(row["draws"]), SAMPLES)
                if arm in ("P", "T"):
                    check(f"{run} {fit} {arm} {metric}", int(row[metric]), int(parent[metric]))
        for metric in "KZ":
            for arm in ("P", "C"):
                a, j = (int(local[run, fit, arm][metric]) for fit in ("A", "J"))
                check(f"Rank reversal {run} {arm} {metric}", a < j if arm == "P" else a > j, True)

    for fit, target in [("A", [2.528, 29, 648, 88125, 10960, 88097]),
                        ("J", [2.525, 202, 2707, 1553, 4214, 1553])]:
        models = [raw[run, fit] for run in RUNS]
        removed = [local[run, fit, "C"] for run in RUNS]
        odd = [local[run, fit, "CT"] for run in RUNS]
        entry = {
            "mean_update_error_percent": round(mean(float(t["P"]) for t in models) * 100, 3),
            "original_energy": total(models, "K"),
            "original_enstrophy": total(models, "Z"),
            "remove_local_cubic_energy": total(removed, "K"),
            "remove_local_cubic_enstrophy": total(removed, "Z"),
            "remove_all_nonlinear_odd_energy": total(odd, "K"),
        }
        check(f"Reported counts {fit}", list(entry.values()), target)
        results[fit] = entry
    results["energy_overlap"] = {k: total([paired[r, "K"] for r in RUNS], k)
                                 for k in ("only_A", "only_J", "both")}
    check("Energy overlap", results["energy_overlap"], {"only_A": 28, "only_J": 201, "both": 1})

    # Mask 15 activates all four local removals. A 'new' gain was absent in the parent.
    subsets = read("subset_flags", fit="A", measure="K", mask="15")
    check("Four-layer panel", sorted(r["run"] for r in subsets), list(RUNS))
    minima = [total(subsets, f"minimum_{i}") for i in range(1, 5)]
    check("New gains", total(subsets, "new"), 88_096)
    check("Partition by minimum number of layers", sum(minima), total(subsets, "new"))
    check("All four needed", minima[-1], 43_370)
    results["new_A_energy_by_min_layers_1_to_4"] = minima

    for method, discrepancies in [("cubic", [78, 32]), ("seventh", [0, 0])]:
        decision = index(read("decisions", sample="fresh", method=method), "tag", "fit", "quantity")
        check("Decision coverage", set(decision), set(itertools.product(RUNS, FITS, "KZ")))
        for (run, fit, metric), row in decision.items():
            check("Network gains", int(row["gains"]), int(raw[run, fit][metric]))
        comparisons = sum(int(raw[run, fit]["N"]) for run, fit, _ in decision)
        counts = [total(decision.values(), k) for k in ("gains", "FP", "FN")]
        check(f"Decision counts {method}", [comparisons] + counts, [12582912, 8914] + discrepancies)
        results[method] = dict(decisions=comparisons, network_gains=counts[0],
                               extra_gains=counts[1], missed_gains=counts[2])

    for arm, key, goal in [("far", "model_specific", [48, 48, 24]),
                          ("common", "shared", [48, 1, 1])]:
        edits = read("rotations", arm=arm)
        index(edits, "tag", "fit", "word")
        check("Base edit checks", all(r["passed"] == "True" for r in edits), True)
        hits = [r for r in edits if r["word_hit"] == "True"]
        full = [r for r in hits if r["full"] == "True"]
        check(f"Weight edits {arm}", [len(edits), len(hits), len(full)], goal)
        results[key] = dict(attempts=len(edits), all_eight=len(hits), also_full_quadratic=len(full))
    return results


def present(s):
    print(f"Matched panels: {s['fields_per_method']:,} fields per method")
    for fit in ("A", "J"):
        x = s[fit]
        print(f"{fit}  update error {x['mean_update_error_percent']:.3f}%  "
              f"energy gains {x['original_energy']:,} -> {x['remove_local_cubic_energy']:,}  "
              f"enstrophy gains {x['original_enstrophy']:,} -> {x['remove_local_cubic_enstrophy']:,}")
    print("Arrows compare the originals with copies after local cubic removal.")
    print(f"Originals both wrong on energy: {s['energy_overlap']['both']} shared field")
    m = s["new_A_energy_by_min_layers_1_to_4"]
    print(f"A: {m[-1]:,} of {sum(m):,} new energy gains needed all four layers.")
    for method in ("cubic", "seventh"):
        d = s[method]
        print(f"{method.capitalize()} reconstruction: "
              f"{d['extra_gains']+d['missed_gains']:,} sign mismatches in {d['decisions']:,} comparisons")
    for key in ("model_specific", "shared"):
        e = s[key]
        print(f"Weight edits ({key}): {e['all_eight']}/{e['attempts']} complete hits, "
              f"{e['also_full_quadratic']} also passed the full quadratic check")
    print("PASS: six stored tables. No model was evaluated or retrained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the checked results as JSON")
    args = parser.parse_args()
    data = summary()
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        present(data)
