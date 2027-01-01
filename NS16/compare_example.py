"""Report portability differences in the S02 worked examples.

Usage: python -IB compare_example.py ../my-quick
Read-only, standard library only. This is a descriptive companion to compare.py.
It does not modify that script, change its strict verdict or recalibrate tolerances.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "manuscript/numbers/field_examples.json"
QUANTITIES = ("K", "Z")
ROWS = ("solver", "parent", "degree2", "add_local", "add_cross", "degree3",
        "degree7", "forecast0", "remove", "double")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def differences(old, new, digits):
    require(old.keys() == new.keys() and len(old) > 0, "Mismatched keys")
    for k in old:
        require(math.isfinite(old[k]) and math.isfinite(new[k]), "Non-finite number")
    return {
        "count": len(old),
        "unequal": sum(old[k] != new[k] for k in old),
        "max_abs": max(abs(old[k] - new[k]) for k in old),
        "different_positive_flags": sum((old[k] > 0) != (new[k] > 0) for k in old),
        "different_at_display_precision": sum(
            format(old[k], f".{digits}f") != format(new[k], f".{digits}f") for k in old),
        "decimal_places": digits,
    }


def flatten(examples):
    fields, margins, coefficients, auxiliary, ratios = {}, {}, {}, {}, {}
    for key, case in sorted(examples.items()):
        ident = (case["tag"], case["seed"], case["block"], case["row"])
        if ident in fields:
            require(fields[ident] == case, "Inconsistent repeated example")
            continue
        fields[ident] = case
        for k, (i, j, re, im) in enumerate(case["waves"]):
            coefficients[ident, k, i, j, "re"] = re
            coefficients[ident, k, i, j, "im"] = im
        for q, v in zip(QUANTITIES, case["solver"], strict=True):
            margins[ident, "solver", q] = v
        require(set(case["choices"]) == {"A", "J"}, "Unexpected model list")
        for model, outputs in case["choices"].items():
            for key, value in outputs.items():
                if key == "error_to_step":
                    ratios[ident, model] = value
                elif key == "K_error_terms":
                    for i, v in enumerate(value):
                        auxiliary[ident, model, i] = v
                else:
                    for q, v in zip(QUANTITIES, value, strict=True):
                        margins[ident, model, key, q] = v
    return fields, margins, coefficients, auxiliary, ratios


def table(case):
    values = {}
    for row in ROWS:
        for model in ("A", "J"):
            v = case["solver"] if row == "solver" else case["choices"][model][row]
            for q, z in zip(QUANTITIES, v, strict=True):
                values[row, model, q] = z
    return values


def compare(parent):
    source = ROOT / NAME
    expected = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))[NAME]
    require([source.stat().st_size, hashlib.sha256(source.read_bytes()).hexdigest()] == expected,
            "The reference example file changed")
    result = (parent / "numbers" / source.name).resolve()
    require(result != source.resolve(), "Use a separate quick run")
    a, b = [json.loads(p.read_text(encoding="utf-8")) for p in (source, result)]
    require(a.keys() == b.keys(), "The case labels changed")
    for k in a:
        for name in ("tag", "seed", "block", "row"):
            require(a[k][name] == b[k][name], f"Different field at {k} / {name}")
    f, x, c, auxiliary, ratios = flatten(a)
    g, y, d, other, newratios = flatten(b)
    require(f.keys() == g.keys(), "The set of cases changed")
    require(len(f) == 3 and a["K_J"]["row"] == 6367, "Unexpected example selection")
    hashes = {(k[:3], f[k]["draw"], g[k]["draw"]) for k in f}
    out = dict(
        strict_example_json_equal=(a == b), labels=len(a), distinct_fields=len(f),
        input_blocks=len(hashes), different_input_block_hashes=sum(i != j for _, i, j in hashes),
        coefficient_components_max_abs=differences(c, d, 16)["max_abs"],
        prediction_error_ratios_max_abs=differences(ratios, newratios, 16)["max_abs"],
        energy_error_terms_ppm=differences(auxiliary, other, 3),
        all_distinct_margins_ppm=differences(x, y, 2),
        table_11_cells_ppm=differences(table(a["K_J"]), table(b["K_J"]), 2),
        scope="Four labels select three distinct fields. Table 11 prints the solver twice per quantity. Display agreement does not establish exact equality."
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_quick_directory", type=Path)
    print(json.dumps(compare(cli.parse_args().new_quick_directory), indent=2))
