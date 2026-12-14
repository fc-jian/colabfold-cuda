"""Recompute the published wall-time ratios and top-1 statistics using only the CSV tables."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
GPUS = ("H100", "A100")
ARMS = ("original", "matched", "shorter_diffusion", "adaptive")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, message):
    check(math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-10), message)


def read(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(filename, count):
    rows = read(filename)
    result = {(x["gpu"], x["pdb"], int(x["tokens"])): x for x in rows}
    check(len(rows) == len(result) == 2 * count, f"Expected {count} pairs per GPU in {filename}")
    keys = [{(p, n) for g, p, n in result if g == gpu} for gpu in GPUS]
    check(keys[0] == keys[1] and len(keys[0]) == count, f"Different panels in {filename}")
    return result


def seconds(rows, arm):
    times = [float(r[arm + "_sec"]) for r in rows]
    check(all(math.isfinite(t) and t > 0 for t in times), "Invalid time")
    return math.fsum(times)


def verify():
    summary = json.loads((HERE / "summary.json").read_bytes())
    cases = index("cases.csv", 100)
    budgets = index("budgets.csv", 100)
    paired = index("paired.csv", 8)
    check(cases.keys() == budgets.keys() and paired.keys() <= cases.keys(), "Case mismatch")
    check(sum(r["cohort"] == "A100 frozen 84" for r in cases.values()) == 84, "A100 holdout")
    for key, r in budgets.items():
        case = cases[key]
        for prefix, arm in (("stock", "original"), ("fast", "adaptive")):
            for field in ("sec", "dockq", "passes", "steps", "pick"):
                check(case[f"{prefix}_{field}"] == r[f"{arm}_{field}"], f"{key} {field}")
        for i, arm in enumerate(ARMS):
            check(0 <= float(r[arm + "_dockq"]) <= 1, f"{key} DockQ")
            check(int(r[arm + "_steps"]) == (200 if i < 2 else 144), f"{key} diffusion")
            check((40 if i == 3 else 100) <= int(r[arm + "_passes"]) <= 100, f"{key} passes")
        close(float(case["stock_sec"]) / float(case["fast_sec"]), case["speedup"], key)
        close(float(case["fast_dockq"]) - float(case["stock_dockq"]), case["delta"], key)
    for gpu in GPUS:
        rows = [row for (g, _, _), row in budgets.items() if g == gpu]
        first = previous = seconds(rows, "original")
        ratios = []
        for arm in ARMS:
            entry = summary[gpu + "_budgets"][arm]
            total = seconds(rows, arm)
            ratios.append(previous / total)
            close(previous / total, entry["incremental"], arm)
            close(first / total, entry["vs_stock"], arm)
            close(total, entry["total_s"], arm)
            scores = [float(r[arm + "_dockq"]) for r in rows]
            close(mean(scores), entry["mean_dockq"], arm)
            close(median(scores), entry["median_dockq"], arm)
            check(entry["threshold_counts"] == [sum(v > t for v in scores) for t in (.23, .49, .8)], arm)
            previous = total
        overall = math.prod(ratios)
        close(overall, summary[gpu]["speedup"], "Overall speedup")
        losses = sum(float(r["adaptive_dockq"]) - float(r["original_dockq"]) < -.05 for r in rows)
        check(losses == summary[gpu]["losses"], "Large losses")
        subset = [row for (g, _, _), row in paired.items() if g == gpu]
        for r in subset:
            check(all(r["identical_" + f] == "True" for f in ("passes", "pick", "top_cif")), "Top pick")
            check(all(int(r["identical_" + f]) == n for f, n in
                      (("cif", 25), ("ranks", 5), ("summary", 25), ("matrix", 25))), "File counts")
            close(r["adaptive_dockq"], r["source_dockq"], "Source vs SIF")
        ratio = seconds(subset, "adaptive") / seconds(subset, "source")
        close(ratio, summary[gpu + "_paired"]["source_over_sif"], "SIF/source")
        print(gpu, "×".join(f"{v:.4f}" for v in ratios[1:]), f"= {overall:.4f}x",
              f"{losses} losses > 0.05, SIF/source {ratio:.4f}x")
    images = read("../sif/validation.csv")
    check(len(images) == 18, "Image comparison count")
    for row in images:
        check(int(row["equal_files"]) == 80, "Image outputs")
        close(row["reference_dockq"], row["v9_dockq"], "Image DockQ")
        close(float(row["reference_s"]) / float(row["v9_s"]), row["ratio"], "Image timing")
    print("Verified 200 case rows, 16 fresh build pairs and 18 image pairs.")


if __name__ == "__main__":
    verify()
