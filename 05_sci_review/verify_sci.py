"""Read-only replay of the SCI evidence subset. Python 3.11+ standard library."""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "02_two_step_fusion"))
from fusion import decide

WINDOWS = ("W2", "W3", "W4", "W5", "W6")
BINS = (-10, -5, 5, 10)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def groups(rows, *fields):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in fields)].append(r)
    return result


def statistics(values):
    center = median(values)
    return (center, median(abs(v - center) for v in values), math.sqrt(mean(v*v for v in values)))


def geometry():
    split = groups(read("rpc"), "window")
    check(set(split) == {(w,) for w in WINDOWS}, "RPC windows")
    target = [(160, 146, 4.49, 4.67), (142, 132, 2.45, 1.95), (117, 109, 1.92, 1.38),
              (152, 143, 9.72, 5.64), (113, 106, 17.50, 5.84)]
    blocks = 0
    for w, expected in zip(WINDOWS, target, strict=True):
        rows = split[w,]
        values = [float(r["after_m"]) for r in rows]
        qc = [float(r["after_m"]) for r in rows if max(float(r["t1_px"]), float(r["t2_px"])) <= 3]
        before = statistics([float(r["before_m"]) for r in rows])[2]
        full, kept = statistics(values), statistics(qc)
        check((len(rows), len(qc), round(full[2], 2), round(kept[2], 2)) == expected, w)
        for block in groups(rows, "block"):
            other = [float(r["after_m"]) for r in rows if r["block"] != block[0]]
            check((statistics(other)[2] <= 5) == (full[2] <= 5), f"{w} block {block}")
            blocks += 1
        fmt = lambda stats: "/".join(f"{x:.2f}" for x in stats)
        print(f"{w} | pre RMSE {before:.2f} m | median/MAD/RMSE (m) "
              f"all {len(rows)}: {fmt(full)} | QC {len(qc)}: {fmt(kept)} | "
              f"5 m gate {'PASS' if full[2] <= 5 else 'FAIL'}")
    check(blocks == 198, "RPC block count")


def features(row, grid):
    # No scenario, true displacement, or expected decision enters ranking.
    samples = []
    for i, z in enumerate(grid):
        item = dict(motion="vertical", dz_m=z, s_m=0)
        for v in "FB":
            item[v + "_shift"] = abs(z) * float(row["slope_" + v])
            item[v + "_zero"] = float(row[v + "0"])
            item[v + "_loss"] = float(row[v + str(i)])
        samples.append(item)
    return samples, int(row["n_F"]), int(row["n_B"])


def summary(rows, field):
    pairs = [(float(r["truth_m"]), float(r[field])) for r in rows if r[field] != ""]
    return (len(pairs), sum(y*p > 0 for y, p in pairs), sum(y == p for y, p in pairs),
            round(mean(abs(y-p) for y, p in pairs), 4))


def replay():
    config = json.loads((TABLES / "settings.json").read_text(encoding="utf-8"))
    grid, cuts = config["grid_m"], config["cut_pct"]
    check(grid == [0, -2, 2, -5, 5, -10, 10] and cuts["two_step"] == cuts["S9"]
          == 4.400759680148071, "Frozen settings")
    cases = read("cases")
    losses = groups(read("losses"), "case")
    check(len(cases) == len(losses) == len({r["case"] for r in cases}) == 400, "Case IDs")
    for r in cases:
        patches = sorted(losses[r["case"],], key=lambda x: int(x["patch"]))
        check([int(q["patch"]) for q in patches] == list(range(5)), "Patch indices")
        center, *adj = [features(q, grid) for q in patches]
        for method, cutoff in cuts.items():
            pred = decide(center, adj, cutoff, method)
            check(pred is not None and pred["z"] == float(r[method]),
                  f"Replay mismatch for case {r['case']} / {method}")
    by_kind = groups(cases, "group")
    main, bg, sham, controls = (by_kind[k,] for k in ("main", "bg", "sham", "control"))
    check([len(q) for q in (main, bg, sham, controls)] == [240, 60, 60, 40], "Group counts")
    sites = groups(main, "window", "site")
    check(len(sites) == 60 and all(sorted(float(r["truth_m"]) for r in t) == list(BINS)
                                   for t in sites.values()), "Four injections/site")
    check(set(groups(bg, "window", "site")) == set(groups(sham, "window", "site"))
          == set(sites), "Background keys")
    expected = {"two_step": (240, 210, 205, 0.8875), "S9": (240, 210, 200, 1.0),
                "F": (240, 186, 181, 1.5333), "B": (240, 90, 69, 4.6792),
                "avg": (240, 187, 185, 1.4792), "adaptive": (240, 186, 183, 1.5208),
                "dsm": (226, 225, 202, 0.4204)}
    check(set(cuts) == set(expected) - {"dsm"}, "Missing fusion method")
    print("WH | 400 cases x 6 rules replayed | valid, direction, exact, MAE (m)")
    for name, target in expected.items():
        result = summary(main, name)
        check(result == target, f"{name}: {result}")
        print(f"  {name}: {result}")
    check(sum(float(r["two_step"]) == 0 for r in main) == 30, "Misses")
    common = [r for r in main if r["dsm"] != ""]
    check(summary(common, "two_step") == (226, 201, 196, 0.7876), "Paired comparison")
    proxy = [r for r in controls if r["proxy"] == "True"]
    for method, expected_joint, expected_alerts in (
            ("two_step", (203, 194), [(1, 60), (1, 60), (1, 40), (1, 37)]),
            ("dsm", (189, 189), [(5, 59), (5, 59), (5, 40), (4, 37)])):
        quiet = {(r["window"], r["site"]) for r in bg if r[method] and float(r[method]) == 0}
        joint = tuple(sum((r["window"], r["site"]) in quiet and r[method] != "" and
                          float(r[method]) == float(r["truth_m"]) for r in subset)
                      for subset in (main, common))
        alerts = [(sum(float(r[method]) != 0 for r in t if r[method]), sum(bool(r[method]) for r in t))
                  for t in (bg, sham, controls, proxy)]
        check(joint == expected_joint and alerts == expected_alerts, (method, joint, alerts))
        print(f"  {method} joint (all, shared) {joint}, alerts (bg, sham, control, proxy) {alerts}")
    return main


def ablation():
    arms = groups(read("ablation"), "arm", "model")
    expected = {"DEM_census_two_step": [(2, 7.188, 0), (13, 4.792, 1)],
                "GS_census_two_step": [(46, 0.208, 1), (44, 0.417, 0)],
                "GS_census_S9": [(43, 0.521, 1), (43, 0.521, 0)],
                "GS_zncc_two_step": [(25, 3.125, 0), (25, 3.125, 0)]}
    keys = None
    check(len(arms) == 8, "Arm count")
    for (arm, model), rows in sorted(arms.items()):
        main = [r for r in rows if r["group"] == "main"]
        ctrl = [r for r in rows if r["group"] == "control"]
        valid = [r for r in ctrl if r["pred_m"]]
        alarms = {r["block"] for r in valid if float(r["pred_m"]) != 0}
        check(len(main) == 48 and len(ctrl) == 16 and len(valid) == 15 and
              len(groups(valid, "block")) == 10, "AZ support")
        current = {(r["site"], r["truth_m"]) for r in main}
        check(len(current) == 48 and keys in (None, current), "Unpaired injections")
        keys = current
        errors = [abs(float(r["pred_m"])-float(r["truth_m"])) for r in main]
        stats = errors.count(0), round(mean(errors), 3), len(alarms)
        check(stats == expected[model]["AB".index(arm)], (arm, model, stats))
        print(f"AZ {arm} {model} | hits {stats[0]}/48 MAE {stats[1]} m alerts {stats[2]}/10")


def heights():
    rows = [tuple(map(float, (r[k] for k in ("dem2_m", "gs2_m", "dem1_m", "gs1_m"))))
            for r in read("tracks")]
    check(len(rows) == 554, "Track count")
    results = []
    for a in (0, 1):
        pairs = [(r[a], r[a+2]) for r in rows]
        results.append(tuple(round(mean(values), 3) for values in
                             ([abs(x) for x, y in pairs], [abs(y) for x, y in pairs],
                              [abs(x-y) for x, y in pairs])))
    both = [r for r in rows if abs(r[1]) < abs(r[0]) and abs(r[3]) < abs(r[2])]
    worse = sum(abs(d-c) > abs(b-a) for b, d, a, c in both)
    delta = [(d-b, c-a) for b, d, a, c in rows]
    shared = sum(((x+y)/2)**2 for x, y in delta) / sum((x*x+y*y)/2 for x, y in delta)
    check(results == [(5.333, 5.225, 1.181), (4.481, 4.547, 1.162)] and
          (len(both), worse, round(shared*100, 2)) == (413, 184, 95.56), "Track errors")
    print(f"AZ | T2, aligned T1, difference MAE (m) DEM vs GS {results};"
          f" both better {len(both)}/554, difference worse {worse}/{len(both)}")
    disks = read("disks")
    check(Counter(r["status"] for r in disks) == {"ok": 301, "few": 1, "sparse": 18,
                                                  "reserved": 180}, "WH disk support")
    kept = groups([r for r in disks if r["status"] == "ok"], "window")
    check([len(kept[w,]) for w in WINDOWS] == [55, 61, 64, 62, 59], "Per-window support")
    macro = [round(mean(mean(abs(float(r[k])) for r in subset) for subset in kept.values()), 3)
             for k in ("dsm_m", "gs_m")]
    check(macro == [3.034, 3.039], "WH surface comparison")
    print(f"WH | 301/320 disks, equal-window MAE (m) DSM vs GS {macro}")


def quantile(rows, estimate, level):
    # One calibration score per site, covering every injection at that site.
    scores = sorted(max(abs(estimate(r) - float(r["truth_m"])) for r in group)
                    for group in groups(rows, "site").values())
    rank = math.ceil((len(scores) + 1) * level)
    return scores[rank-1] if rank <= len(scores) else math.inf


def refinement(wh):
    rows = read("refinement")
    check(Counter(r["group"] for r in rows) == {"main": 48, "new": 96, "weak": 24,
                                                "half": 24, "bg": 12}, "Refinement groups")
    standard = [r for r in rows if r["group"] == "main"]
    primary = [r for r in rows if r["group"] in ("main", "new")]
    def coarse(r):
        return float(r["coarse_m"])
    def fine(r):
        return float(r["fine_m"])
    def midpoint(r):
        return (coarse(r) + fine(r)) / 2
    scores = [round(mean(abs(fn(r)-float(r["truth_m"])) for r in primary), 3)
              for fn in (coarse, fine, midpoint)]
    check(scores == [1.292, 1.295, 1.122], "Refinement MAE")
    print(f"AZ | coarse, fine, midpoint MAE (m), n=144: {scores}")
    for level, target in [(0.8, (79, 6, 6.625)), (0.9, (95, 11, 10.0))]:
        coverage = defaultdict(list)
        widths = []
        for fold in "0123":
            train = [r for r in standard if r["fold"] != fold]
            test = [r for r in rows if r["group"] == "new" and r["fold"] == fold]
            check(len(train) == 36 and len(test) == 24 and
                  not (set(groups(train, "site")) & set(groups(test, "site"))), "Fold leakage")
            radius = quantile(train, midpoint, level)
            for r in test:
                coverage[r["site"]].append(abs(midpoint(r)-float(r["truth_m"])) <= radius)
                widths.append(2*radius)
        result = (sum(sum(v) for v in coverage.values()), sum(all(v) for v in coverage.values()),
                  mean(widths))
        check(result == target, "Off-grid interval")
        print(f"AZ | {level:.0%} midpoint: cases /96, whole sites /12, mean width (m) {result}")
    radius = quantile(standard, coarse, 0.9)
    covered = defaultdict(list)
    for r in wh:
        covered[r["window"], r["site"]].append(abs(float(r["two_step"])-float(r["truth_m"])) <= radius)
    count = sum(sum(q) for q in covered.values())
    complete = sum(all(q) for q in covered.values())
    excludes_zero = sum(abs(float(r["two_step"])) > radius for r in wh)
    check((radius, count, complete, excludes_zero) == (5, 232, 54, 108), "WH fixed band")
    print(f"AZ to WH | +/-{radius} m: {count}/240, {complete}/60 sites, excludes zero {excludes_zero}/240")


if __name__ == "__main__":
    geometry()
    wh = replay()
    ablation()
    heights()
    refinement(wh)
    print("PASS | Frozen records reproduced. Scientific acceptance is reported separately.")
