"""Read-only, standard-library audit of the four published evidence sets."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
NODES = ("01_gf7_rpc_3dgs", "02_two_step_fusion", "03_native_4view_check",
         "04_multisource_counterexamples")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / NODES[1]))
from fusion import decide


def read(node, name):
    with (ROOT / NODES[node - 1] / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def geometry():
    records = read(1, "fresh_qc.csv")
    kept = []
    for r in records:
        ok = max(float(r[k]) for k in ("pre_T1_px", "pre_T2_px")) <= 3
        check(str(ok) == r["kept"], "Ray filter mismatch")
        if ok:
            kept.append(float(r["post_dz_m"]))
    rmse = math.sqrt(mean(x*x for x in kept))
    check((len(records), len(kept), round(rmse, 2)) == (33, 30, 9.09), "Geometry mismatch")
    rows = [q for q in read(1, "center_decisions.csv")
            if q["arm"] == "native" and q["scenario"] == "observed"
            and q["role"] in {"new_stable", "heldout"}]
    slopes = [q for q in rows if q["motion"] == "downslope"]
    alarms = {q["block"] for q in slopes if q["alert"] == "True"}
    check(len({q["block"] for q in slopes}) == 10 and alarms == {"18", "1005", "1007"},
          "Historical alarms changed")
    print(f"01 PASS | 30/33 retained, RMSE {rmse:.2f} m (5 m gate FAILED), 3/10 alarms")
    cuts = {float(q["cut"]) for q in rows if q["motion"] == "vertical"}
    check(len(cuts) == 1, "Need one fixed S9 vertical threshold")
    return cuts.pop()


def transfer(cut):
    # Replay the two methods from the original center and neighbor loss grids.
    counts = {(r["parent"], r["neighbor"]): (int(r["n_F"]), int(r["n_B"]))
              for r in read(2, "challenge_support.csv")
              if r["arm"] == "native" and r["eligible"] == "True"}
    losses = defaultdict(list)
    for r in read(2, "challenge_losses.csv"):
        if r["arm"] == "native" and r["motion"] == "vertical":
            losses[r["parent"], r["scenario"], r["neighbor"]].append(r)
    targets = {(r["parent"], r["scenario"]): float(r["z"])
               for r in read(2, "challenge_truth.csv")
               if not float(r["s"]) and abs(float(r["z"])) in (5, 10)}
    check(len(targets) == 48 and len({i for i, _ in targets}) == 12, "Transfer support")
    for method, expected in (("S9", (46, 43, 0.521)), ("two_step", (46, 46, 0.208))):
        errors = []
        signed = 0
        for (site, scenario), truth in targets.items():
            patch = []
            for j in map(str, range(5)):
                rows = losses[site, scenario, j]
                if rows:
                    check(len({float(r["dz_m"]) for r in rows}) == len(rows) == 7, "Height grid")
                patch.append((rows, *counts[site, j]) if rows else None)
            result = decide(patch[0], patch[1:], cut, method)
            check(result is not None, "Missing decision")
            pred = result["z"]
            signed += pred * truth > 0
            errors.append(abs(pred - truth))
        stats = signed, errors.count(0), round(mean(errors), 3)
        check(stats == expected, f"{method}: {stats}")
        print(f"02 PASS | {method}: sign {signed}/48, exact {stats[1]}/48, MAE {stats[2]} m")


def four_views():
    tracks = read(3, "local_tracks.csv")
    stats = read(3, "GF7_stats.csv")
    for site, n, expected in (("1007", 8, -9.03), ("1005", 14, -9.20), ("15020", 4, 0.40)):
        group = [r for r in tracks if r["id"] == site and float(r["distance"]) <= 40]
        row, = (r for r in stats if r["id"] == site and r["radius"] == "40")
        check(len(group) == int(row["n"]) == n, f"{site}: track count")
        east = median(float(r["adjE"]) for r in group)
        check(math.isclose(east, float(row["E"])) and round(east, 2) == expected, site)
        print(f"03 PASS | {site}: {n} tracks, E {east:+.2f} m")


def summer():
    red = {r["id"]: round(float(r["E"]), 2) for r in read(4, "same_scale_optical.csv")
           if r["width"] == "150" and r["band"] == "B04" and r["omit15020"] == "False"}
    check(red == {"1007": -2.28, "1005": -1.51, "15020": -0.32}, "Summer red band")
    pairs = [r for r in read(4, "shared_dates.csv")
             if r["id"] == "1007" and r["d1"] == "2020-07-28"]
    check(len(pairs) == 3 and len({r["d2"] for r in pairs}) == 3 and
          all(float(r["red"]) < 0 < float(r["nir"]) for r in pairs), "S2 counterexample")
    offsets = {r["band"]: round(float(r["E"]), 2) for r in read(4, "control_recheck.csv")
               if r["id"] == "15020" and r["track"] == "135" and r["width"] == "150"
               and r["omit15020"] == "False"}
    check(offsets == {"vv": -6.42, "vh": 2.62}, "S1 counterexample")
    print("04 PASS | S2 opposite signs 3/3; S1 VV -6.42 m, VH +2.62 m")


if __name__ == "__main__":
    transfer(geometry())
    four_views()
    summer()
