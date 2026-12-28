"""Export only the numerical subset used for offline replay. No image I/O.

Run with two explicit arguments, a local research archive and a NEW directory.
The public verification commands do not require this exporter or the archive.
"""
import argparse
import csv
import json
from pathlib import Path

METHODS = ("two_step", "S9", "F", "B", "avg", "adaptive")
GRID = [0, -2, 2, -5, 5, -10, 10]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def rpc(src, dst):
    rows = []
    for w in ("W2", "W3", "W4", "W5", "W6"):
        tracks = read(src / "wh" / (w + ".json"))["tracks"]
        fit = {r["block"] for r in tracks if r["role"] == "fit"}
        labels = {}
        for r in tracks:
            if r["role"] != "holdout":
                continue
            if r["block"] in fit or r["qc"] != (max(r["r1_post"], r["r2"]) <= 3):
                raise ValueError("Invalid split or QC in " + w)
            block = labels.setdefault(r["block"], len(labels) + 1)
            rows.append((w, block, r["dz0"], r["dz"], r["r1_post"], r["r2"]))
    table(dst / "rpc.csv", "window block before_m after_m t1_px t2_px", rows)


def transfer(src, dst):
    src = src / "round02"
    metrics = read(src / "metrics.json")
    meta = {"grid_m": GRID, "cut_pct": {k: metrics["cuts"][k] for k in METHODS}}
    (dst / "settings.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    sites = {}
    refs, losses = [], []
    for idx, r in enumerate(metrics["cases"], start=1):
        w, site = r["window"], r["site"]
        if (w, site) not in sites:
            sites[w, site] = read(src / "points" / f"{w}_{site}.json")
        p = sites[w, site]
        if (p["key"], p["p"]["center_id"], p["grid"], p["cut"]) != (
                w, site, GRID, meta["cut_pct"]["two_step"]):
            raise ValueError("Inconsistent point metadata")
        label = {"control": "bg", "main": str(r["true"])}.get(r["group"], r["group"])
        refs.append([idx, w, site, r["group"], r["true"], r["proxy"], r["dsm"],
                     *(r[k] for k in METHODS)])
        for q in p["patches"]:
            if not q["valid"]:
                raise ValueError("This snapshot requires five valid patches per case")
            f, b = (v[label] for v in q["losses"])
            losses.append([idx, q["tag"], *q["counts"], *p["shift_per_m"], *f, *b])
    table(dst / "cases.csv", "case window site group truth_m proxy dsm " + " ".join(METHODS), refs)
    table(dst / "losses.csv", "case patch n_F n_B slope_F slope_B " +
          " ".join(f"{v}{i}" for v in "FB" for i in range(7)), losses)


def aniangzhai(src, dst):
    pairs = []
    for arm, filename in (("A", "calibrated.json"), ("B", "height_calibrated.json")):
        data = read(src / filename)["allres"]
        for model in ("DEM_census_two_step", "GS_census_two_step", "GS_census_S9", "GS_zncc_two_step"):
            for group in ("main", "control"):
                for r in data[model][group]:
                    pairs.append((arm, model, group, r["id"], r["block"], r["true"], r["pred"]))
    table(dst / "ablation.csv", "arm model group site block truth_m pred_m", pairs)
    tests = read(src / "round13" / "metrics.json")["cases"]
    table(dst / "refinement.csv", "site fold group truth_m coarse_m fine_m",
          ((q["site"], q["fold"], q["group"], q["true"], q["coarse"], q["fine"]) for q in tests))


def real_heights(src, dst):
    archive = read(src / "round28" / "metrics.json")
    if archive["epoch"][:2] != ["T2", "T1_aligned"]:
        raise ValueError("Epoch order changed")
    est = archive["results"]["20"]["est"]
    table(dst / "tracks.csv", "dem2_m gs2_m dem1_m gs1_m",
          ([round(est[e][i][a] - archive["target"][e][i], 9)
            for e in (0, 1) for a in (2, 3)] for i in range(len(est[0]))))
    archive = read(src / "round30" / "metrics.json")
    if archive["order"] != ["T1", "T2", "GS", "initial"]:
        raise ValueError("Unexpected height order")
    rows = []
    for r in archive["rows"]:
        q = r["radius"].get("20")
        if not q:
            rows.append((r["window"], "reserved", None, None))
        elif q["reason"] == "ok":
            t1, t2, gs, _ = q["plane"]
            rows.append((r["window"], "ok", round(t2 - t1, 9), round(gs - t1, 9)))
        else:
            rows.append((r["window"], q["reason"], None, None))
    table(dst / "disks.csv", "window status dsm_m gs_m", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    for task in (rpc, transfer, aniangzhai, real_heights):
        task(args.archive, args.output)
