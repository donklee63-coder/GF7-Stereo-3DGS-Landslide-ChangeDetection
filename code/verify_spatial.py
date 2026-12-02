"""Recompute Stage 5/5B spatial diagnostics from published observations (stdlib only)."""
import json
import math
from collections import Counter
from statistics import mean, median


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(actual, expected, label):
    check(math.isclose(actual, expected, abs_tol=1e-7, rel_tol=1e-8),
          f"{label}: got {actual}, expected {expected}")


def fit(points, affine):
    blocks = Counter(q[0] for q in points)
    weights = [1 / (len(blocks) * blocks[q[0]]) for q in points]

    def weighted(values):
        return math.fsum(w * value for w, value in zip(weights, values))

    coords = [(q[1] / 500, q[2] / 500) for q in points]
    x0, y0 = (weighted(c[i] for c in coords) for i in (0, 1))
    x = [e - x0 for e, _ in coords]
    y = [n - y0 for _, n in coords]
    # Centering leaves the intercept unpenalized; shrink only displacement gradients.
    xx = weighted(v * v for v in x) + 0.01
    yy = weighted(v * v for v in y) + 0.01
    xy = weighted(u * v for u, v in zip(x, y))
    det = xx * yy - xy * xy
    coefficients = []
    for axis in (3, 4):
        d = [q[axis] for q in points]
        intercept = weighted(d)
        xd = weighted(a * b for a, b in zip(x, d))
        yd = weighted(a * b for a, b in zip(y, d))
        a = (yy * xd - xy * yd) / det if affine else 0
        b = (xx * yd - xy * xd) / det if affine else 0
        coefficients.append((intercept, a, b))

    def residual(q):
        return [q[i + 3] - t - a * (q[1] / 500 - x0) - b * (q[2] / 500 - y0)
                for i, (t, a, b) in enumerate(coefficients)]

    return residual


def geometry(data):
    stage = data / "stage4b_aniangzhai_core"
    pts = json.loads((stage / "alignment_check.json").read_bytes())["views"]
    origin = json.loads((stage / "camera_bundle_4b.json").read_bytes())["local_utm_ellipsoid_origin_e_n_h"]
    excluded = {6, 18, 98, 99}
    reference = {"FWD": (4, 23.44139221, 23.47259875, 6.35595094, 5.73728493),
                 "BWD": (6, 3.94765715, 4.86944675, 2.40905002, 3.50170785)}
    for look, (n, *expected) in reference.items():
        source = pts[look]["points"]
        check(len(source) == len({p["id"] for p in source}) == 11, f"{look}: tie IDs")
        points = [(p["block"], p["E"] - origin[0] - p["de"], p["N"] - origin[1] - p["dn"],
                   p["de"], p["dn"]) for p in source]
        training = [q for q in points if q[0] not in excluded]
        held = [q for q in points if q[0] in excluded]
        check(len(held) == n, f"{look}: spatial holdout")
        for affine, (held_ref, loo_ref) in zip((False, True), (expected[:2], expected[2:])):
            correct = fit(training, affine)
            errs = [correct(q) for q in held]
            models = {k: fit([q for q in points if q[0] != k], affine) for k in {q[0] for q in points}}
            loo = [models[q[0]](q) for q in points]
            for group, target in [(errs, held_ref), (loo, loo_ref)]:
                near(math.sqrt(mean(a*a + b*b for a, b in group)), target, f"{look} RMSE")
            if affine and look == "FWD":
                north = [correct(q)[1] for q in held if q[0] == 18]
                check(len(north) == 1, "5B: block 18 tie count")
                near(north[0], -5.854844338, "5B: signed north residual")


def records(section):
    return [dict(zip(section["columns"], row)) for row in section["rows"]]


def holm_sign_test(block_differences):
    probabilities = []
    for values in block_differences:
        pos = sum(v > 1e-9 for v in values)
        n = pos + sum(v < -1e-9 for v in values)
        probabilities.append(sum(math.comb(n, k) for k in range(pos, n+1)) / (2**n))
    i, j = sorted(range(2), key=probabilities.__getitem__)
    adjusted = probabilities.copy()
    adjusted[i] = min(1, 2 * probabilities[i])
    adjusted[j] = max(adjusted[i], probabilities[j])
    return adjusted


def paired(sites, old, new):
    blocks = sorted({q["spatial_block_200m"] for q in sites})
    check(blocks == [2, 3, 7, 8, 10, 11, 13, 22], "5/5B: archived spatial block IDs")
    cv, stereo = [], []
    for block in blocks:
        cells = [q for q in sites if q["spatial_block_200m"] == block]
        cv.append(median(q[new+"_cv_pct"] - q[old+"_cv_pct"] for q in cells))
        stereo.append(100 * mean(int(q[new+"_stereo"]) - int(q[old+"_stereo"]) for q in cells))
    return [median(cv), median(stereo)], holm_sign_test([cv, stereo])


def verify(data):
    geometry(data)
    report = json.loads((data / "stage5_5b_cases.json").read_bytes())
    check(report["schema"] == 1, "spatial evidence schema")
    cols = report["site_columns"]
    check(all(len(r) == len(cols) for r in report["sites"]), "spatial evidence column count")
    sites = [dict(zip(cols, r)) for r in report["sites"]]
    check(len(sites) == len({q["center_id"] for q in sites}) == 96, "5/5B: unique archived targets")
    for arm, alerts, signs in (("s5_frozen", 4, 3), ("s5_joint", 17, 10),
                                ("s5b_joint", 19, 10), ("s5b_prior", 2, 2)):
        check(sum(q[arm+"_alert"] for q in sites) == alerts and sum(q[arm+"_stereo"] for q in sites) == signs,
              arm + ": alerts or stereo ring matches")
        check(all(math.isfinite(q[arm+"_cv_pct"]) and (not q[arm+"_stereo"] or q[arm+"_alert"]) for q in sites),
              arm + ": held-half or gated stereo evidence")
    for section, arm, expected in (("controls5", "frozen_Z", [False, False]),
                                    ("controls5", "registered_joint", [True, True]),
                                    ("controls5b", "native_affine_Z", [None, False]),
                                    ("controls5b", "prior_Z", [None, False])):
        rows = [q for q in records(report[section]) if q["arm"] == arm]
        old = section == "controls5"
        count, score, cutoff, hit = (("n_centers", "peak_nonzero_pct", "threshold_pct", "alerted") if old
                                     else ("n", "peak_pct", "redline_pct", "alert"))
        by_block = {q["block"]: q for q in rows}
        check(set(by_block) == {6, 18, 98, 99} and len(rows) == 4, arm + ": stable split")
        threshold = max(0, *[by_block[k][score] for k in (6, 98)])
        for k, want in zip((18, 99), expected):
            q = by_block[k]
            near(q[cutoff], threshold, arm + ": calibration cutoff")
            result = q[score] > threshold if q[count] else None
            check(result is want and q[hit] is result, arm + ": stable holdout")
    effects, p = paired(sites, "s5_frozen", "s5_joint")
    for value, ref in zip(effects+p, [-.03774385255, 14.67391304348, .9375, .125]):
        near(value, ref, "stage 5 paired validation")
    print("Stage 5 PASS | holdout RMSE 23.44/3.95 m; stable blocks 0/2 -> 2/2; Holm p=0.9375/0.1250")
    effects, p = paired(sites, "s5b_joint", "s5b_prior")
    for value, ref in zip(effects+p, [.0035459812, -18.3333333333, .6875, 1.0]):
        near(value, ref, "stage 5B paired validation")
    check(sum(q["accepted_full_prior"] for q in sites) == 13 and
          {q["center_id"] for q in sites if q["s5b_prior_alert"]} == {64, 65}, "5B: horizontal prior and alarms")
    cap = report["coverage18"]
    low, = records(report["low_support"])
    check(cap["anchor_actual"] == [97,119] and cap["highest_geometric_counts_no_prior"][0] == 98 and
          cap["dense_stable_centres_examined"] == 1087 and low["block"] == 18 and low["id"] == 74 and low["dz"] == 10,
          "5B: unassessable block 18")
    near(min(low["FWD_pct"],low["BWD_pct"]),low["best_nonzero_pct"],"5B: diagnostic two-view score")
    check(low["best_nonzero_pct"] > low["redline_pct"], "5B: low-support diagnostic")
    print("Stage 5B PASS | affine RMSE 6.36/2.41 m; LOO 5.74/3.50 m; 0/1 eligible stable blocks (18 missing); "
          "13/96 priors, 2/96 vertical alerts; Holm p=0.6875/1.0000")
