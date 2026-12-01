import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def wilson(k,n):
    z=1.959963984540054
    p=k/n
    denom=1+z*z/n
    midpoint=(p+z*z/(2*n))/denom
    hw=z*np.sqrt((p*(1-p)/n)+z*z/(4*n*n))/denom
    return [max(0,float(midpoint-hw)),min(1,float(midpoint+hw))]

def typ(v):
    if not v:return None
    return float(np.median(v))

def pct(x,q=95):
    return float(np.percentile(x,q)) if x else None

def group_summary(rs):
    n=len(rs)
    det=[r for r in rs if r["reported_change"]]
    pos=rs[0]["truth_m"]!=0
    reraw=[r for r in rs if r["raw_selected_m"]!=0]
    record={"n":n,"raw_nonzero":len(reraw),"nonzero":len(det),"rate":len(det)/n,
            "wilson95":wilson(len(det),n),
            "histogram_selected":dict(sorted(Counter(str(r["selected_m"]) for r in rs).items(),key=lambda x:float(x[0]))),
            "median_best_nonzero_gain":typ([r["absolute_gain_best_nonzero"] for r in rs]),
            "max_best_nonzero_gain":float(max(r["absolute_gain_best_nonzero"] for r in rs)),
            "median_reported_gain":typ([r["selected_loss_improvement"] for r in det]),
            "median_relative_best_nonzero_gain":typ([r["relative_gain_best_nonzero"] for r in rs])}
    if pos:
        cent=[r["center_error_m"] for r in det]
        record.update({
         "correct_sign":sum(r["sign_correct"] for r in rs),
         "correct_sign_among_detections":sum(r["sign_correct"] for r in det),
         "center_error_median":typ(cent),"center_error_p95":pct(cent),
         "median_iou":typ([r["patch_iou"] for r in rs]),
         "median_iou_detected":typ([r["patch_iou"] for r in det]),
         "median_quantization_m_all":typ([r["quantization_error_m"] for r in rs]),
         "median_quantization_m_detected":typ([r["quantization_error_m"] for r in det]),
         "mean_quantization_m_all":float(np.mean([r["quantization_error_m"] for r in rs])),
         "registered_recovery_pass":sum(r["registered_recovery_gate"] for r in rs),
         "localized_sign_gate":sum(r["localized_sign_gate"] for r in rs)})
    else:
        record.update({"within_55m_of_test_site":sum(r["distance_from_test_site_m_if_detected"] is not None and
                                  r["distance_from_test_site_m_if_detected"]<=55 for r in det),
                       "median_distance_from_test_site_m":typ([r["distance_from_test_site_m_if_detected"] for r in det
                                                                if r["distance_from_test_site_m_if_detected"] is not None]),
                       "both_views_gain":sum(r["both_views_improve"] for r in det),
                       "median_stable_fraction_among_false":typ([r["stable_fraction_of_false_patch"] for r in det]),
                       "raw_both_views_gain":sum(r["both_views_improve"] for r in reraw)})
    return record

def summarize(out):
    r=read(out/"all_trials.json")
    p=read(out/"preregistered_protocol.json")
    assert len(r)==91 and len({x["case_id"] for x in r})==91
    ag=[v for v in r if v["group"]=="A" and v["trial_type"]!="exact"]
    bg=[v for v in r if v["group"]=="B"]
    ab={"A_exact":group_summary([r[0]]),"A_total":group_summary(ag),
        "A_noise":group_summary([x for x in ag if x["trial_type"]=="noise"]),
        "A_pose_noise":group_summary([x for x in ag if x["trial_type"]=="pose_noise"]),
        "B_total":group_summary(bg)}
    for lev in p["B"]["levels"]:
        for scope in p["B"]["scopes"]:
            k=lev["tag"]+"_"+scope
            ab[k]=group_summary([x for x in bg if x["trial_type"]==scope and x["detail"]["level"]==lev["tag"]])
    amplitudes={}
    combined={}
    for group in ["C","D"]:
        rs=[x for x in r if x["group"]==group]
        amplitudes[group]={str(h):group_summary([x for x in rs if x["truth_m"]==h]) for h in p[group]["truth_m"]}
        combined[group]={str(h):group_summary([x for x in rs if abs(x["truth_m"])==h])
                         for h in sorted({float(abs(a)) for a in p[group]["truth_m"]})}
    positive_levels=sorted(float(h) for h in combined["C"])
    clean_mdl=next((h for i,h in enumerate(positive_levels)
                  if all(combined["C"][str(k)]["registered_recovery_pass"]==6 for k in positive_levels[i:])),None)
    overall_mdl=clean_mdl if max(ab["A_total"]["rate"],ab["B_total"]["rate"])<=.05 else None
    radiometry={}
    for scope in p["B"]["scopes"]:
        passed=None
        for lev in p["B"]["levels"]:
            segment=ab[lev["tag"]+"_"+scope]
            if segment["rate"]>.05:
                break
            passed=lev
        radiometry[scope]=passed
    d={"controls":ab,"signed_recovery":amplitudes,"amplitude_pooled_recovery":combined,
       "MDL":{"clean_same_renderer_m":clean_mdl,"passes_registered_joint_mdl_m":overall_mdl,
              "control_FPR_gate":.05,"scope":"point estimate among the tested settings, not field accuracy"},
       "strongest_registered_radiometric_zero_control_by_scope":radiometry}
    save(out/"experiment_summary.json",d)
    for k,a in ab.items():
        print(k,a["raw_nonzero"],a["nonzero"],a["n"],a["wilson95"],a["histogram_selected"],a["median_best_nonzero_gain"],
              a["both_views_gain"],a["within_55m_of_test_site"])
    for g,d2 in combined.items():
        for k,a in d2.items():
            print(g,k,"det",a["nonzero"],"sign",a["correct_sign"],"pass",a["registered_recovery_pass"],
                  "loc",a["center_error_median"],"iou",a["median_iou"],"quant",a["median_quantization_m_all"],
                  "gain",a["median_reported_gain"],"chosen",a["histogram_selected"])
    print("MDL",d["MDL"],"radiometric boundary",radiometry)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    summarize(a.out)
