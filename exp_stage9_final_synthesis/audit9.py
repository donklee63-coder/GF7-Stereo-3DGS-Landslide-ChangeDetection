"""Standard-library recomputation from per-view candidate surfaces."""
import math, csv, gzip, json, hashlib
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_text(encoding="utf-8-sig"))
def rows(name):
    p=D/name
    opener=open
    if not p.is_file():p=Path(str(p)+".gz");opener=gzip.open
    with opener(p,"rt",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(p,value):(D/p).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
def weights(q):
    return [min(1.,max(0.,(float(q[k+"_shift"])-.25)/.25)) for k in ("F","B")]
def score(q):
    if not float(q["s_m"]) and not float(q["dz_m"]):return 0.
    w=weights(q)
    gains=[100*(float(q[k+"_zero"])-float(q[k+"_loss"]))/max(1e-12,float(q[k+"_zero"])) for k in ("F","B")]
    primary=[v for v,b in zip(gains,w) if b>=.8]
    return min(sum(v*b for v,b in zip(gains,w))/sum(w),min(primary)) if primary else None
def thresholds(raw):
    peaks=defaultdict(dict)
    for q in raw:
        assert q["role"]=="calibration" and int(q["block"]) in (6,98) and int(q["neighbor"])==0
        k=q["arm"]+"/"+q["motion"];b=q["block"];v=score(q)
        if v is not None:peaks[k][b]=max(peaks[k].get(b,0.),v)
    assert len(peaks)==4 and all(set(q)=={"6","98"} for q in peaks.values())
    return {k:dict(block_peaks=v,cut=max(v.values()) or 1.) for k,v in peaks.items()}
def summarize(a):
    return dict(n=len(a),mean=sum(a)/len(a) if a else None,RMSE=math.sqrt(sum(v*v for v in a)/len(a)) if a else None,MAE=sum(abs(v) for v in a)/len(a) if a else None)
def decisions(raw,support,cuts,truth):
    groups=defaultdict(list)
    for q in raw:
        key=q["arm"],q["parent"],q["scenario"],q["motion"],int(q["neighbor"])
        groups[key].append(q)
    winners={}
    for key,rr in groups.items():
        assert len(rr)==(7 if key[3]=="vertical" else 4)
        ns=[q for q in rr if not float(q["s_m"]) and not float(q["dz_m"])]
        assert len(ns)==1
        for q in rr:
            for k in ("F","B"):
                assert float(q[k+"_zero"])==float(ns[0][k+"_loss"])
        vv=[(score(q),q) for q in rr if score(q) is not None]
        peak,best=max(vv,key=lambda it:(it[0],not float(it[1]["s_m"]) and not float(it[1]["dz_m"]),-abs(float(it[1]["dz_m"]))))
        winners[key]=(peak,float(best["dz_m"]),float(best["s_m"]))
    out=[]
    for c in support:
        if int(c["neighbor"]):continue
        a,i=c["arm"],c["parent"]
        cases=[("observed","vertical"),("observed","downslope")]
        cases.extend((tag,("downslope" if tag=="s10m" else "vertical")) for sid,tag in truth if sid==i)
        for tag,mo in cases:
            key=(a,i,tag,mo)
            cut=cuts[a+"/"+mo]["cut"];win=winners.get((*key,0))
            neighbors=[winners[(*key,k)] for k in range(1,5) if (*key,k) in winners]
            eligible=c["eligible"]=="True"
            assert eligible==(win is not None)
            raw=win[0]>cut if eligible else None
            near=sum(v[0]>cut and v[1]*win[1]>0 for v in neighbors) if eligible else 0
            alarm=bool(raw and near>0) if eligible and neighbors else None
            out.append(dict(arm=a,parent=int(i),block=int(c["block"]),role=c["role"],e=float(c["e"]),n=float(c["n"]),scenario=tag,motion=mo,
                n_F=int(c["n_F"]),n_B=int(c["n_B"]),eligible=eligible,peak=win[0] if eligible else None,cut=cut,raw=raw,neighbors=len(neighbors),agree=near,alert=alarm,
                peak_z=win[1] if eligible else None,peak_s=win[2] if eligible else None,z=(win[1] if alarm else 0.) if alarm is not None else None,
                s=(win[2] if alarm else 0.) if alarm is not None else None))
    return out
def geometry():
    geo={}
    for label,name,role in [("fit","archive_qc.csv","fit"),("old_holdout","archive_qc.csv","holdout"),("fresh","fresh_qc.csv","fresh")]:
        rr=[q for q in rows(name) if q["role"]==role];keep=[]
        for q in rr:
            ok=max(float(q["pre_T1_px"]),float(q["pre_T2_px"]))<=3.
            assert ok==(q["kept"]=="True")
            if ok:keep.append(q)
        geo[label]=dict(total=len(rr),kept=len(keep),blocks=len(set(q["block"] for q in keep)),rejected=[int(q["id"]) for q in rr if q not in keep],
            before_QC=summarize([float(q["post_dz_m"]) for q in rr]),after_QC=summarize([float(q["post_dz_m"]) for q in keep]),
            worst=sorted([(int(q["id"]),int(q["block"]),float(q["post_dz_m"])) for q in keep],key=lambda a:-abs(a[2]))[:3])
    orig=rows("archive_qc.csv");fresh=rows("fresh_qc.csv")
    assert not set(q["block"] for q in orig)&set(q["block"] for q in fresh)
    assert not {q["block"] for q in orig if q["role"]=="fit"}&{q["block"] for q in orig if q["role"]=="holdout"}
    return geo
def overlay(qs,over):
    out={}
    for source,col in [("DoD","DoD_median_m"),("Sentinel2","optical_median")]:
        valid=[]
        for q in qs:
            o=over[q["parent"]]
            if q["alert"] is None or o[col] in ("","None","nan"):continue
            if source=="DoD" and o["DoD_event"] not in ("False","True"):continue
            v=float(o[col]);positive=(abs(v)>=2. if source=="DoD" else v<=-.15)
            valid.append((q["alert"],positive,q["z"]*v>0))
        both=sum(a and b for a,b,_ in valid);union=sum(a or b for a,b,_ in valid)
        out[source]=dict(n=len(valid),GS_positive=sum(a for a,b,c in valid),external_positive=sum(b for a,b,c in valid),intersection=both,union=union,IoU=both/union if union else None,
                         same_vertical_sign=sum(a and b and c for a,b,c in valid) if source=="DoD" and qs[0]["motion"]=="vertical" else None)
    return out
def calculate():
    cuts=thresholds(rows("cal_losses.csv"));assert cuts==read("thresholds9.json")
    truth={(str(q["parent"]),q["scenario"]):q for q in rows("truth.csv")}
    over={int(q["center_id"]):q for q in rows("comparators.csv")}
    dd=decisions(rows("test_losses.csv"),rows("test_support.csv"),cuts,truth)
    g=geometry()
    blockstats=[];ins=[];slides=[]
    for a in ("archive","native"):
        arm=[q for q in dd if q["arm"]==a]
        for mode in ("vertical","downslope"):
            vv=[q for q in arm if q["role"] in ("heldout","new_stable") and q["motion"]==mode]
            by={b:[q for q in vv if q["block"]==b] for b in sorted({q["block"] for q in vv})}
            assert len(by)==10
            details=[]
            for b,qq in by.items():
                pre=[q for q in qq if q["raw"] is not None];post=[q for q in qq if q["alert"] is not None]
                details.append(dict(block=b,pre_n=len(pre),post_n=len(post),pre=any(q["raw"] for q in pre) if pre else None,post=any(q["alert"] for q in post) if post else None))
            blockstats.append(dict(arm=a,motion=mode,planned=len(by),pre_valid=sum(q["pre"] is not None for q in details),pre_positive=sum(q["pre"] is True for q in details),
                post_valid=sum(q["post"] is not None for q in details),post_positive=sum(q["post"] is True for q in details),
                pre_z_noise=summarize([(q["peak_z"] if q["raw"] else 0.) for q in vv if q["eligible"]]),post_z_noise=summarize([q["z"] for q in vv if q["z"] is not None]),detail=details))
            qs=[q for q in arm if q["role"]=="slide" and q["motion"]==mode]
            assert len(qs)==len(over)==101 and set(q["parent"] for q in qs)==set(over)
            slides.append(dict(arm=a,motion=mode,centers=len(qs),pre_valid=sum(q["eligible"] for q in qs),pre_positive=sum(q["raw"] is True for q in qs),
                post_valid=sum(q["alert"] is not None for q in qs),post_positive=sum(q["alert"] is True for q in qs),positive_ids=[q["parent"] for q in qs if q["alert"]],cross=overlay(qs,over)))
        for key in ("5","10","s10"):
            val=[];errs=[];es=[];exact=sign=det=0;pre_hits=0
            for q in arm:
                t=truth.get((str(q["parent"]),q["scenario"]))
                if not t or t["group"]!=key:continue
                z,s=float(t["z"]),float(t["s"]);val.append(q);pre_hits+=q["raw"] is True
                if q["alert"] is None:continue
                det+=q["alert"];sign+=q["z"]*z>0
                exact+=bool(abs(q["z"]-z)<1e-7 and abs(q["s"]-s)<1e-7)
                errs.append(q["z"]-z);es.append(q["s"]-s)
            ins.append(dict(arm=a,group=key,planned=len(val),valid=len(errs),pre_detected=pre_hits,post_detected=det,sign=sign,exact=exact,z_error=summarize(errs),s_error=summarize(es)))
    return dict(protocol_id="S9-20261209-01",geometry=g,independent_geometry_pass=g["fresh"]["kept"]>=12 and g["fresh"]["blocks"]>=4 and g["fresh"]["after_QC"]["RMSE"]<=5,
        thresholds=cuts,injection=ins,stable=blockstats,landslide=slides),dd
def metrics_match(actual, expected):
    """Allow only rounding at machine precision; counts and discrete decisions stay exact."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(metrics_match(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(metrics_match(x,y) for x,y in zip(actual,expected))
    if isinstance(actual, float):
        return math.isclose(actual,expected,rel_tol=1e-13,abs_tol=1e-13)
    return actual == expected

def verify():
    if read("input_receipt.json")["prior_coeff"] != read("camera9.json")["coeff"]:
        raise ValueError("Mismatch between S8 bias coefficients and the QC refit")
    with (D/"archive_observations.csv").open("rb") as f:
        digest=hashlib.sha256(f.read()).hexdigest()
    if read("input_receipt.json")["source_sha256"]["exp_stage8_native_geometry_2026-12-05_01/collar_tracks.csv"] != digest:
        raise ValueError("Unexpected archived tie point table")
    expected=read("metrics_9.json");recalc,dd=calculate()
    # Normalize tuple/list representation without rounding.
    if not metrics_match(json.loads(json.dumps(recalc)),expected):raise ValueError("Stage 9 metric mismatch")
    if read("freeze_before.json")!=read("freeze_after.json"):raise ValueError("historical manifests differ")
    for q in rows("sha256.csv"):
        if hashlib.sha256((D/q["file"]).read_bytes()).hexdigest()!=q["sha256"]:raise ValueError("Stage 9 integrity: "+q["file"])
    print("Stage 9 PASS | reproduced raw losses to decisions, 10 controls, 101 targets; independent geometry gate "+str(expected["independent_geometry_pass"]))
if __name__=="__main__":verify()
