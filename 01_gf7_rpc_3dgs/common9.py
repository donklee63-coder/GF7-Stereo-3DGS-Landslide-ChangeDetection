"""Portable paths for local full-data processing; public audit uses only stdlib."""
import csv, json, hashlib, sys
from pathlib import Path
D=Path(__file__).resolve().parent
S8=D.parent/"exp_stage8_native_geometry_2026-12-05_01"
S7=D.parent/"exp_stage7_final_closure"
sys.path.insert(0,str(S8))
def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def rows(p):
    with open(p,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,data):
    with (D/n).open("w",encoding="utf8") as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())
def table(n,rr,fields=None):
    with (D/n).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rr[0]));w.writeheader();w.writerows(rr)
def locked():
    assert sha(D/"protocol_9.json")=="6ce915c5d972b1dc44ad863131eb13431f1b52bb76e2fc1557ac0738ad38ebcb"
