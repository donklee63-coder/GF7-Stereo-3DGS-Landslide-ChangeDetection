from pathlib import Path
import sys,hashlib,json,csv
P=Path(__file__).resolve().parent
R=P.parent
T=next(R.glob('exp_stage10*'))
sys.path.insert(0,str(T))
import guard,common9,io8,io7
from common9 import read,rows,sha,S8
S9=common9.D
G=next((R/'outputs').glob('stage4_real*'))
B=next((R/'outputs').glob('stage3_synthetic*'))/'reference_base'
def put(name,v):
    with (P/name).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda q:q.item())
def write(name,rr):
    with (P/name).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def freeze():
    import audit9
    audit9.verify()
    hist=io8.freeze()
    for k,r in [('stage8',S8),('stage9',S9),('stage10',T)]:
        hist[k]={p.relative_to(r).as_posix():io8.sha(p) for p in sorted(r.rglob('*')) if p.is_file()}
    fp={k:dict(files=len(v),hash=hashlib.sha256(json.dumps(sorted(v.items())).encode()).hexdigest()) for k,v in hist.items()}
    assert {k:v for k,v in fp.items() if k!='stage10'}==read(T/'after.json')
    return fp
if __name__=='__main__':
    a=freeze()
    if sys.argv[1]=='after':assert read(P/'before.json')==a
    put(sys.argv[1]+'.json',a)
    print('Verified',sum(q['files'] for q in a.values()))

def check():
    assert sha(P/'protocol_11.json').upper()=='7196D957F156455232D96C2A1AC57ACF8190AA7E604CAFB26E7BA87BCE0022B5'
    return read(P/'protocol_11.json')

