from pathlib import Path
import sys,csv,json,hashlib
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
P=next(D.parent.glob('exp_stage19_sar_validation*'))
sys.path.insert(0,str(P))
import env19 as old
from env19 import read,rows,sha,np,E,N,S18
def save(key,v):
    with (D/key).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())
def table(k,v):
    with (D/k).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(j for t in v for j in t)));w.writeheader();w.writerows(v)
def freeze():
    v=old.freeze()
    assert v==read(P/'after.json')
    s={p.relative_to(P).as_posix():sha(p) for p in sorted(P.rglob('*')) if p.is_file()}
    assert all(s[k]==h for k,h in read(P/'preliminary_sha256.json').items())
    return dict(previous=sha(P/'after.json'),count=v['count']+len(s),preliminary=s)
if __name__=='__main__':
    a=freeze()
    if sys.argv[1]=='after':assert a==read(D/'before.json')
    save(sys.argv[1]+'.json',a)
    print('verified',a['count'])

