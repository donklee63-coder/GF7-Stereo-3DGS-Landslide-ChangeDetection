from pathlib import Path
import sys,csv,json,hashlib
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
R=D.parent
S19=next(R.glob('exp_stage19_sar_observations*'))
sys.path.insert(0,str(S19))
import basis as old
from basis import P,read,rows,sha,np,E,N,S18
S15=next(R.glob('exp_stage15*'));S14=next(R.glob('exp_stage14*'))
def save(key,v):
    with (D/key).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())
def table(k,v):
    with (D/k).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(j for t in v for j in t)));w.writeheader();w.writerows(v)
def freeze():
    a=old.freeze()
    assert a==read(S19/'after.json')
    files={p.relative_to(S19).as_posix():sha(p) for p in sorted(S19.rglob('*')) if p.is_file()}
    assert all(files[k]==h for k,h in read(S19/'manifest.json').items())
    return dict(count=a['count']+len(files),stage19=files,previous=sha(S19/'after.json'))
if __name__=='__main__':
    a=freeze()
    if sys.argv[1]=='after':assert a==read(D/'before.json')
    save(sys.argv[1]+'.json',a)
    print('verified',a['count'])

