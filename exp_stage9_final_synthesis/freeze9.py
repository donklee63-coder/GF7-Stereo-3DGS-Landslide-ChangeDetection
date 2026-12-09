from common9 import *
import io8
locked()
hist=io8.freeze()
assert hist==read(S8/"freeze_after.json")["files"]
a={p.relative_to(S8).as_posix():io8.sha(p) for p in sorted(S8.rglob("*")) if p.is_file()}
manifest=read(S8/"artifact_sha256.json")
for k,v in manifest.items():assert a[k]==v,k
hist["stage8"]=a
digest={k:dict(files=len(v),hash=hashlib.sha256(json.dumps(sorted(v.items())).encode()).hexdigest()) for k,v in hist.items()}
if sys.argv[1]=="after":assert digest==read(D/"freeze_before.json")
save("freeze_"+sys.argv[1]+".json",digest)
print(digest)
