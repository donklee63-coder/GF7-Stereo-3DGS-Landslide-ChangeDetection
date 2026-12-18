from basis import *
import itertools,cv2
from collections import defaultdict
cv2.setNumThreads(1)
sites={r['id']:(int((float(r['e'])-E+1500)//10),int((N+1500-float(r['n']))//10)) for r in rows(P/'sites.csv')}
targets=list(sites)[:3];far=list(sites)[3:]
def med(t):return float(np.median(t)) if len(t) else None
def epoch(d):return 'P' if d<'2020-06-17' else 'J' if d<'2020-08-01' else 'L'
def peak(a,b,x,y,w):
    h=w//20;k=h+3
    t=a[y-h:y+h+1,x-h:x+h+1]
    z=b[y-k:y+k+1,x-k:x+k+1]
    if z.shape!=(2*k+1,2*k+1) or not np.isfinite(z).all() or not np.isfinite(t).all():return
    mat=cv2.matchTemplate(z,t,cv2.TM_CCOEFF_NORMED)
    _,p,_,(i,j)=cv2.minMaxLoc(mat)
    if p<.65 or min(i,j,6-i,6-j)<1:return
    a2=mat.copy();a2[j-1:j+2,i-1:i+2]=-1
    if p-a2.max()<.06:return
    def sub(l,r):return .5*(l-r)/min(-1e-7,l+r-2*p)
    return np.array([i-3+sub(mat[j,i-1],mat[j,i+1]),j-3+sub(mat[j-1,i],mat[j+1,i])]),p
def match(a,b,x,y,w):
    p=peak(a,b,x,y,w)
    if not p:return
    q=peak(b,a,x,y,w)
    if not q or np.linalg.norm(p[0]+q[0])>.5:return
    return (p[0]-q[0])*[5.,-5.],min(p[1],q[1])
def images(t,b):
    ims={}
    for f in sorted((D/'rtc').glob(str(t)+'_*.npz')):
        with np.load(f) as a:
            v=a[b]
            assert v.shape==(300,300) and np.isfinite(v).all()
            ims[f.stem.split('_')[1]]=cv2.GaussianBlur(np.log(v),(7,7),1.)
    return ims
def run():
    assert sha(D/'rules.json')=='59f47bcb137ac772fc5b5a656400d56c32fe221e30a48022aa3fba279a7a467b'
    files=list((D/'rtc').glob('*.npz'));assert len(files)==44
    save('rtc_hashes.json',{p.name:sha(p) for p in sorted(files)})
    allpairs=[];hits=[];injs=[]
    for t,b in itertools.product([135,26,128],['vv','vh']):
        ims=images(t,b)
        for w in [150,90,210]:
            for d1,d2 in itertools.combinations(ims,2):
                a,r=ims[d1],ims[d2];group=epoch(d1)+epoch(d2)
                info=dict(track=t,band=b,width=w,group=group,d1=d1,d2=d2)
                ok={}
                for k,(x,y) in sites.items():
                    h=match(a,r,x,y,w)
                    if h:ok[k]=h
                allpairs.append(dict(info,nref=sum(k in ok for k in far),nsite=sum(k in ok for k in targets)))
                for k,(v,p) in ok.items():
                    ref=[ok[q][0] for q in far if q!=k and q in ok]
                    if len(ref)<6:continue
                    c=np.median(ref,axis=0)
                    hits.append(dict(info,id=k,nref=len(ref),E=v[0]-c[0],N=v[1]-c[1],rawE=v[0],rawN=v[1],corr=p))
                    if k in targets and group in ['PJ','JL']:
                        x,y=sites[k];h0=match(a,np.roll(r,-1,axis=1),x,y,w)
                        h1=match(a,np.roll(r,1,axis=1),x,y,w)
                        injs.append(dict(info,id=k,minus10=h0[0][0]-v[0] if h0 else None,plus10=h1[0][0]-v[0] if h1 else None))
    print('all/hits/inj',len(allpairs),len(hits),len(injs))
    table('rtc_attempts.csv',allpairs)
    if hits:table('rtc_matches.csv',hits)
    if injs:table('rtc_injection.csv',injs)
    for t,b in itertools.product([135,26,128],['vv','vh']):
        print(t,b,[(w,sum(q['nref']>=6 for q in allpairs if q['track']==t and q['band']==b and q['width']==w),sum(r['id'] in targets and r['track']==t and r['band']==b and r['width']==w for r in hits)) for w in [90,150,210]])
if __name__=='__main__':run()

