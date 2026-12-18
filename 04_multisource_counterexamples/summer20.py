from base20 import *
import itertools
from collections import defaultdict
from match import match,sites,images,med,far
ids=['1007','1005','15020']
def summarize(v):
    if not v:return {}
    t=sorted({d for p in v for d in p})
    lo=[med([x for p,x in v.items() if d not in p]) for d in t]
    lo=[q for q in lo if q!=None]
    return dict(E=med(list(v.values())),n=len(v),early=len(set(p[0] for p in v)),late=len(set(p[1] for p in v)),west=sum(x<0 for x in v.values()),low=min(lo) if lo else None,high=max(lo) if lo else None)
def run():
    matches=rows(next(R.glob('exp_stage17*'))/'matches.csv');s2=[];sar=[]
    for w,b in itertools.product([90,150],['B04','B08']):
        hits=defaultdict(dict)
        for q in matches:
            if q['group']=='post' and q['ref_ok']=='True' and q['band']==b and q['width']==str(w) and q['d1'].startswith('2020-07') and '2020-08-01'<=q['d2']!='2020-08-27':
                hits[q['d1'],q['d2']][q['id']]=float(q['E'])
        for omit in [False,True]:
            refs=[k for k in far if k!='15020' or not omit]
            vals=defaultdict(dict)
            for p,z in hits.items():
                for k in z:
                    other=[z[i] for i in refs if i in z and i!=k]
                    if len(other)>=4:vals[k][p]=z[k]-med(other)
            for k in ids:
                t=vals[k]
                if not t:continue
                controls=[med([vals[q][p] for p in t]) for q in refs if q!=k and set(t)<=vals[q].keys()]
                u=summarize(t)
                s2.append(dict(id=k,width=w,band=b,omit15020=omit,**u,eligible=min(u['early'],u['late'])>=2 and u['n']>=3,nctrl=len(controls),q95=np.percentile(np.abs(controls),95) if controls else None,ge=sum(abs(x)>=abs(u['E']) for x in controls)))
    for track,b in itertools.product([135,26,128],['vv','vh']):
        ims=images(track,b)
        first=[d for d in ims if d[5:7]=='07'];last=[d for d in ims if d[5:7] in ['08','09']]
        for w in [150,210]:
            allv=defaultdict(list)
            for drop in ['']+first+last:
                a,r=[np.mean([ims[d] for d in g if d!=drop],axis=0) for g in [first,last]]
                raw={k:h[0] for k,(x,y) in sites.items() if (h:=match(a,r,x,y,w))}
                for omit in [False,True]:
                    refs=[i for i in far if (not omit or i!='15020') and i in raw]
                    for k in ids:
                        other=[raw[i] for i in refs if i!=k]
                        if k not in raw or len(other)<6:continue
                        q=raw[k]-np.median(other,axis=0)
                        allv[k,omit].append((drop,q,len(other)))
            for (k,omit),v in allv.items():
                if v[0][0]!='':continue
                loo=[r[1][0] for r in v[1:]]
                sar.append(dict(id=k,width=w,track=track,band=b,omit15020=omit,E=v[0][1][0],N=v[0][1][1],nref=v[0][2],nloo=len(loo),dates=len(first+last),low=min(loo) if loo else None,high=max(loo) if loo else None))
    table('same_scale_optical.csv',s2);table('control_recheck.csv',sar)
    for r in s2:
        if r['width']==150 and r['band']=='B04':print(r)
    for r in sar:
        if r['width']==150 and r['omit15020'] and (r['track']==135 or r['id']=='15020'):print(r['track'],r['band'],r['id'],*[round(float(r[i]),2) if r[i]!=None else None for i in ['E','nloo','dates','low','high']])
if __name__=='__main__':run()

