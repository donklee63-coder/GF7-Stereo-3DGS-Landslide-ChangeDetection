from match import *
def estimate(a,b,w):
    hits={k:h[0] for k,(x,y) in sites.items() if (h:=match(a,b,x,y,w))}
    out={}
    for k,u in hits.items():
        r=[hits[v] for v in far if v in hits and v!=k]
        if len(r)>=6:out[k]=u-np.median(r,axis=0)
    return out
def test():
    raw=rows(D/'rtc_matches.csv');s=[];stack=[];ctl=[];counts=[]
    for t,b in itertools.product([135,26,128],['vv','vh']):
        ims=images(t,b)
        for pair in ['PJ','JL','PL','ML']:
            d1,d2=[[i for i in ims if (i[5:7]=='07' if v=='M' else epoch(i)==v)] for v in pair]
            for w in [90,150,210]:
                sub=[q for q in raw if (q['track'],q['band'],q['width'])==(str(t),b,str(w)) and q['d1'] in d1 and q['d2'] in d2]
                head=dict(track=t,band=b,group=pair,width=w)
                for k in targets:
                    z=[q for q in sub if q['id']==k]
                    n1=len({q['d1'] for q in z});n2=len({q['d2'] for q in z})
                    s.append(dict(head,id=k,n=len(z),n1=n1,n2=n2,attempts=len(d1)*len(d2),supported=min(n1,n2)>=3 and len(z)>=6,E=med([float(q['E']) for q in z]),N=med([float(q['N']) for q in z])))
                def mean(days,drop=None):return np.mean([ims[d] for d in days if d!=drop],axis=0)
                a=mean(d1);r=mean(d2);v=estimate(a,r,w)
                fc=[v[k][0] for k in far if k in v]
                counts.append(dict(head,n1=len(d1),n2=len(d2),controls=len(fc),targets=sum(k in v for k in targets)))
                for k in v:
                    if k not in targets:continue
                    x,y=sites[k]
                    leave=[estimate(mean(d1,d),mean(d2,d),w) for d in d1+d2]
                    e=[u[k][0] for u in leave if k in u]
                    q95=np.percentile(np.abs(fc),95) if len(fc)>=6 else None
                    z=dict(head,id=k,n1=len(d1),n2=len(d2),E=v[k][0],N=v[k][1],nctl=len(fc),c95=q95,nloo=len(e),lo=min(e) if e else None,hi=max(e) if e else None,consistent=bool(q95 is not None and len(e)==len(leave) and abs(v[k][0])>q95 and min(n for n in (len(d1),len(d2)))>=3 and all(u*v[k][0]>0 for u in e)))
                    for j,key in [(-1,'minus10'),(1,'plus10')]:
                        o=match(a,r,x,y,w)
                        h=match(a,np.roll(r,j,axis=1),x,y,w)
                        z[key]=h[0][0]-o[0][0] if h else None
                    stack.append(z)
    table('rtc_counts.csv',s);table('stack_coverage.csv',counts)
    if stack:table('stack_loo.csv',stack)
    print('pair support',sum(q['supported'] for q in s),'stack',len(stack),'consistent',sum(q['consistent'] for q in stack))
    for q in stack:
        if q['width']==150 or q['consistent']:print(q['track'],q['band'],q['width'],q['group'],q['id'],round(q['E'],2),q['nctl'],q['nloo'],q['consistent'])
if __name__=='__main__':test()

