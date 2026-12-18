from base20 import *
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
sys.path.insert(0,str(S15))
from geo15 import exclude,sh
pts={r['id']:r for r in rows(P/'sites.csv')}
ids=['1007','1005','15020']
neg=[k for k in pts if k.startswith('15') and k!='15020']
xy={k:np.array([float(q['e'])-E,float(q['n'])-N]) for k,q in pts.items()}
def main():
    rows0=rows(D/'four_tracks.csv')
    v=np.array([[float(r[j]) for j in ('e','n','dE','dN','dZ','r1','r2')] for r in rows0])
    tree=cKDTree(v[:,:2]);a=sh.distance(sh.points(v[:,:2]),exclude)>200
    for k in ids:a&=np.linalg.norm(v[:,:2]-xy[k],axis=1)>210
    def design(s):return np.c_[np.ones(len(s)),s[:,:2]/1000]
    def adjust(ignore):
        bg=v[a & (np.linalg.norm(v[:,:2]-ignore,axis=1)>210)]
        bins=np.floor(bg[:,:2]/100)
        cells=np.array([np.median(bg[(bins==w).all(1)],axis=0) for w in np.unique(bins,axis=0)])
        X=design(cells)
        co=np.stack([least_squares(lambda x:X@x-y,[0.,0.,0.],loss='huber',f_scale=1).x for y in cells[:,2:5].T],axis=1)
        return v[:,2:5]-design(v)@co,co,len(bg),len(cells)
    adj,co,n,l=adjust(xy[ids[0]])
    save('background.json',dict(coeff=co.tolist(),n=n,cells=l))
    print('fit',n,l);allr=[];tr=[]
    for k in ids+neg+['18']:
        z=adj if k in ids else adjust(xy[k])[0]
        for r in [25,40,75,105]:
            i=tree.query_ball_point(xy[k],r)
            rec=dict(id=k,radius=r,n=len(i),supported=len(i)>=3)
            if i:
                vv=z[i];m=np.median(vv,axis=0)
                rec.update(rawE=np.median(v[i,2]),rawN=np.median(v[i,3]),E=m[0],N=m[1],abs2D=np.linalg.norm(m[:2]),west=np.mean(vv[:,0]<0),nmadE=np.median(abs(vv[:,0]-m[0]))*1.4826)
                if len(i)>=3:
                    loo=[np.median(np.delete(vv[:,0],j)) for j in range(len(i))]
                    rec.update(lo=min(loo),hi=max(loo))
                if r==105 and k in ids:
                    for j in i:tr.append(dict(id=k,track=j,distance=np.linalg.norm(v[j,:2]-xy[k]),east=v[j,0],north=v[j,1],adjE=z[j,0],adjN=z[j,1],rawE=v[j,2],rawN=v[j,3],r1=v[j,5],r2=v[j,6]))
            allr.append(rec)
    for r in [25,40,75,105]:
        far=[abs(q['E']) for q in allr if q['radius']==r and q['id'] in neg and q['supported']]
        print('q95',r,len(far),round(float(np.percentile(far,95)),3))
        for q in allr:
            if q['radius']!=r:continue
            q.update(nctrl=len(far),p95=np.percentile(far,95))
            if q['id'] in ids:print(q['id'],q['n'],*[round(q.get(x,0),2) for x in ['rawE','E','N','west','lo','hi']])
    table('GF7_stats.csv',allr);table('local_tracks.csv',tr)
if __name__=='__main__':main()


