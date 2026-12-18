from geo15 import *
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from collections import defaultdict
from optical15 import points
import rasterio
from rasterio.transform import from_origin
from rasterio.features import shapes
from shapely.geometry import mapping
lock()
def pool(name):
    a=defaultdict(list)
    for q in rows(D/name):a[q['id'],q['kind'],q['band']].append(q)
    return a
def stats(a,k,kind,band):
    t=a[k,kind,band]
    z=dict(count=len(t),pre=len(set(v['t1'] for v in t)),post=len(set(v['t2'] for v in t)))
    if t:
        b=np.array([[float(v['E']),float(v['N'])] for v in t])
        m=np.median(b,axis=0)
        z.update(E=m[0],N=m[1],scatter=np.median(np.linalg.norm(b-m,axis=1)),west=np.mean(b[:,0]<0))
        if k in ('18','1005','1007'):
            drop=[np.median([float(v['E']) for v in t if d not in (v['t1'],v['t2'])]) for d in set(v[j] for v in t for j in ('t1','t2')) if any(d not in (v['t1'],v['t2']) for v in t)]
            if drop:z.update(drop_min=min(drop),drop_max=max(drop))
    return z
def main():
    a=pool('field_s2.csv')
    xyz=np.array([[float(q[k]) for k in ('e','n','dE','dN','dZ')] for q in rows(S14/'field.csv')])
    xy=xyz[:,:2];tree=cKDTree(xy)
    far=xyz[sh.distance(sh.points(xy),exclude)>200]
    print('far',len(far))
    bins=np.floor(far[:,:2]/100)
    cells=np.array([np.median(far[(bins==v).all(1)],axis=0) for v in np.unique(bins,axis=0)])
    def design(xy):return np.column_stack((np.ones(len(xy)),xy/1000))
    X=design(cells[:,:2])
    co=np.stack([least_squares(lambda w:X@w-y,[0.,0.,0.],loss='huber',f_scale=1).x for y in cells[:,2:].T],axis=1)
    print(len(cells),co)
    adj=xyz[:,2:]-design(xy)@co
    table('four_view.csv',[dict(e=e,n=n,dE=dx,dN=dy,dZ=dz,adjE=t[0],adjN=t[1],adjZ=t[2]) for (e,n,dx,dy,dz),t in zip(xyz,adj)])
    res=[];targets=[]
    for k,e,n in points():
        if k.isdigit() and k not in ('18','1005','1007'):continue
        i=tree.query_ball_point([e,n],40)
        p=sh.Point(e,n)
        r=dict(id=k,e=e,n=n,inside=slide.covers(p),distance=slide.boundary.distance(p),tracks=len(i))
        if i:
            m=np.median(adj[i],axis=0)
            r.update(rawE=np.median(xyz[i,2]),gfE=m[0],gfN=m[1],gfZ=m[2],west=np.mean(adj[i,0]<0))
        for b in ('B04','B08'):
            for t in ('cross','null'):
                z=stats(a,k,t,b)
                r.update({b+t+j:v for j,v in z.items()})
                if i and 'E' in z:
                    v=np.array([z['E'],z['N']])
                    r[b+t+'cos']=m[:2]@v/max(1e-9,np.linalg.norm(m[:2])*np.linalg.norm(v))
        r['supported']=len(i)>=3 and all(r[b+'count']>=3 and min(r[b+'pre'],r[b+'post'])>=2 for b in ('B04cross','B08cross'))
        for c in (3,4,5):
            r['pass'+str(c)]=bool(r['supported'] and r['gfE']<=-c and r['west']>=2/3 and all(r[b+'E']<=-c and r[b+'cos']>=.7 for b in ('B04cross','B08cross')))
        (targets if k.isdigit() else res).append(r)
    out=dict(tracks=len(xyz),background_tracks=len(far),background_cells=len(cells),co=co.tolist(),support=sum(int(t['supported']) for t in res),gf=sum(t['tracks']>=3 for t in res))
    def mat(k):return np.array([r.get(k,np.nan) for r in res],dtype=float).reshape(42,42)
    geot=from_origin(E-840,N+840,40,40)
    for c in (3,4,5):
        mask=mat('pass'+str(c))
        lab,num=ndi.label(mask,np.ones((3,3)))
        units=np.bincount(lab.ravel())
        chosen=np.where((lab>0)&(units[lab]>=3),lab,0)
        out[str(c)]=dict(before=int(mask.sum()),after=int((chosen>0).sum()),components=sorted([int(i) for i in units[1:] if i>=3],reverse=True),outside=int(((chosen>0)&(mat('inside')==0)).sum()))
        if c==4:
            for r,l in zip(res,chosen.ravel()):r['component']=int(l)
            for r in targets:
                r['nearest_cell_m']=min([np.hypot(t['e']-r['e'],t['n']-r['n']) for t in res if t['component']],default=None)
            to=Transformer.from_crs(32648,4326,always_xy=True)
            polys=[dict(type='Feature',geometry=mapping(transform(to.transform,shape(v))),properties=dict(component=int(l),unit_m=40)) for v,l in shapes(chosen.astype('int32'),mask=chosen>0,transform=geot)]
            save('candidate_extent.geojson',dict(type='FeatureCollection',features=polys))
    keys=['tracks','gfE','gfN','gfZ','B04crossE','B04crossN','B08crossE','B08crossN','supported','component']
    with rasterio.open(D/'motion.tif','w',driver='GTiff',crs='EPSG:32648',transform=geot,width=42,height=42,count=len(keys),dtype='float32',nodata=np.nan) as dst:
        for j,k in enumerate(keys,1):
            dst.write(mat(k).astype('f4'),j);dst.set_band_description(j,k)
    for b in ('B04','B08'):
        null=[abs(t[b+'nullE']) for t in res if t[b+'nullcount']>=3]
        out[b]=dict(null_cells=len(null),null_absE_P95=np.percentile(null,95))
    print(out)
    table('grid.csv',res);table('targets.csv',targets)
    save('field.json',dict(out,targets=targets))
if __name__=='__main__':main()

