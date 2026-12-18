"""Supplementary common features: T2F -> T2B, T1F -> T1B and both temporal edges."""
from native14 import *
from bundle8 import tri
def main():
    sc=scene();cv2.setNumThreads(1)
    g=dict(np.load(B/'prepared_ground.npz'));owner=np.load(S7/'block_ownership.npy')
    pack=[];stat=[]
    for p in sites():
        own=footprint(p,g,owner)
        axis=np.arange(-138,139)
        e,n=np.meshgrid(p['e']+axis,p['n']-axis)
        h=sc.terrain(e,n)
        valid=own[((500-n)*.512).astype(int).clip(0,511),((500+e)*.512).astype(int).clip(0,511)]&(abs(e)<500)&(abs(n)<500)
        ortho=[]
        for j in range(4):
            img=sc.uv(j,e,n,h,'adjusted')
            ortho.append(cv2.remap(sc.images[j],img.astype('f4'),None,cv2.INTER_LINEAR).astype('f4'))
        def link(j,k,xy):
            x,y=np.rint(xy).astype(int)
            a=query(ortho[j],ortho[k],x,y,12,24)
            if a is None or a[2]<.55 or a[3]<.04:return
            uv=xy+np.array(a[:2])
            b=query(ortho[k],ortho[j],*np.rint(uv).astype(int),12,24)
            if b is None or b[2]<.55 or b[3]<.04 or np.linalg.norm(np.array(b[:2])+a[:2])>1.5:return
            return uv
        corners=cv2.goodFeaturesToTrack(ortho[2],80,.001,6,mask=valid.astype('u1'),blockSize=5)
        tracks=[]
        for x in ([] if corners is None else corners[:,0]):
            y=link(2,3,x);u=link(2,0,x)
            if y is None or u is None:continue
            v=link(3,1,y);w=link(0,1,u)
            if v is None or w is None:continue
            cycle=np.linalg.norm(v-w)
            if cycle>2:continue
            tracks.append((np.stack((u,v,x,y)),cycle))
        q=dict(center=p['center_id'],block=p['stable_block'],corners=0 if corners is None else len(corners),closed=len(tracks),kept=0)
        if tracks:
            xyz=np.array([v for v,c in tracks])
            E=p['e']+xyz[:,:,0]-138;N=p['n']+138-xyz[:,:,1];H=sc.terrain(E,N)
            obs=np.stack([sc.uv(j,E[:,j],N[:,j],H[:,j],'adjusted') for j in range(4)],axis=1)
            start=np.column_stack([E[:,2],N[:,2],H[:,2]])
            a,r1=tri(sc,start,obs,(0,1),'adjusted');b,r2=tri(sc,start,obs,(2,3),'adjusted')
            res=obs[:,2:]-np.stack([sc.uv(j,*a.T,'adjusted') for j in [2,3]],axis=1)
            hs=sc.terrain(a[:,0],a[:,1]);ht=sc.terrain(b[:,0],b[:,1])
            slope=np.array([p['downhill_E'],p['downhill_N'],-math.tan(math.radians(p['slope_deg']))])
            ok=(r1<=1.5)&(r2<=1.5)
            values=[]
            for t,(points,cycle) in enumerate(tracks):
                de,dn,dz=b[t]-a[t];s=de*slope[0]+dn*slope[1]
                layer=dict(dE=de,dN=dn,dZ=dz,travel=s,cross=-de*slope[1]+dn*slope[0],slope_z_error=dz-s*slope[2],
                    height1=a[t,2]-hs[t],height2=b[t,2]-ht[t],F_col=res[t,0,0],F_row=res[t,0,1],B_col=res[t,1,0],B_row=res[t,1,1])
                pack.append(dict(center=p['center_id'],block=p['stable_block'],cycle_m=cycle,T1_rms=r1[t],T2_rms=r2[t],kept=ok[t],**layer,**{f'v{j}_{c}':obs[t,j,k] for k,c in enumerate(['col','row']) for j in range(4)}))
                if ok[t]:values.append(layer)
            q['kept']=len(values)
            if values:
                for k in values[0]:
                    arr=np.array([v[k] for v in values]);q[k]=np.median(arr)
                    if k in ('dE','dN','dZ'):q[k+'_nmad']=1.4826*np.median(abs(arr-q[k]))
        stat.append(q);print(p['center_id'],q['closed'],q['kept'],flush=True)
    if pack:table('four_tracks.csv',pack)
    table('four_summary.csv',stat)
if __name__=='__main__':main()
