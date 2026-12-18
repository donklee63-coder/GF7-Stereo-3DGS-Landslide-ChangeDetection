"""Sensor-domain registration. Only T1 is resampled, native T2 is never downsampled."""
from base14 import *
from camera8 import Scene,derivative
from aggregate7 import footprint,load_tif
import cv2, numpy as np, math, rasterio
from rasterio.warp import reproject,Resampling
from scipy.spatial.transform import Rotation
lock()
def scene():
    sc=Scene(True);sc.rpc_test();sc.coeff=np.array(read(S9/'camera9.json')['coeff'])
    return sc
def query(a,b,x,y,r,search=20):
    # Match in T2 detector columns and rows. Native integer grid with subpixel peak.
    s=search;w=r+s
    temp=a[y-r:y+r+1,x-r:x+r+1]
    roi=b[y-w:y+w+1,x-w:x+w+1]
    if roi.shape!=(2*w+1,2*w+1) or temp.min()<=0 or temp.std()<1:return None
    mat=cv2.matchTemplate(roi,temp,cv2.TM_CCOEFF_NORMED)
    _,peak,_,(i,j)=cv2.minMaxLoc(mat)
    if min(i,j,2*s-i,2*s-j)<1:return None
    side=mat.copy();side[max(0,j-4):j+5,max(0,i-4):i+5]=-2
    def sub(l,t):return .5*(float(l)-float(t))/min(-1.e-8,float(l)+float(t)-2*peak)
    return (i-s+sub(mat[j,i-1],mat[j,i+1]),j-s+sub(mat[j-1,i],mat[j+1,i]),peak,peak-float(side.max()))
def pull(sc,p,j):
    x,y=p['e'],p['n'];base=np.array([[x,y,float(sc.terrain(x,y))]])
    uv,J=derivative(sc,j+2,base,'adjusted');A=np.linalg.inv(J[0,:,:2])
    u,v=np.rint(uv[0]).astype(int)
    size=237
    row,col=np.mgrid[v-size:v+size+1,u-size:u+size+1]
    target=np.stack((col,row),axis=-1);en=(target-uv[0])@A.T+[x,y]
    # Invert T2 RPC on the DEM; recompute height at every iteration.
    for _ in range(6):
        e,n=en[...,0],en[...,1];h=sc.terrain(e,n)
        diff=target-sc.uv(j+2,e,n,h,'adjusted')
        if _<5:en+=diff@A.T
    norm=np.linalg.norm(diff,axis=-1)
    src=sc.uv(j,e,n,h,'adjusted')
    a=cv2.remap(sc.images[j].astype('f4'),src.astype('f4'),None,cv2.INTER_LINEAR)
    a[norm>.05]=0
    b=sc.images[j+2][row,col].astype('f4')
    return a,b,e,n,norm,col,row
def measure(sc,p,j,own,g):
    a,b,e,n,err,col,row=pull(sc,p,j)
    i=((500-n)*.512).astype(int);k=((500+e)*.512).astype(int)
    inside=(i>=0)&(k>=0)&(i<512)&(k<512)
    i=i.clip(0,511);k=k.clip(0,511)
    d=np.hypot(e-p['e'],n-p['n'])
    regs={'owned':inside&own[i,k]&(d<=40),'ring':inside&(d>=65)&(d<=115)&g['clear'][i,k]&~g['visual_risk'][i,k]&~g['suspected'][i,k]}
    q=[];stat=[]
    for zone,mask in regs.items():
        yy,xx=np.where(mask&(row%7==0)&(col%7==0)&(err<=.05))
        for size in ([25,35] if zone=='owned' else [25]):
            vals=[];r=size//2
            for y,x in zip(yy,xx):
                start=query(a,b,x,y,r)
                if start is None:continue
                du,dv,peak,gap=start
                tx,ty=round(x+du),round(y+dv)
                back=query(b,a,tx,ty,r)
                if back is None:continue
                fb=math.hypot(du+back[0],dv+back[1])
                ok=min(peak,back[2])>=.55 and min(gap,back[3])>=.04 and fb<=1.5
                q.append(dict(center=p['center_id'],block=p['stable_block'],view=['F','B'][j],zone=zone,size=size,col=col[y,x],row=row[y,x],east=e[y,x],north=n[y,x],inverse=err[y,x],du=du,dv=dv,zncc=peak,gap=gap,back=back[2],back_gap=back[3],cycle=fb,kept=ok))
                if ok:vals.append([du,dv,peak,fb,e[y,x],n[y,x]])
            rec=dict(center=p['center_id'],block=p['stable_block'],view=['F','B'][j],zone=zone,size=size,planned=len(yy),kept=len(vals),qualified=len(vals)>=3)
            if vals:
                vv=np.array(vals);med=np.median(vv,axis=0);spread=np.linalg.norm(vv[:,:2]-med[:2],axis=1)
                rec.update(du=med[0],dv=med[1],norm=np.linalg.norm(med[:2]),zncc=med[2],cycle=med[3],radial_med=np.median(spread),radial_p90=np.percentile(spread,90),east=med[4],north=med[5])
            stat.append(rec)
    return q,stat
def heights(g):
    h=g['dem'];source=np.zeros(h.shape,np.uint8)
    src=D.parent/'outputs/gf7_t2_tieba_dsm_laz_v3_2026-11-24/T2_tieba_v3_s4net_dsm_source.tif'
    with rasterio.open(src) as ds,rasterio.open(B/'T2_S4Net_minus_reference_DEM.tif') as t:
        reproject(rasterio.band(ds,1),source,dst_transform=t.transform,dst_crs=t.crs,resampling=Resampling.nearest)
    return dict(ASP=load_tif(B/'T2_ASP_minus_reference_DEM.tif',512),S4=np.where(source==1,load_tif(B/'T2_S4Net_minus_reference_DEM.tif',512),np.nan),
        T1=load_tif(S8/'T1_physical_stereo_DSM.tif',512)-h,T2=load_tif(S7/'T2_stereo_DSM.tif',512)-h,DoD=load_tif(S8/'DoD_physical_T2_minus_T1.tif',512))
def pin(sc,p,own,g,j):
    x,y,h=[g[k][own].astype(float) for k in ('e','n','dem')]
    cfg=sc.b['views'][['T2_FWDPAN','T2_BWDPAN'][j]]
    pars=np.array(cfg['pinhole_full_source_params'])
    obj=np.stack((x,y,h-sc.b['local_utm_ellipsoid_origin_e_n_h'][2]),axis=1)
    a=obj@Rotation.from_rotvec(pars[4:7]).as_matrix().T+pars[7:]
    pix=a[:,:2]/a[:,2:]*pars[:2]+pars[2:4]
    delta=pix-sc.uv(j+2,x,y,h,'adjusted')
    return np.percentile(np.linalg.norm(delta,axis=1),95)
def run():
    cv2.setNumThreads(2)
    sc=scene();g=dict(np.load(B/'prepared_ground.npz'));owner=np.load(S7/'block_ownership.npy')
    h=heights(g);raw=[];stat=[];elev=[]
    for p in sites():
        own=footprint(p,g,owner)
        r=dict(center=p['center_id'],block=p['stable_block'],east=p['e'],north=p['n'],slope=p['slope_deg'],pixels=int(own.sum()))
        for k,a in h.items():
            v=a[own&np.isfinite(a)]
            r[k+'_n']=len(v);r[k+'_fraction']=len(v)/own.sum()
            if len(v):r[k]=np.median(v);r[k+'_nmad']=1.4826*np.median(abs(v-np.median(v)))
        for j in (0,1):
            r[['F_pin95','B_pin95'][j]]=pin(sc,p,own,g,j)
            q,s=measure(sc,p,j,own,g)
            raw+=q;stat+=s
            print(p['center_id'],j,[(t['planned'],t['kept']) for t in s],flush=True)
        elev.append(r)
    table('ties.csv',raw);table('residuals.csv',stat);table('heights.csv',elev)
if __name__=='__main__':run()

