from base20 import *
sys.path.insert(0,str(S14))
from native14 import scene,query
from bundle8 import tri
import cv2
import rasterio
from rasterio.transform import from_origin
def export(ims,span):
    with rasterio.open(D/'GF7_1m_4view.tif','w',driver='GTiff',width=span*2+1,height=span*2+1,count=4,dtype='uint16',crs='EPSG:32648',transform=from_origin(E-span-.5,N+span+.5,1,1),compress='deflate',predictor=2,nodata=0) as ds:
        for j,v in enumerate(ims):
            ds.write(v.astype('uint16'),j+1)
            ds.set_band_description(j+1,['20200321 FWD','20200321 BWD','20210110 FWD','20210110 BWD'][j])

def main():
    cv2.setNumThreads(2);sc=scene()
    span=1500;axis=np.arange(-span,span+1)
    ims=[]
    for j in range(4):
        img=np.zeros((len(axis),len(axis)),np.float32)
        for row in range(0,len(axis),96):
            e,n=np.meshgrid(axis,-axis[row:row+96]);h=sc.terrain(e,n)
            xy=sc.uv(j,e,n,h,'adjusted').astype('f4')
            img[row:row+len(e)]=cv2.remap(sc.images[j],xy,None,cv2.INTER_LINEAR)
        ims.append(img);print(j,flush=True)
    export(ims,span)
    def link(j,k,xy):
        x,y=np.rint(xy).astype(int)
        if min(x,y,2*span-x,2*span-y)<38:return
        a=query(ims[j],ims[k],x,y,12,24)
        if a is None or a[2]<.55 or a[3]<.04:return
        uv=xy+np.array(a[:2]);u,v=np.rint(uv).astype(int)
        if min(u,v,2*span-u,2*span-v)<38:return
        b=query(ims[k],ims[j],u,v,12,24)
        if b is None or b[2]<.55 or b[3]<.04 or np.linalg.norm(np.array(b[:2])+a[:2])>1.5:return
        return uv
    corners=cv2.goodFeaturesToTrack(ims[2],36000,.0001,12,blockSize=5)
    tracks=[]
    for x in corners[:,0]:
        y=link(2,3,x);u=link(2,0,x)
        if y is None or u is None:continue
        v=link(3,1,y);w=link(0,1,u)
        if v is None or w is None or np.linalg.norm(v-w)>2:continue
        tracks.append(np.stack((u,v,x,y)))
    xyz=np.array(tracks);E=xyz[:,:,0]-span;N=span-xyz[:,:,1];H=sc.terrain(E,N)
    obs=np.stack([sc.uv(j,E[:,j],N[:,j],H[:,j],'adjusted') for j in range(4)],axis=1)
    start=np.column_stack([E[:,2],N[:,2],H[:,2]])
    a,r1=tri(sc,start,obs,(0,1),'adjusted');b,r2=tri(sc,start,obs,(2,3),'adjusted')
    good=(r1<=1.5)&(r2<=1.5)
    g=np.load(next((R/'outputs').glob('stage4b*/prepared_ground.npz')))
    out=[]
    for t in np.where(good)[0]:
        de,dn,dz=b[t]-a[t];e,n=b[t,:2]
        inside=max(abs(e),abs(n))<500
        active=bool(g['reactivated_fig7'][int((500-n)*.512),int((500+e)*.512)]) if inside else None
        out.append(dict(e=e,n=n,dE=de,dN=dn,dZ=dz,r1=r1[t],r2=r2[t],active=active,**{f'v{j}_{c}':obs[t,j,k] for k,c in enumerate(['col','row']) for j in range(4)}))
    table('four_tracks.csv',out);print(len(corners),len(tracks),len(out))
    print('done')
if __name__=='__main__':main()

