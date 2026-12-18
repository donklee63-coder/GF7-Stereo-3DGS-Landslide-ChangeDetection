"""Physical RPC cameras; 5B reference-plane warp is available only as a named seed/baseline."""
from io8 import *
sys.path.insert(0,str(REPO))
import numpy as np,cv2,rasterio
from rasterio.windows import from_bounds
from scipy import ndimage
from pyproj import Transformer
from satellite_3dgs_reconstruct import ViewSpec,load_rpc_model
KEYS=("T1_FWDPAN","T1_BWDPAN","T2_FWDPAN","T2_BWDPAN")
class Scene:
    def __init__(self,images=False):
        self.b=read(B4/"camera_bundle_4b.json");self.aff=read(S5B/"affine_models.json")
        self.tr=Transformer.from_crs(32648,4326,always_xy=True)
        with rasterio.open(self.b["reference_dem"]) as ds:
            win=from_bounds(E0-2300,N0-2300,E0+2300,N0+2300,ds.transform).round_offsets().round_lengths()
            self.dt=ds.window_transform(win);self.da=ds.read(1,window=win,masked=True).astype("f4").filled(np.nan)
        self.meta=[self.b["views"][k] for k in KEYS]
        self.rpcs=[];self.images=[];self.crops=[];self.lows=[]
        for t in ("T1","T2"):
            if t=="T2":path=B4/"reconstruction/prepare/scene.json"
            else:path=None
            if path:
                self.t2crops=[v["source_crop_row_col_height_width"] for v in read(path)["views"]]
        for k,v in zip(KEYS,self.meta):
            raw,_=load_rpc_model(ViewSpec(k,Path(v["image"]),Path(v["source_rpc"]),v["format"],1,k[:2]))
            assert sha(v["source_rpc"])==v["rpc_sha256"]
            self.rpcs.append(raw)
            if images:
                assert sha(v["image"])==v["image_sha256"]
                with rasterio.open(v["image"]) as ds:self.images.append(ds.read(1))
        self.coeff=None
    def terrain(self,e,n):
        e,n=np.broadcast_arrays(np.asarray(e,float),np.asarray(n,float));shape=e.shape
        coords=np.array([((N0+n-self.dt.f)/self.dt.e-.5).reshape(-1),((E0+e-self.dt.c)/self.dt.a-.5).reshape(-1)])
        return ndimage.map_coordinates(self.da,coords,order=1,prefilter=False,mode="constant",cval=np.nan,output=np.float64).reshape(shape)
    def uv(self,j,e,n,h,mode="base"):
        e,n,h=np.broadcast_arrays(np.asarray(e,float),np.asarray(n,float),np.asarray(h,float))
        v=self.meta[j]
        if j<2 and mode in ("legacy","seed"):
            a=self.aff[("FWD","BWD")[j]]
            inv=np.linalg.inv(a["matrix"]);te,tn=a["translation_m"]
            x,y=inv[0,0]*(e-te)+inv[0,1]*(n-tn),inv[1,0]*(e-te)+inv[1,1]*(n-tn)
            if mode=="seed":
                tx,ty=v["terrain_lookup_shift_to_source_utm_m"];h=h-self.terrain(e,n)+self.terrain(x+tx,y+ty)
        else:x,y=e,n
        sx,sy=v["ground_shift_to_source_utm_m"][:2];lo,la=self.tr.transform(E0+x+sx,N0+y+sy)
        m=self.rpcs[j];ll=(lo-m.lon_off)/m.lon_scale;pp=(la-m.lat_off)/m.lat_scale;hh=(h-m.h_off)/m.h_scale
        l2=ll*ll;p2=pp*pp;h2=hh*hh
        def poly(c):
            return (c[0]+ll*(c[1]+ll*(c[7]+c[11]*ll)+pp*(c[4]+pp*c[12])+hh*(c[5]+hh*c[13]))+
                    pp*(c[2]+pp*(c[8]+pp*c[15])+hh*(c[6]+hh*c[16]))+
                    hh*(c[3]+hh*(c[9]+hh*c[19])+l2*c[17]+p2*c[18])+l2*pp*c[14]+pp*ll*hh*c[10])
        row=poly(m.line_num)/poly(m.line_den)*m.line_scale+m.line_off
        col=poly(m.samp_num)/poly(m.samp_den)*m.samp_scale+m.samp_off
        a=v["post_rpc_affine_6000px_col_row"]
        if a:col,row=a[0][0]*col+a[0][1]*row+a[0][2],a[1][0]*col+a[1][1]*row+a[1][2]
        uv=np.stack((col,row),axis=-1)
        if mode=="adjusted" and j<2:
            A=self.coeff[j];uv=uv+A[:,0]+((uv-3000.)/1500.)@A[:,1:].T
        return uv
    def sample(self,j,uv,arr=None):
        image=self.images[j] if arr is None else arr;xy=np.asarray(uv)
        coords=np.vstack((xy[...,1].ravel(),xy[...,0].ravel()))
        return ndimage.map_coordinates(image,coords,order=1,mode="constant",cval=0.,prefilter=False,output=np.float32).reshape(xy.shape[:-1])
    def rpc_test(self):
        x=np.array([-660.,550.]);y=np.array([780.,-390.]);h=self.terrain(x,y)
        for j,(m,v) in enumerate(zip(self.rpcs,self.meta)):
            sx,sy=v["ground_shift_to_source_utm_m"][:2];lon,lat=self.tr.transform(E0+x+sx,N0+y+sy)
            for dz in (-95,0,90):
                rr,cc=m.forward(lon,lat,h+dz);a=v["post_rpc_affine_6000px_col_row"]
                if a:cc,rr=a[0][0]*cc+a[0][1]*rr+a[0][2],a[1][0]*cc+a[1][1]*rr+a[1][2]
                np.testing.assert_allclose(self.uv(j,x,y,h+dz),np.stack((cc,rr),axis=-1),rtol=0,atol=1e-7)
def derivative(sc,j,world,mode):
    uv=sc.uv(j,*world.T,mode)
    dif=[]
    for i in range(3):
        step=np.zeros(3);step[i]=.2
        dif.append((sc.uv(j,*(world+step).T,mode)-sc.uv(j,*(world-step).T,mode))/.4)
    return uv,np.stack(dif,-1)
