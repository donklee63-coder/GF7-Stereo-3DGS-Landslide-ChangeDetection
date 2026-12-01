import os
import io
import re
import sys
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import rasterio
from affine import Affine
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.transform import from_bounds
from rasterio.enums import Resampling
from tifffile import TiffFile

out=Path(sys.argv[1])
mini=Path(os.environ.get("GF7_REPRO_ROOT", out.resolve().parents[1]))/"inputs/mini/s2_check"
bounds=json.loads((out/"window_coverage.json").read_text())["window_utm"]
crs="EPSG:32648"
tile_crs="EPSG:32647"
tr=from_bounds(*bounds,100,100)
base="https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/47/R/QQ/2020"
dates={"pre":"4/S2A_47RQQ_20200414_1_L2A", "post":"8/S2B_47RQQ_20200827_1_L2A"}


class RemoteFile(io.RawIOBase):
    def __init__(self,url):
        self.url=url
        self.pos=0
        self.buffer={}
        self.session=requests.Session()
        self.size=None
        self.fetch(0,32768)

    def fetch(self, offset, length):
        last=offset+length-1
        url=f"{self.url}?stage4b_range={offset}-{last}"
        with self.session.get(url,headers={"Range":f"bytes={offset}-{last}"},timeout=(5,16),stream=True) as result:
            if result.status_code!=206:
                raise IOError(f"HTTP {result.status_code} at {self.url}")
            match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",result.headers.get("Content-Range",""))
            if not match or int(match[1])!=offset:
                raise IOError("COG server returned wrong byte range")
            self.size=int(match[3])
            result_bytes=result.content
            if len(result_bytes)!=int(match[2])-offset+1:
                raise IOError("Incomplete byte range")
        self.buffer[offset]=result_bytes
        return result_bytes

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+offset
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b""
        start=self.pos
        self.pos+=n
        for offset,buf in self.buffer.items():
            i=start-offset
            if 0<=i and i+n<=len(buf):
                return buf[i:i+n]
        return self.fetch(start,n)


def band(job):
    date,b=job
    url=f"{base}/{dates[date]}/{b}.tif"
    remote=RemoteFile(url)
    with TiffFile(remote) as tif:
        page=tif.pages[0]
        scale=page.tags[33550].value
        tie=page.tags[33922].value
        assert tuple(tie[:3])==(0.,0.,0.)
        tile_aff=Affine(scale[0],0,tie[3],0,-scale[1],tie[4])
        geo=page.geotiff_tags
        assert geo["ProjectedCSTypeGeoKey"]==32647
        br=window_from_bounds(*transform_bounds(crs,tile_crs,*bounds),tile_aff)
        i0=int(np.floor(br.row_off))-2; j0=int(np.floor(br.col_off))-2
        i1=int(np.ceil(br.row_off+br.height))+2; j1=int(np.ceil(br.col_off+br.width))+2
        local=np.full((i1-i0,j1-j0),np.nan,np.float32)
        th,tw=page.tilelength,page.tilewidth
        tile_cols=(page.imagewidth+tw-1)//tw
        for i in range(i0//th,(i1-1)//th+1):
            for j in range(j0//tw,(j1-1)//tw+1):
                k=i*tile_cols+j
                remote.seek(page.dataoffsets[k])
                raw=remote.read(page.databytecounts[k])
                array=page.decode(raw,k)[0].squeeze().astype(np.float32)
                y0,y1=max(i*th,i0),min((i+1)*th,i1)
                x0,x1=max(j*tw,j0),min((j+1)*tw,j1)
                local[y0-i0:y1-i0,x0-j0:x1-j0]=array[y0-i*th:y1-i*th,x0-j*tw:x1-j*tw]
        local[local==0]=np.nan
        res=np.full((100,100),np.nan,np.float32)
        reproject(local,res,src_transform=tile_aff*Affine.translation(j0,i0),src_crs=tile_crs,src_nodata=np.nan,
            dst_transform=tr,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.nearest if b=="SCL" else Resampling.bilinear)
        print(date,b,scale[0],float(np.isfinite(res).mean()),flush=True)
        return date+"_"+b,res,dict(url=url,native_pixel_m=scale[0],remote_range_requests=len(remote.buffer))
jobs=[(d,b) for d in dates for b in ("B04","B08","SCL")]
info={}
try:
    with ThreadPoolExecutor(max_workers=6) as pool:
        data={}
        for key,arr,meta in pool.map(band,jobs):
            data[key]=arr
            info[key]=meta
    nd=[]
    for d in dates:
        red,nir,scl=[data[d+"_"+k] for k in ("B04","B08","SCL")]
        nd.append(np.where(np.isin(scl,[4,5]) & (red+nir>0),(nir-red)/(nir+red),np.nan))
    delta=nd[1]-nd[0]
    assert np.isfinite(delta).mean()>.05, "Too few cloud-screened cells"
    np.savez_compressed(out/"sentinel2_native_source_chips.npz",**data)
    source="public COG native 10 m optical bands, SCL 20 m restricted to class 4/5 in both epochs"
    resolution=10
except Exception as error:
    info["native_cog_error"]=f"{type(error).__name__}: {error}"
    fallback=np.load(mini/"nd40_post.npy")-np.load(mini/"nd40_pre.npy")
    a=Affine(*np.load(mini/"tr40.npy").ravel()[:6])
    delta=np.full((100,100),np.nan,np.float32)
    reproject(fallback,delta,src_transform=a,src_crs=tile_crs,src_nodata=np.nan,dst_transform=tr,dst_crs=crs,
        dst_nodata=np.nan,resampling=Resampling.nearest)
    source="40 m archived same-tile NDVI, nearest 10 m reporting grid, SCL unavailable"
    info["physical_cache"]=str(mini)
    resolution=40

with rasterio.open(out/"Sentinel2_NDVI_August_minus_April.tif","w",driver="GTiff",width=100,height=100,count=1,
                  crs=crs,transform=tr,dtype="float32",nodata=np.nan,compress="deflate") as f:
    f.write(delta.astype("float32"),1)
meta={"source":source,"effective_pixel_m":resolution,"Tpre":"2020-04-14","Tpost":"2020-08-27",
      "finite_fraction":float(np.isfinite(delta).mean()),"bands":info}
(out/"sentinel_provenance.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
print(meta,flush=True)

