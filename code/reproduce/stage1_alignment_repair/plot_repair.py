import csv
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro_fonts import plot_font
import numpy as np

from geometry import read_json

def plot(work,out):
    r=read_json(work/"xy_metrics.json")
    old=r["v3"]
    new=r["affine"]
    e,n=new["common_fit_shift_E_N"]
    with (work/"repaired_tiepoints.csv").open(encoding="utf-8",newline="") as stream:
        points=list(csv.DictReader(stream))
    images=np.load(work/"ortho_evidence.npz")
    plt.rcParams.update({"font.family":plot_font(),
                         "axes.unicode_minus":False,"font.size":11})
    yy,xx=np.indices((1000,1000))
    chess=(xx//125+yy//125)%2==0
    ink="#17333d"
    dim="#516771"
    no_data="#377783"
    cmap=plt.get_cmap("gray").copy()
    cmap.set_bad(no_data)
    fig,axs=plt.subplots(2,4,figsize=(21,12.4),facecolor="#f7faf8")
    fig.subplots_adjust(left=.055,right=.976,top=.834,bottom=.092,wspace=.13,hspace=.26)
    fig.text(.052,.949,"高分七号 · 丹巴阿娘寨",color="#277f7f",fontsize=14,weight="bold")
    fig.text(.050,.892,"阶段一相机修复与跨期留出检验",color=ink,fontsize=33,weight="bold")
    fig.text(.973,.949,"固定 18 个跨期留出点  /  正射网格 1 m",ha="right",color=dim,fontsize=12)
    fig.text(.973,.906,f"拟合区共同平移（东、北） {e:+.2f}, {n:+.2f} m",
             ha="right",color=dim,fontsize=12)

    for row,(view,label) in enumerate((("BWD","后视"),("FWD","前视"))):
        v=new[view]
        before=old[view]["before_shift"]
        after=v["after_common_shift"]
        p=[] 
        for t in (1,2):
            origin=images[f"T{t}_{view}PAN_v3"]
            updated=images[f"T{t}_{view}PAN_repaired"]
            lo,hi=np.nanpercentile(origin,[2,98])
            p.append((np.clip((origin-lo)/(hi-lo),0,1),np.clip((updated-lo)/(hi-lo),0,1)))
        (a0,a1),(b0,b1)=p
        warp=cv2.warpAffine(a1,np.float32([[1,0,e],[0,1,-n]]),(1000,1000),
                            flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))
        products=[(a0,b0,f"{label} · 正式 v3",before),
                  (a1,b1,f"{label} · 相机修复后",v["before_shift"]),
                  (warp,b1,f"{label} · 再加共同平移",after)]
        for col,(left,right,title,stat) in enumerate(products):
            ax=axs[row,col]
            ax.imshow(np.where(chess,left,right),cmap=cmap,vmin=0,vmax=1,
                      extent=(0,1000,0,1000),origin="upper",interpolation="nearest")
            for mark in range(125,1000,125):
                ax.axvline(mark,color="#d9eeee",lw=.43,alpha=.43)
                ax.axhline(mark,color="#d9eeee",lw=.43,alpha=.43)
            ax.set_title(title,loc="left",pad=8,color=ink,fontsize=13,weight="bold")
            ax.text(.035,.962,f'留出 RMSE {stat["rmse"]:.1f} m',transform=ax.transAxes,va="top",
                    color="#fffdf2",fontsize=9.6,
                    bbox=dict(facecolor="#12282f",edgecolor="none",pad=4,alpha=.87))
            ax.plot([50,150],[44,44],c="white",lw=2.1)
            ax.text(100,65,"100 m",ha="center",c="white",fontsize=8.8,
                    bbox=dict(facecolor="black",alpha=.60,edgecolor="none",pad=2.2))
        ax=axs[row,3]
        ax.imshow(b1,cmap="gray",vmin=0,vmax=1,extent=(0,1000,0,1000),origin="upper",alpha=.63)
        ax.set_facecolor("#0d1b24")
        for mark in range(200,1000,200):
            ax.axvline(mark,c="#b7dad7",lw=.54,alpha=.58,ls="--")
            ax.axhline(mark,c="#b7dad7",lw=.54,alpha=.58,ls="--")
        s=[q for q in points if q["view"]==view and q["split"]=="holdout"]
        x,y,de,dn=[np.array([float(q[k]) for q in s]) for k in
                   ("affine_E2","affine_N2","affine_common_registered_dE","affine_common_registered_dN")]
        x-=raster_bounds[0]
        y-=raster_bounds[1]
        amp=5
        gold="#f4b849"
        ax.quiver(x,y,amp*de,amp*dn,color=gold,angles="xy",scale_units="xy",scale=1,
                  width=.0058,linewidth=.32,edgecolor="#121717",zorder=4)
        ax.scatter(x,y,s=19,facecolors="none",edgecolors="#c2fff1",linewidths=1,zorder=5)
        ax.set_title(f"{label} · 共同平移后矢量",loc="left",pad=8,color=ink,fontsize=13,weight="bold")
        ax.text(.035,.962,f'n = {after["n"]}   P95 {after["p95"]:.1f} m',
                transform=ax.transAxes,va="top",color="#fcfbef",fontsize=9.6,
                bbox=dict(facecolor="#12282f",edgecolor="none",pad=4,alpha=.87))
        ax.annotate("",xy=(170,70),xytext=(70,70),
                    arrowprops=dict(arrowstyle="-|>",color=gold,lw=2,shrinkA=0,shrinkB=0))
        ax.text(70,98,"残差 20 m（箭头 ×5）",color="#fcfbef",fontsize=9.0,
                bbox=dict(facecolor="#12282f",edgecolor="none",pad=3,alpha=.87))

    for row in range(2):
        for col in range(4):
            ax=axs[row,col]
            ax.set(xlim=(0,1000),ylim=(0,1000),aspect="equal",
                   xticks=[0,250,500,750,1000],yticks=[0,250,500,750,1000])
            ax.set_xlabel("向东 / m",color=dim,labelpad=3)
            ax.tick_params(colors=dim,labelsize=9,length=3,labelleft=col==0)
            if col==0:
                ax.set_ylabel("向北 / m",color=dim,labelpad=3)
            for side in ax.spines.values():
                side.set_color("#68878c")
                side.set_linewidth(.7)
    fig.text(.052,.047,"棋盘格从左上开始，T1 与 T2 逐格交替。各景沿用正式 v3 正射的 2–98% 灰度拉伸。蓝绿色为无数据。",color=dim,fontsize=10)
    fig.text(.052,.023,"空心圆定位修复后的 T2 留出点，箭头为 T2−T1 残差，虚线为 200 m 空间块。共同平移仅用于本图的水平试验。",color=dim,fontsize=10)
    fig.savefig(out/"stage1_repaired_acceptance.png",dpi=260,facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__=="__main__":
    work=Path(sys.argv[1])
    out=Path(sys.argv[2])
    raster_bounds=read_json(work/"pinhole_validation.json")["bounds_utm"]
    plot(work,out)
