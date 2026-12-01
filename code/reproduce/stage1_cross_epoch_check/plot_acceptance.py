import os
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro_fonts import plot_font
import numpy as np

root=Path(os.environ.get("GF7_STAGE1A_OUT", Path.cwd()))
data=np.load(root/"orthos.npz")
m=json.loads((root/"metrics.json").read_text(encoding="utf-8"))
with (root/"stable_tiepoints.csv").open(encoding="utf-8",newline="") as f:
    points=list(csv.DictReader(f))

plt.rcParams.update({"font.family":plot_font(),
                     "axes.unicode_minus":False,"font.size":10})
x,y=np.meshgrid(np.arange(1000),np.arange(1000))
checker=((x//125+y//125)%2==0)
background="#0d1b24"
ink="#17333d"
accent="#f4b849"
dim="#516771"
cmap=plt.get_cmap("gray").copy()
cmap.set_bad("#377783")

def display(im):
    lo,hi=np.nanpercentile(im,[2,98])
    return np.clip((im-lo)/(hi-lo),0,1)

def frame(ax, is_left):
    ax.set(xlim=(0,1000),ylim=(0,1000),aspect="equal",
           xticks=[0,250,500,750,1000],yticks=[0,250,500,750,1000])
    ax.tick_params(colors=dim,labelsize=9,length=3)
    ax.set_xlabel("向东 / m",color=dim,labelpad=3)
    if is_left:
        ax.set_ylabel("向北 / m",color=dim,labelpad=2)
    else:
        ax.tick_params(labelleft=False)
    for side in ax.spines.values():
        side.set_color("#68848b")
        side.set_linewidth(.7)

def bar(ax, color="#fafbf5"):
    ax.plot([45,145],[45,45],color=color,lw=2.5,solid_capstyle="butt")
    ax.text(95,65,"100 m",ha="center",va="bottom",color=color,
            fontsize=9,bbox=dict(facecolor="#000000",alpha=.62,pad=2,edgecolor="none"))

fig,axs=plt.subplots(2,3,figsize=(16.5,12.5),facecolor="#f7faf8")
fig.subplots_adjust(left=.065,right=.969,top=.851,bottom=.087,wspace=.16,hspace=.28)
fig.text(.064,.948,"高分七号 · 丹巴阿娘寨",fontsize=13,color="#277f7f",weight="bold")
fig.text(.061,.890,"跨期稳定点留出验收",fontsize=31,color=ink,weight="bold")
fig.text(.965,.947,"2020-03-21 / 2021-01-10",ha="right",color=dim,fontsize=12)
fig.text(.965,.908,"正式 v3 固定针孔投影   ·   1 m 网格",ha="right",color=dim,fontsize=12)
for row,(view,label,scale,key) in enumerate((("BWD","后视",5,15),("FWD","前视",2,50))):
    v=m["horizontal"][view]["pinhole"]
    e,n=v["add_to_T1_E_N"]
    a=display(data[f"T1_{view}PAN_pinhole"])
    b=display(data[f"T2_{view}PAN_pinhole"])
    shifted=cv2.warpAffine(a,np.float32([[1,0,e],[0,1,-n]]),(1000,1000),
                           flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,
                           borderValue=float("nan"))
    for col,(left,caption) in enumerate(((a,"改正前棋盘格"),(shifted,"改正后棋盘格"))):
        ax=axs[row,col]
        ax.imshow(np.where(checker,left,b),cmap=cmap,vmin=0,vmax=1,
                  extent=(0,1000,0,1000),origin="upper",interpolation="nearest")
        for d in range(125,1000,125):
            ax.axvline(d,color="#dfeae7",lw=.38,alpha=.42)
            ax.axhline(d,color="#dfeae7",lw=.38,alpha=.42)
        ax.set_title(f"{label} · {caption}",loc="left",fontsize=13,color=ink,weight="bold",pad=8)
        frame(ax,col==0)
        bar(ax)
    ax=axs[row,2]
    ax.imshow(b,cmap="gray",vmin=0,vmax=1,extent=(0,1000,0,1000),origin="upper",alpha=.61)
    ax.set_facecolor(background)
    for p in range(200,1000,200):
        ax.axvline(p,c="#b3d9d7",lw=.58,alpha=.7,ls="--")
        ax.axhline(p,c="#b3d9d7",lw=.58,alpha=.7,ls="--")
    subset=[p for p in points if p["view"]==view and p["split"]=="holdout"]
    xx,yy,ee,nn=(np.array([float(p[k]) for p in subset]) for k in
                 ("x2","y2","corrected_pinhole_E","corrected_pinhole_N"))
    xx+=.5
    yy=999.5-yy
    ax.quiver(xx,yy,scale*ee,scale*nn,angles="xy",scale_units="xy",scale=1,
              color=accent,edgecolor="#171818",linewidth=.32,width=.0057,
              zorder=4,headwidth=3.6,headlength=5.5,headaxislength=4.5)
    ax.scatter(xx,yy,s=17,facecolors="none",edgecolors="#c3fff0",lw=.9,zorder=5)
    zz=v["holdout_after"]
    ax.set_title(f"{label} · 改正后留出残差",loc="left",fontsize=13,color=ink,weight="bold",pad=8)
    ax.text(.03,.97,f'n = {zz["n"]}   RMSE {zz["rmse"]:.1f} m   P95 {zz["p95"]:.1f} m',
            transform=ax.transAxes,color="#f8fff9",fontsize=9.7,va="top",
            bbox=dict(facecolor="#102127",edgecolor="none",pad=5,alpha=.86))
    ax.annotate("",xy=(70+scale*key,88),xytext=(70,88),
                arrowprops=dict(arrowstyle="-|>",color=accent,lw=1.9,shrinkA=0,shrinkB=0))
    ax.text(70,106,f"残差 {key} m（箭头 ×{scale}）",color="#fcf7eb",fontsize=9,
            bbox=dict(facecolor="#102127",edgecolor="none",pad=3,alpha=.86))
    frame(ax,False)

fig.text(.065,.046,"棋盘格从左上开始，T1 与 T2 逐格交替。各期统一使用各自全图 2–98% 灰度拉伸，蓝绿色为平移后无数据。",color=dim,fontsize=10)
fig.text(.065,.024,"空心圆为 T2 留出点。箭头指向 T2−T1 改正后的残差方向。虚线为 200 m 空间分块。",color=dim,fontsize=10)
fig.savefig(root/"stage1_cross_epoch_acceptance.png",dpi=285,facecolor=fig.get_facecolor())
plt.close(fig)
