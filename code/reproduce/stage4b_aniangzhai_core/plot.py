import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as colors
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro_fonts import plot_font
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from pyproj import Transformer


out=Path(sys.argv[1])
def read(s):
    return json.loads((out/s).read_text(encoding="utf-8"))

plt.rcParams["font.family"]=plot_font()
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["font.size"]=10
plt.rcParams["savefig.facecolor"]="#f5f7fb"

b=read("camera_bundle_4b.json")
ev=read("multisource_evidence.json")
checks=read("real_calibration_threshold.json")
scores=np.load(out/"multisource_plot_data.npz")
ground=np.load(out/"prepared_ground.npz")
e0,n0,_=b["local_utm_ellipsoid_origin_e_n_h"]
px,py=Transformer.from_crs(4326,b["crs"],always_xy=True).transform(102.024,30.979)
fig=plt.figure(figsize=(17,12.4))
bands=fig.add_gridspec(2,1,top=.858,bottom=.115,left=.047,right=.971,hspace=.23,height_ratios=[1.28,1.75])
top=bands[0].subgridspec(2,4,height_ratios=[1,.06],hspace=.23,wspace=.18)
low=bands[1].subgridspec(3,7,wspace=.12,hspace=.55)
ink="#16273e"; muted="#475974"
fig.text(.048,.962,"丹巴阿娘寨滑坡主体  |  高分七号双时相变化检测",fontsize=25,fontweight="bold",color=ink)
fig.text(.049,.926,"阶段 4B    •    T1 2020-03-21  →  T2 2021-01-10    •    1 km × 1 km    •    200,000 高斯 Static",fontsize=13,color=muted)
fig.text(.049,.898,"234 个有效中心   |   12 个超过稳定区红线   |   8 个同号候选斑块   |   0 个高程变化斑块获得独立确认",
         fontsize=12,color="#1d5061",fontweight="bold")
ext=[-500,500,-500,500]
risk="#f2a32c"
bg="#dfe7f0"
ground_ticks=np.linspace(-500+1000/1024,500-1000/1024,512)
def outline(ax,m,color,ls="-",width=.9,alpha=1.):
    ax.contour(ground_ticks,ground_ticks[::-1],m,[.5],colors=[color],linestyles=ls,linewidths=width,alpha=alpha)
def set_main(ax,ylabels):
    ax.set_facecolor(bg)
    ax.set_xlim(-500,500);ax.set_ylim(-500,500)
    ax.set_aspect("equal")
    ax.set_xticks([-400,0,400]);ax.set_yticks([-400,0,400])
    if not ylabels:ax.tick_params(labelleft=False)
    else: ax.set_ylabel("局部北向 / m",labelpad=1)
    ax.set_xlabel("局部东向 / m",labelpad=1)
    ax.tick_params(axis="both",labelsize=7.5,length=2,color=muted,pad=2)
    for spine in ax.spines.values():spine.set_color("#c2ccda")
def context(ax,slide_color):
    outline(ax,ground["reactivated_fig7"],slide_color,"--",1.10)
    outline(ax,ground["river_reach_approximation"],"#148294",":",.95)
    ax.plot(px-e0,py-n0,marker="*",ms=8,mec="white",mew=.5,mfc="#731c93",linestyle="")
maps=["前视 FWD 相对改善","后视 BWD 相对改善","双视向较小改善","高程下降／抬升候选"]
score_col=plt.colormaps["PuOr_r"].copy()
score_col.set_bad(bg)
# Scores for both views belong to the same winning nonzero hypothesis.
shared=colors.SymLogNorm(linthresh=.23,vmin=-12,vmax=12,base=10)
for j in range(3):
    ax=fig.add_subplot(top[0,j])
    m=ax.imshow(scores["scores"][j],cmap=score_col,norm=shared,extent=ext,interpolation="nearest")
    context(ax,"#5f5268")
    set_main(ax,j==0)
    ax.set_title(maps[j],fontweight="bold",color=ink,pad=6)
cax=fig.add_subplot(top[1,:3])
cb=fig.colorbar(m,cax=cax,orientation="horizontal",ticks=[-12,-2,-.23,0,.23,2,12],extend="both",format="%g")
cb.set_label("相对 0 m 的损失改善 / %（同一候选，两视分别计分；灰色为未评分）",labelpad=3)
cb.ax.tick_params(labelsize=8,length=2)
ax=fig.add_subplot(top[0,3])
relief=(ground["dem"]-np.nanmin(ground["dem"]))/np.ptp(ground["dem"])
ax.imshow(relief,cmap="Greys_r",extent=ext,vmin=-.2,vmax=1.2,alpha=.65)
positive="#bb3c12";negative="#1354a3"
context(ax,"#251a39")
outline(ax,ground["toe_fig7"],"#6b5220","-.",.9)
for g in ev["groups"]:
    peak=g["peak"]
    col=positive if peak["height_m"]>0 else negative
    for q in ev["screened"]:
        if q["center_id"] in g["center_ids"]:
            ax.add_patch(Circle((q["x"],q["y"]),40,facecolor=col,edgecolor=col,alpha=.18,lw=.7))
            ax.scatter(q["x"],q["y"],s=6,c=col,zorder=3)
    ax.scatter(peak["x"],peak["y"],marker="^" if peak["height_m"]>0 else "v",s=42,
               c=col,edgecolor="white",lw=.6,zorder=5)
for q in ev["top"]:
    ax.annotate(str(q["center_id"]),(q["x"],q["y"]),xytext=(8,4),textcoords="offset points",
                color=ink,fontsize=8,fontweight="bold",bbox=dict(fc="white",ec="none",alpha=.9,pad=1))
set_main(ax,False)
ax.set_title(maps[3],fontweight="bold",color=ink,pad=6)
legax=fig.add_subplot(top[1,3]);legax.axis("off")
data=[Line2D([0],[0],marker="v",color=negative,ls="",label="下降候选"),
      Line2D([0],[0],marker="^",color=positive,ls="",label="抬升候选"),
      Line2D([0],[0],marker="*",color="#731c93",ls="",label="文献点"),
      Line2D([0],[0],color="#251a39",ls="--",label="复活区图示"),
      Line2D([0],[0],color="#148294",ls=":",label="河段示意"),
      Line2D([0],[0],color="#6b5220",ls="-.",label="坡脚图示")]
legax.legend(handles=data,ncol=3,loc="upper center",frameon=False,fontsize=7.8,
            handletextpad=.25,columnspacing=.6,borderaxespad=-.5)

cols=[("T1 前视","T1_FWDPAN"),("T2 前视","T2_FWDPAN"),("T1 后视","T1_BWDPAN"),
      ("T2 后视","T2_BWDPAN"),("S4Net − 参考 DEM","S4Net"),
      ("ASP − 参考 DEM","ASP"),("Sentinel-2 ΔNDVI","NDVI")]
div_col=plt.colormaps["RdBu_r"].copy();div_col.set_bad("#dbe3ed")
vi_col=plt.colormaps["BrBG"].copy();vi_col.set_bad("#dbe3ed")
raw_col=plt.colormaps["gray"].copy();raw_col.set_bad("#dbe3ed")
for i,q in enumerate(ev["top"]):
    for j,(title,key) in enumerate(cols):
        a=fig.add_subplot(low[i,j]);a.set_facecolor(bg)
        arr=ground[key] if key in ground.files else scores[key]
        kw={"cmap":div_col,"vmin":-35,"vmax":35} if key in ("S4Net","ASP") else {}
        if key=="NDVI": kw={"cmap":vi_col,"vmin":-.6,"vmax":.6}
        if key.endswith("PAN"):
            mask=(abs(ground["e"]-q["x"])<=70)&(abs(ground["n"]-q["y"])<=70)&np.isfinite(arr)
            lo,hi=np.percentile(arr[mask],[3,97])
            kw={"cmap":raw_col,"vmin":lo,"vmax":hi}
        im=a.imshow(arr,extent=ext,interpolation="nearest",**kw)
        a.add_patch(Circle((q["x"],q["y"]),40,fill=False,lw=.8,ec="#fce46f",linestyle="--"))
        a.set_xlim(q["x"]-66,q["x"]+66);a.set_ylim(q["y"]-66,q["y"]+66);a.set_xticks([]);a.set_yticks([])
        if j==0:
            note=f'#{q["center_id"]}  {q["height_m"]:+d} m  |  {100*q["geom_score"]:.3f}%'
            major_boundary="复活区内" if q["inside_reactivated_proxy"] else "复活区外"
            a.text(.5,1.03,note,transform=a.transAxes,ha="center",va="bottom",fontsize=8.5,fontweight="bold",color=ink)
            a.text(.025,.022,major_boundary,transform=a.transAxes,ha="left",va="bottom",fontsize=6.8,
                   color="white",bbox=dict(fc="#152f43",ec="none",alpha=.86,pad=1.6))
        if i==0:
            a.text(.5,1.32,title,transform=a.transAxes,ha="center",va="bottom",fontsize=9.7,fontweight="bold",color=ink)
        if j>=4:
            v=q[key]["patch"]["median"] if key in ("S4Net","ASP") else q["ndvi"]["median"]
            label="无有效值" if v is None else f"{v:+.1f} m" if j<6 else f"{v:+.3f}"
            a.text(.975,.02,label,transform=a.transAxes,ha="right",va="bottom",fontsize=7.3,
                   color="white",bbox=dict(fc="#152f43",ec="none",alpha=.86,pad=1.5))
        if j==3:
            a.plot([q["x"]+17,q["x"]+57],[q["y"]-55,q["y"]-55],color="white",lw=2)
            a.text(q["x"]+37,q["y"]-50,"40 m",ha="center",fontsize=6.5,color="white")
        for spine in a.spines.values():spine.set_color("#c2ccda")
c1=fig.add_axes([.584,.098,.241,.012])
c2=fig.add_axes([.842,.098,.122,.012])
for c,cmap,lims,label in [(c1,div_col,(-35,35),"T2 DSM 相对参考 DEM / m"),
                         (c2,vi_col,(-.6,.6),"灾后 − 灾前 NDVI")]:
    ticks=[lims[0],0,lims[1]]
    cc=fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(*lims),cmap=cmap),cax=c,
                   orientation="horizontal",ticks=ticks,extend="both")
    cc.ax.tick_params(labelsize=7,length=2)
    cc.set_label(label,labelpad=2,fontsize=8)
fig.text(.05,.066,"黄圈为 40 m 候选支持范围。影像切片独立拉伸，仅用于纹理解读。DSM 比较使用同一参考 DEM；NDVI 比较日期为 2020-04-14 与 2020-08-27。",
         fontsize=9,color=muted)
fig.text(.05,.042,f"经验红线 {100*checks['relative_threshold']:.3f}%（2 个标定块，2 个留出块）。稳定点前视／后视平面 RMSE 为 32.16／10.03 m，候选高程仍受配准误差影响。",
         fontsize=9,color=ink,fontweight="bold")
fig.savefig(out/"stage4b_landslide_detection.png",dpi=320)
fig.savefig(out/"figure_preview.png",dpi=90)


