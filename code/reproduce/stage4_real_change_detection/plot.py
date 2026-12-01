import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,ListedColormap
from matplotlib.patches import Circle,Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro_fonts import plot_font

o=Path(sys.argv[1])
def load(name):return json.loads((o/name).read_text(encoding="utf-8-sig"))
res=load("search_results.json")
c=load("real_calibration_threshold.json")
ev=load("multisource_evidence.json")
a=np.load(o/"prepared_ground.npz")
d=np.load(o/"multisource_plot_data.npz")
plt.rcParams.update({"font.family":plot_font(),"axes.unicode_minus":False,"font.size":10.5})
bg="#f6f9f6"; ink="#103641"; muted="#47646a"; teal="#187971"; rust="#a44c30"
cc=res["centers"]; items=ev["top"]
values=np.array([100*k["min_relative_gain"] for k in cc])
xx,yy=(np.array([k[q] for k in cc]) for q in ["east_local_m","north_local_m"])
extent=(-500,500,-500,500)
ndplot=np.ma.masked_invalid(d["Sentinel_NDVI"])
tau=100*c["relative_threshold"]
sc=plt.get_cmap("RdBu_r").copy(); sc.set_bad("#d2dbd7")
gray=plt.get_cmap("gray").copy();gray.set_bad("#d2dbd7")
normal=TwoSlopeNorm(vmin=-25,vcenter=0,vmax=25)
ndnorm=TwoSlopeNorm(vmin=-.45,vcenter=0,vmax=.45)
def context(ax,tag):
    ax.set_title(tag,loc="left",fontsize=15,weight="bold",color=ink,pad=8)
    ax.set(xlim=(-500,500),ylim=(-500,500),xlabel="局部东向 / m",ylabel="北向 / m",
           xticks=[-500,-250,0,250,500],yticks=[-500,-250,0,250,500])
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)
    ax.imshow(a["clear"],extent=extent,origin="upper",cmap=ListedColormap(["#e5eae6","#cce3d9"]),alpha=.78,interpolation="nearest")
def style(ax,title):
    ax.set_title(title,loc="left",fontsize=11.5,weight="bold",color=ink,pad=5)
    ax.set_facecolor("#dce4df")
    ax.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
def chips(fig,grid,i,sub,items):
    keys=[("T1_FWDPAN","T1 前视"),("T2_FWDPAN","T2 前视"),("T1_BWDPAN","T1 后视"),("T2_BWDPAN","T2 后视")]
    for j,q in enumerate(items):
        xx=q["east_local_m"]; yy=q["north_local_m"]
        limits=(xx-72,xx+72,yy-72,yy+72)
        floor=q["topographic"]["S4Net"]["ring_median_m"]
        for k in range(6):
            ax=fig.add_subplot(grid[i+j,k])
            if k<4:
                key,title=keys[k]
                r=a[key]
                lo,hi=np.nanpercentile(r,[2,98])
                ax.imshow(r,extent=extent,origin="upper",vmin=lo,vmax=hi,cmap=gray,interpolation="nearest")
            elif k==4:
                title="T2 DSM−参考 / m"
                ax.imshow(d["S4Net_dh"]-(floor or 0),extent=extent,origin="upper",norm=normal,
                          cmap=sc,interpolation="nearest")
            else:
                title="Sentinel-2 ΔNDVI"
                ax.imshow(ndplot,extent=extent,origin="upper",norm=ndnorm,cmap=sc,interpolation="nearest")
            style(ax,title if j==0 else "")
            ax.set(xlim=limits[:2],ylim=limits[2:])
            ax.add_patch(Circle((xx,yy),40,fill=False,edgecolor="#ffce65",lw=1.4,ls="--"))
            if k==0:
                ax.text(.04,.05,f'Top {q["rank"]} · {q["height_m"]:+g} m',transform=ax.transAxes,fontsize=9.3,color="white",
                    bbox=dict(facecolor="#253737",alpha=.87,pad=3,edgecolor="none"))
            if k==4:
                z=q["topographic"]["S4Net"]["ring_adjusted_m"]
                ax.text(.04,.05,f'{z:+.2f} m' if z is not None else "缺测",transform=ax.transAxes,
                         color="white",fontsize=8.7,bbox=dict(facecolor="#193036",alpha=.87,pad=2.5,edgecolor="none"))
            if k==5:
                z=q["topographic"]["sentinel"]["patch_median"]
                ax.text(.04,.05,f'{z:+.2f}' if z is not None else "缺测",transform=ax.transAxes,
                         color="white",fontsize=8.7,bbox=dict(facecolor="#193036",alpha=.87,pad=2.5,edgecolor="none"))
def main():
    fig=plt.figure(figsize=(21,14),facecolor=bg)
    top=fig.add_gridspec(1,3,left=.065,right=.953,bottom=.579,top=.853,wspace=.35)
    fig.text(.054,.950,"高分七号  ·  丹巴阿娘寨  ·  真实双时相",color=teal,fontsize=14,weight="bold")
    fig.text(.051,.902,"高程变化候选与多源核查",color=ink,fontsize=35,weight="bold")
    fig.text(.952,.949,"T1 2020-03-21  →  T2 2021-01-10",ha="right",color=muted,fontsize=13)
    fig.text(.952,.905,f"{len(cc)} 个实测中心   /   {ev['confirmed_patches']} 个高置信高程斑块",ha="right",color=ink,fontsize=15,weight="bold")
    ax=fig.add_subplot(top[0,0]);context(ax,"A  全区候选双视向得分")
    h=ax.scatter(xx,yy,c=values,cmap=sc,marker="s",s=20,norm=TwoSlopeNorm(vmin=min(-3,values.min()),vcenter=0,vmax=max(1.25,values.max())),
                 edgecolor="#697c77",lw=.23,zorder=3)
    bar=fig.colorbar(h,ax=ax,fraction=.047,pad=.035);bar.set_label("较弱视向的相对改善 / %",fontsize=8.7)
    for q in items:
        ax.text(q["east_local_m"]+15,q["north_local_m"]+13,str(q["rank"]),color=ink,fontsize=8,weight="bold",zorder=5)
    ax=fig.add_subplot(top[0,1]);context(ax,"B  高置信分布与未确认候选")
    ax.contour(a["e"],a["n"],a["suspected"],levels=[.5],colors=["#968268"],linestyles=":",linewidths=.7)
    for q in items:
        x,y=q["east_local_m"],q["north_local_m"]
        ax.add_patch(Circle((x,y),40,fill=False,lw=1.25,ec=rust,ls="--"))
        ax.text(x,y,str(q["rank"]),ha="center",va="center",fontsize=10,color=rust,weight="bold")
    ax.text(.97,.95,"实线高置信斑块 0\n虚圈为诊断候选",ha="right",va="top",transform=ax.transAxes,
            color=ink,fontsize=9.4,bbox=dict(facecolor=bg,edgecolor="none",alpha=.9,pad=3))
    ax=fig.add_subplot(top[0,2])
    ax.set_title("C  稳定区与疑似变化区得分",loc="left",fontsize=15,weight="bold",color=ink,pad=8)
    stacks=[
        [100*q["min_relative_gain"] for q in res["control_block_maxima"] if q["role"]=="calibration"],
        [100*q["min_relative_gain"] for q in res["control_block_maxima"] if q["role"]=="heldout_check"],
        [100*q["min_relative_gain"] for q in cc if q["inside_weak_suspected"]],
        values.tolist()]
    for idx,s in enumerate(stacks):
        shift=np.linspace(-.14,.14,len(s)) if len(s)>1 else [0]*len(s)
        ax.scatter(idx+np.array(shift),s,marker=["D","s","o","."][idx],s=[42,43,37,14][idx],
                   color=[rust,teal,"#81835e","#476872"][idx],alpha=.84)
    ax.axhline(tau,c=rust,lw=1.2,ls="--")
    ax.text(3.4,tau+.6,f"真实红线 {tau:.2f}%",ha="right",color=rust,fontsize=9.2)
    ax.axhline(0,color="#989f9a",lw=.7)
    ax.set_xticks(range(4),[f"{n}\n{len(t)}" for n,t in zip(["稳定标定块","稳定复核块","视觉疑似区","全区中心"],stacks)])
    ax.set(ylabel="相对改善 / %",xlim=(-.4,3.45));ax.grid(axis="y",alpha=.24,lw=.6)
    ax.text(.04,.045,"历史视觉疑似标签无高程真值",transform=ax.transAxes,color=muted,fontsize=8.8)
    fig.text(.058,.527,"D  两个排名靠前的未确认斑块",fontsize=16,color=ink,weight="bold")
    grid=fig.add_gridspec(2,6,left=.06,right=.955,top=.487,bottom=.105,wspace=.08,hspace=.095)
    chips(fig,grid,0,None,items[:2])
    fig.text(.060,.067,"金色虚圈为 40 m 名义斑块。高程切片减去局部外环中位差，色标为 −25 至 +25 m。Sentinel-2 为 2020 年 8 月减 4 月 NDVI，色标为 −0.45 至 +0.45。",
             color=muted,fontsize=10)
    fig.text(.060,.039,"公开研究阿娘寨代表点位于本窗西南侧，距窗口最近边界约 431 m。代表点不能替代滑坡范围。得分低于红线不表示地表没有发生变化。",
             color=muted,fontsize=10)
    fig.savefig(o/"stage4_real_change_validation.png",dpi=265,facecolor=bg)
    plt.close(fig)
    fig=plt.figure(figsize=(17,15),facecolor=bg)
    fig.text(.053,.967,"五个未确认候选 · 分视向与多源切片",color=ink,fontsize=25,weight="bold")
    fig.text(.054,.938,"同一 40 m 名义斑块，S4Net 高差为斑块相对于局部外环的对照。",color=muted,fontsize=10)
    grid=fig.add_gridspec(5,6,left=.055,right=.948,top=.902,bottom=.035,wspace=.072,hspace=.074)
    chips(fig,grid,0,None,items)
    fig.savefig(o/"all_top_candidate_slices.png",dpi=210,facecolor=bg)
    plt.close(fig)
if __name__=="__main__":main()

