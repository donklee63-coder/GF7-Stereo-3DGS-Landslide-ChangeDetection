"""Stage 9 figure: points denote sampled centers; DoD is available on 93/101."""
from common9 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
m=read(D/"metrics_9.json");fig,ax=plt.subplots(2,2,figsize=(12.4,9.1),layout="constrained")
c=["#247797","#c96925","#72668b"]
q=ax[0,0]
for i,(key,label) in enumerate([("old_holdout","旧留出"),("fresh","新增空间块")]):
    name="fresh_qc.csv" if i else "archive_qc.csv"
    rr=[a for a in rows(D/name) if a["role"]==("fresh" if i else "holdout") and a["kept"]=="True"]
    y=[float(a["post_dz_m"]) for a in rr];x=i+np.linspace(-.15,.15,len(y))
    q.scatter(x,y,s=18,color=c[i],alpha=.82)
    rm=m["geometry"][key]["after_QC"]["RMSE"];q.text(i,-10.3,f"RMSE {rm:.2f} m",ha="center",color=c[i],fontweight="bold")
q.axhline(0,c="#7b8490",lw=.7);q.set(xticks=[0,1],xticklabels=["旧留出（25 点）","新空间块（30 点）"],ylabel="单点 T1 − T2 高程差（m）",ylim=(-13,52),xlim=(-.6,1.6),title="A   双期射线质控后的空间留出误差")
q.annotate("新点 #14",xy=(1,47.22),xytext=(.48,40),arrowprops={"arrowstyle":"->","color":"#58606a"})
q=ax[0,1];x=np.arange(2)
for i,(v,l) in enumerate([([4,0],"阶段 7"),([1,3],"阶段 9（邻域过滤后）")]):
    bars=q.bar(x+(i-.5)*.32,v,.30,label=l,color=c[i]);q.bar_label(bars,fmt="%d/10",padding=3)
q.set(xticks=x,xticklabels=["纯竖直","顺坡"],ylim=(0,5.35),ylabel="发生误报的稳定块数",title="B   十个独立稳定块的误报");q.legend(frameon=False)
q=ax[1,0];t=rows(D/"truth.csv");dd=rows(D/"center_decisions.csv")
for i,p in enumerate(("61395","61760")):
    a=[v for v in dd if v["arm"]=="native" and v["parent"]==p and v["scenario"]!="observed"]
    vals=[(float(next(v["z"] for v in t if v["scenario"]==s["scenario"] and v["parent"]==p)),float(s["z"]),s["motion"]) for s in a]
    for x,y,mo in vals:q.scatter(x,y,s=85 if i else 120,marker=("o" if mo=="vertical" else "^"),facecolors="none" if not i else c[i],edgecolors=c[i],zorder=3)
q.plot([-12,12],[-12,12],lw=1,c="#8a939d",ls="--");q.set(xlim=(-12,12),ylim=(-12,12),xlabel="注入垂直分量（m）",ylabel="估计垂直分量（m）",title="C   真实 T2 注入幅度恢复")
q.legend(handles=[Line2D([],[],marker="o",ls="",color=c[0],mfc="none",label="A 位点"),Line2D([],[],marker="o",ls="",color=c[1],label="B 位点"),Line2D([],[],marker="^",ls="",color="#444",label="顺坡注入")],frameon=False,fontsize=8)
q=ax[1,1];over=rows(D/"comparators.csv");ids={int(s["parent"]) for s in dd if s["arm"]=="native" and s["role"]=="slide" and s["alert"]=="True" and s["motion"]=="downslope"}
for v in over:
    xy=float(v["e"]),float(v["n"]);val=v["DoD_median_m"]
    q.scatter(*xy,marker="s",s=18,c=[plt.cm.RdBu_r(Normalize(-8,8)(float(val)))] if val else ["#c9c9c9"],edgecolor="none")
    if int(v["center_id"]) in ids:q.scatter(*xy,s=74,facecolors="none",edgecolors="#19191a",lw=1)
    if v["optical_median"] and float(v["optical_median"])<=-.15:q.scatter(*xy,marker="x",s=45,color="#00834e")
q.set(aspect="equal",xlabel="局部东向（m）",ylabel="局部北向（m）",title="D   复活区 101 个中心与独立算法对照")
q.legend(handles=[Line2D([],[],marker="o",mfc="none",ls="",color="black",label="顺坡候选"),Line2D([],[],marker="x",ls="",color="#00834e",label="NDVI 下降"),Line2D([],[],marker="s",ls="",color="#c9c9c9",label="DoD 缺测")],loc="lower right",frameon=True,fontsize=7)
fig.colorbar(ScalarMappable(Normalize(-8,8),"RdBu_r"),ax=q,shrink=.75,label="T2 − T1 立体 DoD（m）",extend="both")
fig.suptitle("阿娘寨 GF-7 双时相验证  |  物理相机与 384 尺度 Census 融合",fontweight="bold",fontsize=16)
fig.savefig(D/"stage9_final_synthesis.png",dpi=225)
