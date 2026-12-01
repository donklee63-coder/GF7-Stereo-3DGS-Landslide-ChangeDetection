import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm,ListedColormap
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro_fonts import plot_font
import numpy as np

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def make(out):
    t=read(out/"all_trials.json")
    s=read(out/"experiment_summary.json")
    v=s["controls"]
    plt.rcParams.update({"font.family":plot_font(),
                         "axes.unicode_minus":False,"font.size":11})
    ink="#14343e"
    dim="#47616b"
    green="#187e78"
    bg="#f6faf7"
    amber="#ba632f"
    fig=plt.figure(figsize=(19,12.7),facecolor=bg)
    fig.text(.053,.951,"E15  ·  高分七号 T2  ·  固定 200,000 高斯",color=green,fontsize=14,weight="bold")
    fig.text(.050,.896,"受控合成检测限与抗误报",color=ink,fontsize=34,weight="bold")
    mdl=s["MDL"]["passes_registered_joint_mdl_m"]
    fig.text(.948,.948,"1 km²  /  40 m 半径  /  91 组",color=dim,ha="right",fontsize=12)
    fig.text(.948,.906,
             (f"已测试档位内 MDL {mdl:g} m" if mdl is not None else "未满足预注册 MDL 门槛"),
             color=ink,ha="right",fontsize=15,weight="bold")

    ax=fig.add_axes([.066,.543,.397,.279],facecolor="#fbfdfa")
    cases=["A_exact","A_noise","A_pose_noise","B1","B2","B3"]
    series=[]
    for k in cases:
        if k in v:
            series.append(v[k])
        else:
            a,b=v[k+"_global"],v[k+"_local"]
            series.append({attr:a[attr]+b[attr] for attr in ["raw_nonzero","nonzero","n"]})
    raw=np.array([a["raw_nonzero"]/a["n"]*100 for a in series])
    gated=np.array([a["nonzero"]/a["n"]*100 for a in series])
    xx=np.arange(len(series))
    ax.bar(xx-.10,raw,width=.35,color=amber,alpha=.77,label="仅按最低损失")
    ax.scatter(xx+.10,gated,marker="D",s=40,facecolor=green,edgecolor="white",linewidth=.8,
               zorder=5,clip_on=False,label="预注册判定")
    for i,(pct,row) in enumerate(zip(raw,series,strict=True)):
        ax.text(i-.10,max(3,pct+3),f'{row["raw_nonzero"]}/{row["n"]}',ha="center",color=ink,fontsize=9.3)
    ax.axhline(5,c="#6e7779",ls=":",lw=1.,alpha=.83)
    ax.text(5.40,7,"5% 门槛",ha="right",color=dim,fontsize=9)
    ax.set(ylim=(0,105),xlim=(-.5,5.5),ylabel="零变化误报率 / %",xticks=xx,
           xticklabels=["精确\n零场","A\n噪声","A\n微扰+噪声","B1\n轻","B2\n中","B3\n强"])
    ax.grid(axis="y",lw=.55,alpha=.27)
    ax.set_title("A / B   零变化时的误报",loc="left",fontsize=15,weight="bold",color=ink,pad=12)
    ax.legend(loc="upper right",frameon=False,fontsize=10)

    ax=fig.add_axes([.545,.560,.399,.246],facecolor="#fbfdfa")
    truth=sorted({r["truth_m"] for r in t if r["truth_m"]})
    sites=["L1","L2","L3"]
    z=np.array([[next(r["selected_m"] for r in t if r["truth_m"]==h and r["location"]==key) for h in truth] for key in sites])
    cmap=ListedColormap(["#346765","#77a99a","#b8d8c8","#f3f4e6","#f3d5ad","#df9f64","#b76a43"])
    norm=BoundaryNorm([-11,-7.5,-3.5,-.5,.5,3.5,7.5,11],cmap.N)
    ax.imshow(z,cmap=cmap,norm=norm,aspect="auto",interpolation="nearest")
    for i in range(3):
        for j in range(len(truth)):
            cur=z[i,j]
            ax.text(j,i,f"{cur:+g}" if cur else "0",ha="center",va="center",
                    fontsize=12,weight="bold",c="white" if abs(cur)==10 else ink)
            if abs(truth[j]) in (3.5,7.5):
                ax.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,fill=False,ec="#122a2c",lw=.9,ls="--"))
    ax.set_xticks(range(len(truth)),[f"{h:+g}" for h in truth])
    ax.set_yticks(range(3),sites)
    ax.set_xlabel("注入幅度 / m")
    ax.set_title("C / D   各位置选中的幅度（m）  ·  虚框 = 档位外",loc="left",fontsize=15,
                 weight="bold",color=ink,pad=10)

    a=fig.add_axes([.053,.095,.394,.363]);a.axis("off")
    b=fig.add_axes([.467,.095,.482,.363]);b.axis("off")
    a.text(0,1.033,"零变化明细",transform=a.transAxes,color=ink,fontsize=14,weight="bold")
    b.text(0,1.033,"非零真值明细（各档 × 3 位置）",transform=b.transAxes,color=ink,fontsize=14,weight="bold")
    def table(ax,labels,values,widths):
        tbl=ax.table(cellText=values,colLabels=labels,colWidths=widths,cellLoc="center",bbox=[0,0,1,1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.65)
        for (i,j),cell in tbl.get_celld().items():
            cell.set_edgecolor("#c1d4ce")
            cell.set_linewidth(.45)
            cell.set_facecolor("#dce9e3" if i==0 else ("#fbfdfa" if i%2==1 else "#eef5ef"))
            cell.get_text().set_color(ink)
            if i==0:cell.get_text().set_fontweight("bold")

    labels=["试验","最低损失误报","门槛后误报","门槛后 FPR"]
    left_labels=[("精确零场","A_exact"),("A 纯噪声","A_noise"),("A 视角微扰 + 噪声","A_pose_noise"),("A 扰动合计","A_total"),
                 ("B1 全局","B1_global"),("B1 局部","B1_local"),("B2 全局","B2_global"),("B2 局部","B2_local"),
                 ("B3 全局","B3_global"),("B3 局部","B3_local"),("B 合计","B_total")]
    vals=[]
    for label,key in left_labels:
        w=v[key]
        vals.append([label,f'{w["raw_nonzero"]}/{w["n"]}',f'{w["nonzero"]}/{w["n"]}',f'{w["rate"]:.0%}'])
    table(a,labels,vals,[.38,.205,.205,.21])
    right=[]
    for group in ["C","D"]:
        for h,x in s["signed_recovery"][group].items():
            center=x["center_error_median"]
            iq=x["median_iou"]
            ae=x["median_quantization_m_all"]
            gain=x["median_reported_gain"]
            right.append([f"{group}  {float(h):+g}",f'{x["nonzero"]}/{x["n"]}',f'{x["correct_sign"]}/{x["n"]}',
                          f'{center:.2f}' if center is not None else "—",
                          f'{iq:.3f}',f'{ae:.1f}',f'{1e5*gain:.2f}' if gain is not None else "—"])
    table(b,["真值 / m","检出","符号对","中心误差 / m","IoU","幅度误差 / m","损失改善 / 1e−5"],
          right,[.13,.092,.092,.17,.105,.176,.235])
    fig.text(.053,.067,"非零判定要求相对 0 m 候选的损失改善 >1e−6 且达到 2%。明细中的定位、IoU、幅度误差和损失改善为组内中位数。",
             color=dim,fontsize=10)
    fig.text(.053,.044,"B3 注入名义亮度偏移 ±0.025、对比度变化 ±5%。同一渲染器、三处位置，结论适用于本试验设置。",
             color=dim,fontsize=10)
    fig.text(.053,.023,"真实影像优先用稳定地物复核配准，再用独立视向和地形证据过滤季节辐射与局部高度假信号。",color=dim,fontsize=10)
    fig.savefig(out/"stage3_detection_limit_summary.png",dpi=282,facecolor=bg)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    make(a.out)
