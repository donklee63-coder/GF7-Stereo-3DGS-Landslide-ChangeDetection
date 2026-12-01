import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro_fonts import plot_font
import numpy as np
from PIL import Image

from aligned_bundle import read_json

MODES=["static","dynamic"]

def make(out):
    r=read_json(out/"stage2_metrics.json")
    fig_data=np.load(out/"figure_evidence.npz")
    root=out/"reconstruction"
    plt.rcParams.update({"font.family":plot_font(),
                         "axes.unicode_minus":False,"font.size":11})
    ink="#15333d"
    dim="#4e656c"
    tint="#177d79"
    bg="#f5faf8"
    fig=plt.figure(figsize=(18,12.2),facecolor=bg)
    gs=fig.add_gridspec(2,3,left=.058,right=.958,top=.844,bottom=.241,wspace=.19,hspace=.23,
                       height_ratios=(.55,1))
    fig.text(.056,.950,"高分七号 T2  ·  丹巴阿娘寨",fontsize=13.5,color=tint,weight="bold")
    fig.text(.053,.895,"单期 3DGS 几何与渲染权衡",fontsize=33,color=ink,weight="bold")
    fig.text(.957,.949,"1 km²  /  512 × 512 高程网格",ha="right",fontsize=12,color=dim)
    fig.text(.957,.907,"同一相机、初始高斯和训练步数",ha="right",fontsize=12,color=dim)

    selected={}
    for i in range(2):
        compare0=np.array(Image.open(root/"static"/f"view{i}_comparison.png").convert("RGB"))
        compare1=np.array(Image.open(root/"dynamic"/f"view{i}_comparison.png").convert("RGB"))
        mask0=np.array(Image.open(root/"static"/f"view{i}_mask.png"))>0
        mask1=np.array(Image.open(root/"dynamic"/f"view{i}_mask.png"))>0
        h,w=mask0.shape
        np.testing.assert_array_equal(mask0,mask1)
        np.testing.assert_array_equal(compare0[:,:w],compare1[:,:w])
        patches=[compare0[:,:w],compare0[:,w+8:w*2+8],compare1[:,w+8:w*2+8]]
        selected[i]=[np.where(mask0[...,None],patch,[52,73,77]).astype(np.uint8) for patch in patches]
    titles=["原始训练影像","Static 渲染","Dynamic 渲染"]
    for col,title in enumerate(titles):
        ax=fig.add_subplot(gs[0,col])
        a,b=[selected[i][col] for i in [0,1]]
        gutter=np.full((a.shape[0],8,3),245,dtype=np.uint8)
        ax.imshow(np.hstack((a,gutter,b)),interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title,loc="left",fontsize=15,color=ink,weight="bold",pad=9)
        for x,tag in [(0.025,"前视 FWD"),(.53,"后视 BWD")]:
            ax.text(x,.06,tag,transform=ax.transAxes,color="white",fontsize=9.5,
                    bbox=dict(facecolor="#12282f",alpha=.86,pad=3,edgecolor="none"))

    static,dynamic,ref=(fig_data[k] for k in ["static","dynamic","reference"])
    norm=Normalize(min(np.nanmin(static),np.nanmin(dynamic)),max(np.nanmax(static),np.nanmax(dynamic)))
    cmap=plt.get_cmap("terrain").copy()
    cmap.set_bad("#cedbd6")
    p=r["model_grid_pixel_m"]
    pr=r["profile"]
    rr,cc,L=pr["row"],pr["start_col"],pr["n_cells"]
    prof=np.s_[rr,cc:cc+L]
    east=(np.arange(L)+cc+.5)*p
    north=1000-(rr+.5)*p
    map_axes=[]
    for col,(model,h) in enumerate(zip(MODES,[static,dynamic],strict=True)):
        ax=fig.add_subplot(gs[1,col])
        im=ax.imshow(h,extent=(0,1000,0,1000),origin="upper",norm=norm,cmap=cmap,interpolation="nearest")
        map_axes.append(ax)
        ax.set_title(f"{model.capitalize()} 椭球高",loc="left",fontsize=15,color=ink,weight="bold",pad=7)
        ax.plot(east[[0,-1]],[north,north],c="#351819",lw=2.4)
        ax.plot(east[[0,-1]],[north,north],c="#ffdd68",lw=1.4,ls="--")
        ax.text(east[0]-10,north+32,"A",ha="right",color="#ffefbd",fontsize=10.5,weight="bold",
                bbox=dict(facecolor="#421d22",pad=1.7,edgecolor="none"))
        ax.text(east[-1]+13,north+32,"A′",ha="left",color="#ffefbd",fontsize=10.5,weight="bold",
                bbox=dict(facecolor="#421d22",pad=1.7,edgecolor="none"))
        ax.set(xlabel="向东 / m",ylabel="向北 / m",xticks=[0,250,500,750,1000],yticks=[0,250,500,750,1000],
               xlim=(0,1000),ylim=(0,1000))
        ax.tick_params(colors=dim,labelsize=9)
        ax.xaxis.label.set_color(dim)
        ax.yaxis.label.set_color(dim)
        ax.text(.035,.965,f'实际占格 {r["rendering"][model]["occupancy"]:.1%}',transform=ax.transAxes,
                color="#fff9e8",fontsize=9.2,va="top",bbox=dict(facecolor="#12282f",edgecolor="none",alpha=.84,pad=4))
    cax=fig.add_axes([.5965,.355,.009,.183])
    cb=fig.colorbar(im,cax=cax)
    cb.ax.tick_params(labelsize=8,color=dim,labelcolor=dim)
    cb.ax.set_title("m",fontsize=9,color=dim,pad=4)

    ax=fig.add_subplot(gs[1,2])
    ax.set_title("A–A′ 高程残差剖面",loc="left",fontsize=15,color=ink,weight="bold",pad=7)
    mask=fig_data["base"][prof]
    distances=east-east[0]
    steep=(fig_data["slope"][prof]>=35)&(fig_data["texture"][prof]<=r["low_texture_threshold"])
    for i,ok in enumerate(steep):
        if ok:
            ax.axvspan(distances[i]-p/2,distances[i]+p/2,color="#edb753",alpha=.18,lw=0)
    rival=[np.where(mask,h[prof]-ref[prof],np.nan) for h in [static,dynamic]]
    ax.axhline(0,color="#8c999a",lw=.8)
    ax.plot(distances,rival[0],label="Static",color="#036e6c",lw=1.35,marker="o",ms=2.5)
    ax.plot(distances,rival[1],label="Dynamic",color="#ad482d",lw=1.12,ls="--",marker="^",ms=2.7)
    ax.set(xlim=(0,distances[-1]),xlabel="沿剖面向东 / m",ylabel="高程 − 参考 DEM / m")
    ax.legend(loc="upper left",frameon=False,fontsize=10)
    ax.grid(axis="y",alpha=.28)
    ax.set_facecolor("#fcfdf8")
    ax.tick_params(labelsize=9,color=dim,labelcolor=dim)
    ax.text(.97,.05,"浅黄色 · 陡坡且低纹理\n断线 · 共同观测缺失",transform=ax.transAxes,ha="right",
            fontsize=9,color=dim,bbox=dict(facecolor=bg,edgecolor="none",alpha=.85,pad=4))

    # Quantitative table across the figure footer. Values come from the same
    # support used in the written audit and are not inferred from the images.
    table=fig.add_axes([.056,.071,.904,.102])
    table.set_axis_off()
    columns=["模式","高斯数","FWD / PSNR、SSIM","BWD / PSNR、SSIM","参考 DEM / 四项误差（m）","冻结 ASP DSM / 四项误差（m）"]
    vals=[]
    for model in MODES:
        fit=r["rendering"][model]["fit_metrics"]
        dem=r["elevation"]["DEM"]["common_occupied_support"]["all"][model]
        asp=r["elevation"]["ASP"]["common_occupied_support"]["all"][model]
        def h(v):
            return " / ".join(f"{v[k]:.2f}" for k in ("median_bias_m","mae_m","nmad_m","p95_abs_m"))
        vals.append([model.capitalize(),f'{r["rendering"][model]["gaussian_count"]:,}',
                    f'{fit["view0"]["masked_psnr_db"]:.2f} dB · {fit["view0"]["masked_ssim"]:.4f}',
                    f'{fit["view1"]["masked_psnr_db"]:.2f} dB · {fit["view1"]["masked_ssim"]:.4f}',h(dem),h(asp)])
    t=table.table(cellText=vals,colLabels=columns,cellLoc="center",colWidths=[.085,.105,.175,.175,.222,.238],
                  bbox=[0,0,1,1])
    t.auto_set_font_size(False)
    t.set_fontsize(9.8)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor("#c2d5d0")
        cell.set_linewidth(.45)
        cell.set_facecolor("#dce8e3" if i==0 else ("#f9fdf9" if i==1 else "#eef5f0"))
        cell.get_text().set_color(ink)
        if i==0: cell.get_text().set_fontweight("bold")
    fig.text(.056,.048,"四项高程指标依次为中位偏差、MAE、NMAD 和绝对误差 P95。两模式使用共同的真实占有格。",color=dim,fontsize=9.5)
    fig.text(.056,.028,"上排遮罩外统一置灰。沿视线移动时，像素位置可几乎不变，高程却会改变。本轮前视沿射线深度差 P95 由 7.60 m 增至 10.65 m。",color=dim,fontsize=9.5)
    fig.savefig(out/"stage2_static_vs_dynamic.png",dpi=282,facecolor=bg)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    make(args.out)
