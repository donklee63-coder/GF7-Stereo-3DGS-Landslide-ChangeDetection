# 复现指南

脚本按 [结题汇总](../README.md) 的四阶段整理。阶段一有诊断与修复两个子目录，阶段四另有滑坡主体窗口 4B。原科学脚本中的高度档位、评分和门控保持归档设定，导出副本调整了模块导入、输入位置、输出位置和绘图字体。

## 离线核验和 E15 重绘

在导出仓库根目录运行。轻量核验仅用 Python 标准库，读取随包提供的数据。

```sh
python code/verify_lightweight.py
```

阶段三可从完整的归档逐例记录重算汇总并重绘。下列命令适用于 Bash 或 Git Bash，绘图依赖采用归档 Python 3.12 环境的 NumPy 与 Matplotlib。使用本机的虚拟环境执行 `pip` 安装。

```sh
python -m pip install -r code/requirements-render.txt
render_dir=reproduction/e15-report
mkdir -p "$render_dir"
cp data_lightweight/stage3_synthetic_detection_limit/all_trials.json "$render_dir/"
cp data_lightweight/stage3_synthetic_detection_limit/preregistered_protocol.json "$render_dir/"
python code/reproduce/stage3_synthetic_detection_limit/summarize_e15.py "$render_dir"
python code/reproduce/stage3_synthetic_detection_limit/plot_e15.py "$render_dir"
```

重绘输出为 `experiment_summary.json` 和 `stage3_detection_limit_summary.png`。中文绘图可使用系统已安装的中文字体，或用环境变量 `GF7_PLOT_FONT` 指定字体文件。

## 完整复算准备

原环境记录为 Python 3.12.14、PyTorch 2.11.0、CUDA Toolkit 12.8 和 gsplat 1.5.3。训练与渲染步骤需要支持 CUDA 的 NVIDIA GPU 及可供 gsplat 编译扩展的本机编译器。依赖版本来自归档环境。

```sh
python -m pip install -r code/requirements-cuda.txt
python -c "import torch, gsplat; print(torch.__version__, gsplat.__version__, torch.cuda.is_available())"
```

从 [外部数据入口](../README.md#外部数据入口) 取得资料后，在仓库的 `reproduction/snapshot/` 准备一套独立的工作副本。下表中的路径均相对于这套副本。原始影像与历史基准目录只作为输入。

| 路径 | 所需资料 |
| --- | --- |
| `inputs/mini/` | T1 裁切影像、RPC XML、裁切和匹配清单、阴影代理、人工标注、ASP DSM 与 Sentinel-2 回退缓存。保留 `core_area/`、`core_asp/`、`asp_validation/`、`shadow_feasibility/`、`s2_check/` 等子目录。 |
| `inputs/gf7/`、`work/t2_ba_inputs_v3/` | 按产品目录存放 T1/T2 MUX 影像、RPB 和元数据。T2 前后视 PAN 与相应 RPB 位于 `work/t2_ba_inputs_v3/`。 |
| `inputs/historical_affine/results.json` | 阶段一修复使用的 T1 前视 DEM 锚定历史仿射结果。 |
| `outputs/gf7_t2_tieba_dsm_laz_v3_2026-11-24/` | 椭球高参考 DEM、S4Net DSM、对应的源栅格与高程对照清单。 |
| `baselines/`、`outputs/gf7_temporal_suite_full_v3_2026-11-26/`、`outputs/candidate_multilocation_gf7_e14_2026-11-27/` | v3 与 E14 冻结快照和哈希清单。 |
| `outputs/observability_gf7_v2_2026-11-26/`、`outputs/stable_prior_gf7_v1_2026-11-26/` | 双时相共同可观掩膜、太阳几何记录与稳定地形先验。 |
| `outputs/stage1_*_2026-11-29/` 至 `outputs/stage4_real_change_detection_2026-11-29/` | 各阶段所需的冻结上游输入，包括阶段一相机修复、阶段二对齐正射与 Static、E15 适配基座、阶段四原窗协议及清单。 |
| `examples/` | 从本仓库 [配置样例](examples/) 放入对应配置，路径从 `snapshot/examples/` 解析。 |

外部快照中的场景和运行配置需指向工作副本内实际存在的资源。相对路径按该快照和配置的约定解析，原环境的绝对路径需要在工作副本中重定位。原始哈希校验使用原字节快照或原路径挂载，随包脱敏数据的哈希见 [文件清单](../FILE_LIST.md)。

以下命令从导出仓库根目录起步，每次使用一个新的 `run` 目录。脚本的 `repo` 参数指向独立输入快照，`out` 指向该次运行的阶段目录。各阶段默认以对应的冻结上游为输入。若要把新生成的上游结果接到下游，需在新的可写快照中按输入目录名放置结果及重新生成的清单。

```sh
case "$(uname -s)" in
  MINGW*|MSYS*) export_root="$(pwd -W)" ;;
  *) export_root="$(pwd -P)" ;;
esac
repo="$export_root/reproduction/snapshot"
run="$export_root/reproduction/run-YYYYMMDD-01"
scripts="$export_root/code/reproduce"
data="$export_root/data_lightweight"
export GF7_REPRO_ROOT="$repo"
s1a="$run/stage1a"
s1b="$run/stage1b"
s2="$run/stage2"
s3="$run/stage3"
s4="$run/stage4"
s4b="$run/stage4b"
mkdir -p "$s1a" "$s1b" "$s2" "$s3" "$s4" "$s4b"
cd "$repo"
```

### 阶段 1 · 相机几何

```sh
diag="$scripts/stage1_cross_epoch_check"
repair="$scripts/stage1_alignment_repair"
export GF7_STAGE1A_OUT="$s1a"
cp "$diag/visual_selection.json" "$s1a/"
python "$diag/project_orthos.py" "$repo" "$s1a"
python "$diag/matching.py"
python "$diag/measure_holdout.py" "$repo"
python "$diag/plot_acceptance.py"

python "$repair/geometry.py" "$repo" "$s1b"
python "$repair/remeasure_xy.py" "$repo" "$s1b"
python "$repair/reconstruct_independent.py" "$repo" "$s1b"
python "$repair/remeasure_z.py" "$repo" "$s1b" "$s1b"
python "$repair/plot_repair.py" "$s1b" "$s1b"
```

### 阶段 2 · T2 单期重建

```sh
p="$scripts/stage2_single_epoch_audit"
python "$p/aligned_bundle.py" "$repo" "$s2"
python "$p/verify_alignment.py" "$repo" "$s2"
python "$p/train_stage2.py" "$repo" "$s2"
python "$p/analyze_stage2.py" "$repo" "$s2"
python "$p/plot_stage2.py" "$s2"
```

### 阶段 3 · E15 检测限

```sh
p="$scripts/stage3_synthetic_detection_limit"
cp "$data/stage3_synthetic_detection_limit/preregistered_protocol.json" "$s3/"
python "$p/run_e15.py" "$repo" "$s3"
python "$p/summarize_e15.py" "$s3"
python "$p/plot_e15.py" "$s3"
```

### 阶段 4 · 原窗与 4B 主体窗口

```sh
p="$scripts/stage4_real_change_detection"
cp "$data/stage4_real_change_detection/preregistered_protocol.json" "$s4/"
python "$p/prepare.py" "$repo" "$s4"
python "$p/run.py" "$repo" "$s4"
python "$p/multisource.py" "$repo" "$s4"
python "$p/plot.py" "$s4"

p="$scripts/stage4b_aniangzhai_core"
cp "$data/stage4b_aniangzhai_core/preregistered_protocol.json" "$s4b/"
python "$p/window.py" "$repo" "$s4b"
python "$p/stable_ties.py" "$s4b"
python "$p/masks.py" "$repo" "$s4b"
python "$p/controls.py" "$s4b"
python "$p/train.py" "$repo" "$s4b"
python "$p/search.py" "$repo" "$s4b"
python "$p/sentinel.py" "$s4b"
python "$p/evidence.py" "$repo" "$s4b"
python "$p/plot.py" "$s4b"
```

各阶段附带归档完整性脚本（`verify.py`、`verify_repair.py`、`verify_stage2.py` 或 `verify_e15.py`）。用于历史验收时，应提供原字节上游快照、记录的报告及脚本版本，并满足各脚本的哈希、目录和 Git 检查。公开数据核验走 [轻量入口](verify_lightweight.py)。完整训练和真实影像处理依赖外部资料。
