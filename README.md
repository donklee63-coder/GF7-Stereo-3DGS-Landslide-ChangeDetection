# 高分七号双时相 3DGS 山区地形变化检测

武汉大学导航工程本科生大创项目 · 四川丹巴阿娘寨滑坡 · 结题归档 2026-11-30

本项目用灾前 T1（2020-03-21）和灾后 T2（2021-01-10）的高分七号前视、后视影像，研究三维高斯泼溅（3DGS）能否从山区双时相影像中定位局地高程变化。流程以稳定地物对齐相机，以合成试验标定检测限，再引入立体 DSM 和 Sentinel-2 证据复核真实影像候选。滑坡主体窗口的 234 个有效中心中有 12 个同时通过双视向门槛，合成 8 个候选斑块，独立确认的高程变化斑块为 0。

## 四阶段技术路线

| 阶段 | 做法 |
| --- | --- |
| 1 · 相机基准 | 比较灾前、灾后投影几何，修复局部高程原点的重复叠加。改正 T1 前视 RPC 并固化跨期共用水平平移，再用空间留出同名点验收。 |
| 2 · 单期重建 | 用相同 T2 双视影像、相机、DEM 初始化和训练步数，对照固定高斯数的 Static 与梯度增密的 Dynamic。在共同实占格上核查重建几何，选择 Static 作为变化筛查基座。 |
| 3 · 合成检测限 | E15 在 40 m 半径斑块上注入已知高程变化，对 0、±2、±5、±10 m 档位评分。用零变化噪声、主点微扰和辐射扰动验证预注册门槛。 |
| 4 · 真实影像筛查 | 分视向归一化两期影像，在质量门控后的共同可观区域中，以前后视相对 0 m 损失改善的较小值评分。稳定块标定门槛后，4B 将流程迁移到滑坡主体窗口，并逐点对照立体 DSM 与植被变化。 |

核心区采用 UTM 48N（EPSG:32648）和 WGS84 椭球高。重建和筛查使用 1 km × 1 km、512 × 512 地面格网，格距为 1.953125 m。

## 核心结果

| 阶段 | 指标与统计口径 | 归档结果 |
| --- | --- | --- |
| 1a 几何诊断 | 正式 v3 未改正跨期留出平面 RMSE，前视 / 后视 | 316.83 / 241.15 m |
| 1b 几何修复 | 四景针孔相对输入相机的 P95<br>固化后 8 个前视和 10 个后视留出点的地面平面 RMSE | 0.276–0.353 源像素<br>14.37 / 10.48 m |
| 2 单期审计 | Static → Dynamic 最终高斯数<br>前视 / 后视掩膜内训练 PSNR 增益<br>103,649 个共同实占格相对参考 DEM 的高程 MAE | 200,000 → 399,999<br>+8.13 / +8.20 dB<br>2.08 → 2.86 m |
| 3 合成校验 | E15 共 91 组，40 m 半径下最小可靠实测档位<br>门槛后扰动零变化对照的误报 | 2 m<br>0/60 |
| 4 原窗口 | 稳定块经验门槛<br>双视向超线中心<br>独立确认斑块 | 9.246%<br>0/56<br>0 |
| 4B 主体窗口 | 稳定块经验门槛<br>双视向超线中心<br>空间聚合候选斑块<br>独立确认斑块 | 0.1237%<br>12/234<br>8<br>0 |

源图像素 P95 衡量针孔对输入相机投影的贴合，地面留出 RMSE 衡量同一地物的跨期错位。2 m 是合成设定下的最小实测检出档位。主体窗口的前、后视稳定点平面 RMSE 分别为 32.16 m 和 10.03 m。水平运动、相机残差和局地辐射差异都可能改变竖直候选的得分。现有两套立体 DSM 对照共用 T2 源影像，缺少同基准的独立双时相高程数据。

## 六张成果图

### 阶段 1a · 原相机跨期诊断

![原相机跨期诊断，比较前视和后视的稳定点残差与空间留出](assets/stage1_cross_epoch_acceptance.webp)

### 阶段 1b · 相机修复与留出验收

![修复前后的正射边缘、跨期配准和针孔及留出误差](assets/stage1_repaired_acceptance.webp)

### 阶段 2 · 单期 Static / Dynamic 对照

![固定高斯与增密方案的渲染质量、高程误差和剖面对照](assets/stage2_static_vs_dynamic.webp)

### 阶段 3 · E15 合成检测限

![零变化扰动、已知幅度恢复率与最小合成检测档位](assets/stage3_detection_limit_summary.webp)

### 阶段 4 · 原窗口真实影像筛查

![原窗口候选分数、稳定块门槛与多源判读](assets/stage4_real_change_validation.webp)

### 阶段 4B · 滑坡主体窗口与多源复核

![滑坡主体窗口的候选斑块、置信结果与地形和植被证据](assets/stage4b_landslide_detection.webp)

## 复现

在仓库根目录运行下列命令。Python 3.10 或更高版本即可离线核算留出 RMSE、E15 合成结果、两个真实窗口的筛查门槛以及 4B 的中心和 GeoJSON 斑块对应关系。

```sh
python code/verify_lightweight.py
```

离线核验使用归档表格、相机参数和逐点分数。重绘 E15 图、安装归档 CUDA 环境、准备完整输入以及各阶段的执行命令见 [复现指南](code/REPRODUCTION.md)。

- [稳定同名点](data_lightweight/stage1_cross_epoch_check/stable_tiepoints.csv) · [脱敏对齐相机包](data_lightweight/stage2_single_epoch_audit/camera_bundle_aligned.json) · [单期重建统计](data_lightweight/stage2_single_epoch_audit/stage2_metrics.json)
- [E15 逐例数据](data_lightweight/stage3_synthetic_detection_limit/all_trials.csv) · [E15 预注册规则](data_lightweight/stage3_synthetic_detection_limit/preregistered_protocol.json)
- [4B 多源候选表](data_lightweight/stage4b_aniangzhai_core/screened_candidates_multisource.csv) · [4B 候选斑块 GeoJSON](data_lightweight/stage4b_aniangzhai_core/screened_candidate_patches.geojson) · [4B 实验清单](data_lightweight/stage4b_aniangzhai_core/experiment_manifest.json)

轻量归档保留相机数值、验证点位和候选几何，将机器路径改为相对于仓库根目录的引用。指向 `reproduction/` 的路径需要外部输入。原实验清单中的 SHA-256 对应历史文件，当前导出文件的大小与 SHA-256 见 [文件清单](FILE_LIST.md)。

## 外部数据入口

以下链接为发布占位。完整复算需要将获准使用的影像、DEM 和冻结快照放入 [复现指南](code/REPRODUCTION.md) 约定的目录。

| 数据 | 下载入口 |
| --- | --- |
| GF-7 T1/T2 前后视 PAN、MUX、RPC 和产品元数据 | [GF-7 数据下载占位](https://example.invalid/gf7-pan-mux-rpc) |
| SRTM 椭球高参考 DEM、S4Net / ASP 立体 DSM、质量掩膜与稳定区标记 | [地形及掩膜下载占位](https://example.invalid/gf7-dem-and-masks) |
| 冻结基准、预处理缓存和 Static 模型检查点 | [复现快照下载占位](https://example.invalid/gf7-frozen-reproduction-bundle) |
| Sentinel-2 的 2020-04-14 与 2020-08-27 场景 | [Sentinel-2 下载占位](https://example.invalid/gf7-sentinel-2) · [归档数据来源](data_lightweight/stage4b_aniangzhai_core/sentinel_provenance.json) |

## GitHub 发布

源归档未提供项目许可证。发布者需确定项目代码与成果的许可，第三方数据沿用各自的使用条款。

在这个独立目录初始化 Git 后启用随包提供的体积检查。Unix 系统在首次提交前运行 `chmod +x .githooks/pre-commit .githooks/pre-push`。

```sh
git init -b main
git config --local core.hooksPath .githooks
git add .
git update-index --chmod=+x .githooks/pre-commit .githooks/pre-push
git commit -m "Publish GF-7 3DGS showcase"
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

`.gitignore` 按路径忽略原始栅格、点云、模型权重与本地产物。启用后的 Git 钩子在提交和推送时检查每个文件对象的实际字节数，拦截超过 20,000,000 字节的文件和受屏蔽的原始扩展名。 [Git 忽略规则](https://git-scm.com/docs/gitignore) · [Git 钩子](https://git-scm.com/docs/githooks)
