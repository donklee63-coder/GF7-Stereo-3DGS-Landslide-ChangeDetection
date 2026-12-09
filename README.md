# 高分七号双时相 3DGS 山区地形变化检测

武汉大学导航工程本科生大创项目 · 四川丹巴阿娘寨滑坡 · 结题归档 2026-12-02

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

阶段 5B 的留出平面 RMSE 为前视 6.36 m、后视 2.41 m。八块配对检验中，跨半斑块双视改善和双 DSM 同号率的 Holm p 值为 0.6875 和 1.0000。全流程、重点靶点与七张原始 PNG 的索引见[终版总纲](FINAL_PROJECT_SUMMARY_2026-12-02.md)。

## 六张早期成果图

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

## 跨电脑验证

克隆后在仓库根目录运行以下命令。Python 3.10 或更高版本的标准库即可完成轻量验证。

```sh
python verify.py
# 等价的显式调用
python code/verify_lightweight.py --mode repo
```

默认模式仅打开 41 份随 Git 发布的 JSON / CSV，逐阶段打印 PASS，失败时退出码为 1。它核对公开文本的 SHA-256（按 Git 的 LF 内容计算），原始协议的归档标识另与标定记录交叉核对。在 Windows、macOS 和 Linux 上检出时，换行转换不会改变轻量核验结论。该模式不访问科研电脑的个人目录、网络、影像、缓存或 CUDA。

| 阶段 | 从归档数据实际复核的内容 |
| --- | --- |
| 1、2 | 31 个同名点身份，四景针孔 P95，18 个留出点误差，以及固定 / 增密重建的高斯数、训练 PSNR 增益和共同占格 DEM 误差 |
| 3 | 91 个 E15 实验、60 个零变化扰动对照和 40 m 半径的 2 m 合成检测限 |
| 4、4B | 每中心七档逐视向损失、双视最低改善、稳定块红线、56 / 234 个中心的超线决策和 4B 的 12 中心 / 8 斑块归组 |
| 5、5B | 用 4B 原始同名点重拟合平移与岭仿射、空间留出及逐块留一；用 96 个中心的配对数据复算八块检验、双终点 Holm p 值和稳定块分母。5B 中块 18 不足 100 个前视像元，正式结果为 0/1 个合格块 |

PASS 表示归档完整且可以复算。阶段 5 未满足 0/2，阶段 5B 的形变检验未显著提升，这些负结果也必须精确复现。[阶段 5 与 5B 轻量数据](data_lightweight/stage5_5b_cases.json) · [4B 原始稳定点](data_lightweight/stage4b_aniangzhai_core/alignment_check.json)

### 本机全量模式

在有原始资料的机器上，将 `--archive-root` 指向实际包含 `outputs/` 的科研仓库根目录。也可设置 `GF7_ARCHIVE_ROOT` 或在本仓库准备 `reproduction/snapshot/`。若保留了两景原始产品目录名但更换了存储位置，可用 `--raw-root` 指定它们的父目录。其余外部栅格从经过哈希核对的本机元数据定位。

```sh
python verify.py --mode full-local --archive-root "../research"
```

全量模式先运行同一套轻量检查，再按原始字节逐文件核对 SHA-256。阶段 5B 开始前的历史快照包含 299 个文件；5B 另有 40 个清单条目和清单本身，两个层次分别核对。外部资料包括四景整景 GF-7 PAN、两景原始 MUX、四景实际相机输入、参考 DEM、ASP 和 S4Net DSM。整景 PAN 与 S4Net 输入指纹在本次收尾时从本机原件采集。Sentinel-2 的归档原生波段芯片与 NDVI 栅格已经包含在冻结快照中。整个验证只读，无需重跑训练或重新下载 Sentinel-2。

### 复现目录中的旧入口

`code/reproduce/` 下七个既有验证入口在无参数或显式 `--mode` 时均调用上述验证器。旧的**显式位置参数**保留完整重建流水线所需的产物生成行为，应将运行产物放在新工作目录。原来导致克隆后报错的依赖位置如下。

| 原入口（相对 `code/reproduce/`） | 完整重建分支使用的本机依赖 |
| --- | --- |
| `stage1_cross_epoch_check/verify.py`、`stage1_alignment_repair/verify_repair.py` | v3 清单的 `output_root`、正射与高程 NPZ、场景内影像和 RPC 路径；修复入口还经 `geometry.py` 的 Fixture 读取 DEM 与裁片 |
| `stage2_single_epoch_audit/verify_alignment.py`、`verify_stage2.py`（同目录） | `view["image"]` 中的 PAN、两张导出高程 TIFF、训练占格 NPZ 和历史基准树 |
| `stage3_synthetic_detection_limit/verify_e15.py` | 静态基座 TIFF、候选损失 / 双线性场 NPZ 和清单记录的外部路径 |
| `stage4_real_change_detection/verify.py`、`stage4b_aniangzhai_core/verify.py` | v3 历史树、已制备地面数组、候选 / 置信掩膜、DSM 高差和 NDVI TIFF。上游 `multisource.py`、`evidence.py`、`sentinel.py` 才使用外部立体 DSM、远端波段或本机退回缓存 |

各阶段的完整生成命令与输入规格见[复现指南](code/REPRODUCTION.md)。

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

## 阶段 9 终局验证（2026-12-09）

在干净克隆中运行 `python verify.py --mode repo`，会依次复算阶段 1–5B 及阶段 9。阶段 9 从压缩的分视向候选损失计算指标，无需原始栅格或 GPU。独立空间检验高程 RMSE 为 9.09 m，未通过 5 m 门槛；归档可复算性单独验收。源尺度抗混叠方案在两个受控坡位检出 10/10 次，在真实复活区给出 10 个待复核顺坡中心。[报告](exp_stage9_final_synthesis/REPORT_9.md) · [核心图](exp_stage9_final_synthesis/stage9_final_synthesis.png) · [总纲](FINAL_PROJECT_SUMMARY_2026-12-02.md)
