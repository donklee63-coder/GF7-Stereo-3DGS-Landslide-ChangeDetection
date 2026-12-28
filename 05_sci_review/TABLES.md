# 复核表、单位和数据来源

[两地复核](README.md) · [实验索引](ROUNDS.md) · [表目录](tables/) · [导出脚本](export.py)

所有 CSV 用 UTF-8 编码，首行是列名。空单元格表示缺测或不适用。数值 0 表示有效的零输出。窗口、点位和块编号只在各自试验内使用。新增表不包含经纬度、源像素坐标、卫星原始像元或绝对高程。

|文件|行数|来源及含义|
|---|---:|---|
|[rpc.csv](tables/rpc.csv)|684|第 01 轮武汉 W2–W6 空间留出，按第 07 轮复核口径统计|
|[cases.csv](tables/cases.csv)|400|第 02 轮判决、近档 DSM 对照及稳定代理标记|
|[losses.csv](tables/losses.csv)|2,000|第 02 轮每情形一个中心和四个邻居的双视损失|
|[settings.json](tables/settings.json)|1 份|第 02 轮候选顺序及 6 种规则各自的阈值，单位为百分数|
|[ablation.csv](tables/ablation.csv)|512|第 01 轮阿娘寨 A、B 两组各 4 个模型，每个模型 48 次注入与 16 个对照中心|
|[refinement.csv](tables/refinement.csv)|204|第 13 轮固定预测，供第 34–37 轮估幅与区间分析使用|
|[tracks.csv](tables/tracks.csv)|554|第 28 轮阿娘寨 20 m 邻域平面残差，供第 32 轮分解|
|[disks.csv](tables/disks.csv)|500|第 30 轮武汉 20 m 圆盘支撑与同位置高程对照|

## 武汉

- `rpc` 的 `block` 在每个窗口内重新编号。前后高差 `before_m` 和 `after_m` 都取 T1 减 T2。质控用 `t1_px`、`t2_px`，各自 ≤3 px。导出时检查留出块与拟合块无交集。仓库只保留留出记录。
- `cases` 中 `case` 连接损失表，`window + site` 标识位置。分组 `main`、`bg`、`sham`、`control` 依次为已知位移、未改背景、零位移重采样、额外候选对照。背景和零位移共用 60 处，不能相加当作独立对照。仅对照有 `proxy`，要求双期 DSM 共同有效率 ≥50% 且高差绝对值中位数 ≤3 m。
- `truth_m` 是注入量，对照和背景用零作诊断基准。`dsm` 为 DSM 差分最近档，`two_step`、`S9`、`F`、`B`、`avg`、`adaptive` 是带符号输出，均为 m。
- `losses` 的 `patch` 为 0–4，依次对应中心、东、西、北、南。F 和 B 分别是前后视。`n_*` 表示支持像素数，`slope_*` 为每米对应的像移量，单位 px/m。`F0…F6`、`B0…B6` 对应 0、−2、+2、−5、+5、−10、+10 m。判决程序只读取损失、像移、支持数和冻结阈值。
- `disks` 状态分别为预留区排除 `reserved` 180、共同支持不足一半 `sparse` 18、点数不足 30 的 `few` 1、可用 `ok` 301。两列有符号差均减去 T1 DSM。先取各窗平均绝对差，再给五窗等权。

## 阿娘寨

- `ablation` 用 `arm + model + group + site + truth_m` 索引。A 的 DEM 是三角网，B 的 DEM 表示保留高斯并改用 DEM 高程、重采样纹理。对照同一 `block` 只计一次，至少一个有效中心非零即报警。各臂 16 个中心中 15 个可判，共 10 块。
- `refinement` 中每处 17 行，含背景 1 行、标准档 4 行、非档位 8 行、弱变化 ±2 m 两行及 ±7.5 m 两行。主比较仅用标准档和非档位。`fold` 按相邻三个位置分组。`coarse_m` 和 `fine_m` 分别是离散档和 0.5 m 搜索结果。
- `tracks` 在一行内配对同一条轨迹的 DEM、高斯和两个时期。下标 2 是 T2，1 是校正后的 T1。各列均取模型减立体交会。该表和武汉圆盘残差保留小数点后 9 位。

## 重建小表

复核仓库自带的表无需导出。持有原研究档案时可另行运行下列命令。两个参数分别为档案根目录和一个尚不存在的输出目录。程序仅读取选定的 JSON 并新建小表，已有目录会拒绝覆盖。

```bash
python -I -S -B -X utf8 05_sci_review/export.py ARCHIVE NEW_OUTPUT
```

导出需要原目录的 `wh/W2.json` 至 `wh/W6.json`、`calibrated.json`、`height_calibrated.json`、`round02/points` 及第 02、13、28、30 轮的 `metrics.json`。独立复核脚本从仓库自身的 `tables` 读取，默认不会使用新导出的目录。
