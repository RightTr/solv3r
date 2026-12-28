# Terra3R

输入 8 帧无人机图像、一张正射图和首帧的大致位置、朝向与高度，输出地图上的飞行轨迹和三维点云。

![Terra3R 模块与张量流向。蓝色为无人机分支，绿色为正射图分支，箭头表示特征传递方向。](assets/terra3r-tensors.svg)

[放大查看模块图](assets/terra3r-tensors.svg) · [只看整体流程](assets/terra3r-architecture.png) · [网络代码](terra3r/network/network.py)

## 张量怎么走

左边是无人机图像，右边是正射图。下表按默认的 **8 帧、252×448 像素** 写，特征维度是 768。`T` 是根据相机视野选中的地图块数，`N = 324 × T` 是地图上的空间 Token 数。

| 模块 | 输入 → 输出 |
| --- | --- |
| 无人机 DINOv2 | 每帧切成 `18×32 = 576` 个图像块，加 1 个相机和 4 个寄存器 Token，得到 `U [8,581,768]` |
| [SatelliteEnc](terra3r/network/satellite_enc.py) | 每块连同周围 8 块一起编码，只取中心 `18×18` 个特征。所有地图块共用 1 个 View，得到 `S [1,1+N,768]` |
| [双向注意力](terra3r/network/block.py) | 先在每帧内做注意力，再把 8 帧拼成 `[1,4648,768]`。地图先读图像，图像再读更新后的地图。两边各做全局注意力，重复 16 轮 |
| [几何解码](terra3r/network/heads.py) | 光线 `[8,H,W,6]` 和深度 `[8,H,W,1]` 生成点云 `[8,H,W,3]`。相机特征 `[8,384]` 生成位姿编码 `[8,9]` |
| Gravity / Scale | 每帧的几何特征和焦距拼成 `[8,1538]`，预测竖直方向 `[8,3]` 和对数尺度 `[8,1]`，汇总为整个窗口共用的方向和尺度 |
| [对齐头 SAH](terra3r/network/sah.py) | 共享 View 和首帧全部 576 个图像块共同作 Q，地图块作 K、V。两层自注意力将局部信息汇入 View。读出的 `[768]` 特征同时送入两个头，分别预测 XY 与航向增量 `[3]`、高度修正量（标量） |

例如选中 20 个地图块时，地图特征是 `[1,6481,768]`。SAH 把它拆成 1 个 View 和 6,480 个空间 Token。`phi [8]` 依次保存竖直方向 3 维、航向的余弦和正弦、对数尺度 1 维、首帧 XY 两维。首帧高度单独保存。8 帧相机和点云共用这套变换。

### SAH 怎样用相机投影修正位置和高度

相机从竖直向下偏转 45° 时，前移 5 米和升高 5 米可以让光轴落在同一点，但画面里其他地物的位置会不同。SAH 把每个地图 Patch 的中心放在正射图参考平面上，利用首帧的 XY、航向和高度初值，以及网络预测的重力方向和焦距，算出它在首帧图像中的位置。

投影坐标以图像中心为原点，除以 Patch 大小得到连续的行、列偏移 `[1,N,2]`，用于地图 K 的 RoPE。首帧 18×32 个图像块各自作为空间 Q，保留原始特征和各自的中心坐标。它们用同一原点和原始 Patch 单位做 RoPE，View 不旋转。相机后方的点被屏蔽。画面外的点保留，行、列偏移分别限制在正负一个图高、图宽内。**每套地图网格只读一次**，同一个 View 特征同时修正 XY、航向和高度。高度倍率限制在 0.8～1.25。

SAH 在一次跨模态注意力里同时使用视觉对应和投影位置。

- **视觉对应**　Matching Head 输出首帧与卫星地图的归一化描述子。两者点积除以匹配温度，得到 `[576,N]` 的分数。全部 12 个注意力头都在 Softmax 前把匹配分数加到空间 Q 的 RoPE 打分上。每个头独立学习一个匹配系数，初值为 1。View 没有匹配偏置。所有头都屏蔽无效地图块和相机后方的点。
- **位置传递**　行列偏移分别除以图像网格的高和宽，送入同一个位置 MLP。地图投影位置编码加到 V 上，图像位置编码在跨模态注意力之后加到首帧的空间 Token 上。随后两层自注意力让 View 汇总各区域的信息。

流式窗口保存 Solver 输出的 View。下一窗口通过 `history_proj` 把它加到初始 View 上，即使没有重叠 Tile 也会传递。地图 Patch 只恢复命中 Tile 的历史。SAH 汇总后的 View 仅用于本窗口的位姿修正，修正结果通过下一窗口的位姿先验传递。

## 怎么训练

| 默认计划 | 训练方式 |
| --- | --- |
| **Stage 1 · 单窗口定位** · 第 1～20,000 步 | 每次独立取 8 帧，给首帧加随机误差，学习修正初值。 |
| **Stage 2 · 流式定位** · 第 20,001～80,000 步 | 连跑 5 个窗口，相邻窗口随机重叠 2～7 帧。只给第一个窗口加噪声，后面继承预测位姿和特征。每个窗口更新一次参数，梯度不跨窗口回传。 |

- **采样**　随机选起点和帧间隔（1～5 帧），地图分辨率为每像素 0.15～0.30 米。
- **初值**　水平偏移距离在 0～20 米均匀采样，方向随机。航向 ±20°，横滚和俯仰各 ±10°，高度 ±20%。
- **监督**　首帧 XY、航向、高度分别监督，权重为 1、0.5、0.5。XY 误差用 256 像素归一化，航向用两个单位向量的距离。点云的水平位置相对首帧比较，高度相对地图参考平面比较。两个阶段都监督重建、竖直方向和尺度。
- **辅助任务**　Matching Head 用图像 `[8,576,768]` 和地图 `[N,768]` 的特征学习对应关系。SAH 复用首帧的匹配分数，定位损失不会沿这条路径反传到 Matching Head。匹配损失仍监督全部 8 帧。地图高度头预测地表相对高低，输出不参与 SAH 投影。
- **参数**　冻结 DINO 和基础求解器，训练图像与地图的交互模块和各个预测头。

训练按下表抽取首窗噪声模式。仅倾角表示同时扰动横滚和俯仰。验证保持原来的固定种子联合噪声，投影权重始终为 1。

| 步数 | 仅 XY | 仅航向 | 仅高度 | 仅倾角 | 联合 | 无噪声 | 相对相机 XY 和 Point 3D 权重 |
|---|---:|---:|---:|---:|---:|---:|---|
| 1–20k | 15% | 15% | 10% | 10% | 40% | 10% | 从 0.1 线性升至 1 |
| 20k 之后至 80k | 5% | 5% | 5% | 5% | 75% | 5% | 1 |

`--noise-steps` 决定单窗口阶段的长度，投影权重在这个阶段结束时达到 1。训练日志中的 `projection_weight` 记录两个投影项共用的倍率。

### 怎样减少对齐变量之间的误差补偿

- **尺度监督**　逐帧预测对数像素尺度，以首帧 GT 归一化尺度（米）除以 GSD 后取对数作为目标。使用 L1 损失，`scale_weight` 为 0.5。
- **重力监督**　相对相机 XY 和 Point 3D 全程使用预测重力、GT 航向和首帧相对坐标。GT 重力用于独立的方向监督。
- **双 GSD**　两个训练阶段按 `dual_gsd_probability`（默认 15%）抽取窗口。对同一个带噪先验和地理范围，从原始正射图再采一套网格。第二套 GSD 在训练区间内循环平移半个区间，默认差 0.075 米/像素。两套网格各自选 Tile，边界可能略有不同。第二路复用 UAV 特征和重叠残差，不读写主路 Tile 记忆，只为 SAH 计算首帧匹配描述子，跳过稠密点云、DSM 和额外的匹配损失。
- **一致性监督**　两路都反传，比较 `log(Scale × GSD)`、逐帧相机系重力和首帧地图 XY。XY 差值按 256 像素乘两路 GSD 几何均值归一化。三项之和乘 `gsd_consistency`（默认 0.1）。训练日志记录 `dual_gsd`、`gsd_scale`、`gsd_gravity` 和 `gsd_xy`。验证和推理只跑单路。

## 运行

使用 Python 3.11 或 3.12。先在 [数据清单](train/config/movingdrone.json) 中填写本机数据路径，并准备 `checkpoints/solv3r.safetensors`。默认参数见 [tiles.json](train/config/tiles.json)。

```bash
pip install -e '.[train,eval]'
GPUS=1 bash train/run.sh --output experiments/terra3r
```

**只微调单窗口定位 1,000 步**时，把总步数和 Stage 1 步数都设为 1,000。下面的例子从已有权重开始，输出到新目录。

```bash
GPUS=1 bash train/run.sh --checkpoint /path/to/stage1_step_050000.pt \
  --steps 1000 --noise-steps 1000 --output experiments/finetune_1k
```

`--checkpoint` 只加载权重。从 v7 初始化 v10 时，新增的两层空间自注意力、位置 MLP 和 12 个匹配系数从头训练。推理需要使用训练后的 v10 权重。同架构续训用 `--resume /path/to/latest.pt` 恢复步数和优化器。短程微调可用 `TERRA_CONFIG=/path/to/finetune.json` 指定更短的预热和各组学习率。

每 250 步保存 `latest.pt`，默认每 1,000 步验证。Stage 1 按验证总损失选 `best.pt`，Stage 2 按流式定位的 XY 误差选。

在 `train.log` 的 Stage 1 验证记录中，对比修正前后的误差（米）。

| 误差 | 修正前 | 修正后 |
| --- | --- | --- |
| 首帧水平位置 | `initial_first_camera_xy_error_m` | `refined_first_camera_xy_error_m` |
| 首帧高度 | `initial_agl_error_m` | `refined_agl_error_m` |

## 长序列推理

```bash
python eval/streaming.py --images /data/frames --dop /data/map.tif \
  --prior /data/first_prior.json --checkpoint /path/to/best.pt \
  --out outputs/flight --visualize
```

正射图使用带地理坐标的 8 位 RGB GeoTIFF。首帧 JSON 包含地图投影坐标 `xy`、航向 `heading_rad`、高度 `agl`（米）、相机内参矩阵 `K` 和原图尺寸 `image_hw`（高、宽）。斜拍时补充 `roll_rad` 和 `pitch_rad`。航向从地图的正 X 轴量到相机右轴，角度均用弧度。

推理固定重叠 2 帧，依次处理第 0～7、6～13、12～19 帧。**位姿图只在流式推理时使用**，默认联合调整最近 5 个窗口。重叠帧采用较新窗口的结果，每帧只导出一次。

输出包括轨迹 `trajectory.csv`、窗口记录 `windows.jsonl`、点云 PLY、交互式 HTML 和地图投影 PNG。导出的 Z 以整段飞行的首帧为零，修正后的相机高度另存为 `refined_agl_m`。

[网络](terra3r/network/network.py) · [损失](terra3r/loss/) · [训练](train/train_terra3r.py) · [单窗口可视化](eval/visualize_tiles_val.py) · [地图消融](eval/ablation.py) · [流式推理](eval/streaming.py)

本项目基于 [Solv3R](https://github.com/ubc-vision/solv3r) 和 [DVLT](https://github.com/nv-tlabs/dvlt)。上游版权及许可声明见 [LICENSE](LICENSE) 和各源文件。
