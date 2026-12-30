# Terra3R

输入 8 帧无人机图像、相机内参 K、一张正射图和首帧的大致位置、朝向与高度，输出地图上的飞行轨迹和三维点云。

![Terra3R 模块与张量流向。蓝色为无人机分支，绿色为正射图分支，箭头表示特征传递方向。](assets/terra3r-tensors.svg)

[放大查看模块图](assets/terra3r-tensors.svg) · [只看整体流程](assets/terra3r-architecture.png) · [网络代码](terra3r/network/network.py)

## 张量怎么走

左边是无人机图像，右边是正射图。下表按默认的 **8 帧、252×448 像素** 写，特征维度是 768。`T` 是根据相机视野选中的地图块数，`N = 324 × T` 是地图上的空间 Token 数。

| 模块 | 输入 → 输出 |
| --- | --- |
| 无人机 DINOv2 + 光线编码 | 每帧的 `18×32 = 576` 个图像块分别加上对应的光线编码，再拼接 1 个相机和 4 个寄存器 Token，得到 `U [8,581,768]` |
| [SatelliteEnc](terra3r/network/satellite_enc.py) | 每块连同周围 8 块一起编码，只取中心 `18×18` 个特征。所有地图块共用 1 个 View，得到 `S [1,1+N,768]` |
| [双向注意力](terra3r/network/block.py) | 先在每帧内做注意力，再把 8 帧拼成 `[1,4648,768]`。地图先读图像，图像再读更新后的地图。两边各做全局注意力，重复 16 轮 |
| [几何解码](terra3r/network/heads.py) | 光线 `[8,H,W,6]` 和深度 `[8,H,W,1]` 生成点云 `[8,H,W,3]`。相机特征 `[8,384]` 生成位姿编码 `[8,9]` |
| Gravity / Scale | 两个头读取 SAH 时序层的相机特征 `[8,768]`，预测竖直方向 `[8,3]` 和对数尺度 `[8,1]`，汇总为整个窗口共用的方向和尺度 |
| [对齐头 SAH](terra3r/network/sah.py) | 8 帧的 4,608 个 UAV 图像块分别查询卫星地图。每帧汇总射线和地图对应关系，再通过跨帧注意力预测整窗的 XY、航向和高度修正。 |

例如选中 20 个地图块时，地图特征是 `[1,6481,768]`。SAH 把它拆成 1 个 View 和 6,480 个空间 Token。`phi [8]` 依次保存竖直方向 3 维、航向的余弦和正弦、对数尺度 1 维、首帧 XY 两维。首帧高度单独保存。8 帧相机和点云共用这套变换。

### 相机内参

训练、验证和流式推理默认都提供标定。网络接收与当前图像分辨率对应的像素内参，支持整窗共用的 `[3,3]` 或逐帧的 `[8,3,3]`。

- **Solver**　参考 [π³X 的光线编码](https://github.com/yyfz/Pi3/blob/main/pi3/models/pi3x.py)，对每个像素计算 `K⁻¹ [u,v,1]ᵀ`，直接取前两维，不做单位长度归一化。零初始化的 `PatchEmbed` 将每个 14×14 的两通道光线块映射为 768 维向量，逐块加到 DINO 特征上。像素网格与主点均按左上像素中心为 `(0,0)` 的约定计算。
- **迭代与缓存**　加入光线编码的特征用于初始状态和 16 轮迭代的输入。重叠帧缓存保留原始 DINO 特征。跨窗口残差以加入光线编码后的输入为基准。
- **Gravity / Scale**　SAH 用每帧的相机 Token 直接预测相机坐标系中的竖直方向和米制对数尺度。Camera Head 继续预测视场角，保留 Ray Loss 辅助监督。
- **SAH**　使用 K 计算每帧图像块中心的射线。训练、验证和推理都需要提供 K。

### 整窗 SAH 怎样修正位置和高度

1. 对每个 UAV Patch 中心计算 `K⁻¹[u,v,1]ᵀ`，用前两维编码相机坐标系中的射线。卫星 Patch 中心减去裁图像素坐标下的 XY 先验，逆旋转到先验航向坐标系，再除以 256 px。两侧使用独立的位置编码。预测点云、重力和尺度不参与这两套位置编码。
2. UAV Patch 作 Q，地图 Patch 作 K 和 V。拼接 12 个头并做 L2 归一化，余弦相似度除以 0.1 后在有效地图块上做 Softmax。同一张匹配概率矩阵读取地图视觉特征和 64 维地图位置编码。图像块融合视觉输出、匹配地图位置和射线编码。
3. 每帧的相机 Token 和图像块经过两层空间自注意力，图像块使用二维 RoPE。将 8 个相机摘要与加入 log(AGL 米数 / 50) 编码的 Satellite View 拼接，经过一层跨帧自注意力。
4. 汇总后的 View 预测局部 XY、航向和对数高度共 4 个修正量。局部 XY 每轴最大修正 256 px，首帧 XY 损失也按 256 px 归一化。裁图上的距离乘以当前 GSD 得到米制距离，绝对位置通过裁图的 `pixel_to_global` 仿射变换恢复。SAH 将逐帧竖直方向旋转到统一坐标系后取均值并归一化，对数尺度取整窗均值。重建和联合投影监督保持不变。
5. 修正后的 `geo_state.phi` 和 `geo_state.agl_px` 直接用于整窗投影、监督和流式传递。修正头零初始化，训练开始时沿用输入的首帧位置、航向和高度。重力和尺度独立预测。

流式窗口保存 Solver 输出的 View。下一窗口通过 `history_proj` 把它加到初始 View 上，即使没有重叠 Tile 也会传递。地图 Patch 只恢复命中 Tile 的历史。SAH 汇总后的 View 仅用于本窗口的位姿修正，修正结果通过下一窗口的位姿先验传递。

## 怎么训练

| 默认计划 | 训练方式 |
| --- | --- |
| **Stage 1 · 单窗口定位** · 第 1～55,000 步 | 每次独立取 8 帧，给首帧加随机误差，学习修正初值。 |
| **Stage 2 · 流式定位** · 第 55,001～80,000 步 | 连跑 5 个窗口，相邻窗口固定重叠 2 帧，5 个窗口共用 32 帧。只给第一个窗口加噪声，后面继承预测位姿和特征。每个窗口更新一次参数，梯度不跨窗口回传。 |

- **采样**　随机选起点和帧间隔（1～5 帧），每段训练序列只抽一次地图分辨率（0.15～0.30 米/像素），所有窗口共享同一网格。验证固定为 0.2 米/像素。
- **视场增强**　两个阶段都以 50% 概率对整段训练序列做随机裁剪，放大倍率在 1.0～1.2 之间均匀采样，主点偏移约束在各轴尺寸的约 5% 以内。RGB 和深度按同一范围从原图裁出，缩放至 252×448，同步更新焦距和主点。Stage 2 的 5 个窗口 共用同一变换。验证和推理使用完整视野。
- **初值**　水平偏移距离在 0～10 米均匀采样，方向随机。航向 ±20°，横滚和俯仰各 ±10°，高度 ±20%。
- **首帧监督**　首帧 XY、航向、高度分别监督，权重为 1、0.5、0.5。XY 误差用 256 像素归一化，航向用两个单位向量的距离。
- **联合投影监督**　用预测的首帧 XY、航向、重力和尺度，将整窗相机中心和有效点云投到地图上。相机与点云的 XY 都在地图裁图坐标中比较，点云高度用预测的首帧离地高度换算到地图参考平面。两项损失 `sat_camera_xy` 和 `sat_point_3d` 都会更新 SAH 的 XY、航向修正以及 SAH 的重力和尺度预测，点云高度还会监督 AGL。
- **辅助任务**　训练时，匹配分支取最后一轮 Solver 特征经过 SAH 投影、逐头归一化后的 Q 和 K。复用整窗打分时拼接 12 个头并做 L2 归一化后的描述子，得到 UAV 描述子 [8,576,768] 和卫星描述子 [N,768]。双向匹配损失监督全部 8 帧，温度 0.1，损失权重 0.1。匹配损失与定位损失共同更新 SAH 的 Q、K 投影。地图高度头保留 DINO 跳连，预测地表相对高低，输出不参与 SAH 投影。
- **参数**　冻结 DINO 和基础求解器，训练光线编码、图像与地图的交互模块和各个预测头。

训练和验证共用同一套先验扰动。每个独立窗口或流式序列的首窗同时扰动 XY、航向、横滚、俯仰和高度，后续窗口继承预测。训练随轮次更新随机种子，验证固定种子，便于比较不同检查点。

`--noise-steps` 决定单窗口阶段的长度。相机 XY 和 Point 3D 的投影权重在这一阶段从 0.1 线性升至 1，流式阶段和验证时固定为 1。训练日志中的 `projection_weight` 记录该倍率。

### 怎样减少对齐变量之间的误差补偿

- **尺度监督**　逐帧预测米制对数尺度。预测和 GT 都减去 log(GSD) 后在对数像素尺度下比较。使用 L1 损失，`scale_weight` 为 0.5。
- **重力监督**　用每帧 GT 相机坐标系中的竖直方向独立监督预测重力，`gravity_weight` 为 0.5。

## 运行

使用 Python 3.11 或 3.12。先在 [数据清单](train/config/movingdrone.json) 中填写本机数据路径，并准备 `checkpoints/solv3r.safetensors`。默认参数见 [tiles.json](train/config/tiles.json)。

```bash
pip install -e '.[train,eval]'
GPUS=1 bash train/run.sh --output experiments/terra3r
```

**只微调单窗口定位 1,000 步**时，把总步数和 Stage 1 步数都设为 1,000。下面的例子从已有权重开始，输出到新目录。

```bash
GPUS=1 bash train/run.sh --checkpoint /path/to/stage1_step_055000.pt \
  --steps 1000 --noise-steps 1000 --output experiments/finetune_1k
```

训练可从 Solv3R 基础权重初始化。Terra3R 整模权重只支持当前 v23 架构。`--checkpoint` 只加载模型权重，`--resume` 同时恢复训练进度和优化器状态。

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

在 [tiles.json](train/config/tiles.json) 的 `window` 中设置每窗帧数 `window_size`、流式重叠帧数 `overlap` 和步长 `window_step`。步长必须等于每窗帧数减去重叠帧数，至少重叠 1 帧。Stage 2 训练、流式验证和推理共用固定步长。流式推理默认使用检查点保存的窗口配置，可用 `--config train/config/tiles.json` 覆盖。

默认每窗 8 帧，流式验证和推理固定重叠 2 帧，依次处理第 0～7、6～13、12～19 帧。**位姿图只在流式推理时使用**，默认联合调整最近 5 个窗口。重叠帧采用较新窗口的结果，每帧只导出一次。

输出包括轨迹 `trajectory.csv`、窗口记录 `windows.jsonl`、点云 PLY、交互式 HTML 和地图投影 PNG。导出的 Z 以整段飞行的首帧为零，修正后的相机高度另存为 `refined_agl_m`。

[网络](terra3r/network/network.py) · [损失](terra3r/loss/) · [训练](train/train_terra3r.py) · [单窗口可视化](eval/visualize_tiles_val.py) · [地图消融](eval/ablation.py) · [流式推理](eval/streaming.py)

本项目基于 [Solv3R](https://github.com/ubc-vision/solv3r) 和 [DVLT](https://github.com/nv-tlabs/dvlt)。上游版权及许可声明见 [LICENSE](LICENSE) 和各源文件。
