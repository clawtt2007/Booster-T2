# Booster-T2 踢球动作重定向

从固定机位视频用 GVHMR 恢复世界坐标下的 SMPL-X 人体动作，再用 GMR 将它重定向到 Booster T2 的 31 自由度模型。仓库提供可复跑的脚本与一组已验收的 T2 轨迹。[MuJoCo 动作预览](examples/t2_kick/kick_t2_reference.mp4)

## 输入与输出

| 项目 | 格式 |
| --- | --- |
| 视频 | 固定机位、恒定 30 FPS。踢球示例使用 1280×720 视频、24 mm 全画幅等效焦距，以第 70 帧（从 0 开始）作为站立标定帧。 |
| GVHMR 结果 | `gvhmr/input/hmr4d_results.pt`，含世界坐标参数 `smpl_params_global` 和相机内参 `K_fullimg`。 |
| T2 轨迹 | `kick_t2.csv`，每帧 38 列，依次为根位置（米）、根四元数 `xyzw`、按 `T2_JOINT_NAMES` 排列的 31 个关节角（弧度）。 |
| IK 标定 | `kick_t2.ik.json`，记录人体缩放、连杆映射、位置及方向权重和世界 Z 轴站立高度偏移。 |

示例轨迹共 171 帧，30 FPS，时长 5.7 秒。CSV 表头与 Booster Assets 的 `t2_dance.csv` 一致。读取本项目轨迹时将输入采样率设为 30 FPS。[示例 CSV](examples/t2_kick/kick_t2.csv) · [示例 IK 标定](examples/t2_kick/kick_t2.ik.json) · [Booster Assets 格式说明](https://github.com/BoosterRobotics/booster_assets/blob/12a97516f57469078707afb587a5f84c1cb110d1/README.md#motion-csv-format)

| 已保存的输入和人体动作 | 文件 |
| --- | --- |
| 踢球视频 | [原始录像](examples/t2_kick/video/kick_original.mp4) · [推理使用的 30 FPS 视频](examples/t2_kick/video/kick_1_30fps.mp4) |
| GVHMR 预测 | [hmr4d_results.pt](examples/t2_kick/gvhmr/hmr4d_results.pt) |
| GVHMR 预览 | [原画面叠加](examples/t2_kick/gvhmr/1_incam.mp4) · [世界坐标回放](examples/t2_kick/gvhmr/2_global.mp4) · [并排对照](examples/t2_kick/gvhmr/input_3_incam_global_horiz.mp4) |

## 准备环境

需要 Linux x86-64、Conda、`uv`、FFmpeg（含 `ffprobe`）和可用的 NVIDIA CUDA 驱动。已在 RTX 5060 Laptop GPU、Python 3.10.22、PyTorch 2.7.1+cu128 和 MuJoCo 3.17.0 上验证。以下命令中的 Python 扩展从源码构建时需要 C/C++ 编译工具链。

```bash
git clone https://github.com/clawtt2007/Booster-T2.git
cd Booster-T2
git submodule update --init

conda create -y -n gvhmr --override-channels -c conda-forge python=3.10 pip
conda create -y -n gmr --override-channels -c conda-forge python=3.10 pip

gvhmr_python=$(conda run -n gvhmr python -c 'import sys; print(sys.executable)')
gmr_python=$(conda run -n gmr python -c 'import sys; print(sys.executable)')

uv pip install --python "$gvhmr_python" 'setuptools==78.1.0' wheel 'numpy==1.23.5' 'cython==3.3.2'
uv pip install --python "$gvhmr_python" \
  --index https://download.pytorch.org/whl/cu128 \
  --no-build-isolation-package chumpy --no-build-isolation-package cython-bbox \
  -r requirements/gvhmr-cu128.lock.txt -e ./GVHMR

uv pip install --python "$gmr_python" \
  --index https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
uv pip install --python "$gmr_python" -e ./GMR -e ./booster_assets \
  'mink==1.3.0' 'mujoco==3.17.0' 'daqp==0.12.0' \
  'smplx @ git+https://github.com/vchoutas/smplx@1265df7ba545e8b00f72e7c557c766e15c71632f'

conda run -n gvhmr python -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda"))'
conda run -n gvhmr python -m pip check
conda run -n gmr python -m pip check
```

按 GVHMR 官方安装说明获取模型权重和人体模型，并保留以下路径及文件名。本项目的 `run_gvhmr.py` 会核对四个推理权重的 SHA-256。GMR 与 GVHMR 共用 SMPL-X 中性模型。[GVHMR 权重与人体模型说明](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md)

```text
GVHMR/inputs/checkpoints/
├── gvhmr/gvhmr_siga24_release.ckpt
├── hmr2/epoch=10-step=25000.ckpt
├── vitpose/vitpose-h-multi-coco.pth
├── yolo/yolov8x.pt
└── body_models/
    ├── smpl/SMPL_NEUTRAL.pkl
    └── smplx/SMPLX_NEUTRAL.npz
```

## 运行

从仓库根目录执行即可复跑踢球示例。处理新视频时按实际输入设置视频路径、全画幅等效焦距和站立帧。

```bash
./t2_kick/retarget_video_t2.py \
  --video examples/t2_kick/video/kick_1_30fps.mp4 \
  --f-mm 24 \
  --calibration-frame 70
```

脚本在 `gvhmr` 环境中用 GPU 运行上游 demo（固定机位），再在 `gmr` 环境中求解 T2 的逆运动学。每次执行会在 `t2_kick/retarget_outputs/` 创建运行目录，终端的 `Output directory` 行给出绝对路径。

如果已有 GVHMR 预测，可直接复跑 GMR。

```bash
./t2_kick/retarget_video_t2.py \
  --gvhmr-results examples/t2_kick/gvhmr/hmr4d_results.pt \
  --calibration-frame 70
```

## T2 标定和验收

`retarget_t2.py` 加载官方 `T2_31dof.xml`，在当前进程中向 GMR 注册 `booster_t2`。它使用站立帧对齐初始朝向，根据骨盆到踝的距离计算缩放，并沿世界坐标 Z 轴补回站立高度。逐帧求解后，脚本对轨迹轻度平滑，并根据脚部碰撞盒调整根高度。较低一侧的足底距平地约 3 mm，此处理适用于至少一脚接近地面的片段。[T2 适配脚本](t2_kick/retarget_t2.py) · [GMR 上游支持列表](https://github.com/YanjieZe/GMR/blob/25f56db79ac411258b377b6d4ccba0c8ff3372ac/README.md#supported-robots-and-data-formats)

验收时先用 GVHMR 生成的 `1_incam.mp4` 和 `2_global.mp4` 校对人体动作，再用 MuJoCo 回放 T2 的 CSV，检查助跑、支撑脚、摆腿和收脚的时序。示例已检查帧数、关节顺序、四元数归一化和 T2 关节限位。
