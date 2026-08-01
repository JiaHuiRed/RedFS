# 🎬 Video Face Swap

基于 insightface inswapper_128 的视频换脸工具，GUI + CLI 双入口，开箱即用。

原仓库只提供命令行与 ComfyUI 工作流，且默认跑 CPU。本仓库改造了三条：图形界面（Tkinter，零新依赖）、GPU 加速（CUDA/DML/CPU 自动探测）、H.264 高质量编码。换脸效果端到端做了颜色校正与锐化，肤色过渡不再有接缝。

## ✨ 特性

- 🖥️ **GUI 界面** - `swap.bat` 双击即用，实时日志 + 进度条
- ⚡ **GPU 加速** - CUDA 优先，自动回退 DML/CPU；Blackwell (RTX 50系) 已实测
- 🎨 **画质优化** - 直方图匹配调肤色 + 反锐化 + 椭圆羽化融合
- 🎞️ **H.264 编码** - `--crf` 控制质量，默认 16，体积小画质好
- 🧠 **三种预设** - 极速 / 均衡 / 高质量，自动联动降采样与增强
- 📦 **模型自动下载** - 首次运行自动检测缺失模型

## 📦 安装

需要 **Python 3.11**（换脸依赖 3.10 装不上，见下文注意事项）：

```bash
pip install -r requirements.txt
# GPU 额外需要：
pip install onnxruntime-gpu nvidia-cudnn-cu12
```

首次运行会自动下载模型：
- `~/.insightface/models/buffalo_l/`（检测/识别）
- `~/.insightface/models/inswapper_128.onnx`（换脸核心）

## 🚀 使用

**图形界面**（推荐）：

```bash
swap.bat
# 或 python gui.py
```

**命令行**：

```bash
# 基本换脸（输出到 ./video/）
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4

# 指定输出、区间与编码质量
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4 \
  -o out.mp4 --start-frame 0 --end-frame 300 --crf 18 --device cuda

# 预处理参考图（改善大角度/模糊源图）
python engine/video_face_swap.py preprocess --source ref.jpg
```

## ⚙️ 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--det-size` | `640` | 检测尺寸，视频人脸过小可调大（更慢） |
| `--crf` | `16` | H.264 质量 0-51，越小越清晰文件越大；`0` 跳过重编码 |
| `--skip-frames` | `0` | 跳帧提速（极速预设=2） |
| `--start-frame` / `--end-frame` | `0` / `-1` | 处理区间 |
| `--target` | - | 目标锁定，只换指定人脸 |
| `--target-threshold` | `0.2` | 人脸匹配阈值，越低越宽松 |
| `--enhance` | 关 | GFPGAN 增强（**GPU 模式不可用**，见下） |

输出默认写到项目根 `video/` 目录（自动创建）。

## ⚠️ 注意事项

- **GPU 模式禁用 GFPGAN 增强**：torch 与 onnxruntime 同进程会因 cuDNN DLL 冲突导致 CUDA 静默降级。要增强请用 CPU 模式，或先跑增强再另跑换脸。
- **换脸后不像**：先跑 `preprocess` 优化参考图。
- **处理慢**：`--skip-frames 2` 或调小 `--det-size`。

## 📁 项目结构

```
├── gui.py                     # GUI 入口
├── menu.py                    # 命令行菜单入口
├── swap.bat                   # Windows 双击启动（指向 Python 3.11）
├── engine/
│   ├── video_face_swap.py     # 核心引擎（CLI）
│   ├── gfpgan_light.py        # GFPGAN 轻量封装
│   └── model_downloader.py    # 模型自动下载
├── examples/                  # 示例素材
└── docs/                      # 详细文档
```

## 📄 版本

详见 [VERSION.md](VERSION.md)

## 📄 许可证

MIT License（fork 自 [WangYunchao2023/video-face-swap](https://github.com/WangYunchao2023/video-face-swap)）
