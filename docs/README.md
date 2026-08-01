# 视频换脸工具 - 详细文档

## 快速开始

### 1. 环境准备

需要 **Python 3.11**（3.10 装不上 onnxruntime-gpu 的依赖版本）：

```bash
pip install -r requirements.txt
# GPU 加速额外需要：
pip install onnxruntime-gpu nvidia-cudnn-cu12
```

模型首次运行自动下载：
- `~/.insightface/models/buffalo_l/`（人脸检测 + 识别，约 300MB）
- `~/.insightface/models/inswapper_128.onnx`（换脸模型，528MB）
- GFPGANv1.4.pth（仅增强用，放 `~/ComfyUI/models/facerestore_models/`）

### 2. 图形界面（推荐）

双击 `swap.bat`，或 `python gui.py`。

操作流程：
1. 选择参考照片（要换成谁的脸）与目标视频
2. 选设备（cuda / auto / cpu）与质量预设
3. 点「开始处理」，实时看日志与进度
4. 完成后点「打开输出目录」

三个预设的区别：

| 预设 | 降采样 | 跳帧 | GFPGAN 增强 |
|------|--------|------|-------------|
| 极速 | 720p | 2 | 关 |
| 均衡 | 1080p | 0 | 开 |
| 高质量 | 原分辨率 | 0 | 开 |

> GPU 模式下增强自动禁用：torch 与 onnxruntime 同进程会因 cuDNN DLL 冲突导致 CUDA 静默降级 CPU，这是引擎级限制。

### 3. 命令行

```bash
# 基本换脸
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4

# 指定输出
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4 -o out.mp4

# 处理区间 + 编码质量
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4 \
  --start-frame 0 --end-frame 600 --crf 18

# 目标锁定（只换指定人脸）
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4 -t target.jpg

# 跳帧提速
python engine/video_face_swap.py swap -s ref.jpg -v input.mp4 --skip-frames 2

# 预处理参考图（改善大角度/模糊源图，输出对齐+增强图）
python engine/video_face_swap.py preprocess --source ref.jpg
```

### 4. 命令行菜单

`python menu.py` 提供交互式菜单（预设选择、增强开关、目标锁定），适合不想敲参数的场景。

## 画质优化原理

换脸流程在 inswapper 输出后做了三件事：

1. **颜色校正**：把换脸区域的直方图匹配到原视频对应区域（CDF 插值逐通道映射），肤色与人脸轮廓自然过渡
2. **锐化**：反锐化掩模（unsharp mask），补偿 inswapper 128x128 上采样损失
3. **羽化融合**：椭圆 mask + 高斯模糊边缘，alpha 混合回原帧，替换 inswapper 原始的阈值+膨胀融合

最后整片走 H.264 (`libx264`) 重编码，`--crf` 越小越清晰。默认 16 在 1080p 下约 2.6Mbps，比 mp4v 体积小 27% 且无块状噪点。

## 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 未检测到人脸 | 图片太小/角度太极端 | 先跑 `preprocess`；换更正的参考图 |
| 换脸后不像 | 嵌入质量差 | 预处理参考图；调大 `--det-size` |
| 处理慢 | 视频长/分辨率高 | `--skip-frames 2`；极速预设 |
| CUDA 报错 | 显存不足/驱动旧 | 重启释放显存；`--device cpu` |
| GPU 模式增强勾选灰了 | torch 冲突限制 | 用 CPU 模式增强，或先增强后换脸 |
| 模型下载失败 | 网络问题 | 手动下载放到 `~/.insightface/models/` |
