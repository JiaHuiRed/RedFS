# Video Face Swap - 版本对照表

## 当前版本 (2026-08-01)

| 组件 | 版本 | 路径 | 说明 |
|------|------|------|------|
| 核心引擎 | v3.3.0 | `engine/video_face_swap.py` | GPU 加速 + H.264 + 颜色校正 |
| GUI | v3.4.0 | `gui.py` | Tkinter 图形界面 |

## 更新历史

### v3.4.0 (2026-08-01) — GUI

- 🖥️ Tkinter 图形界面（零新依赖），`swap.bat` 双击即用
- 三种质量预设（极速/均衡/高质量），设备选择联动增强选项
- 实时日志 + 进度条 + 取消/打开输出目录
- 输出目录改为项目根 `video/`（自动创建）

### v3.3.0 (2026-08-01) — 画质与编码

- 🎨 颜色校正：直方图匹配（参考 faceswap match_hist），解决肤色不接
- 🔪 反锐化 + 椭圆羽化融合，替换 inswapper 原始 paste_back
- 🎞️ H.264 重编码：`--crf` 参数（默认 16），体积小 27% 画质更好
- ⚡ GPU 加速：CUDA 优先（Blackwell/RTX 50系 实测），DML/CPU 回退
- 🛠️ 修复 torch 与 onnxruntime 同进程 cuDNN 冲突（albumentations 补丁）

### 历史版本（fork 自上游）

上游 v1.0.0 → v3.2.0 为原作者 Cortana-shadow 维护，包含：
- 智能参数分析（参考图质量评分 + 视频信息）
- 目标锁定模式、多人匹配
- ComfyUI 工作流集成
- ID 保真度优化（512px norm_crop、高质量嵌入）

## Git 标签

```bash
git tag -l
```
