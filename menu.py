"""Video Face Swap - Interactive Menu"""
import sys
import os
import subprocess
import shutil

if sys.platform == "win32":
    os.system("chcp 65001 >nul")

BASE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(BASE, "engine", "video_face_swap.py")

# ── quality presets ──────────────────────────────────────────────────

_P = {
    "mode": 2,
    "name": "均衡",
    "resize_w": 1080,
    "skip": 0,
    "enhance": True,
    "sex_filter": False,
}

_PRESETS = {
    1: {"name": "极速",  "resize_w": 720,  "skip": 2, "enhance": False},
    2: {"name": "均衡",  "resize_w": 1080, "skip": 0, "enhance": True},
    3: {"name": "高质量", "resize_w": 0,    "skip": 0, "enhance": True},
}

def _apply(n: int):
    p = _PRESETS[n]
    _P["mode"] = n
    _P["name"] = p["name"]
    _P["resize_w"] = p["resize_w"]
    _P["skip"] = p["skip"]
    _P["enhance"] = p["enhance"]

# ── helpers ──────────────────────────────────────────────────────────

_FFMPEG_OK = False
_FFMPEG = "ffmpeg"

def _find_ffmpeg():
    global _FFMPEG_OK, _FFMPEG
    if _FFMPEG_OK:
        return True
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        _FFMPEG = get_ffmpeg_exe()
    except Exception:
        pass
    try:
        subprocess.run([_FFMPEG, "-version"],
                       capture_output=True, check=True)
        _FFMPEG_OK = True
    except Exception:
        _FFMPEG_OK = False
    return _FFMPEG_OK

def _get_width(path: str) -> int:
    import cv2
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return w

def _resize_for(input_path: str, target_w: int) -> str:
    """Downscale so width <= target_w. Returns temp path or original."""
    w = _get_width(input_path)
    if w <= target_w:
        return input_path
    base, ext = os.path.splitext(input_path)
    temp = f"{base}_resized{ext}"
    print(f"  [缩放] {w}x → ≤{target_w}px: {os.path.basename(temp)}")
    subprocess.run([
        _FFMPEG, "-y", "-i", input_path,
        "-vf", f"scale={target_w}:-2",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "copy",
        temp
    ], check=True, capture_output=True)
    return temp

def cls():
    os.system("cls" if sys.platform == "win32" else "clear")

def header(title: str, color_code: str = "0B"):
    os.system(f"color {color_code}")
    cls()
    bar = "=" * 56
    print(f"\n  {bar}")
    print(f"  {title:^54s}")
    print(f"  {bar}\n")

def run(cmd: list[str], temp_files=None):
    print(f"  [+] 执行: {' '.join(cmd)}")
    print()
    r = subprocess.run(cmd, cwd=BASE)
    print()
    if temp_files:
        for f in temp_files:
            try:
                if os.path.isfile(f):
                    os.remove(f)
            except OSError:
                pass
    if r.returncode == 0:
        print("  [ok] 完成！")
    else:
        os.system("color 0C")
        print(f"  [!] 出错，退出码 {r.returncode}")
    print()
    input("  按 Enter 继续...")
    return r.returncode

def prompt(text: str) -> str:
    return input(f"  {text}: ").strip().strip('"')

def _quality_badge() -> str:
    e = "增强" if _P["enhance"] else "无增强"
    r = f"{_P['resize_w']}p" if _P["resize_w"] else "原画"
    s = f"跳帧{_P['skip']}" if _P["skip"] else "全帧"
    g = "仅同性" if _P["sex_filter"] else "全性别"
    return f"{_P['name']} ({r}/{s}/{e}/{g})"

def _swap_cmd(s: str, v: str, o: str | None = None) -> tuple[list[str], str | None]:
    """Build swap command respecting quality preset. Returns (cmd, temp_video)."""
    video, temp = _maybe_resize(v)
    cmd = ["python", ENGINE, "swap", "-s", s, "-v", video,
           "--preprocess", "--device", "cuda"]
    if _P["sex_filter"]:
        cmd.append("--sex-filter")
    if _P["skip"]:
        cmd.extend(["--skip-frames", str(_P["skip"])])
    if _P["enhance"]:
        cmd.append("--enhance")
    if o:
        cmd.extend(["-o", o])
    return cmd, temp

def _maybe_resize(path: str) -> tuple[str, str | None]:
    if _P["resize_w"] > 0 and _find_ffmpeg():
        temp = _resize_for(path, _P["resize_w"])
        if temp != path:
            return temp, temp
    return path, None

# ── quality selector ─────────────────────────────────────────────────

def select_quality():
    cls()
    bar = "=" * 56
    print(f"\n  {bar}")
    print(f"  {'请选择处理质量':^54s}")
    print(f"  {bar}\n")
    for k, v in _PRESETS.items():
        e = "✓" if v["enhance"] else "✗"
        s = f"跳帧{v['skip']}" if v["skip"] else "全帧"
        r = f"{v['resize_w']}p" if v["resize_w"] else "原画"
        cur = " ← 当前" if _P["mode"] == k else ""
        print(f"    {k}.  {v['name']:<6s}  {r}/{s}/增强{e}  {cur}")
    g = "开" if _P["sex_filter"] else "关"
    print(f"    4.  性别过滤（仅换同性）: 当前{g}")
    print(f"\n  极速 = 720p + 跳帧 ➔ 省时省显存")
    print(f"  均衡 = 1080p + 全帧 + 增强 ➔ 画质速度兼顾")
    print(f"  高质量 = 原画 + 全帧 + 增强 ➔ 最慢")
    print(f"\n  （可用 ffmpeg 预降采样输入视频）")
    print()
    c = input("  请选择 [1-4] (留空不变): ").strip()
    if c in ("1", "2", "3"):
        _apply(int(c))
        print(f"\n  [ok] 切换至「{_P['name']}」模式")
        input("  按 Enter 继续...")
    elif c == "4":
        _P["sex_filter"] = not _P["sex_filter"]
        print(f"\n  [ok] 性别过滤已{'开启' if _P['sex_filter'] else '关闭'}："
              f"{'仅换与参考同性别的目标人脸' if _P['sex_filter'] else '视频中所有人脸都会替换'}")
        input("  按 Enter 继续...")

# ── menus ────────────────────────────────────────────────────────────

def main_menu():
    while True:
        header("视频换脸工具  v3.5")
        b = _quality_badge()
        print(f"     质量: {b}")
        print()
        print("     1.  快速换脸（预处理 + 换脸 + 增强）")
        print("     2.  预处理参考图（对齐 + 增强 + 提取嵌入）")
        print("     3.  高级功能")
        print("     0.  退出")
        print()
        c = input("  请输入选项 [0-3]: ").strip()
        if c == "1":
            quick_swap()
        elif c == "2":
            preprocess()
        elif c == "3":
            advanced_menu()
        elif c == "0":
            sys.exit(0)

def quick_swap():
    header("快速换脸", "0A")
    print(f"  当前质量: {_quality_badge()}\n")
    s = prompt("参考照片 (拖入或输入路径)")
    v = prompt("目标视频 (拖入或输入路径)")
    print()
    cmd, temp = _swap_cmd(s, v)
    print("  [开始] 正在处理：预处理 → 换脸" +
          (" + 增强" if _P["enhance"] else "") + "...\n")
    run(cmd, [temp] if temp else None)

def preprocess():
    header("预处理参考图", "0A")
    s = prompt("参考照片 (拖入或输入路径)")
    print("\n  [开始] 正在预处理：自动对齐 + 面部增强 + 提取嵌入...\n")
    run(["python", ENGINE, "preprocess", "-s", s])

def advanced_menu():
    while True:
        header("高级功能", "0E")
        b = _quality_badge()
        print(f"     当前质量: {b}")
        print()
        print("     1.  换脸 + 增强（自定义输出路径）")
        print("     2.  仅换脸（不做增强）")
        print("     3.  仅面部增强（对已有视频修复人脸）")
        print("     4.  修改质量设置")
        print("     5.  高清超分（Real-ESRGAN 2x/4x）")
        print("     0.  返回主菜单")
        print()
        c = input("  请输入选项 [0-5]: ").strip()
        if c == "1":
            adv_swap_enhance()
        elif c == "2":
            adv_swap_only()
        elif c == "3":
            adv_enhance_only()
        elif c == "4":
            select_quality()
        elif c == "5":
            adv_upscale()
        elif c == "0":
            return

def adv_swap_enhance():
    header("换脸 + 增强（自定义路径）", "0A")
    print(f"  当前质量: {_quality_badge()}\n")
    s = prompt("参考照片")
    v = prompt("目标视频")
    o = prompt("输出路径 (留空自动生成)")
    print()
    cmd, temp = _swap_cmd(s, v, o or None)
    run(cmd, [temp] if temp else None)

def adv_swap_only():
    header("仅换脸（无增强）", "0A")
    s = prompt("参考照片")
    v = prompt("目标视频")
    print()
    video, temp = _maybe_resize(v)
    cmd = ["python", ENGINE, "swap", "-s", s, "-v", video,
           "--preprocess", "--device", "cuda"]
    if _P["sex_filter"]:
        cmd.append("--sex-filter")
    if _P["skip"]:
        cmd.extend(["--skip-frames", str(_P["skip"])])
    print("  [开始] 正在换脸（跳过面部增强）...\n")
    run(cmd, [temp] if temp else None)

def adv_enhance_only():
    header("仅面部增强（GFPGAN 修复人脸）", "0A")
    v = prompt("输入视频")
    o = prompt("输出视频")
    print("\n  [开始] 正在逐帧修复...\n")
    run(["python", ENGINE, "enhance", "-v", v, "-o", o,
         "--restore", "gfpgan"])

def adv_upscale():
    header("高清超分（Real-ESRGAN）", "0A")
    v = prompt("输入视频 (拖入或输入路径)")
    s = prompt("放大倍数 [2/4] (默认 2)")
    if s not in ("2", "4"):
        s = "2"
    o = prompt("输出视频 (留空自动生成)")
    if not o:
        base, ext = os.path.splitext(os.path.basename(v))
        o = os.path.join(BASE, "video", f"{base}_upscaled{ext or '.mp4'}")
        os.makedirs(os.path.dirname(o), exist_ok=True)
    print(f"\n  [开始] Real-ESRGAN {s}x 高清超分...\n")
    run(["python", ENGINE, "upscale", "-v", v, "-o", o, "--scale", s])

# ── init check ───────────────────────────────────────────────────────

def check_env():
    header("视频换脸工具  v3.5")
    print("  [1/3] 检查 Python 环境...")
    r = subprocess.run(["python", "--version"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        os.system("color 0C")
        print("  [!] Python 未安装或不在 PATH 中")
        input()
        sys.exit(1)
    print(f"       {r.stdout.strip()}")

    print("  [2/3] 检查核心依赖...")
    r = subprocess.run(
        ["python", "-c", "import insightface,cv2,torch"],
        capture_output=True, text=True)
    if r.returncode != 0:
        print("  [!] 缺少依赖，正在安装...")
        r2 = subprocess.run(["pip", "install", "-r",
                            os.path.join(BASE, "requirements.txt")],
                            cwd=BASE)
        if r2.returncode != 0:
            os.system("color 0C")
            print("  [!] 依赖安装失败")
            input()
            sys.exit(1)
    print("  [ok] 核心依赖就绪")

    print("  [3/3] 检查 ffmpeg...")
    if _find_ffmpeg():
        print("  [ok] ffmpeg 可用（支持预降采样缩画质）")
    else:
        print("  [..] ffmpeg 未安装，降采样功能不可用")
        print("        不影响核心换脸功能")
    print()
    print("  =========================================================")
    print("  提示：将文件/图片拖入窗口即可自动填入路径")
    print("  提示：处理质量可随时在高级菜单中修改")
    print("  =========================================================")
    input("  按 Enter 进入主菜单...")

# ── entry ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        check_env()
        select_quality()
        main_menu()
    except KeyboardInterrupt:
        print("\n  再见！")
        sys.exit(0)
