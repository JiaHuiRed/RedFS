# -*- coding: utf-8 -*-
"""Video Face Swap - GUI (tkinter, zero extra deps)

调 engine/video_face_swap.py 的 CLI 子进程，实时显示日志与进度。
"""
import os
import re
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BASE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(BASE, "engine", "video_face_swap.py")

# 质量预设: resize_w(0=原画) / skip / enhance
PRESETS = {
    "极速":   {"resize_w": 720,  "skip": 2, "enhance": False},
    "均衡":   {"resize_w": 1080, "skip": 0, "enhance": True},
    "高质量": {"resize_w": 0,    "skip": 0, "enhance": True},
}

_PROG_RE = re.compile(r"\[进度\] (\d+)/(\d+) \((\d+)%\)")


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("视频换脸工具 v3.5")
        root.geometry("760x680")
        root.minsize(680, 520)

        self.proc = None          # 当前子进程
        self.q = queue.Queue()    # 子线程 -> 主线程
        self.temp_video = None    # 预降采样临时文件
        self.final_output = None  # 引擎最终输出路径

        self._build_ui()
        self._poll_queue()

    # ── UI ──────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        f = ttk.Frame(self.root, padding=10)
        f.pack(fill="both", expand=True)

        # 文件区
        gf = ttk.LabelFrame(f, text="文件", padding=8)
        gf.pack(fill="x", **pad)
        self.src_var = tk.StringVar()
        self.vid_var = tk.StringVar()
        self.out_var = tk.StringVar()
        rows = [
            ("参考照片", self.src_var, self._pick_src),
            ("目标视频", self.vid_var, self._pick_vid),
            ("输出文件", self.out_var, self._pick_out),
        ]
        for i, (label, var, cb) in enumerate(rows):
            ttk.Label(gf, text=label).grid(row=i, column=0, sticky="w", pady=3)
            e = ttk.Entry(gf, textvariable=var)
            e.grid(row=i, column=1, sticky="ew", padx=6, pady=3)
            ttk.Button(gf, text="浏览...", width=8, command=cb).grid(row=i, column=2, pady=3)
        gf.columnconfigure(1, weight=1)

        # 参数区
        pf = ttk.LabelFrame(f, text="参数", padding=8)
        pf.pack(fill="x", **pad)

        self.dev_var = tk.StringVar(value="cuda")
        self.preset_var = tk.StringVar(value="均衡")
        self.det_var = tk.StringVar(value="0")
        self.crf_var = tk.StringVar(value="16")
        self.skip_var = tk.StringVar(value="0")
        self.start_var = tk.StringVar(value="0")
        self.end_var = tk.StringVar(value="-1")
        self.enh_var = tk.BooleanVar(value=False)
        self.sex_var = tk.BooleanVar(value=False)

        ttk.Label(pf, text="计算设备").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Combobox(pf, textvariable=self.dev_var, state="readonly",
                     values=("cuda", "auto", "cpu"), width=8).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(pf, text="质量预设").grid(row=0, column=2, sticky="w")
        ttk.Combobox(pf, textvariable=self.preset_var, state="readonly",
                     values=tuple(PRESETS), width=8).grid(row=0, column=3, sticky="w", padx=6)
        self.enh_cb = ttk.Checkbutton(pf, text="GFPGAN 增强", variable=self.enh_var)
        self.enh_cb.grid(row=0, column=4, sticky="w", padx=6)
        self.enh_hint = ttk.Label(pf, text="", foreground="#b00")
        self.enh_hint.grid(row=0, column=5, sticky="w")

        ttk.Label(pf, text="检测尺寸").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(pf, textvariable=self.det_var, width=8).grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(pf, text="CRF 画质(0=跳过)").grid(row=1, column=2, sticky="w")
        ttk.Entry(pf, textvariable=self.crf_var, width=8).grid(row=1, column=3, sticky="w", padx=6)
        ttk.Label(pf, text="跳帧").grid(row=1, column=4, sticky="w")
        ttk.Entry(pf, textvariable=self.skip_var, width=8).grid(row=1, column=5, sticky="w", padx=6)

        ttk.Label(pf, text="起始帧").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(pf, textvariable=self.start_var, width=8).grid(row=2, column=1, sticky="w", padx=6)
        ttk.Label(pf, text="结束帧(-1=全部)").grid(row=2, column=2, sticky="w")
        ttk.Entry(pf, textvariable=self.end_var, width=8).grid(row=2, column=3, sticky="w", padx=6)
        ttk.Checkbutton(pf, text="仅换同性", variable=self.sex_var).grid(row=2, column=4, sticky="w", padx=6)

        # 高清修复区（Real-ESRGAN 超分，独立于换脸流程）
        uf = ttk.LabelFrame(f, text="高清修复（Real-ESRGAN 超分，2x/4x）", padding=8)
        uf.pack(fill="x", **pad)
        self.up_vid_var = tk.StringVar()
        self.up_out_var = tk.StringVar()
        self.up_scale_var = tk.StringVar(value="2x")
        ttk.Label(uf, text="目标视频").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(uf, textvariable=self.up_vid_var).grid(row=0, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(uf, text="浏览...", width=8, command=self._pick_up_vid).grid(row=0, column=2, pady=3)
        ttk.Label(uf, text="倍率").grid(row=0, column=3, sticky="w", padx=6)
        ttk.Combobox(uf, textvariable=self.up_scale_var, state="readonly",
                     values=("2x", "4x"), width=4).grid(row=0, column=4)
        ttk.Label(uf, text="输出").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(uf, textvariable=self.up_out_var).grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        ttk.Button(uf, text="浏览...", width=8, command=self._pick_up_out).grid(row=1, column=2, pady=3)
        self.upscale_btn = ttk.Button(uf, text="开始高清修复", command=self.start_upscale)
        self.upscale_btn.grid(row=1, column=3, columnspan=2, sticky="w", padx=6)
        uf.columnconfigure(1, weight=1)

        # 按钮区
        bf = ttk.Frame(f)
        bf.pack(fill="x", **pad)
        self.start_btn = ttk.Button(bf, text="开始处理", command=self.start)
        self.start_btn.pack(side="left")
        self.cancel_btn = ttk.Button(bf, text="取消", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        self.open_btn = ttk.Button(bf, text="打开输出目录", command=self.open_outdir, state="disabled")
        self.open_btn.pack(side="left", padx=6)
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(bf, textvariable=self.status_var).pack(side="right")

        # 进度条
        self.prog = ttk.Progressbar(f, mode="determinate")
        self.prog.pack(fill="x", **pad)

        # 日志区
        lf = ttk.LabelFrame(f, text="日志", padding=4)
        lf.pack(fill="both", expand=True, **pad)
        self.log_txt = tk.Text(lf, height=12, state="disabled", wrap="none",
                               font=("Consolas", 9))
        sb = ttk.Scrollbar(lf, command=self.log_txt.yview)
        self.log_txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_txt.pack(fill="both", expand=True)

        self.preset_var.trace_add("write", self._on_preset)
        self.dev_var.trace_add("write", self._on_device)
        self._on_preset()
        self._on_device()

    # ── 事件 ────────────────────────────────────────────────────────

    def _pick_src(self):
        p = filedialog.askopenfilename(title="选择参考照片",
                                       filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp")])
        if p:
            self.src_var.set(p)

    def _pick_vid(self):
        p = filedialog.askopenfilename(title="选择目标视频",
                                       filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv *.webm")])
        if p:
            self.vid_var.set(p)

    def _pick_out(self):
        p = filedialog.asksaveasfilename(title="输出视频（留空取消=自动生成）",
                                         defaultextension=".mp4",
                                         filetypes=[("MP4", "*.mp4")])
        if p:
            self.out_var.set(p)

    def _pick_up_vid(self):
        p = filedialog.askopenfilename(title="选择要超分的视频",
                                       filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv *.webm")])
        if p:
            self.up_vid_var.set(p)

    def _pick_up_out(self):
        p = filedialog.asksaveasfilename(title="高清修复输出（留空自动生成）",
                                         defaultextension=".mp4",
                                         filetypes=[("MP4", "*.mp4")])
        if p:
            self.up_out_var.set(p)

    def _on_preset(self, *a):
        p = PRESETS.get(self.preset_var.get())
        if p:
            self.skip_var.set(str(p["skip"]))
            self.enh_var.set(p["enhance"])

    def _on_device(self, *a):
        if self.dev_var.get() == "cuda":
            self.enh_var.set(False)
            self.enh_cb.state(["disabled"])
            self.enh_hint.config(text="GPU 模式禁用增强 (torch 冲突)")
        else:
            self.enh_cb.state(["!disabled"])
            self.enh_hint.config(text="")

    # ── 日志 ────────────────────────────────────────────────────────

    def log(self, msg: str):
        self.log_txt.configure(state="normal")
        self.log_txt.insert("end", msg + "\n")
        self.log_txt.see("end")
        self.log_txt.configure(state="disabled")

    def _poll_queue(self):
        try:
            while True:
                item = self.q.get_nowait()
                if item[0] == "line":
                    self.log(item[1])
                elif item[0] == "prog":
                    cur, total, pct = item[1]
                    self.prog["maximum"] = total
                    self.prog["value"] = cur
                    self.status_var.set("处理中 %d%%" % pct)
                elif item[0] == "done":
                    self._on_done(item[1])
                elif item[0] == "err":
                    self._on_err(item[1])
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)

    def _on_done(self, code: int):
        self.proc = None
        self.cancel_btn.config(state="disabled")
        self.start_btn.config(state="normal")
        self.upscale_btn.config(state="normal")
        self.prog["value"] = self.prog["maximum"] if code == 0 else self.prog["value"]
        if self.temp_video and os.path.isfile(self.temp_video):
            try:
                os.remove(self.temp_video)
            except OSError:
                pass
            self.temp_video = None
        if code == 0:
            self.status_var.set("完成")
            self.open_btn.config(state="normal")
            self.log("=" * 40)
            self.log("完成! 输出: %s" % self.final_output)
        else:
            self.status_var.set("失败 (退出码 %d)" % code)
            self.log("=" * 40)
            self.log("处理失败，退出码 %d" % code)

    def _on_err(self, msg: str):
        self.proc = None
        self.cancel_btn.config(state="disabled")
        self.start_btn.config(state="normal")
        self.upscale_btn.config(state="normal")
        self.status_var.set("失败")
        self.log("错误: %s" % msg)

    # ── 启动 / 取消 ─────────────────────────────────────────────────

    def start(self):
        src = self.src_var.get().strip().strip('"')
        vid = self.vid_var.get().strip().strip('"')
        if not src or not os.path.isfile(src):
            messagebox.showerror("缺少文件", "请选择参考照片")
            return
        if not vid or not os.path.isfile(vid):
            messagebox.showerror("缺少文件", "请选择目标视频")
            return

        try:
            det = int(self.det_var.get())
            crf = int(self.crf_var.get())
            skip = int(self.skip_var.get())
            start_f = int(self.start_var.get())
            end_f = int(self.end_var.get())
        except ValueError:
            messagebox.showerror("参数错误", "检测尺寸/CRF/跳帧/起止帧必须为整数")
            return

        self.start_btn.config(state="disabled")
        self.upscale_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.open_btn.config(state="disabled")
        self.status_var.set("准备中...")
        self.prog["value"] = 0

        out = self.out_var.get().strip().strip('"') or None
        dev = self.dev_var.get()
        preset = PRESETS.get(self.preset_var.get(), PRESETS["均衡"])
        enh = self.enh_var.get()  # Tk 变量只能在主线程读，worker 线程不能用
        sex_filter = self.sex_var.get()

        threading.Thread(target=self._worker,
                         args=(src, vid, out, dev, preset, enh,
                               det, crf, skip, start_f, end_f, sex_filter),
                         daemon=True).start()

    def _worker(self, src, vid, out, dev, preset, enh, det, crf, skip, start_f, end_f, sex_filter):
        try:
            self.q.put(("line", "命令: %s" % sys.executable))
            # 预降采样（极速/均衡预设，输入超宽时缩到目标宽度）
            video = vid
            if preset["resize_w"] > 0:
                video = self._maybe_resize(vid, preset["resize_w"])

            cmd = [sys.executable, ENGINE, "swap", "-s", src, "-v", video,
                   "--preprocess", "--device", dev]
            if sex_filter:
                cmd.append("--sex-filter")
            if skip > 0:
                cmd += ["--skip-frames", str(skip)]
            if preset["enhance"] and enh and dev != "cuda":
                cmd.append("--enhance")
            if det > 0:
                cmd += ["--det-size", str(det)]
            if crf > 0:
                cmd += ["--crf", str(crf)]
            if start_f > 0:
                cmd += ["--start-frame", str(start_f)]
            if end_f >= 0:
                cmd += ["--end-frame", str(end_f)]
            if out:
                cmd += ["-o", out]

            self.q.put(("line", "执行: " + " ".join(cmd)))
            self.proc = subprocess.Popen(
                cmd, cwd=BASE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True, errors="replace",
                bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            # 引擎最终输出（自动生成时也需要知道路径）
            self.final_output = out
            if out is None:
                base = os.path.splitext(os.path.basename(vid))[0]
                out_dir = os.path.join(BASE, "video")
                os.makedirs(out_dir, exist_ok=True)
                self.final_output = os.path.join(out_dir, base + "_face_swapped.mp4")

            for line in self.proc.stdout:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                m = _PROG_RE.search(line)
                if m:
                    self.q.put(("prog", (int(m.group(1)), int(m.group(2)), int(m.group(3)))))
                self.q.put(("line", line))
            code = self.proc.wait()
            self.q.put(("done", code))
        except Exception as e:
            self.q.put(("err", str(e)))

    def start_upscale(self):
        vid = self.up_vid_var.get().strip().strip('"')
        if not vid or not os.path.isfile(vid):
            messagebox.showerror("缺少文件", "请选择要超分的视频")
            return
        try:
            scale = int(self.up_scale_var.get().rstrip("x"))
        except ValueError:
            messagebox.showerror("参数错误", "倍率无效")
            return
        out = self.up_out_var.get().strip().strip('"')
        if not out:
            base = os.path.splitext(os.path.basename(vid))[0]
            out_dir = os.path.join(BASE, "video")
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, base + "_upscaled.mp4")

        self.start_btn.config(state="disabled")
        self.upscale_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.open_btn.config(state="disabled")
        self.status_var.set("准备中...")
        self.prog["value"] = 0
        self.final_output = out

        threading.Thread(target=self._upscale_worker,
                         args=(vid, out, scale), daemon=True).start()

    def _upscale_worker(self, vid, out, scale):
        try:
            cmd = [sys.executable, ENGINE, "upscale", "-v", vid, "-o", out,
                   "--scale", str(scale)]
            self.q.put(("line", "执行: " + " ".join(cmd)))
            self.proc = subprocess.Popen(
                cmd, cwd=BASE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True, errors="replace",
                bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for line in self.proc.stdout:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                m = _PROG_RE.search(line)
                if m:
                    self.q.put(("prog", (int(m.group(1)), int(m.group(2)), int(m.group(3)))))
                self.q.put(("line", line))
            code = self.proc.wait()
            self.q.put(("done", code))
        except Exception as e:
            self.q.put(("err", str(e)))

    def _maybe_resize(self, path: str, target_w: int) -> str:
        """降采样使宽度 <= target_w，返回临时路径或原路径。"""
        try:
            import cv2
            cap = cv2.VideoCapture(path)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
        except Exception:
            return path
        if w <= target_w:
            return path
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            ff = get_ffmpeg_exe()
        except Exception:
            return path
        base, ext = os.path.splitext(path)
        temp = "%s_gui_resized%s" % (base, ext)
        self.q.put(("line", "[缩放] %dx%d → ≤%dpx: %s" % (w, int(w), target_w, os.path.basename(temp))))
        r = subprocess.run([ff, "-y", "-i", path, "-vf", "scale=%d:-2" % target_w,
                            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                            "-c:a", "copy", temp],
                           capture_output=True)
        if r.returncode != 0:
            self.q.put(("line", "[缩放] 失败，使用原视频: %s" % r.stderr.decode("utf-8", "replace")[-300:]))
            return path
        self.temp_video = temp
        return temp

    def cancel(self):
        if self.proc and self.proc.poll() is None:
            self.log("取消中...")
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                               capture_output=True)
            except Exception:
                self.proc.terminate()

    def open_outdir(self):
        d = os.path.dirname(self.final_output) if self.final_output else BASE
        if d and os.path.isdir(d):
            os.startfile(d)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
