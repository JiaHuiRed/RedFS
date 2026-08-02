# -*- coding: utf-8 -*-
"""Hyperswap 换脸模型封装（facefusion models-3.3.0 hyperswap_1a_256.onnx）

接口兼容 insightface INSwapper.get()，可平替 video_face_swap 里的 self.swapper。

Hyperswap 规格（facefusion 3.8.0 源码确认）：
- 输入 256x256（arcface_128 warp template，与 inswapper 相同裁剪模板，仅尺寸翻倍）
- source = source_face.normed_embedding（直接吃归一化嵌入，无需 inswapper 的 emap 点乘变换）
- 归一化 mean/std = 0.5/0.5
- fp16 权重（onnxruntime 自动处理，喂 float32 即可）

许可证 ResearchRAIL（非商用研究用途）。
"""
import numpy as np
import cv2


class HyperswapSwapper:
    def __init__(self, model_path: str, session):
        self.model_path = model_path
        self.session = session
        self.input_size = (256, 256)
        inputs = session.get_inputs()
        names = [i.name for i in inputs]
        # 按输入名匹配 source/target；找不到则按 inswapper 惯例
        # （input[0] = target 裁剪图, input[1] = source 嵌入）回退
        self.target_input = next((n for n in names if n == "target"), None)
        self.source_input = next((n for n in names if n == "source"), None)
        if self.source_input is None or self.target_input is None:
            if len(names) >= 2:
                self.target_input = self.target_input or names[0]
                self.source_input = self.source_input or names[1]
            else:
                raise ValueError("无法解析 hyperswap 模型输入名: %s" % names)
        self.output_names = [o.name for o in session.get_outputs()]

    def get(self, img, target_face, source_face, paste_back=False):
        """换脸。返回 (bgr_fake, M)，与 INSwapper.get() 同签名。

        img: BGR 帧
        target_face: 目标人脸（被换的人）
        source_face: 参考人脸（换成的人）
        """
        from insightface.utils import face_align
        aimg, M = face_align.norm_crop2(img, target_face.kps, self.input_size[0])

        # 预处理：BGR→RGB /255 → (x-0.5)/0.5 → CHW → [1,3,256,256] float32
        crop = aimg.astype(np.float32)[:, :, ::-1] / 255.0
        crop = (crop - 0.5) / 0.5
        crop = np.transpose(crop, (2, 0, 1))[None, ...].astype(np.float32)

        # source 嵌入：直接吃归一化嵌入（norm≈1.0）
        emb = np.asarray(source_face.normed_embedding, dtype=np.float32).reshape((1, -1))

        pred = self.session.run(
            self.output_names,
            {self.target_input: crop, self.source_input: emb},
        )[0][0]

        # 后处理：反归一化 *0.5+0.5 → clip(0,1) → RGB→BGR → uint8
        pred = np.transpose(pred, (1, 2, 0))
        pred = pred * 0.5 + 0.5
        pred = np.clip(pred, 0.0, 1.0)
        bgr_fake = (pred[:, :, ::-1] * 255.0).astype(np.uint8)

        if paste_back:
            h, w = img.shape[:2]
            result = cv2.warpAffine(bgr_fake, cv2.invertAffineTransform(M), (w, h))
            return result, M
        return bgr_fake, M
