# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: returns the sky mask directly. The ONNX sky segmentation model is from
# https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing (downloaded from huggingface.co/JianyuanWang/skyseg).
"""Sky segmentation (onnxruntime), used to leave the sky out of outdoor point clouds."""
from __future__ import annotations

from functools import lru_cache
import os
import urllib.request

import numpy as np

SKYSEG_ONNX_PATH = "skyseg.onnx"
SKYSEG_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"


@lru_cache(maxsize=1)
def _load_session(intra_op_num_threads=4, inter_op_num_threads=1):
    """The skyseg ONNX model, downloaded to ./skyseg.onnx on first use."""
    import onnxruntime

    if not os.path.exists(SKYSEG_ONNX_PATH):
        print(f"Downloading {SKYSEG_ONNX_PATH}...")
        tmp = SKYSEG_ONNX_PATH + ".part"
        urllib.request.urlretrieve(SKYSEG_URL, tmp)
        os.replace(tmp, SKYSEG_ONNX_PATH)
    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = intra_op_num_threads
    opts.inter_op_num_threads = inter_op_num_threads
    available = onnxruntime.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    return onnxruntime.InferenceSession(SKYSEG_ONNX_PATH, sess_options=opts, providers=providers)


def segment_sky(images):
    """images (S, 3, H, W) torch tensor in [0, 1] -> (S, H, W) bool, True on sky."""
    import cv2

    session = _load_session()
    height, width = images.shape[-2:]
    masks = []
    for image in (images.permute(0, 2, 3, 1) * 255).byte().cpu().numpy():
        scores = _run_skyseg(session, image)
        masks.append(cv2.resize(scores, (width, height)) >= 32)
    return np.stack(masks)


def _run_skyseg(session, image):
    import cv2

    x = cv2.resize(image, (320, 320)).astype(np.float32)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    x = (x / 255 - mean) / std
    x = x.transpose(2, 0, 1)[None].astype("float32")
    out = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: x})
    out = np.array(out).squeeze()
    out = (out - np.min(out)) / (np.max(out) - np.min(out))
    out *= 255
    return out.astype("uint8")
