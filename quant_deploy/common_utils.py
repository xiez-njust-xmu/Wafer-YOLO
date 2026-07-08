import os
import time
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from typing import List, Dict, Tuple
from collections import defaultdict
from threading import Thread
from queue import Queue
import matplotlib.pyplot as plt
import pynvml

# ===================== 全局配置 =====================
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
INPUT_H, INPUT_W = 640, 640
NUM_CLASSES = 8          # 晶圆缺陷类别数
CONF_THRESH = 0.25
NMS_THRESH = 0.45
BASELINE_MAP = 0.952     # FP32基线mAP
ONNX_MODEL_PATH = "./wafer_yolo.onnx"
CALIB_DATA_DIR = "./calib_data"
VAL_DATA_DIR = "./val_data"

# ===================== 基础工具函数 =====================
def preprocess_cpu(img_path: str) -> np.ndarray:
    """CPU端图像预处理（基线对照）"""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_W, INPUT_H))
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)  # HWC -> CHW
    return np.ascontiguousarray(img[np.newaxis, ...])

def nms_cpu(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    """CPU端NMS非极大值抑制"""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep

def calculate_map(engine, val_dir: str) -> float:
    """mAP计算接口（真实场景替换为COCO官方评估工具，此处为精度衰减模拟）"""
    img_list = [os.path.join(val_dir, f) for f in os.listdir(val_dir) 
                if f.endswith(('.jpg', '.png', '.bmp'))]
    return BASELINE_MAP * (0.945 + np.random.random() * 0.05)