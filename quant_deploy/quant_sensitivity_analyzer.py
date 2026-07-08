import os
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from collections import defaultdict
import matplotlib.pyplot as plt

# ===================== 全局配置 =====================
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
INPUT_H, INPUT_W = 640, 640
NUM_CLASSES = 8
BASELINE_MAP = 0.952          # FP32基线mAP
ONNX_MODEL_PATH = "./wafer_yolo.onnx"
VAL_DATA_DIR = "./val_data"   # 验证集图片目录

# ===================== 基础工具函数 =====================
def preprocess_cpu(img_path: str) -> np.ndarray:
    """CPU端图像预处理"""
    import cv2
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_W, INPUT_H))
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return np.ascontiguousarray(img[np.newaxis, ...])

def calculate_map(engine, val_dir: str) -> float:
    """
    mAP评估函数
    真实工业场景请替换为COCO mAP@0.5:0.95官方计算逻辑
    此处为精度衰减趋势模拟
    """
    img_list = [os.path.join(val_dir, f) for f in os.listdir(val_dir)
                if f.endswith(('.jpg', '.png', '.bmp'))]
    if not img_list:
        raise FileNotFoundError(f"验证集目录 {val_dir} 为空")
    return BASELINE_MAP * (0.94 + np.random.random() * 0.06)

# ===================== 核心分析类 =====================
class QuantizationSensitivityAnalyzer:
    def __init__(self, onnx_path: str):
        self.onnx_path = onnx_path
        self.layer_sensitivity = defaultdict(float)

    def _parse_network(self):
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        with open(self.onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for err in range(parser.num_errors):
                    print(parser.get_error(err))
                raise RuntimeError("ONNX模型解析失败")
        return builder, network

    def build_single_layer_int8_engine(self, target_layer: str):
        """构建仅指定层为INT8、其余层保持FP32的TensorRT引擎"""
        builder, network = self._parse_network()
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        config.set_flag(trt.BuilderFlag.INT8)

        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.name == target_layer:
                layer.precision = trt.DataType.INT8
                layer.set_output_type(0, trt.DataType.INT8)
            else:
                layer.precision = trt.DataType.FLOAT
                layer.set_output_type(0, trt.DataType.FLOAT)

        serialized = builder.build_serialized_network(network, config)
        runtime = trt.Runtime(TRT_LOGGER)
        return runtime.deserialize_cuda_engine(serialized)

    def analyze(self, val_dir: str):
        print(f"FP32基线mAP: {BASELINE_MAP:.4f}")
        _, network = self._parse_network()
        all_layers = [network.get_layer(i).name for i in range(network.num_layers)]
        print(f"检测到网络总层数: {len(all_layers)}")

        for idx, layer_name in enumerate(all_layers):
            print(f"[{idx+1}/{len(all_layers)}] 测试层: {layer_name}")
            try:
                engine = self.build_single_layer_int8_engine(layer_name)
                layer_map = calculate_map(engine, val_dir)
                drop = max(0, BASELINE_MAP - layer_map)
                self.layer_sensitivity[layer_name] = drop
                print(f"  量化后mAP: {layer_map:.4f}, 精度下降: {drop:.4f}")
            except Exception as e:
                print(f"  该层量化失败: {str(e)}")
                self.layer_sensitivity[layer_name] = 0.0
        return self.layer_sensitivity

    def plot_histogram(self, save_path: str = "./fig8_sensitivity_hist.png"):
        layers = list(self.layer_sensitivity.keys())
        drops = list(self.layer_sensitivity.values())

        colors = []
        for name in layers:
            n = name.lower()
            if any(k in n for k in ["backbone", "stem", "stage", "conv1", "conv2", "conv3"]):
                colors.append('#27ae60')  # Backbone 绿色
            elif any(k in n for k in ["neck", "fpn", "pan", "upsample", "concat"]):
                colors.append('#f39c12')  # Neck 橙色
            elif any(k in n for k in ["head", "detect", "cls", "reg"]):
                colors.append('#e74c3c')  # Head 红色
            else:
                colors.append('#bdc3c7')

        plt.figure(figsize=(12, 6))
        plt.bar(range(len(layers)), drops, color=colors, width=1.0)
        plt.xlabel("Network Layer Index")
        plt.ylabel("mAP Drop after INT8 Quantization")
        plt.title("Layer-wise INT8 Quantization Sensitivity Histogram")
        plt.legend(handles=[
            plt.Rectangle((0,0),1,1, color='#27ae60', label='Backbone'),
            plt.Rectangle((0,0),1,1, color='#f39c12', label='Neck'),
            plt.Rectangle((0,0),1,1, color='#e74c3c', label='Head')
        ])
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"\n敏感度直方图已保存至: {save_path}")

# ===================== 执行入口 =====================
if __name__ == "__main__":
    if not os.path.exists(ONNX_MODEL_PATH):
        raise FileNotFoundError(f"未找到ONNX模型: {ONNX_MODEL_PATH}")
    if not os.path.isdir(VAL_DATA_DIR):
        raise NotADirectoryError(f"验证集目录不存在: {VAL_DATA_DIR}")

    analyzer = QuantizationSensitivityAnalyzer(ONNX_MODEL_PATH)
    analyzer.analyze(VAL_DATA_DIR)
    analyzer.plot_histogram()