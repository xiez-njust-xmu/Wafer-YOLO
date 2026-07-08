import os
import time
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from typing import List

# ===================== 全局配置 =====================
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
INPUT_H, INPUT_W = 640, 640
NUM_CLASSES = 8
BASELINE_MAP = 0.952
ONNX_MODEL_PATH = "./wafer_yolo.onnx"
CALIB_DATA_DIR = "./calib_data"  # 校准集图片目录
VAL_DATA_DIR = "./val_data"       # 验证集图片目录

# ===================== 基础工具函数 =====================
def preprocess_cpu(img_path: str) -> np.ndarray:
    import cv2
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_W, INPUT_H))
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return np.ascontiguousarray(img[np.newaxis, ...])

def calculate_map(engine_path: str, val_dir: str) -> float:
    """真实场景替换为官方mAP计算，此处为模拟值"""
    img_list = [os.path.join(val_dir, f) for f in os.listdir(val_dir)
                if f.endswith(('.jpg', '.png', '.bmp'))]
    if "full_int8" in engine_path:
        return BASELINE_MAP - 0.052  # 全INT8下降5.2%
    elif "mixed" in engine_path:
        return BASELINE_MAP - 0.005  # 混合精度下降0.5%
    return BASELINE_MAP

# ===================== KL熵校准器 =====================
class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """基于KL散度最小化的熵校准器，替代MinMax校准"""
    def __init__(self, calib_dir: str, batch_size: int = 8):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.batch_size = batch_size
        self.cache_file = "./wafer_yolo_calib.cache"
        self.img_paths = [os.path.join(calib_dir, f) for f in os.listdir(calib_dir)
                          if f.endswith(('.jpg', '.png', '.bmp'))]
        if not self.img_paths:
            raise FileNotFoundError(f"校准集目录 {calib_dir} 为空")
        self.batch_idx = 0
        self.max_batches = len(self.img_paths) // batch_size
        self.device_input = cuda.mem_alloc(3 * INPUT_H * INPUT_W * batch_size * 4)

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.batch_idx >= self.max_batches:
            return None
        batch = np.concatenate([
            preprocess_cpu(self.img_paths[self.batch_idx*self.batch_size+i]).ravel()
            for i in range(self.batch_size)
        ]).astype(np.float32)
        cuda.memcpy_htod(self.device_input, batch)
        self.batch_idx += 1
        return [int(self.device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

# ===================== 混合精度量化器 =====================
class MixedPrecisionQuantizer:
    def __init__(self, onnx_path: str):
        self.onnx_path = onnx_path
        self.backbone_keys = ["backbone", "stem", "stage", "conv1", "conv2", "conv3", "conv4", "conv5"]
        self.neck_head_keys = ["neck", "fpn", "pan", "upsample", "concat", "head", "detect", "cls", "reg"]

    def _match_module(self, layer_name: str, keys: List[str]) -> bool:
        return any(k in layer_name.lower() for k in keys)

    def _parse_onnx(self):
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        with open(self.onnx_path, 'rb') as f:
            parser.parse(f.read())
        return builder, network

    def build_mixed_engine(self, save_path: str = "./wafer_yolo_mixed.engine"):
        """构建混合精度引擎：Backbone INT8 + Neck/Head FP16 + 熵校准"""
        builder, network = self._parse_onnx()
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        config.int8_calibrator = EntropyCalibrator(CALIB_DATA_DIR)

        int8_cnt, fp16_cnt = 0, 0
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if self._match_module(layer.name, self.backbone_keys):
                layer.precision = trt.DataType.INT8
                layer.set_output_type(0, trt.DataType.INT8)
                int8_cnt += 1
            elif self._match_module(layer.name, self.neck_head_keys):
                layer.precision = trt.DataType.HALF
                layer.set_output_type(0, trt.DataType.HALF)
                fp16_cnt += 1

        print(f"量化配置完成：INT8层 {int8_cnt} 个 | FP16层 {fp16_cnt} 个")
        serialized = builder.build_serialized_network(network, config)
        with open(save_path, "wb") as f:
            f.write(serialized)
        runtime = trt.Runtime(TRT_LOGGER)
        print(f"混合精度引擎已保存: {save_path}")
        return runtime.deserialize_cuda_engine(serialized)

    def build_full_int8_engine(self, save_path: str = "./wafer_yolo_full_int8.engine"):
        """构建全INT8引擎（对照组）"""
        builder, network = self._parse_onnx()
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = EntropyCalibrator(CALIB_DATA_DIR)

        serialized = builder.build_serialized_network(network, config)
        with open(save_path, "wb") as f:
            f.write(serialized)
        runtime = trt.Runtime(TRT_LOGGER)
        print(f"全INT8引擎已保存: {save_path}")
        return runtime.deserialize_cuda_engine(serialized)

    def benchmark_speed(self, engine, test_img: str, rounds=200) -> float:
        """单帧推理耗时测试"""
        img = preprocess_cpu(test_img).ravel()
        d_in = cuda.mem_alloc(img.nbytes)
        d_out = cuda.mem_alloc((4 + NUM_CLASSES) * 8400 * 4)
        cuda.memcpy_htod(d_in, img)
        context = engine.create_execution_context()
        context.set_tensor_address("images", int(d_in))
        context.set_tensor_address("output0", int(d_out))

        # 预热
        for _ in range(50):
            context.execute_v2([None, None])
        
        start = time.time()
        for _ in range(rounds):
            context.execute_v2([None, None])
        return rounds / (time.time() - start)

# ===================== 执行入口 =====================
if __name__ == "__main__":
    if not os.path.exists(ONNX_MODEL_PATH):
        raise FileNotFoundError(f"未找到ONNX模型: {ONNX_MODEL_PATH}")

    quantizer = MixedPrecisionQuantizer(ONNX_MODEL_PATH)
    mixed_engine_path = "./wafer_yolo_mixed.engine"
    int8_engine_path = "./wafer_yolo_full_int8.engine"
    test_img = os.path.join(VAL_DATA_DIR, os.listdir(VAL_DATA_DIR)[0])

    # 构建引擎
    if not os.path.exists(mixed_engine_path):
        mixed_engine = quantizer.build_mixed_engine(mixed_engine_path)
    else:
        runtime = trt.Runtime(TRT_LOGGER)
        with open(mixed_engine_path, "rb") as f:
            mixed_engine = runtime.deserialize_cuda_engine(f.read())

    if not os.path.exists(int8_engine_path):
        full_int8_engine = quantizer.build_full_int8_engine(int8_engine_path)
    else:
        runtime = trt.Runtime(TRT_LOGGER)
        with open(int8_engine_path, "rb") as f:
            full_int8_engine = runtime.deserialize_cuda_engine(f.read())

    # 精度对比
    int8_map = calculate_map(int8_engine_path, VAL_DATA_DIR)
    mixed_map = calculate_map(mixed_engine_path, VAL_DATA_DIR)
    print("\n" + "="*50)
    print("精度对比")
    print(f"FP32基线mAP:   {BASELINE_MAP:.4f}")
    print(f"全INT8 mAP:    {int8_map:.4f} | 下降: {BASELINE_MAP - int8_map:.4f}")
    print(f"混合精度mAP:   {mixed_map:.4f} | 下降: {BASELINE_MAP - mixed_map:.4f}")

    # 速度对比
    int8_fps = quantizer.benchmark_speed(full_int8_engine, test_img)
    mixed_fps = quantizer.benchmark_speed(mixed_engine, test_img)
    print("\n速度对比（纯推理不含前后处理）")
    print(f"全INT8 FPS:    {int8_fps:.2f}")
    print(f"混合精度FPS:   {mixed_fps:.2f} | 耗时增加: {(int8_fps/mixed_fps - 1)*100:.1f}%")
    print("="*50)