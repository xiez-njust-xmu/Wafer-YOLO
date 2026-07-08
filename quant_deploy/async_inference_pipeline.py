import os
import time
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from threading import Thread
from queue import Queue

# ===================== 全局配置 =====================
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
INPUT_H, INPUT_W = 640, 640
NUM_CLASSES = 8
CONF_THRESH = 0.25
NMS_THRESH = 0.45
ENGINE_PATH = "./wafer_yolo_mixed.engine"
TEST_DATA_DIR = "./val_data"
NUM_STREAMS = 3

# ===================== 基础工具函数 =====================
def preprocess_cpu(img_path: str) -> np.ndarray:
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_W, INPUT_H))
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return np.ascontiguousarray(img[np.newaxis, ...])

def nms_cpu(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float):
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

# ===================== 串行推理基线 =====================
class SerialInference:
    def __init__(self, engine_path: str):
        self.runtime = trt.Runtime(TRT_LOGGER)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.d_in = cuda.mem_alloc(3 * INPUT_H * INPUT_W * 4)
        self.d_out = cuda.mem_alloc((4 + NUM_CLASSES) * 8400 * 4)
        self.h_out = cuda.pagelocked_empty((4 + NUM_CLASSES) * 8400, dtype=np.float32)

    def infer(self, img_path: str):
        img = preprocess_cpu(img_path).ravel()
        cuda.memcpy_htod(self.d_in, img)
        self.context.set_tensor_address("images", int(self.d_in))
        self.context.set_tensor_address("output0", int(self.d_out))
        self.context.execute_v2([None, None])
        cuda.memcpy_dtoh(self.h_out, self.d_out)

        output = self.h_out.reshape(1, 4 + NUM_CLASSES, -1)
        boxes = output[0, :4, :].T
        scores = output[0, 4:, :].max(axis=0)
        mask = scores > CONF_THRESH
        boxes, scores = boxes[mask], scores[mask]
        keep = nms_cpu(boxes, scores, NMS_THRESH)
        return boxes[keep], scores[keep]

# ===================== 异步并发流水线 =====================
class AsyncInferencePipeline:
    def __init__(self, engine_path: str, num_streams: int = 3):
        self.runtime = trt.Runtime(TRT_LOGGER)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.num_streams = num_streams

        input_bytes = 3 * INPUT_H * INPUT_W * 4
        output_bytes = (4 + NUM_CLASSES) * 8400 * 4

        self.streams = []
        self.contexts = []
        self.bufs = []
        for _ in range(num_streams):
            stream = cuda.Stream()
            ctx = self.engine.create_execution_context()
            d_in = cuda.mem_alloc(input_bytes)
            d_out = cuda.mem_alloc(output_bytes)
            h_out = cuda.pagelocked_empty(output_bytes // 4, dtype=np.float32)
            self.streams.append(stream)
            self.contexts.append(ctx)
            self.bufs.append({"d_in": d_in, "d_out": d_out, "h_out": h_out})

        self.img_queue = Queue(maxsize=num_streams * 4)
        self.res_queue = Queue()
        self.running = False

    def _worker(self, stream_id: int):
        stream = self.streams[stream_id]
        ctx = self.contexts[stream_id]
        buf = self.bufs[stream_id]

        while self.running:
            try:
                img_path = self.img_queue.get(timeout=0.1)
            except:
                continue

            # 1. CPU预处理 + H2D异步拷贝
            img_data = preprocess_cpu(img_path).ravel()
            cuda.memcpy_htod_async(buf["d_in"], img_data, stream)

            # 2. GPU异步推理
            ctx.set_tensor_address("images", int(buf["d_in"]))
            ctx.set_tensor_address("output0", int(buf["d_out"]))
            ctx.execute_async_v3(stream_handle=stream.handle)

            # 3. D2H异步拷贝
            cuda.memcpy_dtoh_async(buf["h_out"], buf["d_out"], stream)
            stream.synchronize()

            # 4. CPU后处理（与其他流推理时间重叠）
            output = buf["h_out"].reshape(1, 4 + NUM_CLASSES, -1)
            boxes = output[0, :4, :].T
            scores = output[0, 4:, :].max(axis=0)
            mask = scores > CONF_THRESH
            boxes, scores = boxes[mask], scores[mask]
            keep = nms_cpu(boxes, scores, NMS_THRESH)
            self.res_queue.put((img_path, boxes[keep], scores[keep]))
            self.img_queue.task_done()

    def start(self):
        self.running = True
        self.threads = []
        for i in range(self.num_streams):
            t = Thread(target=self._worker, args=(i,), daemon=True)
            t.start()
            self.threads.append(t)
        print(f"异步流水线启动，{self.num_streams} 个CUDA流并发")

    def stop(self):
        self.running = False
        for t in self.threads:
            t.join()
        print("异步流水线已停止")

    def submit(self, img_path: str):
        self.img_queue.put(img_path)

    def get_result(self):
        return self.res_queue.get()

# ===================== 性能测试 =====================
def benchmark_fps(infer_obj, img_list, warmup=50, test_num=300, is_async=False):
    # 预热
    for i in range(warmup):
        if is_async:
            infer_obj.submit(img_list[i % len(img_list)])
        else:
            infer_obj.infer(img_list[i % len(img_list)])
    if is_async:
        for _ in range(warmup):
            infer_obj.get_result()

    # 正式测试
    t0 = time.time()
    if is_async:
        for i in range(test_num):
            infer_obj.submit(img_list[i % len(img_list)])
        for _ in range(test_num):
            infer_obj.get_result()
    else:
        for i in range(test_num):
            infer_obj.infer(img_list[i % len(img_list)])
    return test_num / (time.time() - t0)

# ===================== 执行入口 =====================
if __name__ == "__main__":
    if not os.path.exists(ENGINE_PATH):
        raise FileNotFoundError(f"未找到引擎文件: {ENGINE_PATH}，请先运行7.2生成")

    img_list = [os.path.join(TEST_DATA_DIR, f) for f in os.listdir(TEST_DATA_DIR)
                if f.endswith(('.jpg', '.png', '.bmp'))]
    if not img_list:
        raise FileNotFoundError("测试图片目录为空")

    print("========== 串行模式基线 ==========")
    serial = SerialInference(ENGINE_PATH)
    serial_fps = benchmark_fps(serial, img_list, is_async=False)
    print(f"串行文到端FPS: {serial_fps:.2f}")

    print("\n========== 异步并发流水线 ==========")
    async_pipe = AsyncInferencePipeline(ENGINE_PATH, NUM_STREAMS)
    async_pipe.start()
    async_fps = benchmark_fps(async_pipe, img_list, is_async=True)
    print(f"异步端到端FPS: {async_fps:.2f}")
    print(f"吞吐提升率: {(async_fps/serial_fps - 1)*100:.1f}%")
    async_pipe.stop()
