import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import numpy as np
import cv2

# ===================== CUDA预处理核函数 =====================
PREPROCESS_KERNEL = """
__device__ __forceinline__ float bilinear_interpolate(
    const unsigned char* src, int src_h, int src_w,
    float y, float x, int channel)
{
    int y0 = floor(y);
    int y1 = y0 + 1;
    int x0 = floor(x);
    int x1 = x0 + 1;

    y0 = min(max(y0, 0), src_h - 1);
    y1 = min(max(y1, 0), src_h - 1);
    x0 = min(max(x0, 0), src_w - 1);
    x1 = min(max(x1, 0), src_w - 1);

    float yd = y - y0;
    float xd = x - x0;

    // 取值 BGR通道顺序
    float v00 = src[(y0 * src_w + x0) * 3 + channel] / 255.0f;
    float v01 = src[(y0 * src_w + x1) * 3 + channel] / 255.0f;
    float v10 = src[(y1 * src_w + x0) * 3 + channel] / 255.0f;
    float v11 = src[(y1 * src_w + x1) * 3 + channel] / 255.0f;

    // 双线性插值
    float v0 = v00 * (1 - xd) + v01 * xd;
    float v1 = v10 * (1 - xd) + v11 * xd;
    return v0 * (1 - yd) + v1 * yd;
}

__global__ void preprocess_kernel(
    const unsigned char* src_img, int src_h, int src_w,
    float* dst_tensor, int dst_h, int dst_w)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 3 * dst_h * dst_w;
    if (idx >= total) return;

    int c = idx / (dst_h * dst_w);
    int h = (idx % (dst_h * dst_w)) / dst_w;
    int w = (idx % (dst_h * dst_w)) % dst_w;

    // 计算原图坐标（等比例缩放，居中对齐）
    float scale = min((float)dst_w / src_w, (float)dst_h / src_h);
    float src_x = (w - (dst_w - src_w * scale) / 2.0f) / scale;
    float src_y = (h - (dst_h - src_h * scale) / 2.0f) / scale;

    // 边界外填充128灰值
    if (src_x < 0 || src_x >= src_w || src_y < 0 || src_y >= src_h) {
        dst_tensor[idx] = 128.0f / 255.0f;
        return;
    }

    // BGR -> RGB 通道映射
    int src_c = 2 - c;
    float val = bilinear_interpolate(src_img, src_h, src_w, src_y, src_x, src_c);
    dst_tensor[idx] = val;
}
"""

# ===================== Python调用封装 =====================
class GPUPreprocessor:
    """GPU端图像预处理器
    功能：BGR转RGB + 双线性插值Resize + 归一化 + HWC转CHW
    完全卸载至GPU执行，与推理流并发隐藏PCIe拷贝耗时
    """
    def __init__(self, dst_h=640, dst_w=640):
        self.dst_h = dst_h
        self.dst_w = dst_w
        self.output_size = 3 * dst_h * dst_w * 4  # float32字节数

        # 编译CUDA核
        self.mod = SourceModule(PREPROCESS_KERNEL)
        self.kernel = self.mod.get_function("preprocess_kernel")

        # 配置线程块
        self.block_size = 256
        self.grid_size = (3 * dst_h * dst_w + self.block_size - 1) // self.block_size

        # 预分配输出显存
        self.d_output = cuda.mem_alloc(self.output_size)

    def __call__(self, img_bgr: np.ndarray, stream=None):
        """
        Args:
            img_bgr: OpenCV读取的原始图像 (H, W, 3) uint8 BGR
            stream: CUDA流对象，用于异步执行
        Returns:
            d_output: 预处理后的GPU显存指针 (3, dst_h, dst_w) float32 RGB
        """
        src_h, src_w = img_bgr.shape[:2]
        d_input = cuda.mem_alloc(img_bgr.nbytes)

        if stream is not None:
            cuda.memcpy_htod_async(d_input, img_bgr, stream)
            self.kernel(
                d_input, np.int32(src_h), np.int32(src_w),
                self.d_output, np.int32(self.dst_h), np.int32(self.dst_w),
                block=(self.block_size, 1, 1),
                grid=(self.grid_size, 1),
                stream=stream
            )
        else:
            cuda.memcpy_htod(d_input, img_bgr)
            self.kernel(
                d_input, np.int32(src_h), np.int32(src_w),
                self.d_output, np.int32(self.dst_h), np.int32(self.dst_w),
                block=(self.block_size, 1, 1),
                grid=(self.grid_size, 1)
            )

        d_input.free()
        return self.d_output

    def free(self):
        self.d_output.free()


# ===================== 测试示例 =====================
if __name__ == "__main__":
    preprocessor = GPUPreprocessor(640, 640)
    img = cv2.imread("./test.jpg")
    
    # GPU预处理
    d_out = preprocessor(img)
    
    # 回传验证结果
    result = np.zeros((3, 640, 640), dtype=np.float32)
    cuda.memcpy_dtoh(result, d_out)
    print(f"GPU预处理输出shape: {result.shape}, 值域: [{result.min():.3f}, {result.max():.3f}]")
    
    preprocessor.free()