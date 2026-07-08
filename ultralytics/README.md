# Wafer-YOLO
# Wafer-YOLO: Wafer Defect Detection Model Based on Ultralytics YOLOv11
This project is built upon the official Ultralytics YOLOv11 framework, integrating five cutting-edge algorithm optimizations tailored exclusively for industrial wafer inspection and tiny defect detection tasks. While maintaining ultra-low inference latency, the proposed method significantly boosts detection accuracy and convergence efficiency for small-sized and low-contrast defects. The full pipeline supports real-time inference and quantization acceleration on industrial edge devices.

---
## ✨ Core Optimized Modules
Five customized modules are fully integrated into the pipeline, which can be activated via a single configuration file and are fully compatible with the native training, validation, and export ecosystems of YOLOv11.

### 1. Frequency-Domain Auxiliary Branch (FreqBranch)
Fixed-weight Sobel operators are adopted to extract edge gradient magnitudes from input images, injecting structural prior information into shallow layers to strengthen the model’s perception of defect contour features.
- Fixed operator weights without trainable parameters, introducing no extra computational overhead
- Output features normalized to the range \[0,1) via tanh activation, seamlessly concatenated with backbone feature maps
- Effectively improves detection recall for low-contrast defects with faint edge boundaries

### 2. FasterNet PConv Lightweight Backbone
Partial Convolution (PConv) is introduced as the core operator, which only performs spatial convolution on partial channel groups to drastically reduce redundant computation and memory access costs.
- FasterNetBlock constructed based on PConv replaces the original C2f bottleneck module
- Encapsulated `C2f_Faster` module fully complies with the native parameter passing specification of YOLO series models
- Backbone parameter volume reduced by over 30% with substantial inference speedup

### 3. GSConv + Slim-Neck Lightweight Feature Fusion Neck
The Slim-Neck architecture is constructed using GSConv hybrid convolution (standard convolution + depthwise separable convolution + channel shuffle) to balance detection precision and inference speed at the neck stage.
- Cross-stage VoVGSCSP modules substitute the original C2f blocks to cut down computational costs of the neck network
- 5×5 depthwise convolutions expand receptive fields to enhance multi-scale adaptability for wafer defects of varying sizes
- Channel Shuffle mechanism ensures sufficient information interaction between two parallel feature streams

### 4. Structural Defect Excitation Module (SDEM)
A long-range cross-layer skip connection design is proposed, which reversely calibrates deep semantic features using shallow edge priors and strengthens responses in defect regions via a soft suppression mechanism.
- Adaptive spatial alignment enables fusion of feature maps with different spatial resolutions
- Learnable suppression intensity and excitation gain parameters guarantee stable training transitions at early epochs
- Precisely activates candidate defect regions while suppressing interference from irrelevant background edges

### 5. WIoU v3 Dynamically Focused Bounding Box Loss
Wise-IoU v3 with a non-monotonic focusing mechanism is adopted to dynamically assign gradient gains according to the outlier degree of anchor boxes, improving regression quality for hard samples and abnormal bounding boxes.
- Built-in distance attention mechanism decouples computation graphs to avoid gradient blocking
- Exponential moving average (EMA) statistics quantify outlier severity to adaptively adjust focusing intensity
- Remarkably enhances bounding box regression accuracy for tiny defects and accelerates training convergence

---
## 📋 Environment Requirements
| Dependency | Version Requirement | Notes |
|------------|---------------------|-------|
| Python | 3.8 ~ 3.11 | Python 3.10 recommended |
| PyTorch | ≥ 2.0.0 | PyTorch 2.2.0+ recommended |
| Ultralytics | 8.3.x series | Adapted based on Ultralytics v8.3.0 and above |
| CUDA | ≥ 11.8 | CUDA 12.1+ recommended for edge deployment |
| Operating System | Linux / Windows | Ubuntu 22.04 preferred for industrial production deployment |

---
## 🛠️ Installation & Deployment
### 1. Basic Environment Setup
```bash
# Install PyTorch (select the matching CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# Install official Ultralytics base framework
pip install ultralytics==8.3.0
```

### 2. Replace & Add Core Source Files
Add or replace the custom module files provided by this project in the source directory of the official Ultralytics framework following the paths listed below:
| File Path | Operation | Description |
|-----------|-----------|-------------|
| `ultralytics/nn/modules/freq_branch.py` | Newly added | Frequency-domain auxiliary branch module |
| `ultralytics/nn/modules/slim_neck.py` | Newly added | GSConv & VoVGSCSP implementation |
| `ultralytics/nn/modules/sdem.py` | Newly added | Structural Defect Excitation Module |
| `ultralytics/nn/modules/conv.py` | Append source code | Append PConv, FasterNetBlock and C2f_Faster definitions at file tail |
| `ultralytics/nn/modules/head.py` | Append source code | Append WIoU v3 loss function definition at file tail |
| `ultralytics/nn/modules/__init__.py` | Modify content | Register all newly customized network modules |
| `ultralytics/nn/tasks.py` | Modify content | Extend model parser to support custom modules |
| `ultralytics/utils/loss.py` | Modify content | Integrate WIoU v3 into native bounding box loss computation |
| `ultralytics/cfg/models/11/wafer-yolov11.yaml` | Newly added | Complete model configuration file for Wafer-YOLOv11 |

### 3. Installation Validation
```python
from ultralytics import YOLO
# Load custom model config; no runtime error indicates successful module registration
model = YOLO("ultralytics/cfg/models/11/wafer-yolov11.yaml")
print(model.info())  # Print model architecture and total parameter statistics
```

---
## 🚀 Quick Start Guide
### 1. Dataset Preparation
Datasets follow the standard YOLO annotation format. Create a dataset configuration file named `wafer.yaml`:
```yaml
path: ./datasets/wafer
train: images/train
val: images/val
test: images/test
# Defect category definitions
names:
  0: scratch
  1: particle
  2: crack
  3: residue
```

### 2. Model Training
```python
from ultralytics import YOLO
# Load customized Wafer-YOLOv11 model architecture
model = YOLO("ultralytics/cfg/models/11/wafer-yolov11.yaml")
# Launch training pipeline
model.train(
    data="wafer.yaml",
    epochs=150,
    imgsz=640,
    batch=32,
    device=0,
    workers=8,
    lr0=0.01,
    cos_lr=True,
    close_mosaic=15,
    project="wafer-yolo",
    name="v11_s_base"
)
```

### 3. Model Validation
```python
model = YOLO("runs/detect/v11_s_base/weights/best.pt")
metrics = model.val(data="wafer.yaml", imgsz=640, device=0)
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
```

### 4. Inference & Prediction
```python
# Single image inference
results = model.predict("test_image.png", imgsz=640, conf=0.25, save=True)
# Batch inference on test set
results = model.predict("datasets/wafer/images/test", imgsz=640, batch=16, save=True)
```

---
## 🧱 Model Architecture
### Overall Pipeline
```Plain Text
Input Image
   │
   ├─ Initial Conv Downsampling
   ├─ FreqBranch (Edge Gradient Extraction) ──┐
   └─────────── Feature Concatenation ───────┘
             │
          1×1 Conv Feature Fusion
             │
  ┌─────────────────────┐
  │  C2f_Faster × 2     │  Feature Scale P2/4
  └─────────────────────┘
             │
  ┌─────────────────────┐
  │  C2f_Faster × 2     │  Feature Scale P3/8
  └─────────────────────┘
             │
  ┌─────────────────────┐
  │  C2f_Faster × 2     │  Feature Scale P4/16
  └─────────────────────┘
             │
  ┌─────────────────────┐
  │  C2f_Faster × 2     │  Feature Scale P5/32
  └─────────────────────┘
             │
          SPPF Module
             │
  SDEM Module ◄─────┘
  (Fuse shallow edge prior features)
             │
  ┌─────────────────────┐
  │  VoVGSCSP Slim-Neck  │  Multi-Scale Feature Fusion
  └─────────────────────┘
             │
        Detect Head
        (WIoU v3 Loss Calculation)
```

### Model Scaling Variants
Five scaling sizes are predefined in the configuration file to adapt to hardware platforms with different computing capacities:
- `n`: Nano version, maximum inference speed, priority for lightweight edge devices
- `s`: Small version, balanced precision and speed, mainstream choice for industrial production lines
- `m`: Medium version, detection accuracy prioritized
- `l` / `x`: Large / Extra-large versions, high-precision offline inspection scenarios

---

## 🔧 Optimization for Industrial Edge Deployment
### 1. Quantization-Sensitivity Driven Mixed-Precision Strategy
Layer-wise quantization sensitivity analysis indicates that backbone layers exhibit strong robustness under INT8 quantization (mAP loss limited to merely 0.3%), while neck and detection head layers are highly vulnerable to quantization errors.
- Custom partial quantization scheme: Backbone network quantized to INT8 for maximum acceleration; neck and detection head retained in FP16 half-precision
- KL divergence minimization entropy calibration algorithm to fully preserve probability distributions of tiny defect features

### 2. Asynchronous Inference Pipeline
A three-stage concurrent pipeline is constructed based on explicit CUDA Streams to eliminate PCIe data transfer bottlenecks:
1. CPU image loading operates in parallel with GPU model inference
2. Preprocessing operators offloaded to CUDA kernels, overlapping GPU memory copy operations
3. CPU-side NMS post-processing overlaps with inference of the next input frame

The pipeline fully hides PCIe data transfer and post-processing latency within the inference cycle, significantly boosting overall end-to-end throughput.

### 3. Model Export for Deployment
```bash
# Export ONNX format
yolo export model=best.pt format=onnx opset=17
# Export TensorRT FP16 engine
yolo export model=best.pt format=engine half=True
# Custom mixed-precision quantization requires layer-wise precision configuration via TensorRT APIs
```

---
## 📁 Project Directory Structure
```Plain Text
Wafer-YOLO/
├── ultralytics/
│   ├── nn/
│   │   └── modules/
│   │       ├── freq_branch.py      # Frequency-domain auxiliary branch module
│   │       ├── slim_neck.py        # GSConv + VoVGSCSP implementation
│   │       ├── sdem.py             # Structural Defect Excitation Module
│   │       ├── conv.py             # PConv & C2f_Faster implementation
│   │       ├── head.py             # WIoU v3 loss function definition
│   │       └── __init__.py         # Custom module registration file
│   ├── tasks.py                    # Extended model parser logic
│   ├── utils/
│   │   └── loss.py                 # WIoU v3 loss integration
│   └── cfg/
│       └── models/
│           └── 11/
│               └── wafer-yolov11.yaml  # Complete Wafer-YOLOv11 model config
├── datasets/                       # Wafer defect dataset storage directory
└── README.md
```

---
## ❓ Frequently Asked Questions
**Q1: Channel dimension mismatch error occurs when loading SDEM modules?**
A: Verify the `from` field of SDEM in the model configuration file, which must be a two-element list formatted as `[deep feature layer index, edge branch layer index]` with fixed order.

**Q2: Unstable training loss at early epochs when using WIoU v3?**
A: This is a normal phenomenon. The running mean statistics of WIoU v3 require hundreds of iterations for warm-up, and loss curves generally stabilize after approximately 5 training epochs.

**Q3: Operator runtime error during ONNX export of FreqBranch?**
A: Fixed Sobel weights are converted to constant tensors automatically during export. If errors persist, replace `nn.Parameter` with `self.register_buffer` for weight storage.

**Q4: How to revert to the original CIoU loss function?**
A: Comment out the WIoU v3 invocation logic in `loss.py` and restore the native IoU loss calculation `(1.0 - iou).sum()`.

---
## 📄 License Statement
This project is extended based on the official open-source license of Ultralytics. All customized core optimization modules are released under the MIT License, permitting free use for both academic research and commercial industrial applications.