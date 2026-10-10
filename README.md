# Wafer-YOLO
## A Structural Prior-Guided Lightweight Framework for Real-Time Patterned Wafer Inspection
![Python 3.8–3.11](https://img.shields.io/badge/python-3.8%7E3.11-blue.svg)
![PyTorch ≥2.0.0](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)
![Ultralytics 8.3.x](https://img.shields.io/badge/Ultralytics-8.3.x-green.svg)
![TensorRT ≥8.2](https://img.shields.io/badge/TensorRT-8.2%2B-purple.svg)
![MIT License](https://img.shields.io/badge/license-MIT-lightgrey.svg)

Official open-source implementation of **Wafer-YOLO**, a lightweight defect detection model tailored for industrial patterned wafer inspection, introduced in the paper *Wafer-YOLO: A Structural Prior-Guided Lightweight Framework for Real-Time Patterned Wafer Inspection*.

This repository contains two core modules:
1. Wafer-YOLO training framework extended based on Ultralytics YOLOv11
2. Complete TensorRT industrial deployment optimization toolkit for edge real-time inference

## Abstract
Wafer surface tiny defects (scratches, particles, cracks, residues) suffer from low contrast, weak edge features and severe small-object detection degradation under industrial imaging conditions. To address this issue, we propose Wafer-YOLO, a lightweight detection framework guided by structural prior information. Five targeted algorithm improvements are integrated into the YOLOv11 baseline to boost defect feature extraction, reduce computational overhead and optimize bounding box regression for tiny wafer flaws. Combined with a sensitivity-driven mixed-precision quantization pipeline and multi-stream asynchronous TensorRT inference, our method achieves real-time throughput over 72 FPS on NVIDIA T4 edge GPUs while maintaining high detection accuracy for micron-level wafer defects.

## Key Innovations of Wafer-YOLO
We embed five novel plug-and-play modules into the YOLOv11 pipeline, all configurable via a single YAML model file:
### 1. FreqBranch Frequency-Domain Auxiliary Branch
- Fixed Sobel operators extract gradient edge priors without trainable parameters
- Edge feature maps normalized via `tanh` and concatenated with shallow backbone features
- Significantly improves detection rates for low-contrast and faint-edge wafer defects

### 2. FasterNet PConv Lightweight Backbone
- Partial Convolution (PConv) replaces redundant full spatial convolution
- `C2f_Faster` block substitutes original C2f bottleneck, fully compatible with YOLO parameter rules
- 30%+ reduction in backbone parameters with faster inference speed

### 3. GSConv + Slim-Neck Feature Fusion Neck
- VoVGSCSP modules built on GSConv (standard conv + depthwise conv + channel shuffle)
- 5×5 depthwise convolution expands receptive field for multi-scale defects
- Channel shuffle enhances cross-path feature interaction while cutting neck computation cost

### 4. SDEM Structural Defect Excitation Module
- Cross-layer long skip connections to inject shallow edge priors into deep semantic features
- Learnable suppression gain to suppress irrelevant background edges and activate defect regions
- Adaptive spatial alignment for multi-scale feature map fusion

### 5. WIoU v3 Dynamic Focusing Loss
- Non-monotonic focusing mechanism to assign adaptive gradient weights for hard tiny defect samples
- Exponential moving average statistics to quantify box anomaly degree
- Accelerates training convergence and improves small-object bounding box regression accuracy

## Model Architecture Overview
```
Input Image
    │
    ├─ Stem Downsampling Conv
    ├─ FreqBranch (Sobel Edge Extraction) ──┐
    └────────────── Concat Fusion ───────────┘
                │
            1×1 Conv Fusion
                │
    ┌─────────────────────┐
    │ C2f_Faster ×2 (P2/4)│ Backbone Stage 1
    └─────────────────────┘
                │
    ┌─────────────────────┐
    │ C2f_Faster ×2 (P3/8)│ Backbone Stage 2
    └─────────────────────┘
                │
    ┌─────────────────────┐
    │ C2f_Faster ×2 (P4/16)│ Backbone Stage 3
    └─────────────────────┘
                │
    ┌─────────────────────┐
    │ C2f_Faster ×2 (P5/32)│ Backbone Stage 4
    └─────────────────────┘
                │
               SPPF
                │
         ◄──── SDEM (Shallow Edge Prior Injection)
                │
    ┌─────────────────────┐
    │ VoVGSCSP Slim-Neck   │ Multi-Scale Feature Fusion
    └─────────────────────┘
                │
        Detect Head (WIoU v3 Loss)
```
### Scaling Variants
Five pre-defined scaling sizes for different computing hardware:
- `n`: Nano version, ultra-fast, preferred for low-power edge devices
- `s`: Small version, balanced speed & accuracy, mainstream for wafer production lines
- `m`: Medium version, accuracy priority for offline high-precision inspection
- `l` / `x`: Large / X-Large versions, maximum accuracy for laboratory offline analysis

## Environment Requirements
### Base Training Environment
| Dependency | Version Requirement | Recommendation |
|------------|---------------------|----------------|
| Python     | 3.8 ~ 3.11          | 3.10           |
| PyTorch    | ≥2.0.0              | 2.2.0+         |
| Ultralytics| 8.3.x series        | 8.3.0          |
| CUDA       | ≥11.8               | 12.1+          |
| OS         | Linux / Windows     | Ubuntu 22.04   |

### TensorRT Deployment Environment
| Dependency | Requirement |
|------------|------------|
| CUDA Toolkit | ≥11.2 |
| TensorRT | ≥8.2 |
| Python Packages | numpy, opencv-python, pycuda, onnx, onnxsim, matplotlib, nvidia-ml-py3 |
| GPU | NVIDIA T4 / RTX30/40 / A10 (TensorRT supported) |

## Installation Guide
### Step 1: Install Basic Dependencies
```bash
# Install PyTorch (match your CUDA version, cu121 as example)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install Ultralytics base framework
pip install ultralytics==8.3.0

# Install TensorRT deployment extra packages
pip install numpy opencv-python pycuda tensorrt onnx onnxsim matplotlib nvidia-ml-py3
```

### Step 2: Replace & Register Custom Modules
Copy all custom module files into your local Ultralytics source directory following the path mapping below:
| File Path | Operation | Function |
|-----------|-----------|----------|
| `ultralytics/nn/modules/freq_branch.py` | New file | Frequency-domain auxiliary branch |
| `ultralytics/nn/modules/slim_neck.py` | New file | GSConv & VoVGSCSP slim neck |
| `ultralytics/nn/modules/sdem.py` | New file | Structural Defect Excitation Module |
| `ultralytics/nn/modules/conv.py` | Append code | PConv, FasterNetBlock, C2f_Faster |
| `ultralytics/nn/modules/head.py` | Append code | WIoU v3 loss definition |
| `ultralytics/nn/modules/__init__.py` | Modify | Register all custom modules |
| `ultralytics/nn/tasks.py` | Modify | Extend model parser for new blocks |
| `ultralytics/utils/loss.py` | Modify | Integrate WIoU v3 box loss |
| `ultralytics/cfg/models/11/wafer-yolov11.yaml` | New file | Full Wafer-YOLO model config |

### Step 3: Verify Successful Registration
```python
from ultralytics import YOLO
# Load custom Wafer-YOLO config, no error means module registration succeeds
model = YOLO("ultralytics/cfg/models/11/wafer-yolov11.yaml")
print(model.info()) # Print model structure & parameter statistics
```

## Quick Training & Evaluation Pipeline
### 1. Wafer Dataset Preparation
Standard YOLO dataset format, create `wafer.yaml`:
```yaml
path: ./datasets/wafer
train: images/train
val: images/val
test: images/test
# Wafer defect categories
names:
  0: scratch
  1: particle
  2: crack
  3: residue
```

### 2. Model Training Script
```python
from ultralytics import YOLO
# Load Wafer-YOLO model
model = YOLO("ultralytics/cfg/models/11/wafer-yolov11.yaml")
# Start training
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

### 3. Validation
```python
model = YOLO("runs/detect/v11_s_base/weights/best.pt")
metrics = model.val(data="wafer.yaml", imgsz=640, device=0)
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
```

### 4. Inference Prediction
```python
# Single image inference
results = model.predict("test_image.png", imgsz=640, conf=0.25, save=True)
# Batch test set inference
results = model.predict("datasets/wafer/images/test", imgsz=640, batch=16, save=True)
```

## TensorRT Industrial Deployment Toolkit
We provide a full optimization suite for edge real-time deployment, including mixed-precision quantization, GPU preprocessing and multi-stream asynchronous inference.
### Repository Structure of Deployment Kit
```
Wafer-YOLO/
├── export_wafer_yolo_onnx.py        # PyTorch to ONNX conversion & graph simplification
├── quant_sensitivity_analyzer.py    # Layer-wise INT8 quantization sensitivity analysis
├── mixed_precision_quantizer.py     # Build mixed-precision TensorRT engine
├── gpu_preprocess_cuda.py           # CUDA native GPU image preprocessing kernel
├── async_inference_pipeline.py      # Multi-CUDA-stream asynchronous inference pipeline
├── deploy_evaluator.py              # Full-dimension deployment performance evaluator
├── common_utils.py                  # Shared utility functions (NMS, mAP, I/O)
└── tutorial_deployment.md           # Technical principle & experimental analysis
```
### Standard Deployment Workflow
1. Prepare calibration set (100–500 representative wafer defect images) and trained `best.pt` weight
2. Export simplified ONNX graph:
    ```bash
    python export_wafer_yolo_onnx.py
    ```
3. (Optional) Run layer-wise quantization sensitivity analysis:
    ```bash
    python quant_sensitivity_analyzer.py
    ```
4. Build mixed-precision TensorRT engine (Backbone INT8 + Neck/Head FP16):
    ```bash
    python mixed_precision_quantizer.py
    ```
5. Test asynchronous multi-stream inference throughput:
    ```bash
    python async_inference_pipeline.py
    ```
6. Full performance evaluation & visualization report:
    ```bash
    python deploy_evaluator.py
    ```
    
## Industrial Edge Optimization Highlights
1. **Sensitivity-Aware Mixed-Precision Quantization**
   Backbone layers adopt INT8 quantization for maximum acceleration (mAP loss <0.3%), while Neck & Detect Head retain FP16 to avoid tiny defect feature distortion. KL entropy calibration replaces MinMax to preserve micron-level defect distribution.

2. **3-Stage Asynchronous CUDA Stream Pipeline**
   Overlap CPU image loading, GPU preprocessing, model inference and CPU NMS post-processing to hide PCIe data transfer overhead, maximizing GPU utilization.

3. **Full GPU Offloaded Preprocessing**
   Resize, BGR-RGB conversion, normalization and letterbox padding are implemented via CUDA kernels, cutting CPU preprocessing latency by over 70%.

## Project Full Directory Tree
```
Wafer-YOLO/
├── ultralytics/
│   ├── nn/
│   │   └── modules/
│   │       ├── freq_branch.py
│   │       ├── slim_neck.py
│   │       ├── sdem.py
│   │       ├── conv.py
│   │       ├── head.py
│   │       └── __init__.py
│   ├── tasks.py
│   ├── utils/
│   │   └── loss.py
│   └── cfg/
│       └── models/
│           └── 11/
│               └── wafer-yolov11.yaml
├── quant_deploy/
│   ├── export_wafer_yolo_onnx.py
│   ├── quant_sensitivity_analyzer.py
│   ├── mixed_precision_quantizer.py
│   ├── gpu_preprocess_cuda.py
│   ├── async_inference_pipeline.py
│   ├── deploy_evaluator.py
│   └── common_utils.py
└── README.md
```

## Frequently Asked Questions
### Q1: Channel mismatch error when loading SDEM module?
A: Check the `from` list parameter in your YAML config. It must follow the format `[deep_feature_index, edge_branch_index]` with fixed order.

### Q2: WIoU v3 loss is unstable at early training epochs?
A: This is normal. WIoU v3 requires hundreds of iterations to warm up the running mean statistics; loss will stabilize after approximately 5 epochs.

### Q3: ONNX export failure caused by FreqBranch Sobel operator?
A: Convert fixed Sobel weight from `nn.Parameter` to `self.register_buffer` so weights are serialized as constant tensors during ONNX export.

### Q4: How to roll back to original CIoU loss?
A: Comment out the WIoU v3 calling logic in `ultralytics/utils/loss.py` and restore original IoU loss calculation.

### Q5: Large mAP drop after full INT8 quantization?
A: 1) Expand calibration dataset coverage for all defect types; 2) Switch to mixed-precision quantization strategy; 3) Double-check preprocessing consistency between training and deployment.

## License
This project extends the open-source Ultralytics YOLO framework. All custom algorithm modules proposed in this work are released under the MIT License, free for academic research and commercial industrial applications.

## Citation
If you use Wafer-YOLO in your research or industrial projects, please cite our paper:
```
Z. Xie, J. Wang and T. Liu, "Wafer-YOLO: A Structural Prior-Guided Lightweight Framework for Real-Time Patterned Wafer Inspection," in IEEE Transactions on Instrumentation and Measurement, vol. 75, pp. 5018413-5018413, 2026, Art no. 5018413, doi: 10.1109/TIM.2026.3738215.
```

## Contact
For technical issues, algorithm discussions or industrial deployment cooperation, please open an Issue on GitHub.
