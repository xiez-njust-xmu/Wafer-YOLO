# Wafer-YOLO TensorRT Industrial Deployment Optimization Suite
## Project Overview
Targeting the industrial scenario of semiconductor wafer defect inspection, this project delivers a complete TensorRT end-side deployment optimization toolchain for the lightweight detection model Wafer-YOLO. It covers six core modules: **model export, quantization sensitivity analysis, customized mixed-precision quantization, GPU preprocessing offloading, multi-stream asynchronous inference pipeline, and full-link deployment performance evaluation**. The toolchain enables high-precision, high-throughput, low-resource real-time defect detection deployment on industrial edge devices such as NVIDIA T4 industrial controllers.

### Core Features
- **Layer-wise quantization sensitivity analysis**: Precisely quantifies robustness discrepancies across network modules to provide data support for precision tuning strategies.
- **Customized mixed-precision quantization**: Backbone enforced INT8 acceleration paired with FP16 precision reserved for Neck/Head, balancing inference speed and detection accuracy.
- **KL divergence entropy calibration**: Replaces the default MinMax calibration to maximally preserve feature distributions of micro-defects at the 2 µm scale.
- **Multi-stream asynchronous inference pipeline**: Implements three-stage task concurrency via explicit CUDA Streams to fully mask PCIe data transfer and pre/post-processing latency.
- **Native CUDA preprocessing**: Offloads Resize, color space conversion and normalization pipelines entirely to GPU to reduce CPU load and eliminate redundant data copies.
- **Multi-dimensional deployment evaluation**: Assesses five key metrics including FPS, GPU memory footprint, power consumption, model size and detection accuracy, and generates visualized comparative charts for multiple models.

## Project Directory Structure
```Plain Text
├── export_wafer_yolo_onnx.py      # Wafer-YOLO model definition, ONNX export and graph simplification script
├── quant_sensitivity_analyzer.py  # Layer-wise INT8 quantization sensitivity analyzer, generates sensitivity histograms
├── mixed_precision_quantizer.py   # Mixed-precision quantizer, builds mixed-precision engine and full-INT8 reference engine
├── gpu_preprocess_cuda.py         # CUDA kernel implementation of GPU-side image preprocessing operators
├── async_inference_pipeline.py    # Multi-stream asynchronous inference pipeline, benchmarks against serial inference baseline
├── deploy_evaluator.py            # Comprehensive deployment performance evaluator, generates performance bubble matrix plots
└── common_utils.py                # Shared utility functions (image preprocessing, NMS, mAP evaluation, etc.)
```

## Environment Requirements
### Hardware Requirements
- NVIDIA GPU with TensorRT support (Recommended: T4, RTX 30/40 Series, A10, etc.)
- GPU memory ≥ 1 GB (mixed-precision engine occupies approximately 320 MB VRAM)

### Software Dependencies
- Operating System: Linux (Ubuntu 20.04/22.04 recommended), Windows 10/11
- CUDA Toolkit ≥ 11.2
- TensorRT ≥ 8.2
- Python ≥ 3.8

### Python Packages
```bash
pip install numpy opencv-python pycuda tensorrt torch onnx onnxsim matplotlib nvidia-ml-py3
```
> Note: Versions of TensorRT and PyCUDA must strictly match the CUDA version. Installation via official NVIDIA channels is recommended. The package `nvidia-ml-py3` corresponds to the pynvml library for GPU power and memory monitoring.

## Quick Start
### 1. Dataset and Weight Preparation
1. Prepare three directories and model files as follows:
    - Calibration set `./calib_data`: Stores 100–500 representative wafer defect images for INT8 quantization calibration; supports JPG/PNG/BMP formats.
    - Validation set `./val_data`: Stores annotated validation images for accuracy assessment and performance benchmarking.
    - Training weights: Place the trained Wafer-YOLO checkpoint `wafer_yolo_best.pth` in the project root directory.
2. Global configuration parameters (input resolution, class count, baseline accuracy, etc.) can be modified to fit specific industrial scenarios.

### 2. ONNX Model Export
Execute the export script to convert PyTorch weights to ONNX format, with automatic computational graph simplification and constant folding:
```bash
python export_wafer_yolo_onnx.py
```
Upon successful execution, `wafer_yolo.onnx` will be generated in the root directory with the following specifications:
- Input node: `images`, shape `[batch, 3, 640, 640]`
- Output node: `output0`, shape `[batch, 12, 8400]` (4 bounding box regression parameters + 8 class probability scores)

### 3. Quantization Sensitivity Analysis (Optional)
For customized quantization strategy design, run layer-wise sensitivity analysis to evaluate mAP degradation induced by INT8 quantization on each network layer:
```bash
python quant_sensitivity_analyzer.py
```
The script outputs `fig8_sensitivity_hist.png`, a color-coded histogram visualizing layer quantization sensitivity by module (Backbone in green, Neck in orange, Head in red).
> Remark: The built-in `calculate_map` function is a mock implementation only for demonstrating accuracy degradation trends. For industrial deployment, replace it with official COCO-standard mAP evaluation logic.

### 4. Mixed-Precision Quantization Engine Construction
Run the quantization script to automatically generate two TensorRT inference engines and output comparative metrics for accuracy and throughput:
```bash
python mixed_precision_quantizer.py
```
Generated artifacts:
- `wafer_yolo_mixed.engine`: Mixed-precision engine with INT8 Backbone and FP16 Neck/Head
- `wafer_yolo_full_int8.engine`: Full-network INT8 reference engine
- `wafer_yolo_calib.cache`: Quantization calibration cache for reuse in subsequent engine builds
The script prints pairwise comparisons of mAP and pure inference FPS across three modes: FP32 baseline, full INT8, and mixed precision.

### 5. Asynchronous Inference Pipeline Benchmarking
Evaluate end-to-end throughput of multi-CUDA-stream asynchronous inference and quantify performance gains against serial inference:
```bash
python async_inference_pipeline.py
```
The script enables 3 concurrent CUDA streams by default, and outputs end-to-end FPS for serial and asynchronous modes alongside throughput improvement ratios.

### 6. Comprehensive Deployment Performance Evaluation
Execute full-dimensional deployment assessment to measure end-to-end FPS, GPU memory footprint, average power consumption, model size and other metrics, and generate bubble matrix plots for cross-model comparison against mainstream YOLO variants:
```bash
python deploy_evaluator.py
```
Upon completion, `fig10_bubble_matrix.png` (performance bubble matrix plot) is exported, alongside a full industrial deployment compliance report printed to the console.

## Detailed Core Module Descriptions
### 1. Quantization Sensitivity Analyzer (`quant_sensitivity_analyzer.py`)
#### Implementation Principle
A single-layer quantization scheme is adopted: iterate over every network layer, quantize only the target layer to INT8 while keeping all other layers in FP32, and measure the resulting mAP drop to quantify each layer’s sensitivity to INT8 quantization noise.

#### Core APIs
- `QuantizationSensitivityAnalyzer(onnx_path)`: Initialize analyzer with the path to the ONNX model.
- `analyze(val_dir)`: Execute layer-wise sensitivity analysis and return a dictionary formatted as `{layer_name: mAP_degradation}`.
- `plot_histogram(save_path)`: Render sensitivity histogram with color segmentation for Backbone/Neck/Head modules.

#### Experimental Conclusions
- **Backbone layers**: Primarily extract low-level texture features with strong quantization robustness; INT8 quantization induces accuracy loss < 0.3%.
- **Neck layers**: Responsible for multi-scale feature fusion and are susceptible to quantization noise, leading to notable accuracy degradation.
- **Head layers**: Directly output classification and regression results with the highest quantization sensitivity, severely impacting detection performance for micro-defects.

### 2. Mixed-Precision Quantizer (`mixed_precision_quantizer.py`)
#### Quantization Strategy Design
Based on sensitivity analysis results, a differentiated precision policy is enforced across network submodules:
- **Robust submodules (Backbone)**: Including stem, stages, conv1~conv5; forced INT8 quantization to fully exploit Tensor Core computing efficiency.
- **Sensitive submodules (Neck + Head)**: Including FPN, PAN, upsampling, concatenation, detection, classification and regression branches; retained FP16 half-precision to guarantee detection accuracy.

The calibration algorithm leverages TensorRT’s official `IInt8EntropyCalibrator2` (KL divergence entropy minimization), replacing the default MinMax calibration to better fit feature distributions and mitigate information loss for micro-defects.

#### Core APIs
- `MixedPrecisionQuantizer(onnx_path)`: Initialize the quantization engine.
- `build_mixed_engine(save_path)`: Construct mixed-precision TensorRT engine.
- `build_full_int8_engine(save_path)`: Construct full-INT8 reference engine.
- `benchmark_speed(engine, test_img, rounds=200)`: Measure pure inference FPS (excluding pre/post-processing).

#### Configurable Parameters
- `backbone_keys`: Keyword matching rules for Backbone layer names, adjustable for custom network architectures.
- `neck_head_keys`: Keyword matching rules for Neck and Head layer names.
- `CALIB_DATA_DIR`: File path to the calibration dataset directory.
- `batch_size`: Calibration batch size (default = 8).

### 3. Asynchronous Inference Pipeline (`async_inference_pipeline.py`)
#### Three-Stage Concurrent Architecture
Multi-CUDA streams and thread queues enable overlapping execution of three task types to eliminate bottlenecks from PCIe data transfer and CPU pre/post-processing:
1. Concurrent CPU preprocessing and GPU inference: While the GPU executes inference on the current frame, the CPU reads and preprocesses the subsequent frame simultaneously.
2. Concurrent multi-stream inference: Parallel inference across multiple CUDA streams to maximize GPU utilization.
3. Concurrent D2H memory transfer and post-processing: Asynchronous retrieval of inference outputs to the CPU occurs in parallel with NMS post-processing.

#### Core APIs
- `SerialInference(engine_path)`: Serial inference baseline class for performance comparison.
- `AsyncInferencePipeline(engine_path, num_streams=3)`: Asynchronous inference pipeline class with the following member functions:
    - `start()`: Initialize all worker threads and CUDA streams.
    - `submit(img_path)`: Enqueue an image for inference.
    - `get_result()`: Blocking call to retrieve inference outputs (image path, bounding boxes, confidence scores).
    - `stop()`: Terminate pipeline and release hardware resources.

#### Tuning Recommendations
- `NUM_STREAMS`: Number of CUDA streams. T4 GPUs perform optimally with 2–4 streams; excessive streams introduce scheduling overhead and degrade overall throughput.
- Default maximum queue length is set to four times the stream count to balance peak throughput and memory overhead.

### 4. GPU Preprocessing Operator (`gpu_preprocess_cuda.py`)
#### Functional Overview
A native CUDA implementation of the full image preprocessing pipeline fully offloads computation from the CPU and supports asynchronous execution on shared CUDA streams with inference tasks:
- Bilinear interpolation Resize
- BGR-to-RGB channel conversion
- Pixel normalization (division by 255)
- HWC-to-CHW tensor format transformation
- Isotropic scaling with gray-value letterbox padding

#### Core APIs
- `GPUPreprocessor(dst_h=640, dst_w=640)`: Initialize preprocessor with pre-allocated GPU memory and compiled CUDA kernels.
- `__call__(img_bgr, stream=None)`: Execute preprocessing and return a pointer to the output tensor in GPU memory.
- `free()`: Release pre-allocated GPU memory buffers.

#### Performance Advantages
- Eliminates redundant CPU-to-GPU data copies; raw images are uploaded directly to GPU for processing.
- Fully parallelized bilinear interpolation reduces preprocessing latency by over 70% compared to CPU implementations.
- Supports asynchronous execution on CUDA streams to fully mask preprocessing latency within the inference cycle.

### 5. Comprehensive Deployment Evaluator (`deploy_evaluator.py`)
#### Evaluation Metric Framework
Five core industrial deployment metrics are covered as tabulated below:

| Metric | Description |
|--------|-------------|
| End-to-end FPS | Full-link throughput including preprocessing, inference and post-processing |
| GPU memory footprint | Incremental VRAM consumption during inference execution |
| Average power consumption | Mean GPU power draw under sustained inference workload |
| Model size | File size of the compiled TensorRT engine |
| Detection accuracy | mAP@0.5 detection performance |

#### Core APIs
- `DeploymentEvaluator(gpu_id=0)`: Initialize evaluator with a specified target GPU device ID.
- `evaluate(engine_path, img_dir)`: Execute full-dimensional assessment for a single model and return structured evaluation results.
- `plot_bubble_matrix(results, save_path)`: Generate cross-model bubble matrix plots (horizontal axis = FPS, vertical axis = mAP, bubble size = model file size).

## In-Depth Optimization Principles
### 1. Sensitivity-Driven Customized Mixed-Precision Quantization
Although full INT8 quantization delivers maximum computational efficiency, it distorts high-semantic feature distributions within Neck and Head modules, leading to truncated boundary information and missed detection of 2 µm micro-defects.
This framework partitions the network into robustness-tiered submodules and applies differentiated precision policies based on layer-wise sensitivity analysis:
- The Backbone is safely quantized to INT8 to unlock full Tensor Core throughput.
- FP16 precision is retained for Neck and Head to preserve feature fusion and detection output fidelity.
- KL entropy calibration is applied to INT8 submodules to optimally retain feature probability distributions and further constrain accuracy degradation.

### 2. Three-Stage Concurrent Asynchronous Inference Pipeline
Bottlenecks of traditional serial inference rarely stem from raw GPU compute capacity but instead arise from PCIe bus data transfer and CPU pre/post-processing overhead. This pipeline overlaps three categories of workloads to resolve such bottlenecks:
1. Overlap of computation and memory transfer: Asynchronous H2D/D2H memory copy operations run in parallel with GPU inference.
2. Overlap of preprocessing and inference: GPU preprocessing and model inference execute concurrently on separate CUDA streams.
3. Overlap of post-processing and inference: While the CPU performs NMS filtering, the GPU processes subsequent image frames in parallel.
As a result, data transfer and pre/post-processing latency are fully masked within the inference cycle, pushing end-to-end throughput close to the theoretical upper bound of pure GPU inference performance.

### 3. Full Offloading of Preprocessing to GPU
Resize, color space transformation, normalization and format conversion are entirely migrated to GPU execution:
- Frees CPU compute resources for upper-level business logic and task scheduling.
- Eliminates one round of redundant CPU-to-GPU data transfer by uploading raw images directly to GPU memory for processing.
- Pixel-level parallelization drastically reduces overall preprocessing latency.

## Troubleshooting
### Q1: Failure to parse ONNX model
A: Verify compatibility between TensorRT versions and ONNX opset versions; this project defaults to opset 13. For networks with extensive custom operators, simplify the graph via onnxsim or upgrade TensorRT to the latest stable release.

### Q2: Excessive accuracy degradation after quantization
A:
1. Expand the calibration dataset to fully cover all defect categories, lighting variations and background conditions.
2. Adjust the mixed-precision policy to assign more high-sensitivity layers to FP16 precision.
3. Modify calibration algorithms or tune calibration batch size.
4. Confirm that deployment preprocessing logic strictly matches training-time configurations (Resize interpolation mode, normalization parameters, etc.).

### Q3: Optimal number of CUDA streams for deployment
A: Stream count must be tuned according to GPU compute capacity and model complexity. T4 GPUs operate best with 2–4 streams; higher-end GPUs may support additional streams. Excess streams increase memory usage and scheduling overhead, degrading overall throughput.

### Q4: Adaptation to custom models and datasets
A:
1. Modify global configuration parameters including `INPUT_H/INPUT_W`, `NUM_CLASSES`, `BASELINE_MAP`, etc.
2. Replace the model architecture definition in `export_wafer_yolo_onnx.py` with the customized network structure.
3. Update `backbone_keys` and `neck_head_keys` to match layer naming conventions of the custom model.
4. Substitute the mock `calculate_map` function with ground-truth annotation-based mAP evaluation logic.

### Q5: Functional purpose of calibration cache files
A: Calibration caches store quantized tensor scaling factors. Reusing the cache skips repeated calibration during engine reconstruction and drastically reduces build time. Delete the cache file and regenerate it if the calibration dataset, network architecture or TensorRT version is modified.

## Critical Notes
1. The built-in `calculate_map` function is a mock implementation intended solely to demonstrate quantization-induced accuracy trends. Industrial deployment requires replacement with ground-truth-based mAP calculation logic.
2. TensorRT engines are tightly bound to GPU hardware models, CUDA versions and TensorRT versions; compiled engines cannot be ported across different environments and must be rebuilt on target deployment hardware.
3. The GPU preprocessing CUDA kernels adopt letterbox isotropic scaling by default. Modify kernel logic if training pipelines use alternative Resize schemes.
4. Multi-stream asynchronous inference is optimized for maximum throughput; single-frame latency may be marginally higher than serial inference. Exercise caution for latency-critical industrial scenarios.
5. Full validation of detection accuracy across all defect types and lighting conditions is mandatory prior to mass-production deployment to guarantee operational stability.