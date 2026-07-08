import os
import random
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import callbacks

# ===================== 1. 全局可复现配置 =====================
def set_seed(seed=42):
    """固定随机种子，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# ===================== 2. 模型初始化 =====================
model = YOLO("ultralytics/cfg/models/11/wafer-yolov11.yaml")
model.load("yolov11s.pt")  


# ===================== 3. 自定义训练回调 =====================
def on_train_epoch_end(trainer):
    """每轮训练结束后打印自定义信息，可扩展日志、保存中间结果"""
    print(f"\n=== Epoch {trainer.epoch} 完成 ===")
    print(f"  训练Box损失: {trainer.loss_items[0]:.4f} | 分类损失: {trainer.loss_items[1]:.4f}")
    print(f"  当前最佳mAP50: {trainer.best_fitness:.4f}")

# 注册回调
model.add_callback("on_train_epoch_end", on_train_epoch_end)

# ===================== 4. 完整训练参数配置 =====================
results = model.train(
    # ---------- 基础配置 ----------
    data="wafer.yaml",          # 数据集配置文件
    epochs=150,                 # 总训练轮次，工业小数据集建议100-200轮
    imgsz=640,                  # 输入图像尺寸，小目标可试800
    batch=16,                   # 批次大小，根据显存调整
    device=0,                   # GPU设备号，多卡写 [0,1]，CPU写 'cpu'
    workers=8,                  # 数据加载线程数，Windows建议设为0
    seed=42,                    # 随机种子，配合上面的固定函数
    
    # ---------- 预训练与断点 ----------
    pretrained=True,            # 启用预训练迁移
    resume=False,               # 设为True则自动续训last.pt
    save=True,                  # 保存训练权重
    save_period=10,             # 每10轮保存一次权重，防止意外中断
    exist_ok=False,             # 不覆盖已有训练结果
    
    # ---------- 优化器与学习率 ----------
    optimizer="AdamW",          # 优化器：小数据集推荐AdamW，大数据用SGD
    lr0=0.001,                  # 初始学习率，微调建议设小 0.0005-0.001
    lrf=0.01,                   # 最终学习率 = lr0 * lrf
    momentum=0.937,             # 动量
    weight_decay=0.0005,        # 权重衰减，防止过拟合
    warmup_epochs=3,            # 预热轮数，前3轮缓慢升学习率
    warmup_momentum=0.8,        # 预热初始动量
    cos_lr=True,                # 开启余弦退火学习率，适配小目标收敛
    
    # ---------- 损失权重（适配WIoU v3） ----------
    box=7.5,                    # 边界框损失权重，WIoU下可适当提高
    cls=0.5,                    # 分类损失权重，类别少可降低
    dfl=1.5,                    # 分布焦点损失权重
    
    # ---------- 工业场景数据增强 ----------
    hsv_h=0.01,                 # 色调增强幅度，工业图像颜色稳定，调小
    hsv_s=0.05,                 # 饱和度增强幅度
    hsv_v=0.05,                 # 亮度增强幅度
    degrees=0.0,                # 旋转角度，晶圆建议0（圆形方向不敏感）
    translate=0.1,              # 平移幅度
    scale=0.5,                  # 缩放幅度
    shear=0.0,                  # 错切，工业检测建议关闭
    perspective=0.0,            # 透视变换，建议关闭
    flipud=0.0,                 # 上下翻转概率，晶圆可开0.5
    fliplr=0.5,                 # 左右翻转概率
    mosaic=1.0,                 # Mosaic增强概率，小目标建议开启
    mixup=0.0,                  # Mixup，工业缺陷建议关闭
    copy_paste=0.3,             # 复制粘贴增强，小目标缺陷强烈推荐开启
    close_mosaic=15,            # 最后15轮关闭Mosaic，稳定收敛
    
    # ---------- 验证与评估 ----------
    val=True,                   # 每轮训练后执行验证
    plots=True,                 # 自动生成PR曲线、混淆矩阵等可视化图
    rect=False,                 # 矩形训练，关闭保证尺寸统一
    conf=0.001,                 # 验证置信度阈值，小目标设低
    iou=0.5,                    # NMS IoU阈值
    max_det=300,                # 单图最大检测数量，晶圆缺陷多可提高
    half=True,                  # 验证时用半精度加速
    
    # ---------- 性能与显存 ----------
    amp=True,                   # 自动混合精度训练，提速+省显存
    cache="ram",                # 数据集缓存到内存，大幅提升训练速度
    persistent_workers=True,    # 保持数据加载进程，减少轮次间隔
    profile=False,              # 开启则每层测速，调试时用
    
    # ---------- 正则化与防过拟合 ----------
    dropout=0.0,                # Dropout比例，过拟合时可加0.1
    label_smoothing=0.05,       # 标签平滑，少量类别时防过拟合
    overlap_mask=True,          # 实例分割用，检测可忽略
)

# ===================== 5. 训练后自动执行 ============
# 5.1 在测试集上做最终评估
metrics = model.val(
    data="wafer.yaml",
    imgsz=640,
    conf=0.25,
    iou=0.5,
    device=0,
    half=True,
    plots=True,
    save_json=True,             # 保存COCO格式的预测结果
)

print("\n========== 最终测试结果 ==========")
print(f"mAP50:      {metrics.box.map50:.4f}")
print(f"mAP50-95:   {metrics.box.map:.4f}")
print(f"精确率P:    {metrics.box.mp:.4f}")
print(f"召回率R:    {metrics.box.mr:.4f}")

# 5.2 自动导出ONNX模型，方便后续TensorRT部署
model.export(
    format="onnx",
    imgsz=640,
    simplify=True,              # 简化ONNX计算图
    opset=17,                   # ONNX opset版本
    dynamic=False,              # 固定尺寸，部署更快
    half=True,                  # 导出FP16权重
)