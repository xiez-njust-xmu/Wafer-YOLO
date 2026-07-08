import torch
import torch.nn as nn
import onnx
from onnxsim import simplify

# ===================== Wafer-YOLO 核心结构定义 =====================
class DepthwiseConv(nn.Module):
    """深度可分离卷积（Wafer-YOLO轻量化Backbone核心单元）"""
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, k, s, p, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))

class WaferBackbone(nn.Module):
    """轻量化主干网络（对应论文高抗量化鲁棒性Backbone）"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU()
        )
        self.stage1 = DepthwiseConv(32, 64, s=2)
        self.stage2 = DepthwiseConv(64, 128, s=2)
        self.stage3 = DepthwiseConv(128, 256, s=2)
        self.stage4 = DepthwiseConv(256, 512, s=2)

    def forward(self, x):
        x = self.stem(x)
        x1 = self.stage1(x)   # 1/2
        x2 = self.stage2(x1)  # 1/4
        x3 = self.stage3(x2)  # 1/8
        x4 = self.stage4(x3)  # 1/16
        return x2, x3, x4

class WaferNeck(nn.Module):
    """PAN特征融合颈部（对应论文高量化敏感度模块）"""
    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.concat_conv1 = DepthwiseConv(768, 256)
        self.concat_conv2 = DepthwiseConv(384, 128)
        self.down1 = DepthwiseConv(128, 256, s=2)
        self.down2 = DepthwiseConv(256, 512, s=2)

    def forward(self, x2, x3, x4):
        # 上采样融合
        x = self.upsample(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.concat_conv1(x)
        x = self.upsample(x)
        x = torch.cat([x, x2], dim=1)
        p2 = self.concat_conv2(x)
        # 下采样融合
        p3 = self.down1(p2)
        p4 = self.down2(p3)
        return p2, p3, p4

class WaferHead(nn.Module):
    """解耦检测头（对应论文高量化敏感度模块）"""
    def __init__(self, num_classes=8):
        super().__init__()
        self.num_classes = num_classes
        # 三个检测分支
        self.cls_heads = nn.ModuleList([
            nn.Sequential(DepthwiseConv(128, 128), nn.Conv2d(128, num_classes, 1)),
            nn.Sequential(DepthwiseConv(256, 256), nn.Conv2d(256, num_classes, 1)),
            nn.Sequential(DepthwiseConv(512, 512), nn.Conv2d(512, num_classes, 1))
        ])
        self.reg_heads = nn.ModuleList([
            nn.Sequential(DepthwiseConv(128, 128), nn.Conv2d(128, 4, 1)),
            nn.Sequential(DepthwiseConv(256, 256), nn.Conv2d(256, 4, 1)),
            nn.Sequential(DepthwiseConv(512, 512), nn.Conv2d(512, 4, 1))
        ])

    def forward(self, feats):
        outputs = []
        for cls_head, reg_head, feat in zip(self.cls_heads, self.reg_heads, feats):
            cls_pred = cls_head(feat)
            reg_pred = reg_head(feat)
            output = torch.cat([reg_pred, cls_pred.sigmoid()], dim=1)
            # 展平为 [B, 4+num_classes, N] 格式对齐TensorRT输入
            B, C, H, W = output.shape
            output = output.view(B, C, H*W)
            outputs.append(output)
        return torch.cat(outputs, dim=-1)

class WaferYOLO(nn.Module):
    """Wafer-YOLO 完整网络"""
    def __init__(self, num_classes=8):
        super().__init__()
        self.backbone = WaferBackbone()
        self.neck = WaferNeck()
        self.head = WaferHead(num_classes)

    def forward(self, x):
        x2, x3, x4 = self.backbone(x)
        feats = self.neck(x2, x3, x4)
        return self.head(feats)


# ===================== ONNX导出主逻辑 =====================
if __name__ == "__main__":
    # 1. 初始化模型并加载训练权重
    model = WaferYOLO(num_classes=8)
    # 替换为你的训练权重路径
    ckpt_path = "./wafer_yolo_best.pth"
    state_dict = torch.load(ckpt_path, map_location="cpu")["model"]
    model.load_state_dict(state_dict)
    model.eval()
    model.cuda()

    # 2. 构造Dummy输入（640x640 标准输入）
    dummy_input = torch.randn(1, 3, 640, 640).cuda()

    # 3. 导出ONNX
    onnx_path = "./wafer_yolo.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        opset_version=13,
        input_names=["images"],
        output_names=["output0"],
        dynamic_axes={
            "images": {0: "batch_size"},
            "output0": {0: "batch_size"}
        },
        do_constant_folding=True
    )

    # 4. ONNX简化（去除冗余节点，优化计算图）
    onnx_model = onnx.load(onnx_path)
    model_simp, check = simplify(onnx_model)
    assert check, "ONNX简化失败"
    onnx.save(model_simp, onnx_path)

    # 5. 校验导出结果
    onnx.checker.check_model(onnx_path)
    print(f"Wafer-YOLO ONNX模型导出成功: {onnx_path}")
    print(f"输入节点: images [batch, 3, 640, 640]")
    print(f"输出节点: output0 [batch, 12, 8400]")