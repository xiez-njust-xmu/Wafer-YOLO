import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _make_divisible(v, divisor, min_value=None):
    """
    确保通道数能被 divisor 整除 (通常为8)，这对于硬件加速很关键。
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class SELayer(nn.Module):
    """
    Squeeze-and-Excitation 模块 (GhostNet V1 原文中使用)
    """
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class GhostModule(nn.Module):
    """
    Ghost Module: 用更少的参数生成更多的特征图
    Primary Conv -> Intrinsic Feature Maps -> Cheap Operation (DW Conv) -> Ghost Feature Maps
    """
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super(GhostModule, self).__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)

        # 1. Primary Convolution (生成固有特征)
        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

        # 2. Cheap Operation (生成 Ghost 特征)
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.oup, :, :]

class GhostBottleneckV1(nn.Module):
    """
    Ghost Bottleneck V1 实现
    包含两个 Ghost Module 和可选的 SE 模块
    Args:
        c1: 输入通道
        c2: 输出通道
        k:  DW卷积的核大小 (通常为 3 或 5)
        s:  步长 (1 或 2)
        exp: 膨胀系数 (hidden_channel / out_channel) - 这里我们将其作为一个可选参数传入，或者默认计算
    """
    def __init__(self, c1, c2, k=3, s=1, ratio=2, use_se=False):
        super(GhostBottleneckV1, self).__init__()
        self.stride = s
        
        # GhostNet 中通常中间层通道数会膨胀
        # 为了适配 YOLO 的配置文件风格，我们通常不在 YAML 里写膨胀系数，
        # 而是假设一个合理的默认值，或者将 mid_c 作为参数计算。
        # 原论文中 hidden_channel 也是根据具体配置来的。
        # 这里我们设定一个常见的膨胀逻辑，或者让 YAML 传入 mid_c 可能会比较复杂。
        # 简化策略：使用 mid_c = c2 * expansion_factor，但在YOLO中我们简化为 c_mid = c1 * 1.5 或 3.0 等
        # 为了最通用，我们依据输入输出取较大值作为隐藏层基准
        mid_c = _make_divisible(c2 * 1.5, 4) # 这是一个经验值，原论文中是查表得出的特定值
        if c1 == c2: mid_c = _make_divisible(c1 * 3, 4)

        # 1. 第一个 Ghost Module (升维/特征提取)
        self.ghost1 = GhostModule(c1, mid_c, relu=True)

        # 2. Depthwise Convolution (仅在 stride=2 时需要)
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(mid_c, mid_c, k, s, k // 2, groups=mid_c, bias=False)
            self.bn_dw = nn.BatchNorm2d(mid_c)
        
        # 3. Squeeze-and-Excitation
        if use_se:
            self.se = SELayer(mid_c)
        else:
            self.se = None

        # 4. 第二个 Ghost Module (降维/对齐输出)
        self.ghost2 = GhostModule(mid_c, c2, relu=False)
        
        # 5. Shortcut (残差连接)
        if c1 == c2 and self.stride == 1:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c1, c1, k, s, k // 2, groups=c1, bias=False),
                nn.BatchNorm2d(c1),
                nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
                nn.BatchNorm2d(c2),
            )

    def forward(self, x):
        residual = self.shortcut(x)

        x = self.ghost1(x)
        if self.stride > 1:
            x = self.conv_dw(x)
            x = self.bn_dw(x)
        
        if self.se is not None:
            x = self.se(x)
            
        x = self.ghost2(x)
        return x + residual