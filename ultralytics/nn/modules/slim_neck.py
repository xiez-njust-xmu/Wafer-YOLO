# ultralytics/nn/modules/slim_neck.py
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn

class GSConv(nn.Module):
    """
    GSConv: 混合标准卷积与深度可分离卷积，通过均匀混洗融合特征。
    有效降低计算复杂度，同时保持较强的特征表达能力。
    """
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        c_ = c2 // 2  # 隐藏层通道数减半
        
        # 第一部分：标准卷积 (SC)，提取密集特征
        self.cv1 = nn.Conv2d(c1, c_, k, s, padding=k // 2, groups=g, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act1 = nn.SiLU(inplace=True) if act else nn.Identity()

        # 第二部分：深度卷积 (DSC)，通常使用 5x5 卷积核以获取更大感受野
        self.cv2 = nn.Conv2d(c_, c_, 5, 1, padding=2, groups=c_, bias=False)
        self.bn2 = nn.BatchNorm2d(c_)
        self.act2 = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        # 1. 经过标准卷积
        x1 = self.act1(self.bn1(self.cv1(x)))
        # 2. 经过深度卷积
        x2 = self.act2(self.bn2(self.cv2(x1)))
        
        # 3. 拼接特征
        out = torch.cat([x1, x2], dim=1)
        
        # 4. Channel Shuffle (通道混洗)
        # 将连续的通道特征交替打乱，使 SC 和 DSC 的信息均匀渗透
        b, c, h, w = out.size()
        out = out.view(b, 2, c // 2, h, w).permute(0, 2, 1, 3, 4).reshape(b, c, h, w)
        return out


class VoVGSCSP(nn.Module):
    """
    VoV-GSCSP: 基于 GSConv 构建的跨阶段部分网络 (Cross Stage Partial Network)。
    用于替换 YOLO Neck 部分的 C2f 或 C3 模块，实现轻量化。
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # 内部隐藏通道数
        
        # 分支 1：主干特征提取
        self.cv1 = nn.Conv2d(c1, c_, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act1 = nn.SiLU(inplace=True)
        
        # 分支 2：Shortcut 捷径分支
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(c_)
        self.act2 = nn.SiLU(inplace=True)
        
        # GSConv 瓶颈层堆叠
        self.gsconv = nn.Sequential(*[GSConv(c_, c_, 1, 1, g) for _ in range(n)])
        
        # 输出融合层
        self.cv3 = nn.Conv2d(2 * c_, c2, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.act3 = nn.SiLU(inplace=True)

    def forward(self, x):
        # 分支 1 处理
        x1 = self.act1(self.bn1(self.cv1(x)))
        x1 = self.gsconv(x1)
        
        # 分支 2 处理
        x2 = self.act2(self.bn2(self.cv2(x)))
        
        # 跨阶段拼接并融合输出
        out = torch.cat([x1, x2], dim=1)
        return self.act3(self.bn3(self.cv3(out)))