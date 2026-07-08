# ultralytics/nn/modules/freq_branch.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class FreqBranch(nn.Module):
    """频率域辅助分支：使用固定权重的 Sobel 算子提取边缘信息"""
    def __init__(self, in_channels):
        super().__init__()
        # 定义 Sobel 算子卷积核（固定权重，不参与学习）
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0,  0,  0],
            [1,  2,  1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]

        # 处理多通道输入
        sobel_x = sobel_x.repeat(in_channels, 1, 1, 1)  # [in_channels, 1, 3, 3]
        sobel_y = sobel_y.repeat(in_channels, 1, 1, 1)  # [in_channels, 1, 3, 3]

        self.weight_x = nn.Parameter(sobel_x, requires_grad=False)
        self.weight_y = nn.Parameter(sobel_y, requires_grad=False)
        self.in_channels = in_channels
    
    def forward(self, x):
        # 对每个通道分别应用 Sobel 算子
        grad_x = F.conv2d(x, self.weight_x, padding=1, groups=self.in_channels)
        grad_y = F.conv2d(x, self.weight_y, padding=1, groups=self.in_channels)
        edge_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)  # 梯度幅值
        edge_magnitude = torch.tanh(edge_magnitude)  # 归一化到 [0, 1)
        return edge_magnitude