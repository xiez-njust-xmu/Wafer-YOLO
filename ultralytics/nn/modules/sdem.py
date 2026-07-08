# ultralytics/nn/modules/sdem.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SDEM(nn.Module):
    """
    Structural Defect Excitation Module (SDEM)
    跨层结构缺陷激发模块：利用浅层边缘先验反向校准深层语义特征
    """
    def __init__(self, c1, c2):
        super().__init__()
        # c1 是一个包含两个输入通道数的列表: [c_deep, c_edge]
        c_deep, c_edge = c1[0], c1[1]
        
        # 阶段 1：结构先验对齐 (Alignment)
        self.conv1x1 = nn.Conv2d(c_edge, c_deep, kernel_size=1, stride=1, padding=0, bias=False)
        
        # 阶段 2：结构抑制图生成 (Suppression Map)
        self.alpha = nn.Parameter(torch.tensor(1.0)) # 抑制强度控制参数，初始化为 1.0
        self.conv3x3 = nn.Conv2d(c_deep, c_deep, kernel_size=3, stride=1, padding=1,groups=c_deep, bias=False)
        
        # 阶段 3：残差特征激发 (Residual Excitation)
        self.gamma = nn.Parameter(torch.tensor(0.0)) # 初始化为 0，保证训练初期的稳定性

    def forward(self, x):
        # x 为列表形式输入: [F_deep (深层特征), X_edge (浅层边缘先验)]
        f_deep, x_edge = x[0], x[1]
        
        # 阶段 1: P_edge = Conv1x1(AdaptiveAvgPool(X_edge))
        # 动态对齐空间维度
        x_edge_pooled = F.adaptive_avg_pool2d(x_edge, output_size=f_deep.shape[2:])
        p_edge = self.conv1x1(x_edge_pooled)
        
        # 阶段 2: M_excite = sigmoid(Conv3x3(F_deep * sigmoid(-alpha * P_edge)))
        soft_inv = torch.sigmoid(-self.alpha * p_edge) # 软反转：抑制高响应背景边缘，保留低响应缺陷区域
        m_excite = torch.sigmoid(self.conv3x3(f_deep * soft_inv))
        
        # 阶段 3: F_out = F_deep + gamma * (F_deep * M_excite)
        f_out = f_deep + self.gamma * (f_deep * m_excite)
        
        return f_out