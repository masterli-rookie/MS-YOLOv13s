import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import C3, C2f, Conv

# https://arxiv.org/pdf/2506.20922
#ICCV 2025
__all__ = ['MultiScaleAttention','C2f_MultiScaleAttention','C3k2_MultiScaleAttention','DSC3k2_MultiScaleAttention']
class MultiScaleAttention(nn.Module):#levels 这个层数可以自己灵活去设置，不是固定的，可以跑一下消融实验
    def __init__(self, in_channels, out_channels, levels=4):
        super(MultiScaleAttention, self).__init__()
        self.levels = levels
        # 下采样（Down）层：每个尺度级别应用卷积 -> ReLU -> 卷积
        self.downsample_layers = nn.ModuleList()
        for i in range( levels):
            # 下采样：卷积 -> ReLU -> 卷积
            i = i + 1
            if i == 1:
                self.downsample_layers.append(nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, dilation=1, padding=1),  # C2D (3)
                    nn.ReLU(),
                    nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)  # C2D (1)
                ))
            else:
                self.downsample_layers.append(nn.Sequential(
                    nn.AvgPool2d(kernel_size=2**(i-1), stride=2**(i-1)),
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, dilation=2*i+1, padding=2*i+1),  # C2D (3)
                    nn.ReLU(),
                    nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)  # C2D (1)
                ))

        # 上采样（Up）层
        self.upsample_layers = nn.ModuleList()
        for i in range( levels):
            i=i+1
            if i == 1:
                self.upsample_layers.append(nn.Identity())  # Up
            else:
                self.upsample_layers.append(nn.Upsample(scale_factor=2**(i-1), mode='nearest'))  # Up

        # 最后的输出卷积层
        self.conv1x1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.final_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.sigmod = nn.Sigmoid()
        self.rule = nn.ReLU()
    def Gate_Function(self,x):
        att = self.sigmod(self.conv1x1(x))
        output = att * x + (1 - att) * x
        return self.rule(self.conv1x1(output))

    def forward(self, x):
        # 存储每一层的特征
        features = []
        for i in range(self.levels):
            downsampled = self.downsample_layers[i](x)  # 下采样
            features.append(downsampled)

        # 多尺度特征融合
        output = features[0]
        output = self.Gate_Function(output)
        for i in range(1, self.levels):
            upsampled = self.upsample_layers[i](self.Gate_Function(features[i]))

            # 强制对齐尺寸，防止维度不一致
            if upsampled.shape[2:] != output.shape[2:]:
                upsampled = F.interpolate(upsampled, size=output.shape[2:], mode='bilinear', align_corners=False)

            output = output + upsampled  # 融合特征

        # 最后的卷积输出
        output = self.final_conv(output)

        return output
##-----------------------
class C2f_MultiScaleAttention(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(MultiScaleAttention(self.c,self.c) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(MultiScaleAttention(c_, c_) for _ in range(n)))
class C3k2_MultiScaleAttention(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else MultiScaleAttention(self.c,self.c)  for _ in range(n)
        )
#YOLOV13改进
class DSC3k_MultiScaleAttention(C3):
    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                MultiScaleAttention(self.c,self.c)
                for _ in range(n)
            )
        )
class DSC3k2_MultiScaleAttention(C2f):

    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_MultiScaleAttention(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2) for _ in range(n))
        else:
            self.m = nn.ModuleList(MultiScaleAttention(self.c,self.c) for _ in range(n))


if __name__ == '__main__':
    # 定义输入张量的形状为 B, C, H, W
    input =  torch.randn(1, 64, 256, 256)  # 输入大小为[1, 64, 256, 256]
    # 创建 MultiScaleAttention模块
    MSA = MultiScaleAttention(in_channels=64, out_channels=128, levels=4)
    # 将输入图像传入MultiScaleAttention模块进行处理
    output = MSA(input)
    # 打印输入和输出的形状
    print('Ai缝合即插即用模块永久更新_MSA_input_size:', input.size())
    print('Ai缝合即插即用模块永久更新_MSA_output_size:', output.size())
    # MSDAM 多尺度动态注意力模块 是ICCV 2025 MSA的顶会二次创新模块，在二次创新交流群！
    # 二次创新群文件里面都是顶会顶刊论文中的二次创新改进模块，可以直接去发小论文、完成毕业大论文！
