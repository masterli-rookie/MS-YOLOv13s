import torch
import torch.nn as nn
from ultralytics.nn.modules import  Bottleneck, C3k2
from ultralytics.nn.modules.block import C3k
# 论文：https://arxiv.org/abs/2412.17401
__all__= ['HLKConv','HLKConvC3k2']
class HLKConv(nn.Module):
    def __init__(self, dim, k_size):
        super().__init__()

        self.k_size = k_size

        if k_size == 7:
            self.conv0 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=((3 - 1) // 2), groups=dim)
            self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=2, groups=dim, dilation=2)
        elif k_size == 11:
            self.conv0 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=((3 - 1) // 2), groups=dim)
            self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=4, groups=dim, dilation=2)
        elif k_size == 23:
            self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=((5 - 1) // 2), groups=dim)
            self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=7, stride=1, padding=9, groups=dim, dilation=3)
        elif k_size == 35:
            self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=((5 - 1) // 2), groups=dim)
            self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=11, stride=1, padding=15, groups=dim, dilation=3)
        elif k_size == 41:
            self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=((5 - 1) // 2), groups=dim)
            self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=13, stride=1, padding=18, groups=dim, dilation=3)
        elif k_size == 53:
            self.conv0 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=((5 - 1) // 2), groups=dim)
            self.conv_spatial = nn.Conv2d(dim, dim, kernel_size=17, stride=1, padding=24, groups=dim, dilation=3)

        self.conv1 = nn.Conv2d(dim * 2, dim, 1)

    def forward(self, x):
        x = self.conv0(x)
        x = self.conv1(torch.cat([x, self.conv_spatial(x)], dim=1))
        return x


class Bottleneck_HLKConv(Bottleneck):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=1):
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        # self.cv1 = HLKConv(c1, k_size=7)  # 在这里可以替换一种Conv，也可以都替换。自己可以做一下消融实验
        self.cv2 = HLKConv(c_, k_size=7)  # k_size 可以取：7，11，23，35，41，53

class C3k_HLKConv(C3k):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(Bottleneck_HLKConv(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class HLKConvC3k2(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=1, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(C3k_HLKConv(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_HLKConv(self.c, self.c, shortcut) for _ in range(n))
