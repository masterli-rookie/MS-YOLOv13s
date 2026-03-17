# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from einops import rearrange
# from ultralytics.nn.modules import C2f, C3, Attention
#
# __all__ = ['ConvAtt','C2f_ConvAtt','C3k2_ConvAtt','DSC3k2_ConvAtt','C2PSA_ConvAttn']
#
#
# #官方原作者版本，弱点就是即插即用不强，大家使用起来不便捷
# # class ConvAtt(nn.Module):
# #     def __init__(self, pdim: int, kernel_size: int = 13):
# #         super().__init__()
# #         self.pdim = pdim
# #         self.lk_size = kernel_size
# #         self.sk_size = 3
# #         self.dwc_proj = nn.Sequential(
# #             nn.AdaptiveAvgPool2d(1),
# #             nn.Conv2d(pdim, pdim // 2, 1, 1, 0),
# #             nn.GELU(),
# #             nn.Conv2d(pdim // 2, pdim * self.sk_size * self.sk_size, 1, 1, 0)
# #         )
# #         nn.init.zeros_(self.dwc_proj[-1].weight)
# #         nn.init.zeros_(self.dwc_proj[-1].bias)
# #
# #     def forward(self, x: torch.Tensor, lk_filter: torch.Tensor) -> torch.Tensor:
# #         if self.training:
# #             x1, x2 = torch.split(x, [self.pdim, x.shape[1] - self.pdim], dim=1)
# #
# #             # Dynamic Conv
# #             bs = x1.shape[0]
# #             dynamic_kernel = self.dwc_proj(x[:, :self.pdim]).reshape(-1, 1, self.sk_size, self.sk_size)
# #             x1_ = rearrange(x1, 'b c h w -> 1 (b c) h w')
# #             x1_ = F.conv2d(x1_, dynamic_kernel, stride=1, padding=self.sk_size // 2, groups=bs * self.pdim)
# #             x1_ = rearrange(x1_, '1 (b c) h w -> b c h w', b=bs, c=self.pdim)
# #
# #             # Static LK Conv + Dynamic Conv
# #             x1 = F.conv2d(x1, lk_filter, stride=1, padding=self.lk_size // 2) + x1_
# #
# #             x = torch.cat([x1, x2], dim=1)
# #         else:
# #             # for GPU
# #             dynamic_kernel = self.dwc_proj(x[:, :self.pdim]).reshape(self.pdim, 1, self.sk_size, self.sk_size)
# #             x[:, :self.pdim] = F.conv2d(x[:, :self.pdim], lk_filter, stride=1, padding=self.lk_size // 2) \
# #                                + F.conv2d(x[:, :self.pdim], dynamic_kernel, stride=1, padding=self.sk_size // 2,
# #                                           groups=self.pdim)
# #             # For Mobile Conversion, uncomment the following code
# #             # x_1, x_2 = torch.split(x, [self.pdim, x.shape[1]-self.pdim], dim=1)
# #             # dynamic_kernel = self.dwc_proj(x_1).reshape(16, 1, 3, 3)
# #             # x_1 = F.conv2d(x_1, lk_filter, stride=1, padding=13 // 2) + F.conv2d(x_1, dynamic_kernel, stride=1, padding=1, groups=16)
# #             # x = torch.cat([x_1, x_2], dim=1)
# #         return x
# #
# #     def extra_repr(self):
# #         return f'pdim={self.pdim}'
# class ConvAtt(nn.Module):
#     def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
#         """
#         :param in_channels: 输入特征图通道数
#         :param att_channels: 用于注意力通道数，默认为16
#         :param lk_size: 静态大核卷积核尺寸（如图中13）
#         :param sk_size: 动态卷积核尺寸（如图中3）
#         :param reduction: 动态卷积中间层压缩因子
#         """
#         super().__init__()
#         self.in_channels = in_channels
#         self.att_channels = att_channels
#         self.idt_channels = in_channels - att_channels
#         self.lk_size = lk_size
#         self.sk_size = sk_size
#
#         # 动态卷积核生成器
#         self.kernel_gen = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(att_channels, att_channels // reduction, 1),
#             nn.GELU(),
#             nn.Conv2d(att_channels // reduction, att_channels * sk_size * sk_size, 1)
#         )
#         nn.init.zeros_(self.kernel_gen[-1].weight)
#         nn.init.zeros_(self.kernel_gen[-1].bias)
#
#         # 共享静态大核卷积核：定义为参数，非卷积层
#         self.lk_filter = nn.Parameter(torch.randn(att_channels, att_channels, lk_size, lk_size))
#         nn.init.kaiming_normal_(self.lk_filter, mode='fan_out', nonlinearity='relu')
#
#         # 融合层
#         self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)
#
#     def forward(self, x):
#         B, C, H, W = x.shape
#         assert C == self.att_channels + self.idt_channels, f"Input channel {C} must match att + idt ({self.att_channels} + {self.idt_channels})"
#
#         # 通道拆分
#         F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)
#
#         # 生成动态卷积核 [B * att, 1, 3, 3]
#         kernel = self.kernel_gen(F_att).reshape(B * self.att_channels, 1, self.sk_size, self.sk_size)
#
#         # 动态卷积操作
#         F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
#         out_dk = F.conv2d(F_att_re, kernel, padding=self.sk_size // 2, groups=B * self.att_channels)
#         out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)
#
#         # 静态大核卷积
#         out_lk = F.conv2d(F_att, self.lk_filter, padding=self.lk_size // 2)
#
#         # 融合（两个卷积结果加和）
#         out_att = out_lk + out_dk
#
#         # 拼接 F_idt（保留通道）
#         out = torch.cat([out_att, F_idt], dim=1)
#
#         # 1x1 融合
#         out = self.fusion(out)
#         return out
#
# #------------
# def autopad(k, p=None, d=1):  # kernel, padding, dilation
#     """Pad to 'same' shape outputs."""
#     if d > 1:
#         k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
#     if p is None:
#         p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
#     return p
#
#
# class Conv(nn.Module):
#     """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
#     default_act = nn.SiLU()  # default activation
#
#     def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
#         """Initialize Conv layer with given arguments including activation."""
#         super().__init__()
#         self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
#         self.bn = nn.BatchNorm2d(c2)
#         self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
#
#     def forward(self, x):
#         """Apply convolution, batch normalization and activation to input tensor."""
#         return self.act(self.bn(self.conv(x)))
#
#     def forward_fuse(self, x):
#         """Perform transposed convolution of 2D data."""
#         return self.act(self.conv(x))
#
# class Bottleneck_ConvAtt(nn.Module):
#     """Standard bottleneck."""
#
#     def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
#         """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
#         expansion.
#         """
#         super().__init__()
#         c_ = int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, c_, k[0], 1)
#         self.cv2 = Conv(c_, c2, k[1], 1, g=g)
#         self.add = shortcut and c1 == c2
#         self.Attention = ConvAtt(c2)
#
#     def forward(self, x):
#         """'forward()' applies the YOLO FPN to input data."""
#         return x + self.Attention(self.cv2(self.cv1(x))) if self.add else self.Attention(self.cv2(self.cv1(x)))
#
#
#
# class C2f_ConvAtt(nn.Module):
#     """Faster Implementation of CSP Bottleneck with 2 convolutions."""
#
#     def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
#         """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
#         expansion.
#         """
#         super().__init__()
#         self.c = int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, 2 * self.c, 1, 1)
#         self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
#         self.m = nn.ModuleList(Bottleneck_ConvAtt(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
#
#     def forward(self, x):
#         """Forward pass through C2f layer."""
#         y = list(self.cv1(x).chunk(2, 1))
#         y.extend(m(y[-1]) for m in self.m)
#         return self.cv2(torch.cat(y, 1))
#
#     def forward_split(self, x):
#         """Forward pass using split() instead of chunk()."""
#         y = list(self.cv1(x).split((self.c, self.c), 1))
#         y.extend(m(y[-1]) for m in self.m)
#         return self.cv2(torch.cat(y, 1))
# class C3k_ConvAtt(C3):
#     """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""
#
#     def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
#         """Initializes the C3k module with specified channels, number of layers, and configurations."""
#         super().__init__(c1, c2, n, shortcut, g, e)
#         c_ = int(c2 * e)  # hidden channels
#         self.m = nn.Sequential(*(Bottleneck_ConvAtt(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))
#
# class C3k2_ConvAtt(C2f_ConvAtt):
#     """Faster Implementation of CSP Bottleneck with 2 convolutions."""
#
#     def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
#         """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
#         super().__init__(c1, c2, n, shortcut, g, e)
#         self.m = nn.ModuleList(
#             C3k_ConvAtt(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_ConvAtt(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
#         )
# #YOLOV11 C2PSA改进
# class PSABlock_ConvAttn(nn.Module):
#     """
#     PSABlock class implementing a Position-Sensitive Attention block for neural networks.
#
#     This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
#     with optional shortcut connections.
#
#     Attributes:
#         attn (Attention): Multi-head attention module.
#         ffn (nn.Sequential): Feed-forward neural network module.
#         add (bool): Flag indicating whether to add shortcut connections.
#
#     Methods:
#         forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.
#
#     Examples:
#         Create a PSABlock and perform a forward pass
#         >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
#         >>> input_tensor = torch.randn(1, 128, 32, 32)
#         >>> output_tensor = psablock(input_tensor)
#     """
#
#     def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
#         """
#         Initialize the PSABlock.
#
#         Args:
#             c (int): Input and output channels.
#             attn_ratio (float): Attention ratio for key dimension.
#             num_heads (int): Number of attention heads.
#             shortcut (bool): Whether to use shortcut connections.
#         """
#         super().__init__()
#
#         self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
#         self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
#         self.add = shortcut
#         self.ConvAttn = ConvAtt(c)
#     def forward(self, x):
#         """
#         Execute a forward pass through PSABlock.
#
#         Args:
#             x (torch.Tensor): Input tensor.
#
#         Returns:
#             (torch.Tensor): Output tensor after attention and feed-forward processing.
#         """
#         x = x + self.attn(x) if self.add else self.attn(x)
#         x = x + self.ConvAttn(self.ffn(x)) if self.add else self.ConvAttn(self.ffn(x))
#         return x
#
# class C2PSA_ConvAttn(nn.Module):
#
#     def __init__(self, c1, c2, n=1, e=0.5):
#         """
#         Initialize C2PSA module.
#         Args:
#             c1 (int): Input channels.
#             c2 (int): Output channels.
#             n (int): Number of PSABlock modules.
#             e (float): Expansion ratio.
#         """
#         super().__init__()
#         assert c1 == c2
#         self.c = int(c1 * e)
#         self.cv1 = Conv(c1, 2 * self.c, 1, 1)
#         self.cv2 = Conv(2 * self.c, c1, 1)
#
#         self.m = nn.Sequential(*(PSABlock_ConvAttn(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))
#
#     def forward(self, x):
#         """
#         Process the input tensor through a series of PSA blocks.
#
#         Args:
#             x (torch.Tensor): Input tensor.
#
#         Returns:
#             (torch.Tensor): Output tensor after processing.
#         """
#         a, b = self.cv1(x).split((self.c, self.c), dim=1)
#         b = self.m(b)
#         out = self.cv2(torch.cat((a, b), 1))
#         return out
#
#
# #YOLOV13改进
# class DSConv(nn.Module):
#     """The Basic Depthwise Separable Convolution."""
#
#     def __init__(self, c_in, c_out, k=3, s=1, p=None, d=1, bias=False):
#         super().__init__()
#         if p is None:
#             p = (d * (k - 1)) // 2
#         self.dw = nn.Conv2d(
#             c_in, c_in, kernel_size=k, stride=s,
#             padding=p, dilation=d, groups=c_in, bias=bias
#         )
#         self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=bias)
#         self.bn = nn.BatchNorm2d(c_out)
#         self.act = nn.SiLU()
#
#     def forward(self, x):
#         x = self.dw(x)
#         x = self.pw(x)
#         return self.act(self.bn(x))
#
# class DSBottleneck_ConvAtt(nn.Module):
#     """
#     An improved bottleneck block using depthwise separable convolutions (DSConv).
#
#     This class implements a lightweight bottleneck module that replaces standard convolutions with depthwise
#     separable convolutions to reduce parameters and computational cost.
#
#     Attributes:
#         c1 (int): Number of input channels.
#         c2 (int): Number of output channels.
#         shortcut (bool, optional): Whether to use a residual shortcut connection. The connection is only added if c1 == c2. Defaults to True.
#         e (float, optional): Expansion ratio for the intermediate channels. Defaults to 0.5.
#         k1 (int, optional): Kernel size for the first DSConv layer. Defaults to 3.
#         k2 (int, optional): Kernel size for the second DSConv layer. Defaults to 5.
#         d2 (int, optional): Dilation for the second DSConv layer. Defaults to 1.
#
#     Methods:
#         forward: Performs a forward pass through the DSBottleneck module.
#
#     Examples:
#         >>> import torch
#         >>> model = DSBottleneck(c1=64, c2=64, shortcut=True)
#         >>> x = torch.randn(2, 64, 32, 32)
#         >>> output = model(x)
#         >>> print(output.shape)
#         torch.Size([2, 64, 32, 32])
#     """
#
#     def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
#         super().__init__()
#         c_ = int(c2 * e)
#         self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
#         self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
#         self.add = shortcut and c1 == c2
#         self.att = ConvAtt(c2)
#     def forward(self, x):
#         y = self.cv2(self.cv1(x))
#         return self.att(x + y) if self.add else self.att(y)
# class DSC3k_ConvAtt(C3):
#     """
#     An improved C3k module using DSBottleneck blocks for lightweight feature extraction.
#
#     This class extends the C3 module by replacing its standard bottleneck blocks with DSBottleneck blocks,
#     which use depthwise separable convolutions.
#
#     Attributes:
#         c1 (int): Number of input channels.
#         c2 (int): Number of output channels.
#         n (int, optional): Number of DSBottleneck blocks to stack. Defaults to 1.
#         shortcut (bool, optional): Whether to use shortcut connections within the DSBottlenecks. Defaults to True.
#         g (int, optional): Number of groups for grouped convolution (passed to parent C3). Defaults to 1.
#         e (float, optional): Expansion ratio for the C3 module's hidden channels. Defaults to 0.5.
#         k1 (int, optional): Kernel size for the first DSConv in each DSBottleneck. Defaults to 3.
#         k2 (int, optional): Kernel size for the second DSConv in each DSBottleneck. Defaults to 5.
#         d2 (int, optional): Dilation for the second DSConv in each DSBottleneck. Defaults to 1.
#
#     Methods:
#         forward: Performs a forward pass through the DSC3k module (inherited from C3).
#
#     Examples:
#         >>> import torch
#         >>> model = DSC3k(c1=128, c2=128, n=2, k1=3, k2=7)
#         >>> x = torch.randn(2, 128, 64, 64)
#         >>> output = model(x)
#         >>> print(output.shape)
#         torch.Size([2, 128, 64, 64])
#     """
#
#     def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
#         super().__init__(c1, c2, n, shortcut, g, e)
#         c_ = int(c2 * e)
#
#         self.m = nn.Sequential(
#             *(
#                 DSBottleneck_ConvAtt(
#                     c_, c_,
#                     shortcut=shortcut,
#                     e=1.0,
#                     k1=k1,
#                     k2=k2,
#                     d2=d2
#                 )
#                 for _ in range(n)
#             )
#         )
# class DSC3k2_ConvAtt(C2f):
#     """
#     An improved C3k2 module that uses lightweight depthwise separable convolution blocks.
#
#     This class redesigns C3k2 module, replacing its internal processing blocks with either DSBottleneck
#     or DSC3k modules.
#
#     Attributes:
#         c1 (int): Number of input channels.
#         c2 (int): Number of output channels.
#         n (int, optional): Number of internal processing blocks to stack. Defaults to 1.
#         dsc3k (bool, optional): If True, use DSC3k as the internal block. If False, use DSBottleneck. Defaults to False.
#         e (float, optional): Expansion ratio for the C2f module's hidden channels. Defaults to 0.5.
#         g (int, optional): Number of groups for grouped convolution (passed to parent C2f). Defaults to 1.
#         shortcut (bool, optional): Whether to use shortcut connections in the internal blocks. Defaults to True.
#         k1 (int, optional): Kernel size for the first DSConv in internal blocks. Defaults to 3.
#         k2 (int, optional): Kernel size for the second DSConv in internal blocks. Defaults to 7.
#         d2 (int, optional): Dilation for the second DSConv in internal blocks. Defaults to 1.
#
#     Methods:
#         forward: Performs a forward pass through the DSC3k2 module (inherited from C2f).
#
#     Examples:
#         >>> import torch
#         >>> # Using DSBottleneck as internal block
#         >>> model1 = DSC3k2(c1=64, c2=64, n=2, dsc3k=False)
#         >>> x = torch.randn(2, 64, 128, 128)
#         >>> output1 = model1(x)
#         >>> print(f"With DSBottleneck: {output1.shape}")
#         With DSBottleneck: torch.Size([2, 64, 128, 128])
#         >>> # Using DSC3k as internal block
#         >>> model2 = DSC3k2(c1=64, c2=64, n=1, dsc3k=True)
#         >>> output2 = model2(x)
#         >>> print(f"With DSC3k: {output2.shape}")
#         With DSC3k: torch.Size([2, 64, 128, 128])
#     """
#
#     def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
#         super().__init__(c1, c2, n, shortcut, g, e)
#         if dsc3k:
#             self.m = nn.ModuleList(DSC3k_ConvAtt(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
#         else:
#             self.m = nn.ModuleList(DSBottleneck_ConvAtt(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
#
#
# # 创建一个ConvAtt实例
# if __name__ == "__main__":
#     input = torch.randn(1,64,128,128)
#     ConvAtt2 = ConvAtt(in_channels=64)
#     output= ConvAtt2(input)
#     print("Ai缝合怪整理的ConvAtt2_输入张量形状:", input.shape)  # (1, 64, 32, 32)
#     print("Ai缝合怪整理的ConvAtt2_输出张量形状:", output.shape)  # (1, 64, 32, 32)
#

#新的改机版本ConvAttn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from ultralytics.nn.modules import C2f, C3, Attention

__all__ = ['ConvAtt','C2f_ConvAtt','C3k2_ConvAtt','DSC3k2_ConvAtt','C2PSA_ConvAttn']



# 原始版本
class ConvAtt(nn.Module):
    def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
        """
        :param in_channels: 输入特征图通道数
        :param att_channels: 用于注意力通道数，默认为16
        :param lk_size: 静态大核卷积核尺寸（如图中13）
        :param sk_size: 动态卷积核尺寸（如图中3）
        :param reduction: 动态卷积中间层压缩因子
        """
        super().__init__()
        self.in_channels = in_channels
        self.att_channels = att_channels
        self.idt_channels = in_channels - att_channels
        self.lk_size = lk_size
        self.sk_size = sk_size

        # 动态卷积核生成器
        self.kernel_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(att_channels, att_channels // reduction, 1),
            nn.GELU(),
            nn.Conv2d(att_channels // reduction, att_channels * sk_size * sk_size, 1)
        )
        nn.init.zeros_(self.kernel_gen[-1].weight)
        nn.init.zeros_(self.kernel_gen[-1].bias)

        # 共享静态大核卷积核：定义为参数，非卷积层
        self.lk_filter = nn.Parameter(torch.randn(att_channels, att_channels, lk_size, lk_size))
        nn.init.kaiming_normal_(self.lk_filter, mode='fan_out', nonlinearity='relu')

        # 融合层
        self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.att_channels + self.idt_channels, f"Input channel {C} must match att + idt ({self.att_channels} + {self.idt_channels})"

        # 通道拆分
        F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)

        # 生成动态卷积核 [B * att, 1, 3, 3]
        kernel = self.kernel_gen(F_att).reshape(B * self.att_channels, 1, self.sk_size, self.sk_size)

        # 动态卷积操作
        F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
        out_dk = F.conv2d(F_att_re, kernel, padding=self.sk_size // 2, groups=B * self.att_channels)
        out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)

        # 静态大核卷积
        out_lk = F.conv2d(F_att, self.lk_filter, padding=self.lk_size // 2)

        # 融合（两个卷积结果加和）
        out_att = out_lk + out_dk

        # 拼接 F_idt（保留通道）
        out = torch.cat([out_att, F_idt], dim=1)

        # 1x1 融合
        out = self.fusion(out)
        return out


# #改进

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from einops import rearrange


# class ConvAtt(nn.Module):
#     def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
#         """
#         改进的ConvAtt模块 - 保持原始接口，内部增强多尺度能力

#         :param in_channels: 输入特征图通道数
#         :param att_channels: 用于注意力通道数，默认为16
#         :param lk_size: 静态大核卷积核尺寸（最大尺度）
#         :param sk_size: 动态卷积核尺寸（基础尺寸）
#         :param reduction: 动态卷积中间层压缩因子
#         """
#         super().__init__()
#         self.in_channels = in_channels
#         self.att_channels = att_channels
#         self.idt_channels = in_channels - att_channels
#         self.lk_size = lk_size
#         self.sk_size = sk_size

#         # 多尺度静态卷积核尺寸 [大, 中, 小]
#         self.static_scales = [lk_size, max(3, lk_size-4), max(3, lk_size-8)]
#         # 多尺度动态卷积核尺寸
#         self.dynamic_sizes = [sk_size, max(1, sk_size-2), max(1, sk_size+2)]

#         self.num_static_scales = len(self.static_scales)
#         self.num_dynamic_scales = len(self.dynamic_sizes)
#         self.total_scales = self.num_static_scales + self.num_dynamic_scales

#         # 动态卷积核生成器（多尺度）
#         self.kernel_gens = nn.ModuleList([
#             nn.Sequential(
#                 nn.AdaptiveAvgPool2d(1),
#                 nn.Conv2d(att_channels, att_channels // reduction, 1),
#                 nn.GELU(),
#                 nn.Conv2d(att_channels // reduction, att_channels * size * size, 1)
#             ) for size in self.dynamic_sizes
#         ])

#         # 初始化动态卷积核生成器
#         for kernel_gen in self.kernel_gens:
#             nn.init.zeros_(kernel_gen[-1].weight)
#             nn.init.zeros_(kernel_gen[-1].bias)

#         # 多尺度静态大核卷积核
#         self.lk_filters = nn.ParameterList([
#             nn.Parameter(torch.randn(att_channels, att_channels, size, size))
#             for size in self.static_scales
#         ])
#         for lk_filter in self.lk_filters:
#             nn.init.kaiming_normal_(lk_filter, mode='fan_out', nonlinearity='relu')

#         # 修复：多尺度权重自适应 - 正确的输入通道数
#         self.scale_weight_gen = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(self.att_channels * self.total_scales, self.total_scales * 4, 1),
#             nn.GELU(),
#             nn.Conv2d(self.total_scales * 4, self.total_scales, 1),
#             nn.Softmax(dim=1)
#         )

#         # 小目标增强模块
#         self.detail_enhance = nn.Sequential(
#             nn.Conv2d(att_channels, att_channels // 4, 3, padding=1),
#             nn.GELU(),
#             nn.Conv2d(att_channels // 4, att_channels, 3, padding=1),
#             nn.Sigmoid()
#         )

#         # 空间注意力（增强滑坡边界检测）
#         self.spatial_attention = nn.Sequential(
#             nn.Conv2d(2, 1, 7, padding=3),
#             nn.Sigmoid()
#         )

#         # 通道注意力
#         self.channel_attention = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(att_channels, att_channels // 4, 1),
#             nn.GELU(),
#             nn.Conv2d(att_channels // 4, att_channels, 1),
#             nn.Sigmoid()
#         )

#         # 防过拟合设计
#         self.dropout = nn.Dropout2d(0.05)

#         # 最终融合层
#         self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)

#     def forward(self, x):
#         B, C, H, W = x.shape
#         assert C == self.att_channels + self.idt_channels, \
#             f"Input channel {C} must match att + idt ({self.att_channels} + {self.idt_channels})"

#         # 通道拆分
#         F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)

#         # 多尺度动态卷积处理
#         dynamic_outputs = []
#         for i, (kernel_gen, d_size) in enumerate(zip(self.kernel_gens, self.dynamic_sizes)):
#             # 生成动态卷积核
#             kernel = kernel_gen(F_att).reshape(B * self.att_channels, 1, d_size, d_size)

#             # 动态卷积操作
#             F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
#             out_dk = F.conv2d(F_att_re, kernel, padding=d_size // 2, groups=B * self.att_channels)
#             out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)
#             dynamic_outputs.append(out_dk)

#         # 多尺度静态大核卷积处理
#         static_outputs = []
#         for lk_filter, s_size in zip(self.lk_filters, self.static_scales):
#             out_lk = F.conv2d(F_att, lk_filter, padding=s_size // 2)
#             static_outputs.append(out_lk)

#         # 生成多尺度权重 - 修复通道数问题
#         all_features = dynamic_outputs + static_outputs

#         # 将所有特征图拼接用于权重生成
#         concat_for_weights = torch.cat(all_features, dim=1)  # [B, att_channels * total_scales, H, W]

#         # 全局平均池化后生成权重
#         scale_weights = self.scale_weight_gen(concat_for_weights)  # [B, total_scales, 1, 1]

#         # 加权融合
#         fused_att = 0
#         for i, feat in enumerate(all_features):
#             weight = scale_weights[:, i:i+1, :, :]  # [B, 1, 1, 1]
#             fused_att += feat * weight

#         # 小目标细节增强
#         if H > 16 and W > 16:  # 在足够大的特征图上应用
#             detail_weight = self.detail_enhance(F_att)
#             # 使用最小尺度的动态卷积结果进行细节增强
#             smallest_dynamic = dynamic_outputs[-1] if dynamic_outputs else fused_att
#             detail_enhanced = smallest_dynamic * detail_weight
#             fused_att = fused_att + detail_enhanced

#         # 空间注意力增强
#         avg_pool = torch.mean(fused_att, dim=1, keepdim=True)
#         max_pool, _ = torch.max(fused_att, dim=1, keepdim=True)
#         spatial_att = self.spatial_attention(torch.cat([avg_pool, max_pool], dim=1))
#         fused_att = fused_att * spatial_att

#         # 通道注意力增强
#         ca_weight = self.channel_attention(fused_att)
#         fused_att = fused_att * ca_weight

#         # 防过拟合
#         fused_att = self.dropout(fused_att)

#         # 残差连接
#         enhanced_att = F_att + fused_att

#         # 拼接 F_idt（保留通道）
#         out = torch.cat([enhanced_att, F_idt], dim=1)

#         # 1x1 融合
#         out = self.fusion(out)
#         return out





# # 测试代码
# if __name__ == "__main__":
#     # 测试修复后的版本
#     x = torch.randn(2, 64, 128, 128)

#     # 使用修复后的ConvAtt
#     conv_att = ConvAtt(in_channels=64, att_channels=16, lk_size=13, sk_size=3)
#     output = conv_att(x)
#     print(f"Input shape: {x.shape}")
#     print(f"Output shape: {output.shape}")

#     # 测试稳定版本
#     stable_conv_att = StableConvAtt(in_channels=64, att_channels=16, lk_size=13, sk_size=3)
#     stable_output = stable_conv_att(x)
#     print(f"稳定版输出形状: {stable_output.shape}")


#------------
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class Bottleneck_ConvAtt(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.Attention = ConvAtt(c2)

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.Attention(self.cv2(self.cv1(x))) if self.add else self.Attention(self.cv2(self.cv1(x)))



class C2f_ConvAtt(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_ConvAtt(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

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
class C3k_ConvAtt(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(Bottleneck_ConvAtt(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

class C3k2_ConvAtt(C2f_ConvAtt):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k_ConvAtt(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_ConvAtt(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
        )
#YOLOV11 C2PSA改进
class PSABlock_ConvAttn(nn.Module):
    """
    PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        """
        Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut
        self.ConvAttn = ConvAtt(c)
    def forward(self, x):
        """
        Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ConvAttn(self.ffn(x)) if self.add else self.ConvAttn(self.ffn(x))
        return x

class C2PSA_ConvAttn(nn.Module):

    def __init__(self, c1, c2, n=1, e=0.5):
        """
        Initialize C2PSA module.
        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock_ConvAttn(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        """
        Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        out = self.cv2(torch.cat((a, b), 1))
        return out


#YOLOV13改进
class DSConv(nn.Module):
    """The Basic Depthwise Separable Convolution."""

    def __init__(self, c_in, c_out, k=3, s=1, p=None, d=1, bias=False):
        super().__init__()
        if p is None:
            p = (d * (k - 1)) // 2
        self.dw = nn.Conv2d(
            c_in, c_in, kernel_size=k, stride=s,
            padding=p, dilation=d, groups=c_in, bias=bias
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=bias)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return self.act(self.bn(x))

class DSBottleneck_ConvAtt(nn.Module):
    """
    An improved bottleneck block using depthwise separable convolutions (DSConv).

    This class implements a lightweight bottleneck module that replaces standard convolutions with depthwise
    separable convolutions to reduce parameters and computational cost.

    Attributes:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to use a residual shortcut connection. The connection is only added if c1 == c2. Defaults to True.
        e (float, optional): Expansion ratio for the intermediate channels. Defaults to 0.5.
        k1 (int, optional): Kernel size for the first DSConv layer. Defaults to 3.
        k2 (int, optional): Kernel size for the second DSConv layer. Defaults to 5.
        d2 (int, optional): Dilation for the second DSConv layer. Defaults to 1.

    Methods:
        forward: Performs a forward pass through the DSBottleneck module.

    Examples:
        >>> import torch
        >>> model = DSBottleneck(c1=64, c2=64, shortcut=True)
        >>> x = torch.randn(2, 64, 32, 32)
        >>> output = model(x)
        >>> print(output.shape)
        torch.Size([2, 64, 32, 32])
    """

    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2
        self.att = ConvAtt(c2)
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.att(x + y) if self.add else self.att(y)
class DSC3k_ConvAtt(C3):
    """
    An improved C3k module using DSBottleneck blocks for lightweight feature extraction.

    This class extends the C3 module by replacing its standard bottleneck blocks with DSBottleneck blocks,
    which use depthwise separable convolutions.

    Attributes:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of DSBottleneck blocks to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connections within the DSBottlenecks. Defaults to True.
        g (int, optional): Number of groups for grouped convolution (passed to parent C3). Defaults to 1.
        e (float, optional): Expansion ratio for the C3 module's hidden channels. Defaults to 0.5.
        k1 (int, optional): Kernel size for the first DSConv in each DSBottleneck. Defaults to 3.
        k2 (int, optional): Kernel size for the second DSConv in each DSBottleneck. Defaults to 5.
        d2 (int, optional): Dilation for the second DSConv in each DSBottleneck. Defaults to 1.

    Methods:
        forward: Performs a forward pass through the DSC3k module (inherited from C3).

    Examples:
        >>> import torch
        >>> model = DSC3k(c1=128, c2=128, n=2, k1=3, k2=7)
        >>> x = torch.randn(2, 128, 64, 64)
        >>> output = model(x)
        >>> print(output.shape)
        torch.Size([2, 128, 64, 64])
    """

    def __init__( self,c1,c2,n=1,shortcut=True,g=1,e=0.5,k1=3,k2=5,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)

        self.m = nn.Sequential(
            *(
                DSBottleneck_ConvAtt(
                    c_, c_,
                    shortcut=shortcut,
                    e=1.0,
                    k1=k1,
                    k2=k2,
                    d2=d2
                )
                for _ in range(n)
            )
        )
class DSC3k2_ConvAtt(C2f):
    """
    An improved C3k2 module that uses lightweight depthwise separable convolution blocks.

    This class redesigns C3k2 module, replacing its internal processing blocks with either DSBottleneck
    or DSC3k modules.

    Attributes:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of internal processing blocks to stack. Defaults to 1.
        dsc3k (bool, optional): If True, use DSC3k as the internal block. If False, use DSBottleneck. Defaults to False.
        e (float, optional): Expansion ratio for the C2f module's hidden channels. Defaults to 0.5.
        g (int, optional): Number of groups for grouped convolution (passed to parent C2f). Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connections in the internal blocks. Defaults to True.
        k1 (int, optional): Kernel size for the first DSConv in internal blocks. Defaults to 3.
        k2 (int, optional): Kernel size for the second DSConv in internal blocks. Defaults to 7.
        d2 (int, optional): Dilation for the second DSConv in internal blocks. Defaults to 1.

    Methods:
        forward: Performs a forward pass through the DSC3k2 module (inherited from C2f).

    Examples:
        >>> import torch
        >>> # Using DSBottleneck as internal block
        >>> model1 = DSC3k2(c1=64, c2=64, n=2, dsc3k=False)
        >>> x = torch.randn(2, 64, 128, 128)
        >>> output1 = model1(x)
        >>> print(f"With DSBottleneck: {output1.shape}")
        With DSBottleneck: torch.Size([2, 64, 128, 128])
        >>> # Using DSC3k as internal block
        >>> model2 = DSC3k2(c1=64, c2=64, n=1, dsc3k=True)
        >>> output2 = model2(x)
        >>> print(f"With DSC3k: {output2.shape}")
        With DSC3k: torch.Size([2, 64, 128, 128])
    """

    def __init__(self,c1,c2,n=1,dsc3k=False,e=0.5,g=1,shortcut=True,k1=3,k2=7,d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        if dsc3k:
            self.m = nn.ModuleList(DSC3k_ConvAtt(self.c, self.c,n=2,shortcut=shortcut,g=g,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))
        else:
            self.m = nn.ModuleList(DSBottleneck_ConvAtt(self.c, self.c,shortcut=shortcut,e=1.0,k1=k1,k2=k2,d2=d2)for _ in range(n))


# 创建一个ConvAtt实例
if __name__ == "__main__":
    input = torch.randn(1,64,128,128)
    ConvAtt2 = ConvAtt(in_channels=64)
    output= ConvAtt2(input)
    print("Ai缝合怪整理的ConvAtt2_输入张量形状:", input.shape)  # (1, 64, 32, 32)
    print("Ai缝合怪整理的ConvAtt2_输出张量形状:", output.shape)  # (1, 64, 32, 32)

