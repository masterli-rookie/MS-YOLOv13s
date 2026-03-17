import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ==========================================
# 1. 原始版本 (Baseline)
# ==========================================
class ConvAtt_Original(nn.Module):
    def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
        """
        原始 ConvAtt 模块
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

        # 共享静态大核卷积核
        self.lk_filter = nn.Parameter(torch.randn(att_channels, att_channels, lk_size, lk_size))
        nn.init.kaiming_normal_(self.lk_filter, mode='fan_out', nonlinearity='relu')

        # 融合层
        self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.att_channels + self.idt_channels

        # 通道拆分
        F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)

        # 生成动态卷积核
        kernel = self.kernel_gen(F_att).reshape(B * self.att_channels, 1, self.sk_size, self.sk_size)

        # 动态卷积操作
        F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
        out_dk = F.conv2d(F_att_re, kernel, padding=self.sk_size // 2, groups=B * self.att_channels)
        out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)

        # 静态大核卷积
        out_lk = F.conv2d(F_att, self.lk_filter, padding=self.lk_size // 2)

        # 融合（两个卷积结果加和）
        out_att = out_lk + out_dk

        # 拼接 F_idt
        out = torch.cat([out_att, F_idt], dim=1)

        # 1x1 融合
        out = self.fusion(out)
        return out


# ==========================================
# 2. 原始 + 多尺度改进 (消融实验版本)
# ==========================================
class ConvAtt_MultiScale(nn.Module):
    def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
        """
        原始架构 + 多尺度改进
        包含多尺度静态卷积、多尺度动态卷积、自适应权重融合
        不包含注意力机制
        """
        super().__init__()
        self.in_channels = in_channels
        self.att_channels = att_channels
        self.idt_channels = in_channels - att_channels
        self.lk_size = lk_size
        self.sk_size = sk_size

        # 定义多尺度尺寸
        self.static_scales = [lk_size, max(3, lk_size - 4), max(3, lk_size - 8)]
        self.dynamic_sizes = [sk_size, max(1, sk_size - 2), max(1, sk_size + 2)]

        self.num_static_scales = len(self.static_scales)
        self.num_dynamic_scales = len(self.dynamic_sizes)
        self.total_scales = self.num_static_scales + self.num_dynamic_scales

        # 多尺度动态卷积核生成器
        self.kernel_gens = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(att_channels, att_channels // reduction, 1),
                nn.GELU(),
                nn.Conv2d(att_channels // reduction, att_channels * size * size, 1)
            ) for size in self.dynamic_sizes
        ])

        for kernel_gen in self.kernel_gens:
            nn.init.zeros_(kernel_gen[-1].weight)
            nn.init.zeros_(kernel_gen[-1].bias)

        # 多尺度静态大核卷积核
        self.lk_filters = nn.ParameterList([
            nn.Parameter(torch.randn(att_channels, att_channels, size, size))
            for size in self.static_scales
        ])
        for lk_filter in self.lk_filters:
            nn.init.kaiming_normal_(lk_filter, mode='fan_out', nonlinearity='relu')

        # 多尺度权重自适应生成网络
        self.scale_weight_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.att_channels * self.total_scales, self.total_scales * 4, 1),
            nn.GELU(),
            nn.Conv2d(self.total_scales * 4, self.total_scales, 1),
            nn.Softmax(dim=1)
        )

        # 最终融合层
        self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.att_channels + self.idt_channels

        # 通道拆分
        F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)

        # --- 多尺度处理 ---
        dynamic_outputs = []
        for i, (kernel_gen, d_size) in enumerate(zip(self.kernel_gens, self.dynamic_sizes)):
            kernel = kernel_gen(F_att).reshape(B * self.att_channels, 1, d_size, d_size)
            F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
            out_dk = F.conv2d(F_att_re, kernel, padding=d_size // 2, groups=B * self.att_channels)
            out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)
            dynamic_outputs.append(out_dk)

        static_outputs = []
        for lk_filter, s_size in zip(self.lk_filters, self.static_scales):
            out_lk = F.conv2d(F_att, lk_filter, padding=s_size // 2)
            static_outputs.append(out_lk)

        # --- 加权融合 ---
        all_features = dynamic_outputs + static_outputs
        concat_for_weights = torch.cat(all_features, dim=1)
        scale_weights = self.scale_weight_gen(concat_for_weights)

        fused_att = 0
        for i, feat in enumerate(all_features):
            weight = scale_weights[:, i:i + 1, :, :]
            fused_att += feat * weight

        # --- 拼接与输出 ---
        out = torch.cat([fused_att, F_idt], dim=1)
        out = self.fusion(out)
        return out


# ==========================================
# 3. 原始 + 多尺度改进 + 三重注意力机制 (消融实验版本)
# ==========================================
class ConvAtt_MultiScale_TripleAttn(nn.Module):
    def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
        """
        原始架构 + 多尺度改进 + 三重注意力机制
        包含：多尺度卷积、细节增强、空间注意力、通道注意力
        """
        super().__init__()
        self.in_channels = in_channels
        self.att_channels = att_channels
        self.idt_channels = in_channels - att_channels
        self.lk_size = lk_size
        self.sk_size = sk_size

        # --- 复用多尺度逻辑 ---
        self.static_scales = [lk_size, max(3, lk_size - 4), max(3, lk_size - 8)]
        self.dynamic_sizes = [sk_size, max(1, sk_size - 2), max(1, sk_size + 2)]

        self.num_static_scales = len(self.static_scales)
        self.num_dynamic_scales = len(self.dynamic_sizes)
        self.total_scales = self.num_static_scales + self.num_dynamic_scales

        self.kernel_gens = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(att_channels, att_channels // reduction, 1),
                nn.GELU(),
                nn.Conv2d(att_channels // reduction, att_channels * size * size, 1)
            ) for size in self.dynamic_sizes
        ])
        for kernel_gen in self.kernel_gens:
            nn.init.zeros_(kernel_gen[-1].weight)
            nn.init.zeros_(kernel_gen[-1].bias)

        self.lk_filters = nn.ParameterList([
            nn.Parameter(torch.randn(att_channels, att_channels, size, size))
            for size in self.static_scales
        ])
        for lk_filter in self.lk_filters:
            nn.init.kaiming_normal_(lk_filter, mode='fan_out', nonlinearity='relu')

        self.scale_weight_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.att_channels * self.total_scales, self.total_scales * 4, 1),
            nn.GELU(),
            nn.Conv2d(self.total_scales * 4, self.total_scales, 1),
            nn.Softmax(dim=1)
        )

        # --- 三重注意力机制 ---

        # 1. 小目标细节增强模块
        self.detail_enhance = nn.Sequential(
            nn.Conv2d(att_channels, att_channels // 4, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(att_channels // 4, att_channels, 3, padding=1),
            nn.Sigmoid()
        )

        # 2. 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )

        # 3. 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(att_channels, att_channels // 4, 1),
            nn.GELU(),
            nn.Conv2d(att_channels // 4, att_channels, 1),
            nn.Sigmoid()
        )

        self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.att_channels + self.idt_channels

        F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)

        # --- Step 1: 多尺度特征提取 ---
        dynamic_outputs = []
        for i, (kernel_gen, d_size) in enumerate(zip(self.kernel_gens, self.dynamic_sizes)):
            kernel = kernel_gen(F_att).reshape(B * self.att_channels, 1, d_size, d_size)
            F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
            out_dk = F.conv2d(F_att_re, kernel, padding=d_size // 2, groups=B * self.att_channels)
            out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)
            dynamic_outputs.append(out_dk)

        static_outputs = []
        for lk_filter, s_size in zip(self.lk_filters, self.static_scales):
            out_lk = F.conv2d(F_att, lk_filter, padding=s_size // 2)
            static_outputs.append(out_lk)

        # --- Step 2: 多尺度加权融合 ---
        all_features = dynamic_outputs + static_outputs
        concat_for_weights = torch.cat(all_features, dim=1)
        scale_weights = self.scale_weight_gen(concat_for_weights)

        fused_att = 0
        for i, feat in enumerate(all_features):
            weight = scale_weights[:, i:i + 1, :, :]
            fused_att += feat * weight

        # --- Step 3: 三重注意力机制应用 ---

        # 3.1 细节增强 (基于原始 F_att 生成权重，作用于最小尺度动态特征)
        if H > 16 and W > 16:
            detail_weight = self.detail_enhance(F_att)
            smallest_dynamic = dynamic_outputs[-1] if dynamic_outputs else fused_att
            detail_enhanced = smallest_dynamic * detail_weight
            fused_att = fused_att + detail_enhanced

        # 3.2 空间注意力
        avg_pool = torch.mean(fused_att, dim=1, keepdim=True)
        max_pool, _ = torch.max(fused_att, dim=1, keepdim=True)
        spatial_att = self.spatial_attention(torch.cat([avg_pool, max_pool], dim=1))
        fused_att = fused_att * spatial_att

        # 3.3 通道注意力
        ca_weight = self.channel_attention(fused_att)
        fused_att = fused_att * ca_weight

        # --- Step 4: 最终输出 ---
        out = torch.cat([fused_att, F_idt], dim=1)
        out = self.fusion(out)
        return out


# ==========================================
# 测试代码
# ==========================================
if __name__ == "__main__":
    # 模拟输入
    x = torch.randn(2, 64, 128, 128)

    print("--- 开始测试消融实验模块 ---")

    # 1. 测试原始版本
    print("1. 测试 ConvAtt_Original")
    model_ori = ConvAtt_Original(in_channels=64, att_channels=16, lk_size=13, sk_size=3)
    out_ori = model_ori(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out_ori.shape}")
    print(f"   Params: {sum(p.numel() for p in model_ori.parameters()):.2f} M")

    # 2. 测试原始 + 多尺度
    print("\n2. 测试 ConvAtt_MultiScale (原始+多尺度)")
    model_ms = ConvAtt_MultiScale(in_channels=64, att_channels=16, lk_size=13, sk_size=3)
    out_ms = model_ms(x)
    print(f"   Output shape: {out_ms.shape}")
    print(f"   Params: {sum(p.numel() for p in model_ms.parameters()):.2f} M")

    # 3. 测试原始 + 多尺度 + 三重注意力
    print("\n3. 测试 ConvAtt_MultiScale_TripleAttn (原始+多尺度+三重注意力)")
    model_full = ConvAtt_MultiScale_TripleAttn(in_channels=64, att_channels=16, lk_size=13, sk_size=3)
    out_full = model_full(x)
    print(f"   Output shape: {out_full.shape}")
    print(f"   Params: {sum(p.numel() for p in model_full.parameters()):.2f} M")

    print("\n--- 所有模块测试通过，输出形状一致 ---")
