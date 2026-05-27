import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# 1. RevIN 实现
class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def _get_statistics(self, x):
        # x: [Batch, Seq_Len, Features]
        # dim=1 是序列长度维度
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps ** 2)
            x = x * self.stdev + self.mean
        return x


# 2. KANLinear 实现
class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3,
                 scale_noise=0.1, scale_base=1.0, scale_spline=1.0,
                 base_activation=F.silu, grid_range=[-1, 1]):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.base_activation = base_activation
        self.grid_range = grid_range
        self.grid_eps = 0.02

        # 预计算初始网格
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]).float()
        # 扩展到 [in_features, grid_points]
        self.initial_grid = grid.expand(in_features, -1).clone()

        # 注册 grid 为 buffer (不参与梯度下降，但随模型保存)
        self.register_buffer("grid", self.initial_grid)

        # 基础权重 (Base Weight): w_b
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))

        # 样条权重 (Spline Weight): c
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))

        # 样条缩放系数 (Spline Scaler): w_s
        self.spline_scaler = nn.Parameter(torch.Tensor(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self):
        # 初始化 base_weight (类似于 TF VarianceScaling)
        nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5) * self.scale_base)

        # 初始化 spline_weight (类似于 RandomNormal)
        nn.init.normal_(self.spline_weight, mean=0.0, std=self.scale_noise / self.grid_size)

        # 初始化 spline_scaler
        nn.init.kaiming_uniform_(self.spline_scaler, a=np.sqrt(5) * self.scale_spline)

    def b_splines(self, x):
        """
        x: [Batch * Seq, In]
        returns: [Batch * Seq, In, Grid]
        """
        x = x.unsqueeze(-1)  # [B*S, In, 1]
        grid = self.grid  # [In, G]

        eps = 1e-7
        # 初始阶 (k=0)
        # 逻辑: grid[i] <= x < grid[i+1]
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).float()

        # 递推计算 (k=1 to spline_order)
        for k in range(1, self.spline_order + 1):
            # Term 1: (x - grid_i) / (grid_{i+k} - grid_i) * B_{i, k-1}
            term1 = (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)] + eps) * bases[:, :, :-1]
            # Term 2: (grid_{i+k+1} - x) / (grid_{i+k+1} - grid_{i+1}) * B_{i+1, k-1}
            term2 = (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k] + eps) * bases[:, :, 1:]
            bases = term1 + term2

        return bases

    def forward(self, x):
        # x: [Batch, Seq, In] or [Batch, In]
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)

        # 1. Base Path: Linear(SiLU(x))
        # nn.Linear 计算是 x @ w.T
        base_output = F.linear(self.base_activation(x_flat), self.base_weight)

        # 2. Spline Path
        bases = self.b_splines(x_flat)  # [Batch*Seq, In, Grid]

        # spline_weight: [Out, In, Grid]
        # spline_scaler: [Out, In]
        # 我们需要计算 sum(bases * weight * scaler)

        # 将 output 维度放在最后以便 reshape
        spline_output = torch.einsum(
            'big,oig,oi->bo',
            bases,
            self.spline_weight,
            self.spline_scaler
        )

        output = base_output + spline_output
        return output.reshape(*orig_shape[:-1], self.out_features)

    @torch.no_grad()
    def update_grid(self, x):
        """
        根据输入 x 的分布更新网格点
        """
        x_flat = x.reshape(-1, self.in_features)
        batch_size = x_flat.shape[0]

        # 1. 计算自适应网格点 (基于分位数)
        # 对每个特征维度进行排序
        x_sorted, _ = torch.sort(x_flat, dim=0)

        # 生成均匀索引
        indices = torch.linspace(0, batch_size - 1, self.grid_size + 1, device=x.device).long()
        grid_adaptive = x_sorted[indices]  # [G+1, In]
        grid_adaptive = grid_adaptive.t()  # [In, G+1]

        # 2. 计算均匀网格点
        x_min = x_sorted[0]  # [In]
        x_max = x_sorted[-1]  # [In]

        step = (x_max - x_min) / self.grid_size  # [In]
        # [G+1]
        steps = torch.arange(self.grid_size + 1, device=x.device).float()
        # [In, 1] + [In, 1] * [1, G+1] -> [In, G+1]
        grid_uniform = x_min.unsqueeze(1) + step.unsqueeze(1) * steps.unsqueeze(0)

        # 3. 混合网格
        grid_new = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive

        # 4. 扩展边界以适应样条阶数
        # 计算新步长
        step_new = (grid_new[:, -1:] - grid_new[:, :1]) / self.grid_size  # [In, 1]

        # 前缀
        prefix_range = torch.arange(self.spline_order, 0, -1, device=x.device).float()
        prefix = grid_new[:, :1] - prefix_range.unsqueeze(0) * step_new

        # 后缀
        suffix_range = torch.arange(1, self.spline_order + 1, device=x.device).float()
        suffix = grid_new[:, -1:] + suffix_range.unsqueeze(0) * step_new

        grid_final = torch.cat([prefix, grid_new, suffix], dim=1)

        # 5. 更新 buffer
        self.grid.copy_(grid_final)


# 3. ResBlock 实现
class ResBlock(nn.Module):
    def __init__(self, configs):
        super(ResBlock, self).__init__()

        # Temporal Mixing
        self.temporal = nn.Sequential(
            KANLinear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            KANLinear(configs.d_model, configs.seq_len),
            nn.Dropout(configs.dropout)
        )

        # Channel Mixing
        self.channel = nn.Sequential(
            KANLinear(configs.enc_in, configs.d_model),
            nn.ReLU(),
            KANLinear(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout)
        )

    def forward(self, x):
        # x: [Batch, Seq_Len, Features]

        # Temporal Mixing: 操作 Seq 维度
        # PyTorch Linear 默认是对最后一维操作，所以需要将 Seq 移到最后
        x_t = x.transpose(1, 2)  # [Batch, Features, Seq_Len]
        x_t = x_t + self.temporal(x_t)
        x = x_t.transpose(1, 2)  # [Batch, Seq_Len, Features]

        # Channel Mixing: 操作 Feature 维度
        # 直接传入即可，因为 Feature 就在最后一维
        x = x + self.channel(x)

        return x


# 4. KANMixer 主模型实现
class KANMixer(nn.Module):
    def __init__(self, configs):
        super(KANMixer, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.layer_num = configs.e_layers

        self.rev_in = RevIN(configs.enc_in)

        self.res_blocks = nn.ModuleList([
            ResBlock(configs) for _ in range(self.layer_num)
        ])

        self.projection = nn.Linear(configs.seq_len, self.pred_len)

    def forecast(self, x_enc):
        # x_enc: [Batch, Seq_Len, Features]
        x = self.rev_in(x_enc, mode='norm')

        for block in self.res_blocks:
            x = block(x)

        # Projection
        # 这里的投影是将 Seq_Len 映射到 Pred_Len，需要转置
        x = x.transpose(1, 2)  # [Batch, Features, Seq_Len]
        x = self.projection(x)  # [Batch, Features, Pred_Len]
        dec_out = x.transpose(1, 2)  # [Batch, Pred_Len, Features]

        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if any(t in self.task_name for t in ['forecast', 'long_term', 'short_term']):
            dec_out = self.forecast(x_enc)
            dec_out = self.rev_in(dec_out, mode='denorm')
            return dec_out[:, -self.pred_len:, :]
        else:
            raise ValueError(f'Unsupported task: {self.task_name}')

    @torch.no_grad()
    def update_grids(self, x_batch):
        """
        遍历所有层并触发网格更新。
        建议在每个 Epoch 开始时调用一次。
        """
        # RevIN 归一化
        x_norm = self.rev_in(x_batch, mode='norm')  # [B, S, D]

        for block in self.res_blocks:
            # 1. 更新 Temporal 层
            # 输入需要转置: [B, D, S]
            x_t = x_norm.transpose(1, 2)

            # Temporal 层 0 (KANLinear)
            block.temporal[0].update_grid(x_t)

            # 计算中间结果以更新 Temporal 层 2
            x_t_mid = block.temporal[0](x_t)
            x_t_mid = block.temporal[1](x_t_mid)  # ReLU
            block.temporal[2].update_grid(x_t_mid)

            # 2. 更新 Channel 层
            # 输入: [B, S, D]
            block.channel[0].update_grid(x_norm)

            # 计算中间结果
            x_c_mid = block.channel[0](x_norm)
            x_c_mid = block.channel[1](x_c_mid)  # ReLU
            block.channel[2].update_grid(x_c_mid)