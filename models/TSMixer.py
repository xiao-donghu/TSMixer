import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, configs):
        super(ResBlock, self).__init__()

        # Temporal Mixing: 处理时间维度
        # 输入维度变换逻辑: [B, L, D] -> [B, D, L] -> Linear处理L -> [B, D, L] -> [B, L, D]
        # 第一层 Linear: seq_len -> d_model
        # 第二层 Linear: d_model -> seq_len
        self.temporal = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.seq_len),
            nn.Dropout(configs.dropout)
        )

        # Channel Mixing: 处理特征维度
        # 输入维度: [B, L, D], Linear处理D
        # 第一层 Linear: enc_in -> d_model
        # 第二层 Linear: d_model -> enc_in
        self.channel = nn.Sequential(
            nn.Linear(configs.enc_in, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout)
        )

    def forward(self, x):
        # x: [Batch, Seq_Len, Enc_In] (即 [B, L, D])

        # Temporal Mixing
        # PyTorch 的 transpose(1, 2) 相当于 TF 的 perm=[0, 2, 1]
        x_t = x.transpose(1, 2)
        x_t = self.temporal(x_t)
        x_t = x_t.transpose(1, 2)
        x = x + x_t

        # Channel Mixing
        x_c = self.channel(x)
        x = x + x_c

        return x


class TSMixer(nn.Module):
    def __init__(self, configs):
        super(TSMixer, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.layer = configs.e_layers

        # 使用 ModuleList 注册层列表
        self.res_blocks = nn.ModuleList([ResBlock(configs) for _ in range(configs.e_layers)])

        # Projection layer
        # 同样作用于时间维度 (L -> pred_len)
        self.projection = nn.Linear(configs.seq_len, configs.pred_len)

    def forecast(self, x_enc):
        # x_enc: [B, L, D]

        for block in self.res_blocks:
            x_enc = block(x_enc)

        # Projection
        # 需要转置，让 Linear 作用在 Seq_Len 维度上
        # [B, L, D] -> [B, D, L]
        enc_out = x_enc.transpose(1, 2)

        # [B, D, L] -> [B, D, Pred_Len]
        enc_out = self.projection(enc_out)

        # 转置回 [B, Pred_Len, D]
        enc_out = enc_out.transpose(1, 2)

        return enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast_a', 'long_term_forecast_b', 'short_term_forecast',
                              'long_term_forecast_b_hour', 'long_term_forecast_jintang_b',
                              'long_term_forecast_jintang_b_hour', 'long_term_forecast_jintang_a',
                              'long_term_forecast_nansha_a', 'long_term_forecast_nansha_b',
                              'long_term_forecast_nansha_b_hour']:
            dec_out = self.forecast(x_enc)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            raise ValueError('Only forecast tasks implemented yet')