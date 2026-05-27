import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, configs):
        super(LSTM, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len

        # LSTM 核心参数
        # input_size: 特征维度 (D)
        # hidden_size: 隐藏层维度 (d_model)
        # num_layers: 堆叠层数 (e_layers)
        self.lstm = nn.LSTM(
            input_size=configs.enc_in,
            hidden_size=configs.d_model,
            num_layers=configs.e_layers,
            batch_first=True,
            dropout=configs.dropout if configs.e_layers > 1 else 0
        )

        # 输出投影层 (Projection layer)
        # LSTM 的输出维度为 [B, L, d_model]
        # 我们需要将其映射到目标预测长度和原始特征维度
        # 逻辑：[B, L, d_model] -> 处理时间维度 (L -> pred_len) -> 处理通道维度 (d_model -> enc_in)

        # 1. 时间维度投影：将历史窗口长度 L 映射为预测长度 H
        self.temporal_projection = nn.Linear(configs.seq_len, configs.pred_len)

        # 2. 通道维度投影：将隐藏层维度 d_model 映射回原始特征数 D
        self.channel_projection = nn.Linear(configs.d_model, configs.enc_in)

    def forecast(self, x_enc):
        # x_enc: [B, L, D] (Batch, Seq_Len, Enc_In)

        # 1. 经过 LSTM 层
        # lstm_out: [B, L, d_model]
        # h_n, c_n: 最后的隐藏状态和细胞状态 (本任务中主要使用序列输出)
        lstm_out, (h_n, c_n) = self.lstm(x_enc)

        # 2. 时间维度投影 (L -> pred_len)
        # 参照 TSMixer 逻辑，先转置使 Linear 作用于 Seq_Len 维度
        # [B, L, d_model] -> [B, d_model, L]
        x = lstm_out.transpose(1, 2)
        # [B, d_model, L] -> [B, d_model, pred_len]
        x = self.temporal_projection(x)
        # 转置回 [B, pred_len, d_model]
        x = x.transpose(1, 2)

        # 3. 通道维度投影 (d_model -> enc_in)
        # [B, pred_len, d_model] -> [B, pred_len, D]
        dec_out = self.channel_projection(x)

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 任务名校验列表（与您的 TSMixer 保持一致）
        valid_tasks = [
            'long_term_forecast_a', 'long_term_forecast_b', 'short_term_forecast',
            'long_term_forecast_b_hour', 'long_term_forecast_jintang_b',
            'long_term_forecast_jintang_b_hour', 'long_term_forecast_jintang_a',
            'long_term_forecast_nansha_a', 'long_term_forecast_nansha_b',
            'long_term_forecast_nansha_b_hour'
        ]

        if self.task_name in valid_tasks:
            dec_out = self.forecast(x_enc)
            # 返回最后 pred_len 个时间步的结果: [B, pred_len, D]
            return dec_out[:, -self.pred_len:, :]
        else:
            raise ValueError(f'Task {self.task_name} not implemented in LSTMModel')