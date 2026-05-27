import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    # 将预测值和真实值都转换为整数
    pred = np.round(pred).astype(int)
    true = np.round(true).astype(int)

    # 筛选出实际值不为0的样本


    valid_indices = true != 0
    valid_true = true[valid_indices]
    valid_pred = pred[valid_indices]

    # 计算 MAPE
    mape = np.mean(np.abs((valid_true - valid_pred) / valid_true))

    return mape


def MSPE(pred, true):
    return np.mean(np.square((true - pred) / true))
def SMAPE(pred, true):
    # 保持与你的 MAPE 一致的预处理逻辑（可选，若不需要取整可删除下面两行）
    pred = np.round(pred).astype(float)
    true = np.round(true).astype(float)

    # 筛选出 真实值和预测值 不同时为 0 的样本，避免分母为 0
    # 只要两者之和大于 0，计算就有意义
    mask = (np.abs(true) + np.abs(pred)) != 0
    valid_true = true[mask]
    valid_pred = pred[mask]

    # 计算 SMAPE 公式:
    # 分母是 (|true| + |pred|) / 2
    # 我们将 2 提出来放到分子上
    smape = np.mean(2.0 * np.abs(valid_pred - valid_true) / (np.abs(valid_true) + np.abs(valid_pred)))

    return smape

def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    smape = SMAPE(pred, true)
    return mae, mse, rmse, mape, mspe,smape
