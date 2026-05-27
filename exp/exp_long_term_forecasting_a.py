from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
from utils.dtw_metric import dtw, accelerated_dtw
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import pandas as pd
import holidays
import logging

logging.basicConfig(format='%(asctime)s,%(msecs)03d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s',
                    datefmt='%Y-%m-%d:%H:%M:%S', level=logging.INFO)
warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast_a(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast_a, self).__init__(args)
        # 模型已在父类 Exp_Basic 中构建并移动到了 device
        self.optimizer = self._select_optimizer()
        self.criterion = self._select_criterion()

    def _select_optimizer(self):
        # PyTorch 优化器
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        # PyTorch 损失函数
        criterion = nn.MSELoss()
        return criterion

    def _get_data(self, flag):
        # 使用之前转换好的 data_provider (返回 PyTorch DataLoader)
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()  # 切换到评估模式

        with torch.no_grad():  # 不计算梯度
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                # 数据移动到 GPU
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()  # 先不移动全部 label，只移动需要计算的部分
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Decoder input
                # 创建全0的预测部分占位符
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                # 拼接 Label (Context) + 占位符
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # Encoder - Decoder 前向传播
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # 截取预测部分
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)
                total_loss.append(loss)

        total_loss = np.average(total_loss)
        self.model.train()  # 切回训练模式
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        # PyTorch 混合精度 Scaler
        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()  # 梯度清零

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # 前向传播与反向传播
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())

                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                    loss.backward()
                    model_optim.step()

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * len(train_loader) - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, len(train_loader), train_loss, vali_loss, test_loss))

            # Early Stopping (PyTorch 版本会保存 .pth 文件)
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print(f"Setting: {setting}")
            # 更改：PyTorch 使用 .pth
            model_path = os.path.join('./checkpoints/' + setting, 'checkpoint.pth')
            if os.path.exists(model_path):
                print('Loading model...')
                self.model.load_state_dict(torch.load(model_path))
            else:
                print('Model not found')
                return

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # Inference
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                # 转回 numpy
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                # Inverse Transform
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)

                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], batch_y[0, :, -1]), axis=0)
                    pd1 = np.concatenate((input[0, :, -1], outputs[0, :, -1]), axis=0)
                    visual(gt, pd1, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # 结果保存
        result_folder_path = './results/' + setting + '/'
        if not os.path.exists(result_folder_path):
            os.makedirs(result_folder_path)

        # DTW 计算
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = -999

        mae, mse, rmse, mape, mspe, smape = metric(preds,
                                                   trues)  # 注意 metrics 顺序可能是 (pred, true) 或 (true, pred)，请根据你的 utils.metrics 确认
        print('mse:{}, mae:{}, dtw:{}, mape:{},mspe:{},smape:{}'.format(mse, mae, dtw, mape, mspe, smape))

        with open("result_long_term_forecast.txt", 'a') as f:
            f.write(setting + "  \n")
            f.write('mse:{}, mae:{}, dtw:{}, mape:{},mspe:{},smape:{}'.format(mse, mae, dtw, mape, mspe, smape))
            f.write('\n')
            f.write('\n')

        np.save(result_folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(result_folder_path + 'pred.npy', preds)
        np.save(result_folder_path + 'true.npy', trues)

        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            if os.path.exists(best_model_path):
                print('Loading model...')
                self.model.load_state_dict(torch.load(best_model_path))
            else:
                print('Model not found!')
                return

        preds = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # Inference
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                pred = outputs.detach().cpu().numpy()

                # Inverse Transform
                if pred_data.scale and self.args.inverse:
                    shape = pred.shape
                    pred = pred_data.inverse_transform(pred.reshape(shape[0] * shape[1], -1)).reshape(shape)

                preds.append(pred)

        preds = np.array(preds)
        preds = np.concatenate(preds, axis=0)  # 保持和 numpy 操作一致

        print('Prediction shape:', preds.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        print('Prediction shape after reshape:', preds.shape)

        # 保存结果
        result_folder_path = './results/' + setting + '/'
        if not os.path.exists(result_folder_path):
            os.makedirs(result_folder_path)

        np.save(result_folder_path + 'real_prediction.npy', preds)

        # -----------------------------------------------------------
        # 以下是你的数据处理逻辑（保持原样，纯 Pandas/Python 处理）
        # -----------------------------------------------------------
        preds = np.maximum(preds, 0)
        preds_flattened = preds.reshape(preds.shape[0] * preds.shape[1], preds.shape[-1])

        # 读取现有的时间序列 CSV 文件
        history_csv_path = './dataset/Overall/Overall_re.csv'
        df_history = pd.read_csv(history_csv_path)

        last_timestamp = pd.to_datetime(df_history['date'].iloc[-1])
        time_interval = 10

        future_timestamps = [
            last_timestamp + pd.Timedelta(minutes=time_interval * (i + 1)) for i in range(preds.shape[1])
        ]
        future_timestamps = [ts.strftime('%Y-%m-%d %H:%M') for ts in future_timestamps]

        df_preds = pd.DataFrame(preds_flattened, columns=[f'Prediction_{i}' for i in range(preds_flattened.shape[1])])

        num_predictions = preds_flattened.shape[1]
        half_num_predictions = num_predictions // 2

        df_preds_first_half = df_preds.iloc[:, :half_num_predictions].copy()
        df_preds_second_half = df_preds.iloc[:, half_num_predictions:].copy()
        df_preds_first_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_second_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_first_half['time'] = pd.to_datetime(df_preds_first_half['time'])
        df_preds_second_half['time'] = pd.to_datetime(df_preds_second_half['time'])

        df_preds_first_half['year'] = df_preds_first_half['time'].apply(lambda x: x.year)
        df_preds_second_half['year'] = df_preds_second_half['time'].apply(lambda x: x.year)

        df_preds_first_half.columns = ['y_pred_in', 'y_pred_out', 'time', 'year']
        df_preds_second_half.columns = ['y_pred_in', 'y_pred_out', 'time', 'year']

        def find_max_hourly_flow(df_preds_first_half, df_preds_second_half):
            # 将 'time' 列转换为 datetime 类型
            df_preds_first_half['time'] = pd.to_datetime(df_preds_first_half['time'])
            df_preds_second_half['time'] = pd.to_datetime(df_preds_second_half['time'])

            # 计算每小时的进出流量总和
            df_hourly_first_half = df_preds_first_half.groupby(pd.Grouper(key='time', freq='H')).agg({
                'y_pred_in': 'sum',
                'y_pred_out': 'sum'
            }).reset_index()

            df_hourly_second_half = df_preds_second_half.groupby(pd.Grouper(key='time', freq='H')).agg({
                'y_pred_in': 'sum',
                'y_pred_out': 'sum'
            }).reset_index()

            # 找到进流量最高的小时
            max_in_hour_first_half = df_hourly_first_half.loc[
                df_hourly_first_half['y_pred_in'].idxmax(), 'time']
            max_in_hour_second_half = df_hourly_second_half.loc[
                df_hourly_second_half['y_pred_in'].idxmax(), 'time']

            # 找到出流量最高的小时
            max_out_hour_first_half = df_hourly_first_half.loc[
                df_hourly_first_half['y_pred_out'].idxmax(), 'time']
            max_out_hour_second_half = df_hourly_second_half.loc[
                df_hourly_second_half['y_pred_out'].idxmax(), 'time']

            return max_in_hour_first_half, max_out_hour_first_half, max_in_hour_second_half, max_out_hour_second_half

        df_max_in_first_half, df_max_out_first_half, df_max_in_second_half, df_max_out_second_half = find_max_hourly_flow(
            df_preds_first_half, df_preds_second_half)
        print(df_max_in_first_half)

        df_preds_first_half['in_high_time'] = df_max_in_first_half
        df_preds_first_half['out_high_time'] = df_max_out_first_half
        df_preds_second_half['in_high_time'] = df_max_in_second_half
        df_preds_second_half['out_high_time'] = df_max_out_second_half
        print(df_preds_first_half.shape)

        df_preds_first_half['location'] = '舟山西'
        df_preds_second_half['location'] = '朱家尖'

        def add_date_range(df):
            def get_date_range(row):
                row['time'] = pd.to_datetime(row['time'])
                date = row['time'].date()
                year = row['time'].year
                cn_holidays = holidays.China(years=[year])

                if date in cn_holidays:
                    holiday_name = cn_holidays.get(date, "节假日")
                    return pd.Series([f"{date} - {date}", holiday_name, date],
                                     index=['date_range', 'date_type', 'record_time'])
                elif row['time'].weekday() >= 5:  # 周末
                    next_day = row['time'] + pd.DateOffset(days=1)
                    return pd.Series([f"{date} - {next_day.date()}", "周末", date],
                                     index=['date_range', 'date_type', 'record_time'])
                else:  # 工作日
                    return pd.Series([f"{date}", "工作日", date], index=['date_range', 'date_type', 'record_time'])

            df[['date_range', 'date_type', 'record_time']] = df.apply(lambda row: get_date_range(row), axis=1)

        add_date_range(df_preds_second_half)
        add_date_range(df_preds_first_half)

        df_preds_first_half.columns = ['y_pred_in', 'y_pred_out', 'time', 'year', 'in_high_time', 'out_high_time',
                                       'location', 'date_range', 'date_type', 'record_time']
        df_preds_second_half.columns = ['y_pred_in', 'y_pred_out', 'time', 'year', 'in_high_time', 'out_high_time',
                                        'location', 'date_range', 'date_type', 'record_time']

        new_column_order = ['date_range', 'time', 'date_type', 'year', 'location', 'y_pred_in', 'y_pred_out',
                            'in_high_time',
                            'out_high_time', 'record_time']

        df_preds_first_half = df_preds_first_half.reindex(columns=new_column_order)
        df_preds_second_half = df_preds_second_half.reindex(columns=new_column_order)
        predicted_data_a = pd.concat([df_preds_first_half, df_preds_second_half], ignore_index=True)

        ############################################生成第二个dataframe###############################################################

        df_preds_first_half = df_preds.iloc[:, :1].copy()
        df_preds_second_half = df_preds.iloc[:, 1:2].copy()
        df_preds_third_half = df_preds.iloc[:, 2:3].copy()
        df_preds_fourth_half = df_preds.iloc[:, 3:4].copy()

        df_preds_first_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_second_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_third_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_fourth_half['time'] = np.tile(future_timestamps, preds.shape[0])

        df_preds_first_half['time'] = pd.to_datetime(df_preds_first_half['time'])
        df_preds_second_half['time'] = pd.to_datetime(df_preds_second_half['time'])
        df_preds_third_half['time'] = pd.to_datetime(df_preds_third_half['time'])
        df_preds_fourth_half['time'] = pd.to_datetime(df_preds_fourth_half['time'])

        def add_date_type(df):
            year = df['time'].dt.year.unique()[0]
            cn_holidays = holidays.China(years=[year])

            def get_date_type(row):
                date = row['time'].date()
                if date in cn_holidays:
                    return "节假日"
                elif row['time'].weekday() >= 5:
                    return "周末"
                else:
                    return "工作日"

            df['date_type'] = df.apply(lambda row: get_date_type(row), axis=1)

        add_date_type(df_preds_first_half)
        add_date_type(df_preds_second_half)
        add_date_type(df_preds_third_half)
        add_date_type(df_preds_fourth_half)

        def extract_date(timestamp):
            try:
                return timestamp.date().isoformat()
            except AttributeError:
                return None

        df_preds_first_half['date'] = df_preds_first_half['time'].apply(extract_date)
        df_preds_second_half['date'] = df_preds_second_half['time'].apply(extract_date)
        df_preds_third_half['date'] = df_preds_third_half['time'].apply(extract_date)
        df_preds_fourth_half['date'] = df_preds_fourth_half['time'].apply(extract_date)
        df_preds_first_half['location'] = '舟山西'
        df_preds_second_half['location'] = '舟山西'
        df_preds_third_half['location'] = '朱家尖'
        df_preds_fourth_half['location'] = '朱家尖'

        df_preds_first_half['direction'] = 'in'
        df_preds_second_half['direction'] = 'out'
        df_preds_third_half['direction'] = 'in'
        df_preds_fourth_half['direction'] = 'out'

        df_preds_first_half['model_type'] = '实战预测a'
        df_preds_second_half['model_type'] = '实战预测a'
        df_preds_third_half['model_type'] = '实战预测a'
        df_preds_fourth_half['model_type'] = '实战预测a'

        df_preds_first_half['model_name'] = 'TSMixer'
        df_preds_second_half['model_name'] = 'TSMixer'
        df_preds_third_half['model_name'] = 'TSMixer'
        df_preds_fourth_half['model_name'] = 'TSMixer'

        df_preds_first_half.columns = ['y_pred', 'time', 'date_type', 'date', 'location', 'direction', 'model_type',
                                       'model_name']
        df_preds_second_half.columns = ['y_pred', 'time', 'date_type', 'date', 'location', 'direction', 'model_type',
                                        'model_name']
        df_preds_third_half.columns = ['y_pred', 'time', 'date_type', 'date', 'location', 'direction', 'model_type',
                                       'model_name']
        df_preds_fourth_half.columns = ['y_pred', 'time', 'date_type', 'date', 'location', 'direction', 'model_type',
                                        'model_name']

        new_column_order = ['date', 'time', 'date_type', 'location', 'direction', 'model_type', 'model_name', 'y_pred']

        df_preds_first_half = df_preds_first_half.reindex(columns=new_column_order)
        df_preds_second_half = df_preds_second_half.reindex(columns=new_column_order)
        df_preds_third_half = df_preds_third_half.reindex(columns=new_column_order)
        df_preds_fourth_half = df_preds_fourth_half.reindex(columns=new_column_order)

        predicted_data_a_1 = pd.concat(
            [df_preds_first_half, df_preds_second_half, df_preds_third_half, df_preds_fourth_half],
            ignore_index=True)

        return predicted_data_a, predicted_data_a_1