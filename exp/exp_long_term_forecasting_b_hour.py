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


class Exp_Long_Term_Forecast_b_hour(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast_b_hour, self).__init__(args)
        # model 已经在 Exp_Basic 中通过 _build_model 初始化并移动到 device
        self.optimizer = self._select_optimizer()
        self.criterion = self._select_criterion()

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # Encoder - Decoder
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
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)
                total_loss.append(loss)

        total_loss = np.average(total_loss)
        self.model.train()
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

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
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

            # Save pytorch model (.pth)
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
            model_path = os.path.join('./checkpoints/' + setting, 'checkpoint.pth')
            if os.path.exists(model_path):
                print('Loading model...')
                self.model.load_state_dict(torch.load(model_path))
            else:
                print(f"Error: Model file does not exist at {model_path}")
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

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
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

                # 转移到CPU并转为numpy
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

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

        mae, mse, rmse, mape, mspe, smape = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}, mape:{},mspe:{},smape:{}'.format(mse, mae, dtw, mape, mspe, smape))

        with open("result_long_term_forecast.txt", 'a') as f:
            f.write(setting + "  \n")
            f.write('mse:{}, mae:{}, dtw:{}, mape:{},mspe:{},smape:{}'.format(mse, mae, dtw, mape, mspe, smape))
            f.write('\n')
            f.write('\n')

        np.save(result_folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(result_folder_path + 'pred.npy', preds)
        np.save(result_folder_path + 'true.npy', trues)

        # Squeeze 维度并保存到 CSV
        preds = np.squeeze(preds)
        trues = np.squeeze(trues)
        print("Preds shape after squeeze:", preds.shape)
        print("Trues shape after squeeze:", trues.shape)

        if len(preds.shape) == 1:
            df_preds = pd.DataFrame(preds, columns=['Predictions'])
            df_trues = pd.DataFrame(trues, columns=['True Values'])
        else:
            num_columns = preds.shape[1]
            pred_columns = [f'Prediction_{i + 1}' for i in range(num_columns)]
            true_columns = [f'True_Value_{i + 1}' for i in range(num_columns)]

            df_preds = pd.DataFrame(preds, columns=pred_columns)
            df_trues = pd.DataFrame(trues, columns=true_columns)

        df_preds.to_csv(result_folder_path + 'predictions.csv', index=False)
        df_trues.to_csv(result_folder_path + 'true_values.csv', index=False)

        print("CSV files saved successfully.")

        return

    def predict(self, setting, load=False):
        # 获取预测数据和预测数据加载器
        pred_data, pred_loader = self._get_data(flag='pred')

        # 加载模型
        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = os.path.join(path, 'checkpoint.pth')
            logging.info(best_model_path)

            if os.path.exists(best_model_path):
                print('Loading model...')
                self.model.load_state_dict(torch.load(best_model_path))
            else:
                print(f"Error: Model file does not exist at {best_model_path}")
                return

        preds = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # 运行模型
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

                # 转为 numpy
                outputs = outputs.detach().cpu().numpy()

                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)

                preds.append(outputs)

        # 合并所有批次的预测结果
        preds = np.concatenate(preds, axis=0)

        print('Prediction shape:', preds.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        print('Prediction shape after reshape:', preds.shape)

        # 保存结果
        result_folder_path = './results/' + setting + '/'
        if not os.path.exists(result_folder_path):
            os.makedirs(result_folder_path)

        # 保存预测结果为 Numpy 文件
        np.save(result_folder_path + 'real_prediction.npy', preds)

        # -------------------------------------------------------------------------
        # 以下是你的业务逻辑 (Pandas处理)，保持原样
        # -------------------------------------------------------------------------
        preds = np.maximum(preds, 0)

        # 将预测结果展平
        preds_flattened = preds.reshape(preds.shape[0] * preds.shape[1], preds.shape[-1])

        # 读取现有的时间序列 CSV 文件
        history_csv_path = './dataset/Overall/Overall_merge_hour.csv'  # 你的历史数据文件路径
        df_history = pd.read_csv(history_csv_path)

        # 假设历史数据的时间戳在一列中，并且未来时间间隔为 60 分钟
        last_timestamp = pd.to_datetime(df_history['date'].iloc[-1])  # 获取最后一个时间戳
        time_interval = 60  # 这里假设预测是每 60 分钟进行的

        # 根据预测步长生成未来的时间戳（包括小时和分钟）
        future_timestamps = [
            last_timestamp + pd.Timedelta(minutes=time_interval * (i + 1)) for i in range(preds.shape[1])
        ]

        # 将未来的时间戳格式化为日期+小时+分钟
        future_timestamps = [ts.strftime('%Y-%m-%d %H:%M') for ts in future_timestamps]

        # 将预测结果放入 DataFrame 并附加未来的时间戳
        df_preds = pd.DataFrame(preds_flattened, columns=[f'Prediction_{i}' for i in range(preds_flattened.shape[1])])

        # 将预测结果分割成两个 DataFrame
        num_predictions = preds_flattened.shape[1]
        half_num_predictions = num_predictions // 2

        df_preds_first_half = df_preds.iloc[:, :half_num_predictions].copy()  # 前半部分预测列
        df_preds_second_half = df_preds.iloc[:, half_num_predictions:].copy()  # 后半部分预测列

        df_preds_first_half['start_time'] = np.tile(future_timestamps, preds.shape[0])  # 重复时间戳
        df_preds_second_half['start_time'] = np.tile(future_timestamps, preds.shape[0])

        df_preds_first_half['start_time'] = pd.to_datetime(df_preds_first_half['start_time'])
        df_preds_second_half['start_time'] = pd.to_datetime(df_preds_second_half['start_time'])
        # 从时间戳中提取年份
        df_preds_first_half['year'] = df_preds_first_half['start_time'].apply(lambda x: x.year)
        df_preds_second_half['year'] = df_preds_second_half['start_time'].apply(lambda x: x.year)
        # 计算 end_time 列
        df_preds_first_half['end_time'] = pd.to_datetime(df_preds_first_half['start_time']) + pd.Timedelta(
            minutes=time_interval)
        df_preds_second_half['end_time'] = pd.to_datetime(df_preds_second_half['start_time']) + pd.Timedelta(
            minutes=time_interval)

        # 添加 pred_time 列（时间间隔）
        df_preds_first_half['pred_time'] = time_interval
        df_preds_second_half['pred_time'] = time_interval

        # 添加 location 列
        df_preds_first_half['location'] = '舟山西'
        df_preds_second_half['location'] = '朱家尖'

        def add_date_range(df):
            def get_date_range(row):
                row['start_time'] = pd.to_datetime(row['start_time'])
                date = row['start_time'].date()
                year = row['start_time'].year
                cn_holidays = holidays.China(years=[year])

                if date in cn_holidays:
                    # 如果是节假日，返回节假日名称
                    holiday_name = cn_holidays.get(date, "节假日")
                    return pd.Series([f"{date} - {date}", holiday_name, date],
                                     index=['date_range', 'date_type', 'record_time'])
                elif row['start_time'].weekday() >= 5:  # 周末
                    next_day = row['start_time'] + pd.DateOffset(days=1)
                    return pd.Series([f"{date} - {next_day.date()}", "周末", date],
                                     index=['date_range', 'date_type', 'record_time'])
                else:  # 工作日
                    return pd.Series([f"{date}", "工作日", date], index=['date_range', 'date_type', 'record_time'])

            # 应用 get_date_range 函数，并将返回的三个值分别赋给 'date_range', 'date_type' 和 'record_time' 列
            df[['date_range', 'date_type', 'record_time']] = df.apply(lambda row: get_date_range(row), axis=1)

        # 示例使用
        # 假设df_preds_second_half和df_preds_first_half已经被定义并且包含了'start_time'列
        add_date_range(df_preds_second_half)
        add_date_range(df_preds_first_half)

        # 重命名预测列
        df_preds_first_half.columns = ['y_pred_in', 'y_pred_out', 'start_time', 'year', 'end_time', 'pred_time',
                                       'location', 'date_range', 'date_type', 'record_time']
        df_preds_second_half.columns = ['y_pred_in', 'y_pred_out', 'start_time', 'year', 'end_time', 'pred_time',
                                        'location', 'date_range', 'date_type', 'record_time']
        print(df_preds_first_half.head())
        new_column_order = ['date_range', 'year', 'date_type', 'location', 'start_time', 'end_time', 'pred_time',
                            'y_pred_in',
                            'y_pred_out', 'record_time']

        # 对于第一个数据帧
        df_preds_first_half = df_preds_first_half.reindex(columns=new_column_order)

        # 对于第二个数据帧
        df_preds_second_half = df_preds_second_half.reindex(columns=new_column_order)

        predicted_data_b_hour = pd.concat([df_preds_first_half, df_preds_second_half], ignore_index=True)
        #####################################################生成第二个dataframe#########################################
        df_preds_first_half = df_preds.iloc[:, :1].copy()  # 第一列部分预测列
        df_preds_second_half = df_preds.iloc[:, 1:2].copy()  # 第二列预测列
        df_preds_third_half = df_preds.iloc[:, 2:3].copy()
        df_preds_fourth_half = df_preds.iloc[:, 3:4].copy()

        df_preds_first_half['time'] = np.tile(future_timestamps, preds.shape[0])  # 重复时间戳
        df_preds_second_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_third_half['time'] = np.tile(future_timestamps, preds.shape[0])
        df_preds_fourth_half['time'] = np.tile(future_timestamps, preds.shape[0])

        df_preds_first_half['time'] = pd.to_datetime(df_preds_first_half['time'])
        df_preds_second_half['time'] = pd.to_datetime(df_preds_second_half['time'])
        df_preds_third_half['time'] = pd.to_datetime(df_preds_third_half['time'])
        df_preds_fourth_half['time'] = pd.to_datetime(df_preds_fourth_half['time'])

        def add_date_type(df):
            """
            添加 data_type 列，用于标识工作日、周末或节假日。

            参数:
                df (pd.DataFrame): 包含 'time' 列的 DataFrame。
            """

            # 初始化中国节假日
            year = df['time'].dt.year.unique()[0]  # 假设所有时间戳都在同一年
            cn_holidays = holidays.China(years=[year])

            def get_date_type(row):
                date = row['time'].date()
                if date in cn_holidays:
                    # 如果是节假日，返回节假日名称
                    return "节假日"
                elif row['time'].weekday() >= 5:  # 周末
                    return "周末"
                else:  # 工作日
                    return "工作日"

            # 应用 get_date_type 函数，并将返回的值赋给 'data_type' 列
            df['date_type'] = df.apply(lambda row: get_date_type(row), axis=1)

        # 调用函数
        add_date_type(df_preds_first_half)
        add_date_type(df_preds_second_half)
        add_date_type(df_preds_third_half)
        add_date_type(df_preds_fourth_half)

        # 从 time 列中提取日期，并添加为 date 列
        def extract_date(timestamp):
            try:
                # 直接从 Timestamp 中提取日期部分
                return timestamp.date().isoformat()  # 返回 'YYYY-MM-DD' 格式的字符串
            except AttributeError:
                return None  # 如果不是 Timestamp 对象，返回 None

        # 应用函数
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

        df_preds_first_half['model_type'] = '实战预测b_hour'
        df_preds_second_half['model_type'] = '实战预测b_hour'
        df_preds_third_half['model_type'] = '实战预测b_hour'
        df_preds_fourth_half['model_type'] = '实战预测b_hour'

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

        predicted_data_b_1_hour = pd.concat(
            [df_preds_first_half, df_preds_second_half, df_preds_third_half, df_preds_fourth_half],
            ignore_index=True)

        return predicted_data_b_hour, predicted_data_b_1_hour