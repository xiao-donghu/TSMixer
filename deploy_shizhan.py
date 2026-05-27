import os
import sys

sys.path.append('./')

import pandas

import warnings
import datetime
from run import run_model
import pandas as pd
current_script_path = os.path.abspath(__file__)
model_path = os.path.dirname(current_script_path)
from datetime import datetime
from datetime import datetime

from datetime import datetime, timedelta

# 获取当前的日期和时间
now = datetime.now()
# 将秒和微秒设置为零，并更新 now 变量
now = now.replace(second=0, microsecond=0)

# run_model(task_name=None, data=None, root_path=None, data_path=None, seq_len=None, pred_len=None,enc_in=None,dec_in=None,c_out=None, start_time=None,end_time=None, itr=None):
# 定义基于时间的两种不同的函数调用
def conditional_run(now):
    seven_am = now.replace(hour=7, minute=0, second=0, microsecond=0)

    if now.time() == seven_am.time():
        # 如果是正好上午7点，运行 exp1

        df1, df2 = run_model('long_term_forecast_a', 'Overall_re', './dataset/Overall/', 'Overall_re.csv', 192, 102, 4,
                             4, 4,
                             '2022-01-01 00:00:00',
                             '2024-12-01 00:00:00', 1)
        df3, df4 = run_model('long_term_forecast_jintang_a', 'Overall_jintang_re', './dataset/Overall/',
                             'Overall_jintang_re.csv', 192, 102, 2, 2, 2,
                             '2024-05-01 00:00',
                             now, 1)

        df1, df2 = run_model('long_term_forecast_nansha_a', 'Overall_re', './dataset/Overall/', 'Overall_re.csv', 192, 102, 6,
                             6, 6,
                             '2024-01-10 00:00',
                             now, 1)


    else:

        df1, df2 = run_model('long_term_forecast_a', 'Overall_re', './dataset/Overall/', 'Overall_re.csv', 192, 102, 4,
                             4, 4,
                             '2022-01-01 00:00:00',
                             '2024-12-01 00:00:00', 1)
        '''
        one_minute_ago = now - timedelta(minutes=1)
        df1, df2 = run_model('long_term_forecast_b', 'Overall_merge', './dataset/Overall/', 'Overall_merge.csv',
                             96, 1, 4, 4, 4,
                             '2022-01-01 00:00:00',
                             '2024-12-01 00:00:00', 0)  # 使用当前时间减去一分钟作为结束时间

        # 再次运行 exp0，但是使用不同的参数，并且同样使用当前时间减去一分钟作为结束时间
        df3, df4 = run_model('long_term_forecast_b_hour', 'Overall_merge_hour', './dataset/Overall/',
                             'Overall_merge_hour.csv', 48,
                             1, 4, 4, 4,
                             '2022-01-01 00:00:00',
                             '2024-12-01 00:00:00', 0)
        '''


        '''
        df8, df9 = run_model('long_term_forecast_nansha_b', 'Overall_merge', './dataset/Overall/', 'Overall_merge.csv',
                             96, 1, 6,6,6,
                             '2024-01-10 00:00:00',
                             '2024-12-04 23:59:00', 0)  # 使用当前时间减去一分钟作为结束时间
        # 再次运行 exp0，但是使用不同的参数，并且同样使用当前时间减去一分钟作为结束时间
        df10, df11 = run_model('long_term_forecast_nansha_b_hour', 'Overall_merge_hour', './dataset/Overall/',
                             'Overall_merge_hour.csv', 36,
                             1, 6, 6, 6,
                             '2024-01-10 00:00:00',
                             '2024-12-04 23:59:00',  0)
        '''
# todo 多个10分钟的数据，一次跑完
# todo 缺少少量数据时，用差值补全
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    conditional_run(now)