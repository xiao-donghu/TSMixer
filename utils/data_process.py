import sys
import pandas as pd
from datetime import datetime
from chinese_calendar import get_holiday_detail
import mysql.connector

from utils.settings import task_io_dict, kktype2location_dict, kktype2direction_dict


# 数据载入
def load_data(task, table, dataload_dir=None, sql_limit_cnt=None, sql_sta_time=None, sql_end_time=None):
    """
    读取数据，如果dataload_dir参数未被提供（默认），则从数据库读取数据，否则从 CSV 文件读取数据。

    参数：
    task（str）：任务名，如realtime_a。所有的任务名可在settings.py的task_io_dict字典中查看。
    table（str）：表名，如realtime_a_input。所有的表名可在settings.py的task_io_dict字典中查看。
    dataload_dir（str）：载入csv文件所在的目录，默认为空。
    sql_limit_cnt（int）：数据库读入的数据条数限制，默认为空。
    sql_sta_time（str）：数据库读入的时间范围的开始时间（包含边界），格式为"Y-m-d H:M:S"或"Y-m-d"，如"2024-09-28 14:03:36"或"2024-09-28"。默认为空。
    sql_end_time（str）：数据库读入的时间范围的结束时间（包含边界），格式为"Y-m-d H:M:S"或"Y-m-d"，如"2024-09-28 14:03:36"或"2024-09-28"。默认为空。

    返回：
    pd.DataFrame：载入的原始数据。
    """
    if dataload_dir:  # 从csv读数
        print(f"{table} 数据载入from csv......")
        csv_fname = task_io_dict[task][table]["csv_fname"]
        data = pd.read_csv(dataload_dir + csv_fname)

    else:  # 从数据库读数
        print(f"{table} 数据载入 from database......")
        # 连接数据库的算法输入表
        cnx = mysql.connector.connect(
            host=task_io_dict[task][table]["database_table"]["host"],
            port=task_io_dict[task][table]["database_table"]["port"],
            user=task_io_dict[task][table]["database_table"]["user"],
            password=task_io_dict[task][table]["database_table"]["password"],
            database=task_io_dict[task][table]["database_table"]["database"]
        )
        cursor = cnx.cursor()
        if sql_limit_cnt:  # 限制读取条数
            query = f"""SELECT * 
            FROM `{task_io_dict[task][table]['database_table']['table']}` 
            ORDER BY {task_io_dict[task][table]['schema']['time']} DESC
            LIMIT {sql_limit_cnt}; 
            """
        elif sql_sta_time and sql_end_time:  # 限制读取时间起点和终点
            query = f"""SELECT * 
            FROM `{task_io_dict[task][table]['database_table']['table']}` 
            WHERE  {task_io_dict[task][table]['schema']['time']} >= '{sql_sta_time}'
            AND  {task_io_dict[task][table]['schema']['time']} <= '{sql_end_time}'; 
            """
        elif sql_sta_time:  # 限制读取时间起点
            query = f"""SELECT * 
            FROM `{task_io_dict[task][table]['database_table']['table']}` 
            WHERE  {task_io_dict[task][table]['schema']['time']} >= '{sql_sta_time}';
            """
        elif sql_end_time:  # 限制读取时间终点
            query = f"""SELECT * 
            FROM `{task_io_dict[task][table]['database_table']['table']}` 
            WHERE  {task_io_dict[task][table]['schema']['time']} <= '{sql_end_time}'; 
            """
        else:  # 全量读取
            query = f"""SELECT * 
            FROM `{task_io_dict[task][table]['database_table']['table']}`; 
            """

        cursor.execute(query)
        results = cursor.fetchall()
        data = pd.DataFrame(
            results, columns=[description[0] for description in cursor.description]
        )

    print("complete\n")
    return data


def convert_to_datetime(string):
    """
    将时间从string格式转换为datetime格式

    参数：
    string（str）：string格式的时间。

    返回：
    pd.datetime：datetime格式的时间。
    """
    formats = [
        "%d/%m/%Y",
        "%d/%m/%Y %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]  # 添加所有可能的格式
    # 一旦匹配，则返回转换结果
    for fmt in formats:
        try:
            return datetime.strptime(string, fmt)
        except ValueError:
            pass
    # 如果没有可匹配的格式，则返回None
    return None


def convert_to_datetime_series(data, col_name):
    """
    时间列转换为datetime格式

    参数：
    data（pd.DataFrame）：数据集。
    col_name（str）：时间列列名。

    返回：
    pd.Series：datetime格式的时间列。
    """

    data_copy = data.copy()

    print(f"转换时间列{col_name}：")
    original_nan_count = data_copy[col_name].isna().sum()
    if original_nan_count != 0:
        print(
            f"--转换前，有{original_nan_count}个空值，若该问题对本次监测具有较大影响，则建议联系数据开发人员解决。"
        )
    else:
        print(f"--转换前，没有空值。")
    data_copy[col_name] = data_copy[col_name].astype(str)
    try:
        time_col = pd.to_datetime(data_copy[col_name])
        print(f"--转换成功，空值数量不变。")
    except:
        print(f"--转换失败，正在尝试调用convert_to_datetime函数尝试逐个匹配各种时间格式。")
        time_col = data_copy[col_name].apply(convert_to_datetime)
        new_nan_count = time_col.isna().sum()
        if new_nan_count > original_nan_count:
            print(
                f"--依旧转换失败。转换前和转换后，时间列{col_name}中分别包含{original_nan_count}和{new_nan_count}个空值。"
            )
            print(
                f"警告：\n--转换后空值数量变多，用户【必须】到convert_to_datetime.formats中手动添加缺失的时间格式"
            )
            sys.exit()
        else:
            print(f"--转换成功，空值数量不变。")

    return time_col


def clean_data(data, table):
    """
    清洗数据：时间格式转化、去重、点位和方向重编码等

    参数：
    task（str）：任务名，如realtime_a。所有的任务名可在settings.py的task_io_dict字典中查看。
    table（str）：表名，如realtime_a_input。所有的表名可在settings.py的task_io_dict字典中查看。

    返回：
    pd.DataFrame：清洗干净的数据。
    """
    data_copy = data.copy()
    print(f"{table} 数据清洗......")

    # 前瞻预测
    if table in ['prospect_input_flow', 'advent_fest_input_flow_fest', 'advent_wk_input_flow',
                 'advent_fest_input_flow_day']:  # 实际流量表，前瞻预测与临战预测节假日相同
        # 时间格式
        data_copy["date"] = convert_to_datetime_series(data_copy, "date")
        data_copy["modify_time"] = convert_to_datetime_series(data_copy, "modify_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["date", "location", "direction", "modify_time"],
            ascending=[False, False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["date", "location", "direction"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[["location", "direction", "date", "flow"]]
        data_copy.columns = ["location", "direction", "time", "flow_actual"]

    elif "festlist" in table:  # 节假日清单表，包括['advent_wk_input_festlist', 'advent_fest_input_festlist', 'prospect_input_festlist']
        # 时间格式
        data_copy["date"] = convert_to_datetime_series(data_copy, "date")
        data_copy["update_time"] = convert_to_datetime_series(data_copy, "update_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["date", "update_time"],
            ascending=[False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["date"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[["date", "fest_type"]]
        data_copy.columns = ["time", "fest_type"]

    elif table == 'prospect_output':  # 预测流量表
        # 时间格式
        data_copy["date"] = convert_to_datetime_series(data_copy, "date")
        data_copy["modify_time"] = convert_to_datetime_series(data_copy, "modify_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["date", "kk_name", "modify_time"],
            ascending=[False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["date", "kk_name"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[["date", "kk_name", "in_flow", "out_flow"]]
        data_copy.columns = ["time", "location", "in", "out"]

        # 对in_flow和out_flow做列转行
        data_copy = data_copy.melt(
            id_vars=["time", "location"],
            value_vars=["in", "out"],
            var_name="direction",
            value_name="flow_pred",
        )

    # 临战预测周末
    elif table in ['advent_wk_input_boat', 'advent_fest_input_boat']:  # 船票表
        # 时间格式
        data_copy["rbrq"] = convert_to_datetime_series(data_copy, "rbrq")
        data_copy["jprq"] = convert_to_datetime_series(data_copy, "jprq")
        data_copy["cjrq"] = convert_to_datetime_series(data_copy, "cjrq")
        data_copy["gxrq"] = convert_to_datetime_series(data_copy, "gxrq")
        # 数据矫正
        data_copy["cjrq"] = data_copy["cjrq"].apply(lambda x: None if x.year == 1970 else x)
        # 去重
        data_copy = data_copy.sort_values(
            by=["type_dmmc", "status_dmmc", "rbrq", "jprq", "cjrq", "gxrq"],
            ascending=[False, False, False, False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["type_dmmc", "status_dmmc", "rbrq", "jprq", "cjrq"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[["type_dmmc", "status_dmmc", "rbrq", "jprq", "cjrq", "certno_count"]]
        data_copy.columns = ["type_dmmc", "status_dmmc", "rbrq", "jprq", "time", "certno_count"]

    elif table == 'advent_wk_output':  # 预测流量表
        # 时间格式
        data_copy["date"] = convert_to_datetime_series(data_copy, "date")
        data_copy["update_time"] = convert_to_datetime_series(data_copy, "update_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["date", "location", "direction", "update_time"],
            ascending=[False, False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["date", "location", "direction"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[["location", "direction", "date", "pred_flow"]]
        data_copy.columns = ["location", "direction", "time", "flow_pred"]

    # 临战预测节假日
    elif table == 'advent_fest_output':  # 预测流量表
        # 时间格式
        data_copy["date"] = convert_to_datetime_series(data_copy, "date")
        data_copy["modify_time"] = convert_to_datetime_series(data_copy, "modify_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["date", "kk_name", "modify_time"],
            ascending=[False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["date", "kk_name"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[["date", "kk_name", "in_flow", "out_flow"]]
        data_copy.columns = ["time", "location", "in_flow", "out_flow"]

        # 对in_flow和out_flow做列转行
        data_copy = data_copy.melt(
            id_vars=["time", "location"],
            value_vars=["in_flow", "out_flow"],
            var_name="direction",
            value_name="flow_pred",
        )

    # 实战预测a
    elif table == 'realtime_a_input':  # 实际流量表
        # 时间格式
        data_copy["window_start"] = convert_to_datetime_series(
            data_copy, "window_start"
        )
        data_copy["modify_time"] = convert_to_datetime_series(data_copy, "modify_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["window_start", "kk_type", "modify_time"],
            ascending=[False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["window_start", "kk_type"], keep="first"
        )
        # 重编码
        data_copy["location"] = data_copy["kk_type"].replace(kktype2location_dict)
        data_copy["direction"] = data_copy["kk_type"].replace(kktype2direction_dict)
        # 选择并重命名字段
        data_copy = data_copy[["location", "direction", "window_start", "kk_flow"]]
        data_copy.columns = ["location", "direction", "time", "flow_actual"]

    elif table == 'realtime_a_output':  # 预测流量表
        # 时间格式
        data_copy["time"] = convert_to_datetime_series(data_copy, "time")
        data_copy["create_time"] = convert_to_datetime_series(data_copy, "create_time")
        # 数据矫正：create_time为24年9月29日00:00:00之前的算法输出表里所谓的金塘，其实是舟山西，要改过来。
        mask = (data_copy["kk_name"] == "金塘") & (
            ~(data_copy["create_time"] > pd.Timestamp("2024-09-29 00:00:00"))
        )
        data_copy.loc[mask, "kk_name"] = data_copy.loc[mask, "kk_name"].str.replace(
            "金塘", "舟山西"
        )
        # 去重，按照time列，若有重复则取creat_time最晚的一条记录
        data_copy = data_copy.sort_values(
            by=["time", "kk_name", "create_time"], ascending=[False, False, False]
        )
        data_copy = data_copy.drop_duplicates(subset=["time", "kk_name"], keep="first")
        # 选择并重命名字段
        data_copy = data_copy[["kk_name", "time", "in_flow_pre", "out_flow_pre"]]
        data_copy.columns = ["location", "time", "in", "out"]
        data_copy = data_copy.melt(
            id_vars=["location", "time"],
            value_vars=["in", "out"],
            var_name="direction",
            value_name="flow_pred",
        )

    # 实战预测b
    elif table in ['realtime_b_input_recentness', 'realtime_b_input_history']:  # 实际流量表_实时表, 实际流量表_历史表
        # 时间格式
        data_copy["window_start"] = convert_to_datetime_series(
            data_copy, "window_start"
        )
        # data_copy['modify_time'] = convert_str_to_datetimevector(data_copy,'modify_time')
        data_copy["create_time"] = convert_to_datetime_series(data_copy, "create_time")
        # 去重
        data_copy = data_copy.sort_values(
            by=["window_start", "kk_type", "create_time"],
            ascending=[False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["window_start", "kk_type"], keep="first"
        )
        # 重编码
        data_copy["location"] = data_copy["kk_type"].replace(kktype2location_dict)
        data_copy["direction"] = data_copy["kk_type"].replace(kktype2direction_dict)
        # 筛选保留：金塘、舟山西、朱家尖
        data_copy = data_copy[data_copy["location"].isin(
            ["金塘", "舟山西",
             "朱家尖", "朱家尖_潮汐车道", "朱家尖_辅道"])]
        # 将朱家尖主道、辅道、潮汐车道的流量合并
        ## 筛选朱家尖相关
        zhujiajian = data_copy[data_copy["location"].isin(["朱家尖", "朱家尖_潮汐车道", "朱家尖_辅道"])]
        ## 剔除24年5月12日及之后的辅道流量（因为那时开始，主道的摄像头升级了，同时也能拍到辅道，所以为了避免重复就要剔除辅道摄像头的流量）
        zhujiajian = zhujiajian[
            ~ ((zhujiajian['location'] == "朱家尖_辅道") & (zhujiajian['window_start'] >= "2024-05-12"))]
        zhujiajian["location"] = "朱家尖"
        zhujiajian = zhujiajian.groupby(["window_start", "location", "direction"])['kk_flow'].sum().reset_index()
        ## 筛选朱家尖之外的卡口
        others = data_copy[~data_copy["location"].isin(["朱家尖", "朱家尖_潮汐车道", "朱家尖_辅道"])]
        ## 数据合并
        data_copy = pd.concat([zhujiajian, others])
        data_copy = data_copy.reset_index(drop=True)
        # 选择并重命名字段
        data_copy = data_copy[["window_start", "location", "direction", "kk_flow"]]
        data_copy.columns = ["time", "location", "direction", "flow_actual"]

    elif table == 'realtime_b_output':  # 预测流量表
        # 时间格式
        data_copy["window_start"] = convert_to_datetime_series(
            data_copy, "window_start"
        )
        data_copy["create_time"] = convert_to_datetime_series(data_copy, "create_time")
        # 数据矫正：create_time为24年9月29日00:00:00之前的算法输出表里所谓的金塘，其实是舟山西，要改过来。
        mask = (data_copy["kk_name"] == "金塘") & (
            ~(data_copy["create_time"] > pd.Timestamp("2024-09-29 00:00:00"))
        )
        data_copy.loc[mask, "kk_name"] = data_copy.loc[mask, "kk_name"].str.replace(
            "金塘", "舟山西"
        )
        # 变量值规范：time_type中的30改为30分钟，60改为60分钟
        data_copy["time_type"] = data_copy["time_type"].astype(str)
        data_copy["time_type"] = data_copy["time_type"].replace(
            {"30分钟": "30", "60分钟": "60"}
        )
        # 去重，按照time列，若有重复则取creat_time最晚的一条记录
        data_copy = data_copy.sort_values(
            by=["window_start", "kk_name", "time_type", "create_time"],
            ascending=[False, False, False, False],
        )
        data_copy = data_copy.drop_duplicates(
            subset=["window_start", "kk_name", "time_type"], keep="first"
        )
        # 选择并重命名字段
        data_copy = data_copy[
            ["kk_name", "window_start", "in_flow_pre", "out_flow_pre", "time_type"]
        ]
        data_copy.columns = ["location", "time", "in", "out", "time_type"]
        # 先对in和out做列转行
        data_copy = data_copy.melt(
            id_vars=["location", "time", "time_type"],
            value_vars=["in", "out"],
            var_name="direction",
            value_name="flow_pred",
        )
        # 再对time_type(30分钟和60分钟)做行转列
        data_copy = data_copy.pivot_table(
            index=["location", "direction", "time"],
            columns=["time_type"],
            values=["flow_pred"],
            fill_value=None,
        )
        data_copy.columns = list(map("_".join, data_copy.columns))
        data_copy.reset_index(inplace=True)

    # 数据异常检出
    elif table == 'outliers_detect_input':  # 标签数据表for训练
        # 时间格式
        data_copy["window_start"] = convert_to_datetime_series(
            data_copy, "window_start"
        )
        # 重编码
        data_copy["location"] = data_copy["kk_type"].replace(kktype2location_dict)
        data_copy["direction"] = data_copy["kk_type"].replace(kktype2direction_dict)
        # 选择并重命名字段
        data_copy = data_copy[
            ["location", "direction", "window_start", "kk_flow", "is_outlier"]
        ]
        data_copy.columns = [
            "location",
            "direction",
            "time",
            "flow_actual",
            "is_outlier",
        ]


    # 其他
    else:
        print(
            "警告：暂不存在该table对应的处理方式，必须到data_process.clean_data函数中添加"
        )
        sys.exit()
    print("complete\n")
    return data_copy


# 时序完整性的检查和补全
def check_and_fill_time_series(data, start_time, end_time, result_dir, time_col=None, keys_except_time_col=[],
                               indicator_col=None, freq=None, table=None):
    # def check_and_fill_time_series(data, table, start_time, end_time, result_dir):
    """
    时序完整性的检查和补全

    参数：
    data（pd.DataFrame）：待检查的数据集
    start_time（str/pd.Timestamp/datetime）：检查时间范围的起点
    end_time（str/pd.Timestamp/datetime）：检查时间范围的终点
    result_dir：输出缺数清单的目录
    time_col（str）：时间字段，默认为None。
    keys_except_time_col（list）：数据集主键中除了时间字段外的其他字段，默认为空列表[]。
    indicator_col（str）：指标列，默认为None。
    freq（str）：时间粒度，如 '5h'或'D'。默认为None。
    table（str）：表名，如realtime_a_input。所有的表名可在settings.py的task_io_dict字典中查看。

    返回：
    pd.DataFrame：清洗干净的数据。
    """
    print(f"{table} 时序完整性的检查和补全......")
    data_copy = data.copy()
    # 参数映射
    ## 前瞻
    if table in ['prospect_input_flow', 'advent_fest_input_flow_fest', 'advent_wk_input_flow',
                 'advent_fest_input_flow_day']:
        freq = "D"
        indicator_col = "flow_actual"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    elif table == 'prospect_output':
        freq = "D"
        indicator_col = "flow_pred"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    ## 临战-周末
    elif table in ['advent_wk_input_boat', 'advent_fest_input_boat']:
        freq = "D"
        indicator_col = "certno_count"
        time_col = 'time'
        keys_except_time_col = []
    elif table == 'advent_wk_output':
        freq = "D"
        indicator_col = "flow_pred"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    ## 临战-节假日
    elif table == 'advent_fest_output':
        freq = "D"
        indicator_col = "flow_pred"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    ## 实战-a
    elif table in ['realtime_a_input', 'outliers_detect_input']:
        freq = "10min"
        indicator_col = "flow_actual"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    elif table == 'realtime_a_output':
        freq = "10min"
        indicator_col = "flow_pred"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    ## 实战-b
    elif table in ['realtime_b_input_recentness', 'realtime_b_input_history']:  # 实际流量表_实时表, 实际流量表_历史表
        freq = "1min"
        indicator_col = "flow_actual"
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]
    elif table == 'realtime_b_output':
        freq = "1min"
        indicator_col = "flow_pred_30"  # flow_pred_60也行，效果一样。因为30和60要么一起缺失,要么一起存在。
        time_col = 'time'
        keys_except_time_col = ["location", "direction"]

    # 时序完整性的检查和补全
    ## 生成【完整时序】
    time_series = pd.date_range(start=start_time, end=end_time, freq=freq)
    if keys_except_time_col:  # 当data含有time_col之外的其他主键部分，例如其他主键部分为【点位location和方向direction】
        ## 生成【点位x方向组】
        comb = data_copy.drop_duplicates(subset=keys_except_time_col, keep="first")
        ## 【完整时序】与【点位x方向组】 进行笛卡尔积运算,得到【完整时序x点位x方向】组
        multi_index = pd.MultiIndex.from_product(
            [comb.index, time_series], names=["item", time_col]
        )
        df_cartesian = pd.DataFrame(index=multi_index).reset_index()
        for col in keys_except_time_col:
            df_cartesian[col] = df_cartesian["item"].apply(
                lambda x: comb.loc[x, col]
            )
            df_cartesian[col] = df_cartesian["item"].apply(
                lambda x: comb.loc[x, col]
            )
        df_cartesian.drop("item", axis=1, inplace=True)
    else:  # 当data的主键是time_col
        df_cartesian = pd.DataFrame(time_series)
        df_cartesian.columns = ['time']
    ## 【完整时序x点位x方向】组 与 data 全关联，得到带有完整时序的complete_data
    complete_data = pd.merge(
        df_cartesian, data_copy, on=[time_col] + keys_except_time_col, how="outer"
    )
    ## 添加日期标签
    complete_data["on_holiday"] = complete_data[time_col].apply(
        lambda x: get_holiday_detail(x)[0]
    )
    complete_data["festival"] = complete_data[time_col].apply(
        lambda x: get_holiday_detail(x)[1]
    )
    complete_data["weekday"] = complete_data[time_col].apply(lambda x: x.weekday() + 1)

    # 生成缺数标签列
    ## 一般意义上的缺数
    complete_data["if_missing"] = complete_data[indicator_col].isna()
    ## 特殊意义上的缺数
    if table == "advent_wk_output":  # 对于临战预测周末的output表，认为"周末"的缺数才算缺数。
        complete_data["if_missing"] = complete_data.apply(
            lambda row: (row["if_missing"])
                        & (row["on_holiday"])
                        & (row["weekday"] in [6, 7])
                        & (row["festival"] is None),
            axis=1,
        )
    elif table in ["advent_fest_output", "prospect_output"]:  # 对于临战预测节假日、前瞻预测的output表，认为"节假日"的缺数才算缺数。
        complete_data["if_missing"] = complete_data.apply(
            lambda row: (row["if_missing"])
                        & (row["on_holiday"])
                        & (row["festival"] is not None),
            axis=1,
        )

    # 输出缺数清单for后续补数
    if complete_data["if_missing"].any() == True:
        write_dir = (
                result_dir
                + f"data_missing_detect_in_({table})_{start_time.date()}~{end_time.date()}.csv"
        )
        complete_data.to_csv(write_dir)
        print(f"存在流量数据缺失，缺失数据清单已写到目录 {write_dir}")

    print("complete\n")
    return complete_data


# 计算实战预测b未来一段时间的流量汇总值
def calculate_future_rolling_sum_for_realtime_b_actual(realtime_b_actual):
    # 分组计算未来一段时间窗口汇总值
    def calculate_future_rolling_sum(df, grouped_cols, time_col, time_window, sum_col):
        result_df = df.copy()
        for group_name, group_df in result_df.groupby(grouped_cols):
            group_df = group_df.sort_values(time_col)
            shifted_data = group_df[sum_col].shift(-1)
            reversed_sum = (
                shifted_data[::-1]
                .rolling(window=time_window, min_periods=1)
                .sum()[::-1]
            )
            result_df.loc[
                group_df.index, f"future_rolling_{time_window}_sum_grouped"
            ] = reversed_sum
        return result_df[f"future_rolling_{time_window}_sum_grouped"]

    realtime_b_actual["future_rolling_sum_30"] = calculate_future_rolling_sum(
        realtime_b_actual, ["location", "direction"], "time", 30, "flow_actual"
    )
    realtime_b_actual["future_rolling_sum_60"] = calculate_future_rolling_sum(
        realtime_b_actual, ["location", "direction"], "time", 60, "flow_actual"
    )

    # 去除多余列，并统一命名流量列为flow_actual
    realtime_b_actual_30 = realtime_b_actual.drop(
        ["future_rolling_sum_60", "flow_actual"], axis=1
    )
    realtime_b_actual_30.rename(
        columns={"future_rolling_sum_30": "flow_actual"}, inplace=True
    )
    realtime_b_actual_60 = realtime_b_actual.drop(
        ["future_rolling_sum_30", "flow_actual"], axis=1
    )
    realtime_b_actual_60.rename(
        columns={"future_rolling_sum_60": "flow_actual"}, inplace=True
    )
    return realtime_b_actual_30, realtime_b_actual_60
