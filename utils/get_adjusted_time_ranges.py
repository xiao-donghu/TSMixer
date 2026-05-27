from datetime import datetime, timedelta
def get_adjusted_time_ranges(start_time, end_time):
    """
    根据给定的start_time和end_time，计算调整后的时间范围。

    参数：
    start_time（str）：原始开始时间，格式为"d/m/Y H:M:S"。
    end_time（str）：原始结束时间，格式为"d/m/Y H:M:S"。

    返回：
    tuple: (df1_start_time, df1_end_time, df2_start_time, df2_end_time)
    """
    # 将字符串转换为datetime对象，使用正确的格式说明符
    end_dt = datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S')
    start_dt = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')

    # 计算end_time所在日期的凌晨时间
    midnight_of_end = end_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    # 返回时间范围
    return start_dt, midnight_of_end, midnight_of_end, end_dt