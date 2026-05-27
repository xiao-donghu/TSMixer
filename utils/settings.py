# 配置数据库主机ip
host = "localhost"  # 个人PC服务器ip，用于开发环境
# host = '41.248.129.109' # 舟山服务器主机ip，用于生产环境

# 天气效应模型的控制变量
fest_weather_model_control_var = ["fest_type"]
wk_weather_model_control_var = ["?"]



kktype2location_dict = {2: "舟山西", 1: "舟山西",
                        7: "朱家尖", 8: "朱家尖", 9: "朱家尖_潮汐车道", 10: "朱家尖_潮汐车道", 17: "朱家尖_辅道", 18: "朱家尖_辅道",
                        15: "金塘", 16: "金塘", 25: "长峙岛", 26: "长峙岛",
                        13: "岱山", 14: "岱山", 11: "南沙", 12: "南沙",
                        }
kktype2direction_dict = {2: "out", 1: "in",
                        7: "in", 8: "out", 9: "in", 10: "out", 17: "in", 18: "out",
                        15: "in", 16: "out", 25: "in", 26: "out",
                        13: "in", 14: "out", 11: "in", 12: "out",
                        }


# 配置【（任务名，输入输出）to数据表名】的映射字典
task_io_dict = {
    "prospect": {  # 前瞻预测
        "prospect_input_flow": {  # 实际流量表_节假日
            "csv_fname": "zs_zdxz_day_flow_tag.csv",  # 这里跟临战预测用的是同一张表
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_day_flow_tag",
            },
            "schema" : {
                'location': 'kk_name',
                'direction': 'direction',
                'time': 'date',
                'flow': 'flow',
            }
        },
        "prospect_input_festlist": {  # 节假日清单表
            "csv_fname": "zs_zdxz_day_flow_tag_prospect_allfest.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_day_flow_tag_prospect_allfest",
            },
            "schema" : {
                'time': 'date',
                'fest_type':'fest_type',
            }
        },
        "prospect_output": {  # 预测流量表
            "csv_fname": "zs_zdxz_practice_prediction1.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_practice_prediction1",
            },
            "schema" : {
                'date_range': 'date_range',     # 预测的时间范围
                'time': 'date',
                'date_type': 'date_type',       # 节假日类型 如‘2024年中秋节’
                'location': 'kk_name',         # 如’金塘‘
                'y_pred_in': 'in_flow',       # in预测值
                'y_pred_out': 'out_flow',     # out预测值
                'y_pred_sum': 'total_flow',     # 总流量
                'record_time': 'record_time',
                'create_time': 'create_time',
                'modify_time': 'modify_time',    # 模型开始运行时的时间
            }
        },
    },
    "advent_wk": {  # 临战预测周末
        "advent_wk_input_flow": {  # 实际流量表_每日
            "csv_fname": "zs_zdxz_day_flow_tag.csv",  # 这里跟前瞻预测用的是同一张表
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_day_flow_tag",
            },
            "schema" : {
                'location': 'kk_name',
                'direction': 'direction',
                'time': 'date',
                'flow': 'flow',
            }
        },
        "advent_wk_input_festlist": {  # 节假日清单表
            "csv_fname": "zs_zdxz_day_flow_tag_prospect_allfest.csv",  # 这里跟前瞻预测用的是同一张表
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_day_flow_tag_prospect_allfest",
            },
            "schema" : {
                'time': 'date',
                'fest_type':'fest_type',
            }
        },
        "advent_wk_input_boat": {  # 船票表
            "csv_fname": "zs_zdxz_sj_wgzcp_df.csv",  # 这里跟临战预测节假日用的是同一张表
            "database_table": {
                "database": "zdxz",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_sj_wgzcp_df",
            },
            "schema": {
                    'ticket_dmmc': 'ticket_dmmc', # 船票类型
                    'status_dmmc': 'status_dmmc', # 船票状态
                    'rbrq': 'rbrq', # 买票日期
                    'jprq': 'jprq', # 检票日期
                    'cjrq': 'cjrq', # 创建日期
                    'certno_count': 'certno_count', # 记录数
                    }
        },
        "advent_wk_output": {  # 预测流量表
            "csv_fname": "zs_kk_flow_advent_prediction_weekend.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_kk_flow_advent_prediction_weekend",
            },
            "schema":  {
                'time': 'date',
                'location': 'location',
                'direction': 'direction',
                'model_type': 'model_type',
                'model_name': 'model_name',
                'y_pred': 'pred_flow',
            }
        },
    },
    "advent_fest": {  # 临战预测节假日
        "advent_fest_input_flow_day": {  # 实际流量表_每日
            "csv_fname": "zs_zdxz_day_flow_tag.csv",  # 这里跟前瞻预测用的是同一张表
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_day_flow_tag",
            },
            "schema" : {
                'location': 'kk_name',
                'direction': 'direction',
                'time': 'date',
                'flow': 'flow',
            }
        },
        # "advent_fest_input_flow_fest": {  # 实际流量表_节假日
        #     "csv_fname": "zs_zdxz_day_flow_tag_prospect.csv",  # 这里跟前瞻预测用的是同一张表
        #     "database_table": {
        #         "database": "flow_jsc",
        #         "user": "root",
        #         "password": "Yuce@2020pwd",
        #         "host": host,
        #         "port": "3306",
        #         "table": "zs_zdxz_day_flow_tag_prospect",
        #     },
        # },
        "advent_fest_input_festlist": {  # 节假日清单表
            "csv_fname": "zs_zdxz_day_flow_tag_prospect_allfest.csv",  # 这里跟前瞻预测用的是同一张表
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_day_flow_tag_prospect_allfest",
            },
            "schema" : {
                'time': 'date',
                'fest_type':'fest_type',
            }
        },
        "advent_fest_input_boat": {  # 船票表
            "csv_fname": "zs_zdxz_sj_wgzcp_df.csv",  # 这里跟临战预测节假日用的是同一张表
            "database_table": {
                "database": "zdxz",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_sj_wgzcp_df",
            },
            "schema": {
                    'ticket_dmmc': 'ticket_dmmc', # 船票类型
                    'status_dmmc': 'status_dmmc', # 船票状态
                    'rbrq': 'rbrq', # 买票日期
                    'jprq': 'jprq', # 检票日期
                    'cjrq': 'cjrq', # 创建日期
                    'certno_count': 'certno_count', # 记录数
                    }
        },
        "advent_fest_output": {  # 预测流量表
            "csv_fname": "zs_zdxz_practice_prediction.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_practice_prediction",
            },
            "schema":  {
                'date_range': 'date_range',     # 预测的时间范围
                'time': 'date',
                'date_type': 'date_type',       # 节假日类型 如‘2024年中秋节’
                'location': 'kk_name',         # 如’金塘‘
                'y_pred_in': 'in_flow',       # in预测值
                'y_pred_out': 'out_flow',     # out预测值
                'y_pred_sum': 'total_flow',     # 总流量
                'record_time':'record_time',    # 模型开始运行时的时间
                'create_time':'create_time',    # 模型开始运行时的时间
                'modify_time':'modify_time',    # 模型开始运行时的时间
            }
        },
    },
    "realtime_a": {  # 实战预测a
        "realtime_a_input": {  # 输入流量表
            "csv_fname": "zs_kk_minute_stat_ft_yuan.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_kk_minute_stat_ft",
            },
            "schema" : {
                'kk_code':'kk_code',
                'kk_name':'kk_name',
                'kk_type':'kk_type',
                'time':'window_start',
                'end_time':'window_end',
                'flow':'kk_flow',
                'create_time': 'create_time',
                'modify_time':'modify_time',
            }
        },
        "realtime_a_output": {  # 预测流量表
            "csv_fname": "zs_zdxz_actual_prediction_a.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_actual_prediction_a",
            },
            "schema": {
                'date_range': 'date_range', #预测的日期范围，三类，节假日从第一天到最后一天，周末第一天到第二天，工作日当日日期
                'time': 'time',
                'date_type': 'date_type',  #日期类型，三类，如‘2024年中秋节’’周末‘’工作日‘
                'year': 'year',  # 年份，如2024
                'location': 'kk_name',    #如金塘
                'y_pred_in': 'in_flow_pre',
                'y_pred_out': 'out_flow_pre',
                'in_high_time': 'in_hour_pre', #数据汇总到小时粒度，然后获取一天中流量最大的时间段，每天都填同一值
                'out_high_time': 'out_hour_pre',
                'record_time':'record_time'
            }
        },
    },
    "realtime_b": {  # 实战预测b
        "realtime_b_input_recentness": {  # 实际流量表_实时表
            "csv_fname": "zs_kk_minute_stat_rt.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_kk_minute_stat_rt",
            },
            "schema": {
                'kk_code':'kk_code',
                'kk_name':'kk_name',
                'kk_type':'kk_type',
                'time':'window_start',
                'end_time':'window_end',
                'flow':'kk_flow',
                'create_time': 'create_time',
                'modify_time':'modify_time',
            }
        },
        "realtime_b_input_history": {  # 实际流量表_历史表
            "csv_fname": "zs_kk_minute_stat_mt.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_kk_minute_stat_mt.csv",
            },
            "schema": {
                'kk_code':'kk_code',
                'kk_name':'kk_name',
                'kk_type':'kk_type',
                'time':'window_start',
                'end_time':'window_end',
                'flow':'kk_flow',
                'create_time': 'create_time',
                'modify_time':'modify_time',
            }
        },
        "realtime_b_output": {  # 预测流量表
            "csv_fname": "zs_zdxz_actual_prediction_b.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "zs_zdxz_actual_prediction_b",
            },
            "schema" : {
                'date_range': 'date_range', #预测的日期范围，三类，节假日从第一天到最后一天，周末第一天到第二天，工作日当日日期
                'year':'year',
                'date_type': 'date_type',  #日期类型，三类，如‘2024年中秋节’’周末‘’工作日‘
                'location': 'kk_name',    #如金塘
                'time':'window_start', #预测时间的起点
                'end_time':'window_end',     #预测时间的终点
                'pred_time':'time_type',   #预测时段类型，如'30分钟''六十分钟'
                'y_pred_in': 'in_flow_pre',
                'y_pred_out': 'out_flow_pre',
                'record_time':'record_time',
            }
        },
    },
    "outliers_detect": {  # 数据异常检出
        "outliers_detect_input": {  # 标签数据表for训练
            "csv_fname": "merged_anomaly_all_1.csv",
            "database_table": {
                "database": "flow_jsc",
                "user": "root",
                "password": "Yuce@2020pwd",
                "host": host,
                "port": "3306",
                "table": "outliers_tag",
            },
        },
        "outliers_detect_output": {
            "best_model_fname": "best_tree_model_2024-12-10.joblib",  # 最佳模型文件
            "csv_fname": "predicted_outliers_2024-12-10.csv",  # 预测结果表
        },
    },
}

