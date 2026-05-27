from data_provider.data_loader import Dataset_Custom, Dataset_Pred
from torch.utils.data import DataLoader

# 保持原有的映射字典不变
data_dict = {
    'custom': Dataset_Custom,
    'ZhouShanIn': Dataset_Custom,
    'ZhouShanPred': Dataset_Custom,
    'ZhouShanIn_yuan': Dataset_Custom,
    'ZhouShanIn_tian': Dataset_Custom,
    "ZhuJiaJianIn": Dataset_Custom,
    "ZhuJiaJianIn_yuan": Dataset_Custom,
    "ZhouShanOut": Dataset_Custom,
    "ZhouShanOut_OT": Dataset_Custom,
    "Overall_re": Dataset_Custom,
    "Overall_merge": Dataset_Custom,
    "Overall_merge_hour": Dataset_Custom,
    "ZhouShanIn_merge": Dataset_Custom,
    "ZhouShanOut_merge": Dataset_Custom,
    "ZhuJiaJianIn_merge": Dataset_Custom,
    "ZhuJiaJianOut_merge": Dataset_Custom,
    'Overall_jintang_re': Dataset_Custom,
    'Overall_jintang': Dataset_Custom,
    'Overall_jintang_hour': Dataset_Custom,
}


def data_provider(args, flag):
    timeenc = 0 if args.embed != 'timeF' else 1

    # 1. 确定参数：shuffle 和 batch_size
    if flag == 'test':
        shuffle_flag = False
        drop_last = True  # 测试时通常不丢弃最后一个batch，但为了防止batch norm报错，有时会设为True，这里视情况而定
        batch_size = args.batch_size
        freq = args.freq
        Data = data_dict[args.data]
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
        Data = Dataset_Pred
    else:
        # flag == 'train' or 'val'
        shuffle_flag = True
        drop_last = True  # 训练时通常丢弃最后一个不完整的 batch，避免维度不一致影响训练
        batch_size = args.batch_size
        freq = args.freq
        Data = data_dict[args.data]

    # 2. 实例化 Dataset (和之前代码逻辑一致)
    if flag == 'pred':
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            data_path=args.data_path,
            target=args.target,
            scale=True,
            inverse=True,
            timeenc=timeenc,
            freq=freq
        )
    else:
        data_set = Data(
            args=args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )

    print(f'{flag} : {len(data_set)}')

    # 3. 实例化 DataLoader (替代 tf.data.Dataset)
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,  # 需要在 args 中添加 num_workers 参数，通常设为 4 或 8
        drop_last=drop_last
    )

    return data_set, data_loader