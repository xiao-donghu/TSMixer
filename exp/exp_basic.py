import os
import torch
import torch.nn as nn
from models.TSMixer import TSMixer
from models.KANMixer import KANMixer
from models.Transformer import Transformer
from models.DLinear import DLinear
from models.LSTM import LSTM
class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'TSMixer': TSMixer,
            'KANMixer': KANMixer,
            'Transformer': Transformer,
            'DLinear': DLinear,
            'LSTM': LSTM,
        }
        # 动态加载 Mamba，和原逻辑保持一致
        if args.model == 'Mamba':
            print('Please make sure you have successfully installed mamba_ssm')
            from models import Mamba
            self.model_dict['Mamba'] = Mamba

        # 1. 获取设备 (CPU / GPU)
        self.device = self._acquire_device()
        # 2. 构建模型并移动到设备
        self.model = self._build_model()

    def _acquire_device(self):
        if self.args.use_gpu:
            # 设置可见显卡 (这一步很重要，这决定了程序能看到哪些物理显卡)
            if self.args.use_multi_gpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = self.args.devices
                # 在 PyTorch 中，一旦设置了环境变量，代码内部索引总是从 0 开始
                device = torch.device('cuda:0')
                print(f'Use GPU: {self.args.devices}')
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu)
                device = torch.device('cuda:0')
                print(f'Use GPU: cuda:{self.args.gpu}')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _build_model(self):
        model_class = self.model_dict.get(self.args.model)
        if model_class is None:
            raise ValueError(f"Model {self.args.model} not found in model_dict.")

        # 1. 实例化模型
        # .float() 确保所有参数初始化为 float32，避免类型冲突
        model = model_class(self.args).float()

        # 2. 多 GPU 并行处理
        if self.args.use_gpu and self.args.use_multi_gpu:
            # 假设 args.devices = "0,1,2"，那么 visible devices 就是 3 个
            # PyTorch 内部索引为 [0, 1, 2]
            device_ids = list(range(len(self.args.devices.split(','))))
            model = nn.DataParallel(model, device_ids=device_ids)

        # 3. 将模型移动到主设备
        model.to(self.device)
        return model

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass