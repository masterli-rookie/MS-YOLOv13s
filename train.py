# from ultralytics import YOLO
# import warnings
# warnings.filterwarnings('ignore')
# # 模型配置文件
# model_yaml_path = r'E:\yolo\yolov11v12\ultralytics\cfg\models\addv11\yolov11n_C3k2_CGHalfConv.yaml'
#
# #数据集配置文件
# data_yaml_path = r'./datasets/data.yaml'
# if __name__ == '__main__':
#     model = YOLO(model_yaml_path)
#     #训练模型
#     results = model.train(data=data_yaml_path,
#                           imgsz=640,
#                           epochs=30,
#                           batch=4,
#                           workers=0,
#                           amp=False,  # 如果出现训练损失为Nan可以关闭amp
#                           project='runs/V11train',
#                           name='exp',
#                           )
#


from ultralytics import YOLO
import warnings
import torch
import random
import numpy as np
import os

warnings.filterwarnings('ignore')


# 设置随机种子
def set_seed(seed=42):
    """设置所有随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU

    # 设置cuDNN以获得确定性结果（可能会降低性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 设置Python哈希种子
    os.environ['PYTHONHASHSEED'] = str(seed)

    print(f"随机种子已设置为: {seed}")


# 模型配置文件
model_yaml_path = r'../yolov11v12v13_2025_11_23/ultralytics/cfg/models/addv13/yolov13n.yaml'
# 数据集配置文件
data_yaml_path = r'../yolov11v12v13_2025_11_23/landslide/data.yaml'

if __name__ == '__main__':
    # 设置随机种子（可以调整这个值）
    set_seed(42)

    # 初始化模型
    model = YOLO(model_yaml_path)

    # 训练模型
    results = model.train(
        data=data_yaml_path,
        imgsz=640,
        epochs=500,
        batch=32,
        workers=0,
        amp=False,  # 如果出现训练损失为Nan可以关闭amp
        project='runs/V11train',
        name='exp',
        deterministic=True,  # 确保确定性行为
        seed=42,  # 传递给训练器的种子
    )
