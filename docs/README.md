# MSConvAttn-YOLO: Landslide Detection

This repository contains the implementation of **MSConvAttn-YOLO**, a Multi-Scale Convolutional Attention Network for High-Accuracy and Real-Time Landslide Detection in Remote Sensing Imagery.

## 📦 Installation

Run the following commands to set up the environment.

```bash
pip install pydantic==1.10.14
pip install ultralytics tensorboard wandb matplotlib opencv-python
pip install optuna  
pip install --upgrade fastapi>=0.100.0 lightning>=2.1.0
pip install antialiased-cnns
pip install torch_dct
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install numpy==1.26.4 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install lightning==1.9.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -U openmim -i https://pypi.tuna.tsinghua.edu.cn/simple
mim install mmengine -i https://pypi.tuna.tsinghua.edu.cn/simple
mim install "mmcv>=2.0.0" -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install torchsummary -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install lightning -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install onnx==1.14.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install onnxruntime==1.15.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install pycocotools==2.0.7 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install PyYAML==6.0.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install scipy==1.13.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install onnxsim==0.4.36 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install onnxruntime-gpu==1.18.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install timm==1.0.7 thop efficientnet_pytorch==0.7.1 einops grad-cam==1.4.8 dill==0.3.6 albumentations==1.4.11 pytorch_wavelets==1.3.0 tidecv PyWavelets -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install "pydantic<2"
pip install "numpy<2"
pip install easydict -i https://pypi.tuna.tsinghua.edu.cn/simple
🚀 Quick Start
Prepare Data: Ensure your dataset is in YOLO format.
Train: Open train.ipynb and run the cells to start training.
🔧 Core Module
The proposed MSConvAttn module is implemented in:

utils/nn/newsAddmodules/ConvAtt_2025ICCV.py

📄 Citation

