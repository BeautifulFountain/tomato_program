# 基于 YOLO 的温室番茄果实成熟度分级

定位图像中的番茄并区分未熟、转色和成熟三个等级。先比较 YOLOv8n 与 YOLO11n 的原图检测表现，再对验证集表现较好的架构比较伽马校正、CLAHE 和两者串联的效果。

## 测试集结果

|模型|输入|精确率|召回率|mAP50|mAP50–95|
|---|---|---:|---:|---:|---:|
|yolov8n|raw|80.56%|69.85%|76.41%|41.83%|
|yolo11n|raw|83.16%|69.46%|78.50%|45.45%|
|yolo11n|gamma|82.74%|70.11%|78.21%|45.52%|
|yolo11n|clahe|80.22%|67.54%|76.64%|42.62%|
|yolo11n|both|80.62%|68.26%|76.06%|42.34%|

原图 YOLO11n 的 mAP50 为 78.50%。伽马校正组在验证集上的 mAP50–95 最高，但相对原图组的测试集 mAP50–95 仅提高约 0.07 个百分点。数据来自同一公开子集，结果不能直接代表其他温室。

[五组测试指标](results/test.csv) · [目标尺度分析](results/size.csv) · [推理尺寸对比](results/scale.csv)

## 复现实验

原环境为 Windows、Python 3.12、NVIDIA GPU 和 CUDA 12.8 版 PyTorch。所有命令从仓库根目录执行。数据和权重需单独准备。

1. 在 Windows 命令提示符运行 setup_env.cmd，然后执行 .venv\Scripts\activate。
2. 按 [数据说明](02_datasets/README.md) 准备原始压缩包。执行 restore_data.cmd，依次筛选、划分和预处理。训练、验证、测试集分别含 437、85、201 张图片。
3. 执行 python get_weights.py 准备[预训练权重](04_weights/README.md)，然后按下列顺序运行。

```bat
python hsv.py
python rerun.py
python paired.py
python scenetest.py
python scale.py
python casecheck.py
python pairs.py
python colorchart.py
```

hsv.py 实现 HSV 直方图与 K 近邻分类基线。rerun.py 以 640 像素输入、批量 12 训练 40 轮，按验证集 mAP50–95 选择模型。复验640 目录保存本次训练输出，已有 best.pt 时脚本跳过相应训练。results 目录保存原始实验记录，两者相互独立。若复训选出的架构不同，请相应调整 paired.py 和 colorchart.py 中的组名。

## 单图检测

训练完成后执行 `python detect640.py "image.jpg"`。脚本读取复验640/choice.txt 和对应的 best.pt，按所选方案预处理，置信度阈值为 0.25，标注图保存到 demo 目录。
