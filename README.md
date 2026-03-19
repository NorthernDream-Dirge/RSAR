#                                   RSAR-配置文档

----



### 一、项目简介

​        本项目基于 **YOLO11M-OBB（Oriented Bounding Box）** 模型，针对 **RSAR大规模SAR图像多类别有向目标检测任务** 进行了算法设计与优化。项目目标是实现对高分辨率SAR影像中多类别目标的精准定位与方向估计，重点解决传统目标检测算法在 **目标旋转不变性**、**复杂背景干扰** 以及 **小目标检测精度不足** 等问题。



####✨ 算法创新点

1. **引入旋转边界框检测（Oriented Bounding Box）机制**，提升SAR图像中目标方向预测精度。  
2. **基于数据增强策略（augment.py）** 对训练样本进行多角度、噪声、亮度与尺度变换，提高模型的泛化能力。  
3. **数据清洗与修复模块（cleaner.py / datarepair.py）**，自动剔除异常样本与缺失标签，确保数据质量。  
4. **多阶段训练策略（split_7_2_augmented.py）**，按7:2比例划分训练与验证集，平衡模型性能与收敛速度。  


----



### 二、环境配置

#### 1️⃣ 创建虚拟环境

```bash
conda create -n YOLO-OBB python=3.9
conda activate YOLO-OBB
```



#### 2️⃣ 安装依赖

- **推荐核心环境版本：**

| 组件               | 版本             |
| ---------------- | -------------- |
| **Python**       | 3.9            |
| **PyTorch**      | 2.5.1 + cu121  |
| **TorchVision**  | 0.20.1 + cu121 |
| **TorchAudio**   | 2.5.1 + cu121  |
| **CUDA Toolkit** | 12.1           |
| **Ultralytics**  | 最新版（YOLOv8支持）  |

- **使用`pip install ultralytics`直接进行环境安装：**

  如果安装速度过慢可使用国内镜像源安装 ultralytics：

  ```bash
  # 使用清华镜像源
  pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple

  # 或者使用阿里云镜像
  pip install ultralytics -i https://mirrors.aliyun.com/pypi/simple/

  # 或者使用豆瓣镜像
  pip install ultralytics -i https://pypi.douban.com/simple/
  ```

安装GPU版本的torch以及1.x版本的Numpy(需更改opencv版本)：

```bash
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install opencv-python==4.10.0.84 numpy==1.26.4
```

安装进度条显示tqdm：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple tqdm`

安装数据增广包albumentations：`pip install albumentations`

安装数据划分包sclearn：

```bash
pip install scikit-learn
# 或者使用 conda 安装
conda install scikit-learn
```



>**⚙️ CUDA 下载链接：**
>
>- https://developer.nvidia.com/cuda-toolkit-archive  
>
>**⚙️ 若安装速度过慢，可使用清华镜像源： **
>
>- pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple



----



### 三、数据准备

- 数据获取：从官网链接处下载

  ![](C:\Users\O.N.N\Desktop\RSAR\README_image\数据集下载链接.png)

项目原始数据（即从官网下载的数据集）格式如下（datasets文件夹中包含空目录示例）

----

>datasets/
>├── images/
>└── labels/   #将annfiles更名为labels

------

#### 1️⃣ 数据集说明

- **数据集来源：**RSAR大赛官方提供数据；
- **包含多类别SAR图像目标样本；**
- **数据标注格式兼容 YOLO/DOTA 格式；**
- 数据划分比例为 **7:2 (train:val)**，脚本为  **`split_7_2_augmented.py`**



#### 2️⃣ 数据预处理

- **A. 处理原始数据集中的非法数据：**

  ```bash
  python cleaner.py
  python datarepair.py
  ```

  - **`cleaner.py`:**是对数据集中的非法数据（例如：数据坐标为复数或者超出图像）进行提取分类，同时生成两个文件

    ---

    >datasets_legal/
    >├── images/
    >└── labels/
    >datasets_illegal/
    >├── images/
    >└── labels/

    ---

  - **`datarepair.py`:**是对提取出的非法数据文件夹 **`datasets_illegal`** 中的标签进行修改，使其框都在图片内，最后生成文件夹   **`datasets_repaired`**

  ​

  ⭐使用Linux指令将两个文件夹 **datasets_legal** 与 **datasets_repaired** 进行合并，重新更名为 **datasets**；

  ```bash
  # 移动 images 文件夹中的所有图片
  mv datasets_repaired/images/* datasets_legal/images/

  # 移动 labels 文件夹中的所有标签
  mv datasets_repaired/labels/* datasets_legal/labels/
  ```

  ​

- **B.归一化：** 

  ```bash
  python convert_dota_to_yolo.py
  ```

  - 运行成功后结果如图：

    ![](C:\Users\O.N.N\Desktop\RSAR\README_image\数据归一化结果.png)

  - 执行该代码后，会在生成一个名为 `yolo_obb_dataset` 的文件夹

  - 文件结构为：

    > yolo_obb_dataset/
    > ​    ├── images/
    > ​    └── labels/





- **C. 数据增广：** 

  ```bash
  python augment.py
  ```

  - 运行成功后结果如图：

    ![](C:\Users\O.N.N\Desktop\RSAR\README_image\数据增广结果.png)

  - 执行该代码后，会在生成一个名为 `yolo_obb_augmented` 的文件夹

  - 输出文件结构为：

    >yolo_obb_dataset_augmented/
    >​    ├── images/
    >​    └── labels/





- **D. 数据集划分：**

  ```bash
  python split_7_2_augmented.py
  ```

  - 运行成功后结果如图：

    ![](C:\Users\O.N.N\Desktop\RSAR\README_image\数据划分结果.png)

  - 执行该代码后，会在生成一个名为 `7_2_split`  的文件夹

  - 输出文件结构为：

    >7_2_split/
    >├── train/
    >│ ├── images/
    >│ └── labels/
    >└── val/
    >├── images/
    >└── labels/
    >
    >7_2_split.yaml

---



### 四、项目复现

#### 1️⃣ 模型文件导入并执行训练：

- - **train.py 的参数配置如下：**

    ```bash
    # === 核心训练配置 ===
        train_config = {
            "data": args.data,
            "epochs": args.epochs,
            "batch": 32,   #默认
            "imgsz": 640,  
            "save_period": 10,  # 每10个epoch保存一次检查点
            "lr0": args.lr0,
            "lrf": args.lrf,
            "device": args.device,
            "project": args.project,
            "name": args.name,
            "exist_ok": args.exist_ok,
            "amp": True,  # 混合精度训练
            "patience": 15,  
            "save": True,
            "val": True,
            "plots": True,
            "verbose": True,
            "task": "obb",  # 指定OBB任务
            "single_cls": False,  
            "resume": args.resume if args.resume else False, # 从检查点恢复
            # === 数据增强 - SAR优化 ===
            "mosaic": 0.4,  # mosaic概率
            "fliplr": 0.5,  # 保持水平翻转
            "flipud": 0.25,  # 保持垂直翻转
            "shear": 0.05,  # 降低剪切变换强度
            "translate": 0.1,  # 平移增强
            "scale": 0.5,  # 尺度变换

            # === SAR专用色彩增强===
            "hsv_h": 0.0,  # SAR无色调变化
            "hsv_s": 0.0,  # SAR无饱和度变化
            "hsv_v": 0.3,  # 只保留亮度/对比度增强

            # === 学习率调度 ===
            "lr0": 0.001,
            "lrf": 0.01,
            "cos_lr": True,  # 余弦学习率调度
            "warmup_epochs": 5,  # 让大尺度batch先预热
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.01,

            # === 损失函数调整===
            "cls": 1.2,  # 分类损失权重
            "box": 8.5,  # 边界框损失权重
            "dfl": 2.0, 
            # === OBB专用参数 ===
            "iou": 0.45,  # OBB任务初始IoU阈值
            "conf": 0.15,
            "max_det": 300,  

            # === 优化器配置 ===
            "optimizer": "AdamW", 
            "momentum": 0.9,

            "label_smoothing": 0.15,  # 标签平滑
            "close_mosaic": 10,  # 后期关闭mosaic
            "dropout": 0.25,
            "weight_decay":0.1,  #权重衰减
        }
    ```

  - 参数设置参照YOLO官方文档给出的参数列表并结合本赛题的要求设计；

  - 下表列出了部分YOLO11 中用于超参数调整的默认搜索空间参数。每个参数都有一个由元组定义的特定取值范围 `(min, max)`。

    | 参数                  | 类型    | 值范围          | 描述                                |
    | ------------------- | ----- | ------------ | --------------------------------- |
    | **lr0**             | float | (1e-5, 1e-1) | 训练开始时的初始学习率。较低的值提供更稳定的训练，但收敛速度较慢  |
    | **lrf**             | float | (0.01, 1.0)  | 最终学习率因子，表示为lr0的比例。控制训练期间学习率的降低程度  |
    | **momentum**        | float | (0.6, 0.98)  | SGD 动量因子。较高的值有助于保持一致的梯度方向，并可以加速收敛 |
    | **weight_decay**    | float | (0.0, 0.001) | L2 正则化因子，用于防止过拟合。值越大，正则化效果越强      |
    | **warmup_epochs**   | float | (0.0, 5.0)   | 线性学习率预热的 epoch 数。有助于防止早期训练不稳定     |
    | **warmup_momentum** | float | (0.0, 0.95)  | 预热阶段的初始动量。逐渐增加到最终动量值              |
    | **box**             | float | (0.02, 0.2)  | 总损失函数中的边界框损失权重。平衡框回归与分类           |
    | **cls**             | float | (0.2, 4.0)   | 分类损失在总损失函数中的权重。值越高，越强调正确分类的预测     |
    | **hsv_h**           | float | (0.0, 0.1)   | HSV 颜色空间中的随机色调增强范围。帮助模型泛化到各种颜色变化  |
    | **hsv_s**           | float | (0.0, 0.9)   | HSV 空间中的随机饱和度增强范围。模拟不同的光照条件       |
    | **hsv_v**           | float | (0.0, 0.9)   | 随机值（亮度）增强范围。帮助模型处理不同的曝光水平         |
    | **degrees**         | float | (0.0, 45.0)  | 最大旋转增强角度。帮助模型对对象方向保持不变            |
    | **translate**       | float | (0.0, 0.9)   | 最大平移增强，以图像尺寸的比例表示。提高对象位置的鲁棒性      |
    | **scale**           | float | (0.0, 0.9)   | 随机缩放增强范围。帮助模型检测不同尺寸的物体            |
    | **shear**           | float | (0.0, 10.0)  | 最大剪切增强角度。向训练图像添加类似透视的扭曲           |

- ##### 使用如下命令进行模型训练（指令提示会在数据划分后给出）：

  ```bash
  python train.py --data {yaml_path} --model yolo11m-obb.pt
  ```

  - 等待训练完成后找到训练结果保存目录：xxx/runs/obb

  - 找到内部带时间戳的实验名称的文件夹

    - 例如

      ```python
      sar_20251103_20572
      ```

  - 在其下找到weights文件夹，选择其中筛选后的xxx.pt进行下一步的使用。



#### 2️⃣ 导出pkl文件：

- **使用predict_new_pkl.py 文件来进行pkl的导出：**

- **在括号内修改填入上面weights文件夹中选择的模型文件地址：**

  ```python
  model = YOLO("path/to/best.pt")  # 加载模型
  ```

- **在括号内修改填入复赛测试集的图片的文件地址：**

  ```python
  image_dir = r"path/to/test_B_images/images"# 加载图片路径
  ```

- **路径修改完成后于命令行输入下述命令开始生成pkl文件：**

  ```bash
  python predict_new_pkl.py
  ```

- **运行完成后得到最后生成的  rsar_results.pkl。**

  ​

