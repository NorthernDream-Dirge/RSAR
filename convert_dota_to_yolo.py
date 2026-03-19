import os
import glob
import shutil
from pathlib import Path


def convert_dota_to_yolo_obb(dota_label_path, yolo_label_path, img_width, img_height, class_names):
    """
    将DOTA格式标签转换为YOLO OBB格式
    """
    with open(dota_label_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    yolo_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 9:
            continue

        # 提取坐标和类别
        coords = [float(x) for x in parts[:8]]
        class_name = parts[8]

        # 获取类别ID
        if class_name in class_names:
            class_id = class_names.index(class_name)
        else:
            continue

        # 归一化坐标 (0-1)
        normalized_coords = []
        for i in range(0, 8, 2):
            normalized_coords.append(coords[i] / img_width)  # x
            normalized_coords.append(coords[i + 1] / img_height)  # y

        # 构建YOLO OBB格式
        yolo_line = f"{class_id} " + " ".join([f"{coord:.6f}" for coord in normalized_coords])
        yolo_lines.append(yolo_line)

    # 确保目标目录存在
    os.makedirs(os.path.dirname(yolo_label_path), exist_ok=True)

    # 保存YOLO格式标签
    with open(yolo_label_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(yolo_lines))


def copy_images(src_dir, dst_dir):
    """复制图像文件到新目录"""
    os.makedirs(dst_dir, exist_ok=True)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff']
    
    for ext in image_extensions:
        for img_path in glob.glob(os.path.join(src_dir, ext)):
            shutil.copy2(img_path, dst_dir)
            print(f"复制图像: {os.path.basename(img_path)}")


def copy_all_images(base_path, output_base):
    """复制所有图像文件到统一目录"""
    # 查找所有可能的图像子目录
    possible_dirs = [
        f"{base_path}/images",
        f"{base_path}/images/train", 
        f"{base_path}/images/val",
        f"{base_path}/train/images",
        f"{base_path}/val/images"
    ]
    
    for img_dir in possible_dirs:
        if os.path.exists(img_dir):
            print(f"从 {img_dir} 复制图像")
            copy_images(img_dir, f"{output_base}/images")
            break
    else:
        print(f"警告: 在 {base_path} 下未找到图像目录")


def process_all_labels(base_path, output_base, img_width, img_height, class_names):
    """处理所有标签文件"""
    # 查找所有可能的标签子目录
    possible_dirs = [
        f"{base_path}/labels",
        f"{base_path}/labels/train", 
        f"{base_path}/labels/val",
        f"{base_path}/train/labels",
        f"{base_path}/val/labels"
    ]
    
    label_files = []
    for label_dir in possible_dirs:
        if os.path.exists(label_dir):
            label_files.extend(glob.glob(f"{label_dir}/*.txt"))
    
    print(f"找到 {len(label_files)} 个标签文件")
    
    for dota_label in label_files:
        filename = os.path.basename(dota_label)
        yolo_label = f"{output_base}/labels/{filename}"
        convert_dota_to_yolo_obb(dota_label, yolo_label, img_width, img_height, class_names)
        print(f"转换标签: {filename}")


if __name__ == '__main__':
    # 类别列表 - 可以根据需要修改
    class_names = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']
    img_width, img_height = 256, 256

    # 使用相对路径
    script_dir = Path(__file__).parent
    base_path = script_dir / "datasets"  # 输入数据集路径
    output_base = script_dir / "yolo_obb_dataset"  # 输出到当前目录下的 yolo_obb_dataset 文件夹

    print(f"输入数据集路径: {base_path}")
    print(f"输出路径: {output_base}")

    # 检查输入路径是否存在
    if not base_path.exists():
        print(f"错误: 数据集路径不存在: {base_path}")
        exit(1)

    # 创建输出目录结构
    os.makedirs(f"{output_base}/images", exist_ok=True)
    os.makedirs(f"{output_base}/labels", exist_ok=True)

    # 处理所有标签文件（归一化）
    process_all_labels(base_path, output_base, img_width, img_height, class_names)

    # 复制所有图像到统一的images目录
    copy_all_images(base_path, output_base)

    # 创建数据配置文件
    dataset_config = f"""
# YOLO OBB 数据集配置
path: {output_base}
train: images
val: images

nc: {len(class_names)}
names: {class_names}
"""

    with open(f"{output_base}/dataset.yaml", 'w', encoding='utf-8') as f:
        f.write(dataset_config)

    print(f"\n完整的YOLO OBB数据集已创建在: {output_base}")
    print("标签归一化和图像复制完成！")