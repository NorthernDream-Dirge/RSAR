import os
import shutil
import random
from sklearn.model_selection import train_test_split
import yaml

def split_7_2_from_existing():
    """
    从现有的yolo_obb_dataset_augmented结构创建7:2划分
    适配平级目录结构:
    yolo_obb_dataset_augmented/
    ├── images/
    └── labels/
    """
    
    # 配置路径
    base_path = "/home/vipuser/RSAR"
    augmented_base = os.path.join(base_path, "yolo_obb_dataset_augmented")
    
    # 现有数据路径 - 平级结构
    existing_images_dir = os.path.join(augmented_base, "images")
    existing_labels_dir = os.path.join(augmented_base, "labels")
    
    # 输出目录
    output_dir = os.path.join(base_path, "7_2_split")
    train_images_dir = os.path.join(output_dir, "train/images")
    train_labels_dir = os.path.join(output_dir, "train/labels")
    val_images_dir = os.path.join(output_dir, "val/images")
    val_labels_dir = os.path.join(output_dir, "val/labels")
    
    # 创建输出目录
    os.makedirs(train_images_dir, exist_ok=True)
    os.makedirs(train_labels_dir, exist_ok=True)
    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)
    
    # 检查现有数据
    print("🔍 检查现有数据...")
    
    # 获取所有图像文件
    all_images = [f for f in os.listdir(existing_images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tif', '.bmp'))]
    
    print(f"总图像数量: {len(all_images)} 张")
    
    if len(all_images) == 0:
        print("❌ 错误: 没有找到图像文件!")
        return None, None, None
    
    # 验证标签文件存在
    valid_images = []
    for img_file in all_images:
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(existing_labels_dir, label_file)
        
        if os.path.exists(label_path):
            valid_images.append(img_file)
        else:
            print(f"⚠️ 警告: 找不到标签文件 {label_file}")
    
    print(f"有效图像-标签对数量: {len(valid_images)}")
    
    if len(valid_images) == 0:
        print("❌ 错误: 没有找到有效的图像-标签对!")
        return None, None, None
    
    # 7:2划分
    train_images, val_images = train_test_split(
        valid_images, 
        test_size=0.2,  # 20%验证集
        random_state=42,
        shuffle=True
    )
    
    print(f"\n📊 划分结果:")
    print(f"训练集: {len(train_images)} 张图像")
    print(f"验证集: {len(val_images)} 张图像")
    print(f"训练集比例: {len(train_images)/len(valid_images):.2%}")
    print(f"验证集比例: {len(val_images)/len(valid_images):.2%}")
    
    # 复制训练集文件
    print("\n📁 复制训练集文件...")
    for i, img_file in enumerate(train_images):
        if i % 100 == 0:
            print(f"进度: {i}/{len(train_images)}")
        
        # 复制图像
        src_img = os.path.join(existing_images_dir, img_file)
        dst_img = os.path.join(train_images_dir, img_file)
        shutil.copy2(src_img, dst_img)
        
        # 复制标签
        label_file = os.path.splitext(img_file)[0] + '.txt'
        src_label = os.path.join(existing_labels_dir, label_file)
        dst_label = os.path.join(train_labels_dir, label_file)
        shutil.copy2(src_label, dst_label)
    
    # 复制验证集文件
    print("📁 复制验证集文件...")
    for i, img_file in enumerate(val_images):
        if i % 100 == 0:
            print(f"进度: {i}/{len(val_images)}")
        
        # 复制图像
        src_img = os.path.join(existing_images_dir, img_file)
        dst_img = os.path.join(val_images_dir, img_file)
        shutil.copy2(src_img, dst_img)
        
        # 复制标签
        label_file = os.path.splitext(img_file)[0] + '.txt'
        src_label = os.path.join(existing_labels_dir, label_file)
        dst_label = os.path.join(val_labels_dir, label_file)
        shutil.copy2(src_label, dst_label)
    
    print("✅ 文件复制完成!")
    
    return train_images, val_images, output_dir

def create_yaml_config(output_dir):
    """创建YOLO数据配置文件"""
    config = {
        'path': os.path.dirname(output_dir),  # 项目根路径
        'train': '7_2_split/train',  # 训练集相对路径
        'val': '7_2_split/val',      # 验证集相对路径
        
        # 根据你的实际类别修改
        'nc': 6,  # 类别数
        'names': ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor'],  # 类别名称
        
        # OBB任务配置
        'task': 'obb'
    }
    
    yaml_path = os.path.join(os.path.dirname(output_dir), '7_2_split.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print(f"✅ YAML配置文件已创建: {yaml_path}")
    return yaml_path

def verify_split(output_dir):
    """验证划分结果"""
    train_images_dir = os.path.join(output_dir, "train/images")
    val_images_dir = os.path.join(output_dir, "val/images")
    train_labels_dir = os.path.join(output_dir, "train/labels")
    val_labels_dir = os.path.join(output_dir, "val/labels")
    
    train_images = [f for f in os.listdir(train_images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tif', '.bmp'))]
    val_images = [f for f in os.listdir(val_images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.tif', '.bmp'))]
    train_labels = [f for f in os.listdir(train_labels_dir) if f.endswith('.txt')]
    val_labels = [f for f in os.listdir(val_labels_dir) if f.endswith('.txt')]
    
    print(f"\n🔍 验证结果:")
    print(f"训练集图像: {len(train_images)} 张")
    print(f"训练集标签: {len(train_labels)} 个")
    print(f"验证集图像: {len(val_images)} 张") 
    print(f"验证集标签: {len(val_labels)} 个")
    
    # 检查图像和标签是否匹配
    train_image_names = {os.path.splitext(f)[0] for f in train_images}
    train_label_names = {os.path.splitext(f)[0] for f in train_labels}
    val_image_names = {os.path.splitext(f)[0] for f in val_images}
    val_label_names = {os.path.splitext(f)[0] for f in val_labels}
    
    train_mismatch = train_image_names.symmetric_difference(train_label_names)
    val_mismatch = val_image_names.symmetric_difference(val_label_names)
    
    if train_mismatch:
        print(f"⚠️ 训练集图像-标签不匹配: {len(train_mismatch)} 个")
    else:
        print("✅ 训练集图像-标签完全匹配")
        
    if val_mismatch:
        print(f"⚠️ 验证集图像-标签不匹配: {len(val_mismatch)} 个")
    else:
        print("✅ 验证集图像-标签完全匹配")
    
    total_images = len(train_images) + len(val_images)
    print(f"总计: {total_images} 张")
    print(f"划分比例: {len(train_images)/total_images:.1%} : {len(val_images)/total_images:.1%}")

def analyze_class_distribution(output_dir):
    """分析类别分布"""
    print("\n📊 分析类别分布...")
    
    for split in ['train', 'val']:
        labels_dir = os.path.join(output_dir, split, 'labels')
        class_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        class_names = ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']
        
        label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
        
        for label_file in label_files:
            label_path = os.path.join(labels_dir, label_file)
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 9:
                        class_id = int(parts[0])
                        if class_id in class_counts:
                            class_counts[class_id] += 1
        
        print(f"\n{split.upper()} 集类别分布:")
        total_objects = sum(class_counts.values())
        for class_id, count in class_counts.items():
            percentage = count / total_objects * 100 if total_objects > 0 else 0
            print(f"  {class_names[class_id]}: {count} ({percentage:.1f}%)")

if __name__ == "__main__":
    print("🚀 从现有结构创建7:2划分...")
    print("使用: yolo_obb_dataset_augmented/ 中的数据进行重新划分")
    print("适配平级目录结构")
    
    # 执行划分
    train_imgs, val_imgs, output_dir = split_7_2_from_existing()
    
    if train_imgs is not None:
        # 创建配置文件
        yaml_path = create_yaml_config(output_dir)
        
        # 验证结果
        verify_split(output_dir)
        
        # 分析类别分布
        analyze_class_distribution(output_dir)
        
        print(f"\n🎉 7:2划分完成!")
        print(f"📂 输出目录: {output_dir}")
        print(f"⚙️ 配置文件: {yaml_path}")
        print(f"\n📋 立即开始训练命令:")
        print(f"python train.py --data {yaml_path} --model yolo11m-obb.pt --batch 32 --epochs 50 --device 0")
    else:
        print("❌ 划分失败，请检查数据路径!")