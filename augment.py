# augment_normalized_data.py
#!/usr/bin/env python3
"""
augment_normalized_data.py - 在归一化数据上进行增强
适配平级目录结构版本
"""

import os
import cv2
import numpy as np
import random
import shutil
import json
from collections import Counter

class NormalizedDataAugmentor:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.images_dir = os.path.join(dataset_path, 'images')
        self.labels_dir = os.path.join(dataset_path, 'labels')
        
        # 调试：检查目录结构
        print("🔍 检查数据集结构...")
        print(f"数据集路径: {dataset_path}")
        print(f"图像目录: {self.images_dir} (存在: {os.path.exists(self.images_dir)})")
        print(f"标签目录: {self.labels_dir} (存在: {os.path.exists(self.labels_dir)})")
        
        if os.path.exists(self.images_dir):
            image_files = [f for f in os.listdir(self.images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            print(f"找到图像文件: {len(image_files)} 个")
            if image_files:
                print(f"示例图像: {image_files[:3]}...")
        
        if os.path.exists(self.labels_dir):
            label_files = [f for f in os.listdir(self.labels_dir) if f.endswith('.txt')]
            print(f"找到标签文件: {len(label_files)} 个")
            if label_files:
                print(f"示例标签: {label_files[:3]}...")
                
                # 检查第一个标签文件内容
                first_label = os.path.join(self.labels_dir, label_files[0])
                if os.path.exists(first_label):
                    print(f"\n🔍 检查标签文件格式: {first_label}")
                    with open(first_label, 'r') as f:
                        content = f.read().strip()
                        lines = content.split('\n') if content else []
                        print(f"标签文件行数: {len(lines)}")
                        for i, line in enumerate(lines[:2]):  # 只显示前2行
                            print(f"  行 {i}: {line}")

        self.stats = {
            'original_counts': {},
            'augmented_counts': {},
            'augmentation_types_used': {}
        }

        self.class_names = {
            0: 'ship', 1: 'aircraft', 2: 'car', 
            3: 'tank', 4: 'bridge', 5: 'harbor'
        }

        # 针对归一化数据的增强管道
        self.augmentation_pipelines = {
            'brightness_contrast': self.create_brightness_contrast,
            'blur_noise': self.create_blur_noise,
            'color_jitter': self.create_color_jitter,
            'combined_light': self.create_combined_light,
        }

        self.target_counts = self.calculate_targets()

    def create_brightness_contrast(self):
        """亮度对比度增强"""
        import albumentations as A
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=0.2, 
                contrast_limit=0.2, 
                p=0.7
            ),
        ], p=0.6)

    def create_blur_noise(self):
        """模糊和噪声增强"""
        import albumentations as A
        return A.Compose([
            A.Blur(blur_limit=3, p=0.5),
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.5),
        ], p=0.5)

    def create_color_jitter(self):
        """色彩抖动增强"""
        import albumentations as A
        return A.Compose([
            A.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.0,  # SAR图像无色调变化
                p=0.6
            ),
        ], p=0.4)

    def create_combined_light(self):
        """轻度组合增强"""
        import albumentations as A
        return A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.Blur(blur_limit=2, p=0.3),
            A.GaussNoise(var_limit=(5.0, 15.0), p=0.3),
        ], p=0.5)

    def calculate_targets(self):
        """计算目标数量 - 适配平级目录"""
        current_stats = self.get_current_stats()
        total_count = sum(current_stats.values())
        
        print(f"\n📊 当前数据统计:")
        for class_id in range(6):
            count = current_stats.get(class_id, 0)
            print(f"  {self.class_names[class_id]}: {count}")
        print(f"  总目标数: {total_count}")
        
        # 如果数据量很小，设置合理的最小目标
        if total_count == 0:
            print("⚠️ 警告：未检测到任何目标！请检查标签文件格式")
            targets = {0: 100, 1: 50, 2: 40, 3: 30, 4: 20, 5: 20}
        elif total_count < 100:
            # 小数据集：适度增加
            multiplier = 5
            targets = {}
            for class_id in range(6):
                current = current_stats.get(class_id, 0)
                targets[class_id] = max(10, current * multiplier)
        else:
            # 大数据集：基于比例设定目标
            targets = {}
            for class_id in range(6):
                current = current_stats.get(class_id, 0)
                if current == 0:
                    targets[class_id] = 50  # 对于缺失类别设置最小目标
                else:
                    targets[class_id] = min(10000, current * 3)  # 最多增加到3倍
        
        print("\n🎯 目标数量设定:")
        for class_id, target in targets.items():
            current = current_stats.get(class_id, 0)
            if current > 0:
                ratio = target / current
                print(f"  {self.class_names[class_id]}: {current} → {target} (×{ratio:.1f})")
            else:
                print(f"  {self.class_names[class_id]}: {current} → {target} (新增)")
            
        return targets

    def get_current_stats(self):
        """获取当前统计 - 适配平级目录"""
        print("\n📊 统计当前数据分布...")
        class_stats = {class_id: 0 for class_id in range(6)}
        
        # 修复：直接使用labels目录
        if not os.path.exists(self.labels_dir):
            print(f"❌ 标签目录不存在: {self.labels_dir}")
            return class_stats
            
        label_files = [f for f in os.listdir(self.labels_dir) if f.endswith('.txt')]
        print(f"📁 找到 {len(label_files)} 个标签文件")
        
        if not label_files:
            print("⚠️ 没有找到标签文件！")
            return class_stats
        
        total_objects = 0
        for label_file in label_files:
            label_path = os.path.join(self.labels_dir, label_file)
            labels = self.read_normalized_labels(label_path)
            for class_id, _ in labels:
                class_stats[class_id] += 1
                total_objects += 1
        
        self.stats['original_counts'] = class_stats.copy()
        print(f"📦 总目标数量: {total_objects}")
        
        return class_stats

    def read_normalized_labels(self, label_path):
        """读取归一化标签（YOLO-OBB格式）"""
        labels = []
        if os.path.exists(label_path):
            try:
                with open(label_path, 'r') as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:  # 跳过空行
                            continue
                            
                        parts = line.split()
                        if len(parts) >= 9:
                            try:
                                class_id = int(parts[0])
                                coords = list(map(float, parts[1:9]))
                                labels.append((class_id, coords))
                            except ValueError as e:
                                print(f"⚠️ 标签格式错误 {label_path} 第{line_num}行: {e}")
                        else:
                            print(f"⚠️ 标签格式不完整 {label_path} 第{line_num}行: 只有{len(parts)}个字段")
            except Exception as e:
                print(f"❌ 读取标签文件失败 {label_path}: {e}")
        else:
            print(f"❌ 标签文件不存在: {label_path}")
            
        return labels

    def write_normalized_labels(self, label_path, labels):
        """写入归一化标签"""
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        with open(label_path, 'w') as f:
            for class_id, coords in labels:
                coords_str = ' '.join([f'{coord:.6f}' for coord in coords])
                f.write(f'{class_id} {coords_str}\n')

    def apply_augmentation(self, image, augmentation_type):
        """应用图像增强"""
        if augmentation_type in self.augmentation_pipelines:
            try:
                pipeline = self.augmentation_pipelines[augmentation_type]()
                augmented = pipeline(image=image)
                return augmented['image']
            except Exception as e:
                print(f"⚠️ 增强失败 {augmentation_type}: {e}")
                return image
        return image

    def augment_dataset(self, output_suffix='_augmented'):
        """增强整个数据集"""
        print("\n🧠 开始在归一化数据上进行增强...")
        
        output_path = f"{self.dataset_path}{output_suffix}"
        
        # 创建输出目录 - 保持平级结构
        os.makedirs(os.path.join(output_path, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'labels'), exist_ok=True)
        
        print("📋 复制原始数据集...")
        self.copy_original_data(output_path)
        
        current_stats = self.get_current_stats()
        augmentation_types = list(self.augmentation_pipelines.keys())
        
        # 对所有类别进行增强
        for class_id in range(6):
            current_count = current_stats.get(class_id, 0)
            target_count = self.target_counts[class_id]
            
            if current_count >= target_count:
                print(f"✅ {self.class_names[class_id]} 已达到目标数量，跳过增强")
                continue
                
            needed_count = target_count - current_count
            print(f"\n🎯 增强类别: {self.class_names[class_id]}")
            print(f"   当前: {current_count}, 目标: {target_count}, 需要: {needed_count}")
            
            self.augment_single_class(
                class_id, needed_count, augmentation_types, output_path, current_count
            )
        
        self.generate_augmentation_report(output_path)
        self.create_augmented_dataset_yaml(output_path)

    def augment_single_class(self, class_id, needed_count, augmentation_types, output_path, original_count):
        """增强单个类别"""
        output_images_dir = os.path.join(output_path, 'images')
        output_labels_dir = os.path.join(output_path, 'labels')
        
        # 找到包含目标类别的图像
        target_images = []
        image_files = [f for f in os.listdir(self.images_dir) 
                      if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        print(f"🔍 扫描 {len(image_files)} 张图像寻找类别 {class_id}...")
        
        for img_file in image_files:
            label_file = img_file.rsplit('.', 1)[0] + '.txt'
            label_path = os.path.join(self.labels_dir, label_file)
            
            if not os.path.exists(label_path):
                continue
                
            labels = self.read_normalized_labels(label_path)
            for lbl_class_id, _ in labels:
                if lbl_class_id == class_id:
                    target_images.append((img_file, label_file, labels))
                    break
        
        if not target_images:
            print(f"  ⚠️ 在数据集中未找到 {self.class_names[class_id]} 类别的图像")
            return
        
        print(f"  📁 找到 {len(target_images)} 张包含目标类别的图像")
        
        if needed_count <= 0:
            print(f"  ⚠️ 不需要增强，跳过")
            return
            
        # 计算每张图像需要增强的次数
        augment_per_image = max(1, needed_count // len(target_images))
        print(f"  🔄 每张图像增强约 {augment_per_image} 次")
        
        augmented_count = 0
        random.shuffle(target_images)
        
        for img_idx, (img_file, label_file, labels) in enumerate(target_images):
            if augmented_count >= needed_count:
                break
                
            src_img_path = os.path.join(self.images_dir, img_file)
            image = cv2.imread(src_img_path)
            if image is None:
                print(f"  ⚠️ 无法读取图像: {src_img_path}")
                continue
                
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 为每张图像生成多个增强版本
            for aug_idx in range(augment_per_image):
                if augmented_count >= needed_count:
                    break
                    
                try:
                    # 随机选择增强类型
                    aug_type = random.choice(augmentation_types)
                    
                    # 应用图像增强
                    augmented_image = self.apply_augmentation(image_rgb, aug_type)
                    
                    # 生成新的文件名
                    base_name = img_file.rsplit('.', 1)[0]
                    new_img_name = f"{base_name}_cls{class_id}_aug{augmented_count:05d}.jpg"
                    new_label_name = f"{base_name}_cls{class_id}_aug{augmented_count:05d}.txt"
                    
                    # 保存增强后的图像（转换回BGR）
                    aug_img_bgr = cv2.cvtColor(augmented_image, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(output_images_dir, new_img_name), aug_img_bgr)
                    
                    # 保存标签（使用原始归一化标签）
                    self.write_normalized_labels(os.path.join(output_labels_dir, new_label_name), labels)
                    
                    # 更新统计
                    if aug_type not in self.stats['augmentation_types_used']:
                        self.stats['augmentation_types_used'][aug_type] = 0
                    self.stats['augmentation_types_used'][aug_type] += 1
                    
                    augmented_count += 1
                    
                    if augmented_count % 10 == 0:
                        print(f"  ✅ 已增强 {augmented_count}/{needed_count}")
                        
                except Exception as e:
                    print(f"  ⚠️ 增强失败 {img_file}: {e}")
                    continue
            
            if (img_idx + 1) % 10 == 0:
                print(f"  📈 处理进度: {img_idx + 1}/{len(target_images)}")
        
        # 更新该类别的增强后数量
        if class_id not in self.stats['augmented_counts']:
            self.stats['augmented_counts'][class_id] = original_count
        self.stats['augmented_counts'][class_id] += augmented_count
        
        print(f"  🎉 {self.class_names[class_id]} 增强完成: +{augmented_count}")

    def copy_original_data(self, output_path):
        """复制原始数据 - 适配平级目录"""
        output_images_dir = os.path.join(output_path, 'images')
        output_labels_dir = os.path.join(output_path, 'labels')
        
        print(f"📂 复制图像文件...")
        copied_images = 0
        for img_file in os.listdir(self.images_dir):
            if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
                src_img = os.path.join(self.images_dir, img_file)
                dst_img = os.path.join(output_images_dir, img_file)
                if not os.path.exists(dst_img):
                    shutil.copy2(src_img, dst_img)
                    copied_images += 1
        
        print(f"📂 复制标签文件...")
        copied_labels = 0
        for label_file in os.listdir(self.labels_dir):
            if label_file.endswith('.txt'):
                src_label = os.path.join(self.labels_dir, label_file)
                dst_label = os.path.join(output_labels_dir, label_file)
                if not os.path.exists(dst_label):
                    shutil.copy2(src_label, dst_label)
                    copied_labels += 1
        
        print(f"✅ 已复制 {copied_images} 张图像和 {copied_labels} 个标签到 {output_path}")

    def create_augmented_dataset_yaml(self, output_path):
        """创建增强后数据集的YAML配置文件"""
        yaml_content = f"""# YOLO-OBB 数据集配置文件 (增强版)
# 生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# 基于归一化数据增强

path: {os.path.abspath(output_path)}
train: images
val: images  # 注意：平级结构，训练验证使用相同数据

nc: 6
names: ['ship', 'aircraft', 'car', 'tank', 'bridge', 'harbor']
"""
        
        yaml_path = os.path.join(output_path, 'dataset.yaml')
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        
        print(f"📄 增强数据集配置文件: {yaml_path}")

    def generate_augmentation_report(self, output_path):
        """生成增强报告"""
        report = {
            'augmentation_statistics': self.stats,
            'augmentation_pipelines_used': list(self.augmentation_pipelines.keys()),
            'target_distribution': self.target_counts,
            'source_dataset': self.dataset_path
        }
        
        report_path = os.path.join(output_path, 'augmentation_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📊 增强报告已生成: {report_path}")
        
        # 打印简要报告
        print("\n" + "="*50)
        print("🎯 增强完成报告")
        print("="*50)
        for class_id in range(6):
            original = self.stats['original_counts'].get(class_id, 0)
            augmented = self.stats['augmented_counts'].get(class_id, original)
            target = self.target_counts[class_id]
            status = "✅" if augmented >= target else "⚠️"
            print(f"{status} {self.class_names[class_id]:<10} | 原始: {original:>5} | 增强后: {augmented:>5} | 目标: {target:>5}")

def main():
    """主函数"""
    print("🚀 归一化数据增强工具 - 平级目录适配版")
    print("=" * 50)
    print("注意: 此脚本适配平级目录结构的YOLO-OBB数据")
    print("=" * 50)
    
    # 使用转换后的归一化数据集
    dataset_path = "yolo_obb_dataset"
    
    if not os.path.exists(dataset_path):
        print(f"❌ 归一化数据集不存在: {dataset_path}")
        print("请先运行: python convert_dota_to_yolo.py")
        return
    
    augmenter = NormalizedDataAugmentor(dataset_path)
    augmenter.augment_dataset()

if __name__ == "__main__":
    main()