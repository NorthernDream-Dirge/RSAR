import os
import shutil
import cv2
import numpy as np
from pathlib import Path


class OBBDataCleaner:
    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.images_dir = self.project_root / "datasets" / "images"
        self.labels_dir = self.project_root / "datasets" / "labels"

        # 创建合法和非法数据目录
        self.legal_dir = self.project_root / "datasets_legal"
        self.illegal_dir = self.project_root / "datasets_illegal"

        # 创建子目录结构
        for base_dir in [self.legal_dir, self.illegal_dir]:
            (base_dir / "images").mkdir(parents=True, exist_ok=True)
            (base_dir / "labels").mkdir(parents=True, exist_ok=True)

        # 用于记录错误类型统计
        self.error_stats = {
            "negative_coords": 0,
            "out_of_bounds": 0,
            "invalid_polygon": 0,
            "format_error": 0,
            "missing_image": 0,
            "image_read_error": 0
        }

    def parse_obb_line(self, line):
        """解析OBB标签行"""
        parts = line.strip().split()
        if len(parts) < 9:  # 至少需要8个坐标+1个类别
            return None, None, "format_error"

        try:
            # 提取坐标点 (x1, y1, x2, y2, x3, y3, x4, y4)
            coords = list(map(float, parts[:8]))
            class_name = parts[8] if len(parts) > 8 else "unknown"
            return coords, class_name, None
        except ValueError:
            return None, None, "format_error"

    def validate_obb(self, coords, img_width, img_height):
        """验证OBB坐标是否合法"""
        if coords is None:
            return False, "format_error"

        # 检查坐标数量
        if len(coords) != 8:
            return False, "format_error"

        # 检查是否有负坐标
        if any(coord < 0 for coord in coords):
            return False, "negative_coords"

        # 将坐标转换为点对
        points = [(coords[i], coords[i + 1]) for i in range(0, 8, 2)]

        # 检查是否超出图像边界
        for x, y in points:
            if x > img_width or y > img_height:
                return False, "out_of_bounds"

        return True, None


    def get_image_size(self, image_path):
        """获取图像尺寸"""
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return None, None, "image_read_error"
            height, width = img.shape[:2]
            return width, height, None
        except Exception as e:
            print(f"读取图像失败 {image_path}: {e}")
            return None, None, "image_read_error"

    def clean_dataset(self):
        """清洗数据集，分离合法和非法数据"""
        legal_count = 0
        illegal_count = 0

        # 获取所有标签文件
        label_files = list(self.labels_dir.glob("*.txt"))
        print(f"找到 {len(label_files)} 个标签文件")

        for label_file in label_files:
            # 查找对应的图像文件
            image_name = label_file.stem
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
            image_path = None

            for ext in image_extensions:
                potential_path = self.images_dir / f"{image_name}{ext}"
                if potential_path.exists():
                    image_path = potential_path
                    break

            if image_path is None:
                print(f"警告: 未找到 {image_name} 对应的图像文件")
                self.error_stats["missing_image"] += 1
                illegal_count += 1
                self._move_to_illegal(label_file, None, "missing_image")
                continue

            # 获取图像尺寸
            img_width, img_height, error_type = self.get_image_size(image_path)
            if img_width is None:
                print(f"警告: 无法读取图像尺寸 {image_path}")
                self.error_stats[error_type] += 1
                illegal_count += 1
                self._move_to_illegal(label_file, image_path, error_type)
                continue

            # 读取并验证标签
            is_legal = True
            valid_objects = []
            error_reason = None

            try:
                with open(label_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()

                if not lines:  # 空文件
                    is_legal = False
                    error_reason = "format_error"
                else:
                    for line_num, line in enumerate(lines, 1):
                        coords, class_name, parse_error = self.parse_obb_line(line)
                        if parse_error:
                            print(f"解析错误: {label_file.name} 第{line_num}行 - {line.strip()}")
                            is_legal = False
                            error_reason = parse_error
                            break

                        is_valid, validation_error = self.validate_obb(coords, img_width, img_height)
                        if not is_valid:
                            print(f"非法OBB: {label_file.name} 第{line_num}行 - {line.strip()}")
                            is_legal = False
                            error_reason = validation_error
                            break
                        else:
                            valid_objects.append((coords, class_name))

            except Exception as e:
                print(f"读取标签文件失败 {label_file}: {e}")
                is_legal = False
                error_reason = "format_error"

            # 根据验证结果移动文件
            if is_legal and valid_objects:
                self._move_to_legal(label_file, image_path, valid_objects)
                legal_count += 1
            else:
                self.error_stats[error_reason] += 1
                self._move_to_illegal(label_file, image_path, error_reason)
                illegal_count += 1

        # 打印统计结果
        print(f"\n清洗完成!")
        print(f"合法数据: {legal_count} 个样本")
        print(f"非法数据: {illegal_count} 个样本")
        print(f"合法数据路径: {self.legal_dir}")
        print(f"非法数据路径: {self.illegal_dir}")

        # 打印错误类型统计
        self.print_error_statistics()

    def _move_to_legal(self, label_file, image_path, valid_objects):
        """移动合法数据到合法目录"""
        # 复制图像文件
        if image_path:
            shutil.copy2(image_path, self.legal_dir / "images" / image_path.name)

        # 创建合法的标签文件
        legal_label_path = self.legal_dir / "labels" / label_file.name
        with open(legal_label_path, 'w', encoding='utf-8') as f:
            for coords, class_name in valid_objects:
                coords_str = " ".join(f"{coord}" for coord in coords)
                f.write(f"{coords_str} {class_name}\n")

    def _move_to_illegal(self, label_file, image_path, error_reason):
        """移动非法数据到非法目录"""
        # 复制标签文件
        shutil.copy2(label_file, self.illegal_dir / "labels" / label_file.name)

        # 复制图像文件
        if image_path and image_path.exists():
            shutil.copy2(image_path, self.illegal_dir / "images" / image_path.name)

        # 记录错误原因到单独的文件
        error_log_path = self.illegal_dir / "error_log.txt"
        with open(error_log_path, 'a', encoding='utf-8') as f:
            f.write(f"{label_file.name}: {error_reason}\n")

    # ========== 额外功能：错误类型分析 ==========
    def print_error_statistics(self):
        """打印错误类型统计信息"""
        print("\n" + "=" * 50)
        print("错误类型统计:")
        print("=" * 50)

        total_errors = sum(self.error_stats.values())
        if total_errors == 0:
            print("没有发现错误数据")
            return

        for error_type, count in self.error_stats.items():
            if count > 0:
                percentage = (count / total_errors) * 100
                print(f"  {self._get_error_description(error_type)}: {count} 个 ({percentage:.1f}%)")

    def _get_error_description(self, error_type):
        """获取错误类型的描述"""
        descriptions = {
            "negative_coords": "坐标值为负数",
            "out_of_bounds": "坐标超出图像边界",
            "invalid_polygon": "无效的多边形（面积太小）",
            "format_error": "标签格式错误",
            "missing_image": "对应的图像文件缺失",
            "image_read_error": "图像文件读取失败"
        }
        return descriptions.get(error_type, error_type)

    def analyze_illegal_samples(self):
        """详细分析非法样本"""
        illegal_labels_dir = self.illegal_dir / "labels"

        if not illegal_labels_dir.exists():
            print("没有非法数据可分析")
            return

        print("\n" + "=" * 50)
        print("非法样本详细分析:")
        print("=" * 50)

        illegal_files = list(illegal_labels_dir.glob("*.txt"))
        print(f"总共 {len(illegal_files)} 个非法样本文件")

        # 读取错误日志
        error_log_path = self.illegal_dir / "error_log.txt"
        error_reasons = {}
        if error_log_path.exists():
            with open(error_log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    filename, reason = line.strip().split(": ")
                    error_reasons[filename] = reason

        # 分析每个非法文件
        for label_file in illegal_files:
            if label_file.name in error_reasons:
                reason = error_reasons[label_file.name]
                print(f"\n文件: {label_file.name}")
                print(f"错误类型: {self._get_error_description(reason)}")

                # 如果是坐标问题，显示具体坐标
                if reason in ["negative_coords", "out_of_bounds", "invalid_polygon"]:
                    try:
                        with open(label_file, 'r', encoding='utf-8') as f:
                            lines = f.readlines()
                            if lines:
                                print(f"问题行: {lines[0].strip()}")
                    except:
                        print("无法读取标签文件内容")

    def generate_cleaning_report(self):
        """生成清洗报告"""
        report_path = self.project_root / "data_cleaning_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("数据清洗报告\n")
            f.write("=" * 50 + "\n\n")

            # 基本统计
            legal_count = len(list((self.legal_dir / "labels").glob("*.txt")))
            illegal_count = len(list((self.illegal_dir / "labels").glob("*.txt")))
            original_count = len(list(self.labels_dir.glob("*.txt")))

            f.write(f"原始数据量: {original_count}\n")
            f.write(f"合法数据量: {legal_count}\n")
            f.write(f"非法数据量: {illegal_count}\n")
            f.write(f"保留比例: {legal_count / max(1, original_count) * 100:.1f}%\n\n")

            # 错误类型统计
            f.write("错误类型分布:\n")
            total_errors = sum(self.error_stats.values())
            for error_type, count in self.error_stats.items():
                if count > 0:
                    percentage = (count / total_errors) * 100
                    f.write(f"  {self._get_error_description(error_type)}: {count} ({percentage:.1f}%)\n")

        print(f"\n清洗报告已生成: {report_path}")


def main():
    # 设置项目根目录路径
    project_root = "/home/vipuser/rsar/SAR_OBB_Project"  # 修改为您的实际路径

    # 创建清洗器并执行清洗
    cleaner = OBBDataCleaner(project_root)
    cleaner.clean_dataset()

    # 运行额外功能
    cleaner.analyze_illegal_samples()
    cleaner.generate_cleaning_report()


if __name__ == "__main__":
    main()