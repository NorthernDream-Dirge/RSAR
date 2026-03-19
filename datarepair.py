import os
import random
import csv
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


# ========== 基本路径配置 ==========
PROJECT_ROOT = Path(__file__).resolve().parent  # 自动定位脚本所在目录
ILLEGAL_DIR = PROJECT_ROOT / "datasets_illegal"
REPAIRED_DIR = PROJECT_ROOT / "datasets_repaired"

IMAGES_DIR = ILLEGAL_DIR / "images"
LABELS_DIR = ILLEGAL_DIR / "labels"

REPAIRED_IMG_DIR = REPAIRED_DIR / "images"
REPAIRED_LABEL_DIR = REPAIRED_DIR / "labels"
VIS_DIR = REPAIRED_DIR / "visualization"
LOG_FILE = REPAIRED_DIR / "repair_log.csv"


# ========== 创建输出目录 ==========
for d in [REPAIRED_IMG_DIR, REPAIRED_LABEL_DIR, VIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ========== 辅助函数 ==========
def obb_to_rect_params(coords):
    """8坐标 → (cx, cy, w, h, angle_deg)"""
    pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), angle = rect
    return cx, cy, w, h, angle


def rect_params_to_obb(cx, cy, w, h, angle):
    """(cx, cy, w, h, angle_deg) → 8坐标"""
    rect = ((cx, cy), (w, h), angle)
    box = cv2.boxPoints(rect)
    return box.flatten().tolist()


# ========== 修复 OBB ==========
def repair_obb(coords, w_img, h_img):
    """
    修复单个OBB标签：保持矩形形状与角度，自动缩放使其在图像内部
    """
    cx, cy, w, h, angle = obb_to_rect_params(coords)

    # 计算当前矩形的4个角点
    def get_box(cx, cy, w, h, angle):
        rect = ((cx, cy), (w, h), angle)
        return cv2.boxPoints(rect)

    box = get_box(cx, cy, w, h, angle)

    # 若在图像范围内则不修复
    if np.all((box[:, 0] >= 0) & (box[:, 0] < w_img) &
              (box[:, 1] >= 0) & (box[:, 1] < h_img)):
        return box.flatten().tolist(), False

    # 缩放比率搜索（从1递减到0）
    scale = 1.0
    for s in np.linspace(1.0, 0.01, 200):
        scaled_box = get_box(cx, cy, w * s, h * s, angle)
        if np.all((scaled_box[:, 0] >= 0) & (scaled_box[:, 0] < w_img) &
                  (scaled_box[:, 1] >= 0) & (scaled_box[:, 1] < h_img)):
            scale = s
            break

    # 应用最终缩放
    new_box = get_box(cx, cy, w * scale, h * scale, angle)
    new_box[:, 0] = np.clip(new_box[:, 0], 0, w_img - 1)
    new_box[:, 1] = np.clip(new_box[:, 1], 0, h_img - 1)

    return new_box.flatten().tolist(), True


# ========== 修复单个标签文件 ==========
def process_label_file(label_path, img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return []

    h_img, w_img = img.shape[:2]
    repaired_data = []
    modified = False

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            coords = list(map(float, parts[:8]))
            cls = parts[8]
            diff = parts[9]

            new_coords, changed = repair_obb(coords, w_img, h_img)
            if changed:
                modified = True
            repaired_data.append((new_coords, cls, diff))

    if modified:
        out_label = REPAIRED_LABEL_DIR / label_path.name
        with open(out_label, "w", encoding="utf-8") as f:
            for coords, cls, diff in repaired_data:
                coord_str = " ".join(map(lambda x: f"{x:.1f}", coords))
                f.write(f"{coord_str} {cls} {diff}\n")

        out_img = REPAIRED_IMG_DIR / img_path.name
        if not out_img.exists():
            cv2.imwrite(str(out_img), img)

        return [label_path.name]

    return []


# ========== 可视化 ==========
def visualize_samples(repaired_labels, num_samples=100):
    samples = random.sample(repaired_labels, min(num_samples, len(repaired_labels)))
    for name in samples:
        img_path = REPAIRED_IMG_DIR / name.replace(".txt", ".png")
        if not img_path.exists():
            img_path = REPAIRED_IMG_DIR / name.replace(".txt", ".jpg")
        label_path = REPAIRED_LABEL_DIR / name

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 10:
                    continue
                coords = list(map(float, parts[:8]))
                cls = parts[8]
                pts = np.array(coords, dtype=np.int32).reshape(-1, 2)
                cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=1)
                cv2.putText(img, cls, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv2.imwrite(str(VIS_DIR / name.replace(".txt", "_vis.png")), img)


# ========== 主函数 ==========
def main():
    print(f"扫描非法数据目录：{ILLEGAL_DIR}")
    label_files = list(LABELS_DIR.glob("*.txt"))
    if not label_files:
        print("❌ 未找到标签文件。")
        return

    repaired_labels = []
    print(f"找到 {len(label_files)} 个标签文件，开始修复...")

    for label_path in tqdm(label_files):
        img_path_jpg = IMAGES_DIR / label_path.with_suffix(".jpg").name
        img_path_png = IMAGES_DIR / label_path.with_suffix(".png").name
        img_path = img_path_jpg if img_path_jpg.exists() else img_path_png
        if not img_path.exists():
            continue
        result = process_label_file(label_path, img_path)
        repaired_labels.extend(result)

    with open(LOG_FILE, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["filename"])
        for name in repaired_labels:
            writer.writerow([name])

    print(f"✔ 修复完成。\n输出目录: {REPAIRED_DIR}")
    print(f"日志文件: {LOG_FILE}")

    print("生成可视化样本（随机抽取 100 张）...")
    visualize_samples(repaired_labels)
    print(f"可视化样本位于: {VIS_DIR}")


if __name__ == "__main__":
    main()
