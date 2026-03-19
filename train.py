import os
import argparse
import logging
from datetime import datetime
from ultralytics import YOLO


def parse_args():
    """增强型参数解析"""
    parser = argparse.ArgumentParser(description="SAR目标检测模型训练脚本 (优化版)")
    # ===== 核心参数 =====
    parser.add_argument("--model", type=str, default="yolo11m-obb.pt",
                        help="预训练模型路径（默认：yolo11m-obb.pt ）")
    parser.add_argument("--data", type=str, required=True,
                        help="数据集配置文件路径")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="输入图像尺寸（默认：640）")
    # ===== 训练优化参数 =====
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练轮数（默认：100）")
    parser.add_argument("--batch", type=int, default=-1,
                        help="批次大小（-1=自动调整，默认：-1）")
    parser.add_argument("--lr0", type=float, default=0.001,
                        help="初始学习率（默认：0.001）")
    parser.add_argument("--lrf", type=float, default=0.01,
                        help="最终学习率比例（默认：0.1）")

    # ===== 系统参数 =====
    parser.add_argument("--device", type=str, default="0",
                        help="训练设备（支持多GPU，如'0,1'）")
    parser.add_argument("--workers", type=int, default=8,
                        help="数据加载线程数（默认：8）")

    # ===== 实验管理 =====
    parser.add_argument("--project", type=str, default="runs/obb",
                        help="训练结果保存目录（默认：runs/obb）")
    parser.add_argument("--name", type=str,
                        default=f"sar_{datetime.now().strftime('%Y%m%d_%H%M')}",
                        help="实验名称（自动带时间戳）")
    parser.add_argument("--exist_ok", action="store_true",
                        help="允许覆盖已有实验目录")
    parser.add_argument("--resume", type=str, default="",
                        help="从检查点恢复训练（提供检查点路径）")

    return parser.parse_args()


def setup_logging(project, name):
    """配置日志系统"""
    log_dir = os.path.join(project, name)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "training.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()


def main():
    args = parse_args()
    logger = setup_logging(args.project, args.name)

    # ==== 安全校验 ====
    assert os.path.exists(args.model), f"预训练模型不存在：{args.model}"
    assert os.path.exists(args.data), f"数据集配置文件不存在：{args.data}"

    # ==== 自动配置 ====
    auto_config = {
        "batch": -1 if args.batch == -1 else args.batch,
        "workers": min(args.workers, os.cpu_count() // 2)
    }

    # === 核心训练配置 ===
    train_config = {
        "data": args.data,
        "epochs": args.epochs,
        "batch": 32,   #auto_config["batch"],
        "imgsz": 640,  # SAR图像通常需要较高分辨率
        "save_period": 10,  # 每10个epoch保存一次检查点
        "lr0": args.lr0,
        "lrf": args.lrf,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "amp": True,  # 混合精度训练
        "patience": 15,  # SAR目标检测可能需要更多耐心
        "save": True,
        "val": True,
        "plots": True,
        "verbose": True,
        "task": "obb",  # 明确指定OBB任务
        "single_cls": False,  # SAR通常多类别
        "resume": args.resume if args.resume else False, # 从检查点恢复
        # === 数据增强 - SAR优化 ===
        "mosaic": 0.4,  # mosaic概率
        ## OBB任务会自动处理全方位旋转
        "fliplr": 0.5,  # 保持水平翻转
        "flipud": 0.25,  # 保持垂直翻转
        "shear": 0.05,  # 降低剪切变换强度
        "translate": 0.1,  # 平移增强
        "scale": 0.5,  # 尺度变换

        # === SAR专用色彩增强（调整）===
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
        # === OBB专用参数 ===（特意修改要考察）
        "iou": 0.45,  # OBB任务初始IoU阈值
        # 针对不同训练阶段
        "conf": 0.15,
        "max_det": 300,  # SAR场景可能目标较多

        # === 优化器配置 ===
        "optimizer": "AdamW",  # SAR数据可能受益于AdamW
        "momentum": 0.9,

        "label_smoothing": 0.15,  # 标签平滑
        "close_mosaic": 10,  # 后期关闭mosaic
        "dropout": 0.25,
        "weight_decay":0.1,  #权重衰减
    }

    # ==== 设备优化 ====
    if "," in args.device:
        train_config["workers"] = min(16, int(os.cpu_count() / len(args.device.split(","))))

    logger.info(f"启动训练 | 设备: {args.device} | 模型: {args.model}")
    logger.info(f"训练配置: {train_config}")

    # ==== 加载并训练模型 ====
    model = YOLO(args.model)
    # 添加断点续训日志信息
    if args.resume:
        logger.info(f"从检查点恢复训练: {args.resume}")
    else:
        logger.info("开始新的训练")

    results = model.train(**train_config)

    # ==== 训练后分析 ====
    logger.info("\n==== 训练完成 ====")
    best_model = os.path.join(args.project, args.name, 'weights', 'best.pt')
    logger.info(f"最佳模型: {best_model}")

    # 自动验证最佳模型
    val_results = model.val(data=args.data, split='test')
    logger.info(f"测试集mAP50: {val_results.box.map50:.4f} | mAP50-95: {val_results.box.map:.4f}")


if __name__ == "__main__":
    main()