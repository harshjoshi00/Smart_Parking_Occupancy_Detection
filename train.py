"""
Fine-tune YOLO on a custom dataset.
===================================

Usage:
    python train.py                        # Default: yolo11x, 50 epochs
    python train.py --model yolov8n.pt     # Faster training with smaller model
    python train.py --epochs 100           # More epochs
    python train.py --resume               # Resume interrupted training

The fine-tuned model will be saved to: runs/detect/train/weights/best.pt
"""

import argparse
from ultralytics import YOLO


def train(
    model_path="yolo26m.pt",
    data_yaml="data.yaml",
    epochs=50,
    img_size=640,
    batch_size=16,
    patience=10,
    resume=False,
    name="parking_detector",
):
    """
    Fine-tune a YOLO model on the custom dataset.

    Args:
        model_path:  Pretrained model weights to start from.
        data_yaml:   Path to dataset YAML config.
        epochs:      Number of training epochs.
        img_size:    Training image size.
        batch_size:  Batch size (reduce if GPU OOM).
        patience:    Early stopping patience (epochs without improvement).
        resume:      Resume from last checkpoint.
        name:        Experiment name for the runs directory.
    """
    print("=" * 60)
    print("  YOLO FINE-TUNING")
    print("=" * 60)

    # Load pretrained model
    model = YOLO(model_path)

    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=patience,
        resume=resume,
        name=name,
        # ── Optimization ─────────────────────────────────
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        # ── Augmentation ─────────────────────────────────
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        # ── Output ───────────────────────────────────────
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
    )

    # Evaluate on validation set
    print("\n" + "=" * 60)
    print("  VALIDATION")
    print("=" * 60)
    val_results = model.val()

    # Print best model path
    best_model = f"runs/detect/{name}/weights/best.pt"
    print(f"\n{'=' * 60}")
    print(f"  TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Best model saved: {best_model}")
    print(f"\n  To use the fine-tuned model:")
    print(f"    python main.py video --input your_video.mp4 -m {best_model}")
    print(f"    python main.py image --input your_image.jpg -m {best_model}")
    print()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on custom dataset")
    parser.add_argument("--model", "-m", default="yolo26m.pt",
                        help="Pretrained model to fine-tune (default: yolo26m.pt)")
    parser.add_argument("--data", "-d", default="data.yaml",
                        help="Dataset YAML config (default: data.yaml)")
    parser.add_argument("--epochs", "-e", type=int, default=50,
                        help="Training epochs (default: 50)")
    parser.add_argument("--batch", "-b", type=int, default=16,
                        help="Batch size (default: 16, reduce if OOM)")
    parser.add_argument("--img-size", type=int, default=640,
                        help="Training image size (default: 640)")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience (default: 10)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    parser.add_argument("--name", default="parking_detector",
                        help="Experiment name (default: parking_detector)")
    args = parser.parse_args()

    train(
        model_path=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        img_size=args.img_size,
        batch_size=args.batch,
        patience=args.patience,
        resume=args.resume,
        name=args.name,
    )
