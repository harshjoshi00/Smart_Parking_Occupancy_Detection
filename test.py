"""
Test the fine-tuned YOLO model on the test dataset and optionally on a video.
=============================================================================

Usage:
    python test.py                                          # Evaluate on test set
    python test.py --video path/to/video.mp4               # Run on a video
    python test.py --model runs/detect/parking_detector/weights/best.pt
"""

import argparse
import os
from ultralytics import YOLO


def evaluate_test_set(model_path, data_yaml="data.yaml"):
    """Run evaluation on the test split and print metrics."""
    print("=" * 60)
    print("  TEST SET EVALUATION")
    print("=" * 60)

    model = YOLO(model_path)
    results = model.val(data=data_yaml, split="test")

    print(f"\n{'=' * 60}")
    print(f"  RESULTS")
    print(f"{'=' * 60}")
    print(f"  mAP50:      {results.box.map50:.4f}")
    print(f"  mAP50-95:   {results.box.map:.4f}")
    print(f"  Precision:  {results.box.mp:.4f}")
    print(f"  Recall:     {results.box.mr:.4f}")

    # Per-class metrics
    names = results.names
    print(f"\n  Per-class AP50:")
    for i, ap in enumerate(results.box.ap50):
        print(f"    {names[i]:20s}  {ap:.4f}")
    print()

    return results


def run_on_video(model_path, video_path, output_path=None):
    """Run the fine-tuned model on a video using main.py pipeline."""
    if output_path is None:
        os.makedirs("output", exist_ok=True)
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join("output", f"{base}_finetuned.mp4")

    print(f"\n  Running fine-tuned model on video...")
    print(f"  Model:  {model_path}")
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_path}\n")

    from app.pipelines.video import run as run_video
    run_video(
        input_path=video_path,
        output_path=output_path,
        model_path=model_path,
        use_tracker=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test fine-tuned YOLO model")
    parser.add_argument("--model", "-m",
                        default="runs/detect/parking_detector26/weights/best.pt",
                        help="Fine-tuned model path")
    parser.add_argument("--data", "-d", default="data.yaml",
                        help="Dataset YAML config")
    parser.add_argument("--video", "-v", default=None,
                        help="Optional video path to run detection on")
    parser.add_argument("--output", "-o", default=None,
                        help="Output video path")
    args = parser.parse_args()

    # Always run test set evaluation
    evaluate_test_set(args.model, args.data)

    # Optionally run on video
    if args.video:
        run_on_video(args.model, args.video, args.output)
