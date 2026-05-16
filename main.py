"""
YOLO Object Detection — CLI Entrypoint
=======================================

Usage:
    python main.py video  --input video.mp4 [--output result.mp4]
    python main.py image  --input photo.jpg  [--output results/]
    python main.py webcam [--camera 0]

Options are available for each subcommand. Use --help for details:
    python main.py video --help
"""

import argparse
import sys


def cmd_video(args):
    from app.pipelines.video import run
    run(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        use_tracker=not args.no_tracker,
        max_frames=args.max_frames,
        show_preview=args.preview,
    )


def cmd_image(args):
    from app.pipelines.image import run
    run(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
    )


def cmd_webcam(args):
    from app.pipelines.webcam import run
    run(
        camera_id=args.camera,
        model_path=args.model,
        use_tracker=not args.no_tracker,
    )


def main():
    parser = argparse.ArgumentParser(
        prog="YOLO Detector",
        description="End-to-end YOLO object detection on video, images, or webcam.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Pipeline mode")

    # ── VIDEO ───────────────────────────────────────────────────
    p_video = subparsers.add_parser("video", help="Detect objects in a video file")
    p_video.add_argument("--input", "-i", required=True, help="Input video path")
    p_video.add_argument("--output", "-o", default=None, help="Output video path")
    p_video.add_argument("--model", "-m", default=None, help="YOLO model weights")
    p_video.add_argument("--max-frames", type=int, default=None,
                         help="Process only N frames (for quick testing)")
    p_video.add_argument("--no-tracker", action="store_true",
                         help="Disable object tracking")
    p_video.add_argument("--preview", action="store_true",
                         help="Show live preview while processing")

    # ── IMAGE ───────────────────────────────────────────────────
    p_image = subparsers.add_parser("image", help="Detect objects in image(s)")
    p_image.add_argument("--input", "-i", required=True,
                         help="Image file or folder path")
    p_image.add_argument("--output", "-o", default=None,
                         help="Output directory for annotated images")
    p_image.add_argument("--model", "-m", default=None, help="YOLO model weights")

    # ── WEBCAM ──────────────────────────────────────────────────
    p_webcam = subparsers.add_parser("webcam", help="Real-time webcam detection")
    p_webcam.add_argument("--camera", "-c", type=int, default=0,
                          help="Camera device index (default: 0)")
    p_webcam.add_argument("--model", "-m", default=None, help="YOLO model weights")
    p_webcam.add_argument("--no-tracker", action="store_true",
                          help="Disable object tracking")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {"video": cmd_video, "image": cmd_image, "webcam": cmd_webcam}
    commands[args.command](args)


if __name__ == "__main__":
    main()
