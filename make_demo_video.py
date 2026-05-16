"""Create a demo video from detected output images."""
import cv2
import os
import glob
import sys

input_dir = sys.argv[1] if len(sys.argv) > 1 else "output_test"
output_path = sys.argv[2] if len(sys.argv) > 2 else "demo_detection.mp4"
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 5

images = sorted(glob.glob(os.path.join(input_dir, "*.jpg")))
if not images:
    images = sorted(glob.glob(os.path.join(input_dir, "*.png")))

if not images:
    print(f"No images found in {input_dir}")
    sys.exit(1)

# Use first 100 images for a quick demo
images = images[:100]

# Read first image to get dimensions
frame = cv2.imread(images[0])
h, w = frame.shape[:2]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

print(f"Creating demo video: {output_path}")
print(f"  {len(images)} frames @ {fps} FPS → {len(images)/fps:.1f}s")

for i, path in enumerate(images):
    frame = cv2.imread(path)
    if frame is not None:
        # Resize if needed to match first frame
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)
    print(f"  [{i+1}/{len(images)}]", end="\r")

writer.release()
print(f"\n✅ Demo video saved: {output_path} ({os.path.getsize(output_path)/1024/1024:.1f} MB)")
