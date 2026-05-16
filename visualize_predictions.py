import cv2
import os
import glob
from ultralytics import YOLO

# Load your fine-tuned model
model_path = r"runs\detect\parking_detector26\weights\best.pt"
print(f"Loading model: {model_path}")
try:
    model = YOLO(model_path)
except Exception as e:
    print(f"Failed to load model from {model_path}. Error: {e}")
    exit(1)

# Define paths
images_dir = os.path.join("test", "images")

# Get list of images
image_files = glob.glob(os.path.join(images_dir, "*.jpg")) + glob.glob(os.path.join(images_dir, "*.png"))

if not image_files:
    print("No images found in the test folder.")
    exit()

print(f"Found {len(image_files)} images in test/images.")
print("Press 'd' or 'Right Arrow' to go to next image.")
print("Press 'a' or 'Left Arrow' to go to previous image.")
print("Press 'q' or 'ESC' to quit.")

colors = {
    0: (0, 255, 0),    # space-empty : Green
    1: (0, 0, 255)     # space-occupied : Red
}

current_idx = 0

while True:
    img_path = image_files[current_idx]
    
    img = cv2.imread(img_path)
    if img is None:
        current_idx += 1
        if current_idx >= len(image_files):
            break
        continue

    # Run YOLO detection
    results = model(img, verbose=False, conf=0.25)
    
    # Draw predictions
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            
            color = colors.get(cls_id, (255, 255, 0))
            label = f"{cls_name} {conf:.2f}"
            
            # Draw bounding box and label
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    img_h, img_w = img.shape[:2]
    # Resize image to fit screen reasonably well
    display_img = cv2.resize(img, (1280, 720)) if img_w > 1280 else img
    
    cv2.imshow("Fine-tuned Model Predictions (Press 'q' to quit, 'd'/'a' to navigate)", display_img)
    
    key = cv2.waitKey(0) & 0xFF
    
    if key == ord('q') or key == 27:  # 'q' or ESC
        break
    elif key == ord('d') or key == 83: # 'd' or right arrow
        current_idx = (current_idx + 1) % len(image_files)
    elif key == ord('a') or key == 81: # 'a' or left arrow
        current_idx = (current_idx - 1) % len(image_files)

cv2.destroyAllWindows()
