import cv2
import os
import glob
import yaml

# Load class names from data.yaml
with open("data.yaml", "r") as f:
    data = yaml.safe_load(f)
class_names = data.get("names", [])

# Define paths
images_dir = os.path.join("test", "images")
labels_dir = os.path.join("test", "labels")

# Get list of images
image_files = glob.glob(os.path.join(images_dir, "*.jpg")) + glob.glob(os.path.join(images_dir, "*.png"))

if not image_files:
    print("No images found in the test folder.")
    exit()

print(f"Found {len(image_files)} images in test folder.")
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
    filename = os.path.basename(img_path)
    label_path = os.path.join(labels_dir, os.path.splitext(filename)[0] + ".txt")
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read {img_path}")
        current_idx += 1
        if current_idx >= len(image_files):
            break
        continue

    img_h, img_w = img.shape[:2]
    
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center, y_center, w, h = map(float, parts[1:5])
                    
                    # Convert YOLO format (normalized center) to absolute top-left/bottom-right
                    x1 = int((x_center - w / 2) * img_w)
                    y1 = int((y_center - h / 2) * img_h)
                    x2 = int((x_center + w / 2) * img_w)
                    y2 = int((y_center + h / 2) * img_h)
                    
                    color = colors.get(class_id, (255, 255, 255))
                    label = class_names[class_id] if class_id < len(class_names) else str(class_id)
                    
                    # Draw bounding box and label
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, label, (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    else:
        cv2.putText(img, "No annotations found", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Resize image to fit screen reasonably well
    display_img = cv2.resize(img, (1280, 720)) if img_w > 1280 else img
    
    cv2.imshow("Test Data Labels Viewer (Press 'q' to quit, 'd'/'a' to navigate)", display_img)
    
    key = cv2.waitKey(0) & 0xFF
    
    if key == ord('q') or key == 27:  # 'q' or ESC
        break
    elif key == ord('d') or key == 83: # 'd' or right arrow
        current_idx = (current_idx + 1) % len(image_files)
    elif key == ord('a') or key == 81: # 'a' or left arrow
        current_idx = (current_idx - 1) % len(image_files)

cv2.destroyAllWindows()
