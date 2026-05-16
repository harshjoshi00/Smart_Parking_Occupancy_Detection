import streamlit as st
import cv2
import tempfile
import time
import os
from app.tracker import CentroidTracker
from app.detector import YOLODetector
from app.visualizer import Visualizer
from app.parking import ParkingManager
from app import config

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YOLO Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🚗 YOLO Parking & Traffic Dashboard")
st.markdown("---")

# ── SIDEBAR CONTROLS ──────────────────────────────────────────────────────────
st.sidebar.header("Model Settings")

# Model Selection
model_options = ["yolov8m.pt", "yolo26m.pt", "yolo11x.pt", config.FINETUNED_MODEL_PATH]
selected_model = st.sidebar.selectbox("Select Model", model_options, index=3)

# Accuracy Tuning
st.sidebar.subheader("Accuracy Tuning")
conf_thres = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
iou_thres = st.sidebar.slider("IoU Threshold", 0.0, 1.0, 0.45, 0.05)

# Tiling
enable_tiling = st.sidebar.checkbox("Enable Tiled Inference", value=True, help="Better for small objects (slower)")

# ── MAIN CONTENT ──────────────────────────────────────────────────────────────

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Upload Video/Image")
    uploaded_file = st.file_uploader("Choose a file...", type=["mp4", "avi", "mov", "jpg", "png"])

if uploaded_file is not None:
    # Save uploaded file to temp
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    path = tfile.name

    # Determine file type
    is_video = uploaded_file.name.lower().endswith(('.mp4', '.avi', '.mov'))
    
    # ── processing ────────────────────────────────────────────────────────────
    
    if st.button("Run Detection"):
        st.write("Initializing model...")
        
        # Init Detector with sidebar settings
        detector = YOLODetector(
            model_path=selected_model,
            conf=conf_thres,
            iou=iou_thres,
            enable_tiling=enable_tiling
        )
        
        # Init Tracker
        tracker = CentroidTracker()
        viz = Visualizer()
        
        parking_slots_config = config.PARKING_SLOTS if hasattr(config, "PARKING_SLOTS") else []
        max_empty_frames = config.PARKING_MAX_EMPTY_FRAMES if hasattr(config, "PARKING_MAX_EMPTY_FRAMES") else 10
        parking_manager = ParkingManager(parking_slots_config, max_empty_frames)
        
        st_frame = st.empty()
        st_status = st.empty()
        st_metrics = st.empty()

        if is_video:
            cap = cv2.VideoCapture(path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            os.makedirs(config.OUTPUT_DIR, exist_ok=True)
            output_filename = f"detected_{os.path.basename(path)}.mp4" if not path.startswith(tempfile.gettempdir()) else f"detected_upload_{int(time.time())}.mp4"
            # Using the original uploaded file name if possible, Streamlit names might be complex so let's use a timestamped name
            output_filename = f"detected_{uploaded_file.name}.mp4"
            output_filepath = os.path.join(config.OUTPUT_DIR, output_filename)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_filepath, fourcc, fps, (width, height))
            
            progress_bar = st.progress(0)
            frame_idx = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                # Detect
                detections = detector.detect(frame)
                
                # Track
                tracked = tracker.update(detections)
                active_objects = list(tracked.values()) if tracked else detections
                
                # Parking logic
                if selected_model == config.FINETUNED_MODEL_PATH:
                    from app.parking import ParkingSlot
                    slots = []
                    car_dets = []
                    for i, det in enumerate(active_objects):
                        if det.class_name in ["space-occupied", "space-empty"]:
                            slot = ParkingSlot(i, det.bbox)
                            slot.is_occupied = (det.class_name == "space-occupied")
                            slots.append(slot)
                        else:
                            car_dets.append(det)
                    
                    viz.draw_parking_slots(frame, slots)
                    viz.draw_detections(frame, car_dets)
                    
                    occupied_count = sum(1 for s in slots if s.is_occupied)
                    vehicle_count = occupied_count
                    parking_stats = {
                        "Total Spaces": len(slots),
                        "Occupied": occupied_count,
                        "Available": len(slots) - occupied_count
                    }
                    viz.draw_hud(frame, detections, frame_idx, total_frames, extra_info=parking_stats)
                else:
                    slots = parking_manager.update(active_objects)
                    viz.draw_parking_slots(frame, slots)
                    viz.draw_detections(frame, detections)
                    vehicle_count = len(detections)
                    parking_stats = parking_manager.get_stats() if parking_slots_config else None
                    viz.draw_hud(frame, detections, frame_idx, total_frames, extra_info=parking_stats)
                
                # Write to file
                writer.write(frame)
                
                # Convert BGR to RGB for Streamlit
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Update UI
                st_frame.image(frame_rgb, caption=f"Frame {frame_idx}/{total_frames}", use_container_width=True)
                st_metrics.metric(label="Occupancy Count", value=vehicle_count)
                
                progress_bar.progress(min(frame_idx / max(total_frames, 1), 1.0))
                frame_idx += 1
                
            cap.release()
            writer.release()
            st.success(f"Video processing complete! Saved to `{output_filepath}`")
            
            with open(output_filepath, "rb") as file:
                st.download_button(
                    label="Download Annotated Video",
                    data=file,
                    file_name=output_filename,
                    mime="video/mp4"
                )
            
        else: # Image
            frame = cv2.imread(path)
            detections = detector.detect(frame)
            
            if selected_model == config.FINETUNED_MODEL_PATH:
                from app.parking import ParkingSlot
                slots = []
                car_dets = []
                for i, det in enumerate(detections):
                    if det.class_name in ["space-occupied", "space-empty"]:
                        slot = ParkingSlot(i, det.bbox)
                        slot.is_occupied = (det.class_name == "space-occupied")
                        slots.append(slot)
                    else:
                        car_dets.append(det)
                viz.draw_parking_slots(frame, slots)
                viz.draw_detections(frame, car_dets)
                
                occupied_count = sum(1 for s in slots if s.is_occupied)
                parking_stats = {
                    "Total Spaces": len(slots),
                    "Occupied": occupied_count,
                    "Available": len(slots) - occupied_count
                }
                viz.draw_hud(frame, detections, extra_info=parking_stats)
            else:
                viz.draw_detections(frame, detections)
                viz.draw_hud(frame, detections)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            st_frame.image(frame_rgb, caption="Detected Image", use_container_width=True)
            st.metric(label="Detections", value=len(detections))
            
else:
    st.info("Please upload a file to start.")

st.sidebar.markdown("---")
st.sidebar.info("Adjust thresholds to filter out false positives or detect smaller objects.")
