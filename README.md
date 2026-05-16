# Smart Parking Occupancy Detection

This project uses YOLO (You Only Look Once) to detect parking slot occupancy in real-time. It provides a robust, visual way to identify which parking spots are available and which are occupied.

## Demo

![Demo Detection Video](demo_detection.mp4)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/harshjoshi00/Smart_Parking_Occupancy_Detection.git
   cd Smart_Parking_Occupancy_Detection
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### Real-time Dashboard
Run the Streamlit dashboard to monitor the parking lots in real-time:
```bash
streamlit run dashboard.py
```

### Run YOLO Detection
To run the YOLO application directly for detection:
```bash
python yolo_app.py
```

### Other Commands
- `python train.py`: Train the YOLO model on the dataset.
- `python test.py`: Evaluate the model.
- `python main.py`: Core application entry point.

## Tech Stack
- Python
- YOLOv8 / YOLO11
- OpenCV
- Streamlit
