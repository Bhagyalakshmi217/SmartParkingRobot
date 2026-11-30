# Vision-Based Smart Parking Robot Using YOLO Object Detection and A* Path Planning

## Project Overview

The **Vision-Based Smart Parking Robot Using YOLO Object Detection and A* Path Planning** is a software-based intelligent parking assistance system designed to detect vehicles, identify parking-space availability, and simulate robot navigation towards a selected parking slot.

The project integrates computer vision, deep learning, and path planning techniques to demonstrate an automated parking management solution. It uses the YOLO object detection model to identify vehicles in parking-lot images and video frames. Based on the detected vehicle positions, predefined parking-slot regions are classified as FREE or OCCUPIED.

The system provides automatic and manual parking-slot selection modes. In automatic mode, the nearest available parking slot is selected based on the robot's current position, while manual mode allows users to select a preferred available slot. The A* path planning algorithm is then used to generate a suitable route towards the selected destination.

An interactive Streamlit dashboard brings all these functionalities together, allowing users to upload images and videos, view detection results, monitor parking availability, and visualize the robot navigation process.

## Objectives

- To develop an intelligent vision-based parking assistance system.
- To detect vehicles using YOLO object detection.
- To identify free and occupied parking spaces.
- To support image-based and video-based vehicle detection.
- To implement automatic and manual parking-slot selection.
- To generate suitable navigation paths using the A* algorithm.
- To visualize parking detection and robot navigation through a Streamlit dashboard.

## Key Features

### 1. Image-Based Vehicle Detection
- Upload parking-lot images for vehicle detection.
- Detect cars, buses, and trucks using YOLO.
- Display bounding boxes and class labels around detected vehicles.

### 2. Video-Based Vehicle Detection
- Upload recorded parking-lot videos.
- Process video frames using OpenCV.
- Display detected vehicles with bounding boxes.

### 3. Parking-Slot Identification
- Uses predefined polygon coordinates to represent parking spaces.
- Compares detected vehicle positions with parking-slot regions.
- Classifies parking spaces as FREE or OCCUPIED.
- Displays parking availability visually.

### 4. Automatic Parking Navigation
- Identifies available parking spaces.
- Selects the nearest free parking slot based on the robot's current position.
- Generates a navigation route using the A* algorithm.

### 5. Manual Parking Navigation
- Allows users to select a preferred available parking slot.
- Checks the selected slot's availability.
- Generates a suitable route towards the selected destination.

### 6. Interactive Streamlit Dashboard
- Provides an easy-to-use interface.
- Supports image and video uploads.
- Displays vehicle detection and parking-slot status.
- Visualizes the robot's starting position, destination, and planned path.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO | Vehicle object detection |
| OpenCV | Image and video processing |
| NumPy | Numerical and array operations |
| Streamlit | Interactive web dashboard |
| A* Algorithm | Robot path planning |
| Visual Studio Code | Development environment |

## System Architecture

The system follows a sequential workflow:

1. Input: Upload a parking-lot image or video.
2. Image Processing: Read and process the input using OpenCV.
3. Vehicle Detection: Detect vehicles using the YOLO model.
4. Slot Identification: Compare vehicle positions with predefined parking-slot regions.
5. Slot Classification: Identify FREE and OCCUPIED parking spaces.
6. Slot Selection: Select a destination using automatic or manual mode.
7. Path Planning: Generate a suitable route using the A* algorithm.
8. Navigation Simulation: Visualize robot movement towards the selected parking slot.
9. Output: Display detection and navigation results through the Streamlit dashboard.

## Project Structure


SmartParkingRobot/
│
├── app.py
├── safe_robot_app.py
├── main.py
├── robot_navigation.py
├── select_slots.py
├── parking_slots.json
├── yolo11n.pt
│
├── data/
│   ├── images/
│   │   └── parking.jpg
│   │
│   └── videos/
│       └── parking_vid.mp4
│
└── README.md




## Installation and Setup

### Step 1: Clone the Repository

git clone https://github.com/Bhagyalakshmi217/SmartParkingRobot.git


### Step 2: Navigate to the Project Folder

cd SmartParkingRobot

### Step 3: Create a Virtual Environment

python -m venv venv

Activate the environment on Windows:
venv\Scripts\activate

### Step 4: Install Required Libraries

pip install streamlit opencv-python ultralytics numpy

### Step 5: Verify the YOLO Model

Ensure that the YOLO model file `yolo11n.pt` is available in the project directory. If it is not present, the Ultralytics library can download the pretrained model when required and internet access is available.

### Step 6: Run the Application

For the main Streamlit dashboard:
python -m streamlit run safe_robot_app.py

### Step 7: Open the Application

After execution, Streamlit displays a local URL, usually:

http://localhost:8501

Open this URL in web browser to access the smart parking application.

## Working Procedure

1. Launch the Streamlit application.
2. Select image or video detection.
3. Upload a parking-lot image or video.
4. Allow the YOLO model to detect vehicles.
5. View the detected vehicles and bounding boxes.
6. Check the FREE and OCCUPIED parking-slot status.
7. Select automatic or manual navigation mode.
8. Select or confirm the target parking slot.
9. View the A* generated path and robot navigation simulation.

## Algorithm Used

### YOLO Object Detection

YOLO (You Only Look Once) is a deep-learning-based object detection algorithm used to identify vehicles in images and video frames. It generates bounding boxes, class labels, and confidence scores for detected objects.

### A* Path Planning

A* is a heuristic-based search algorithm used to find a suitable path from a starting position to a destination.

The evaluation function is:

**f(n) = g(n) + h(n)**

Where:

- `g(n)` – Actual cost from the starting node to the current node.
- `h(n)` – Estimated cost from the current node to the destination.
- `f(n)` – Total estimated path cost.

The algorithm considers the obstacle cells represented in the planning grid while generating a route.

## Applications

- Shopping mall parking management.
- College and university parking facilities.
- Hospital parking areas.
- Office and commercial building parking.
- Smart city parking management.
- Automated parking assistance systems.
- Autonomous robot navigation research.

## Advantages

- Automated vehicle detection using YOLO.
- Supports both image and video inputs.
- Identifies available parking spaces.
- Provides automatic and manual slot selection.
- Generates navigation paths using A*.
- Offers an interactive dashboard for visualization.
- Reduces the need for manual parking-space monitoring.

## Limitations

- Detection performance depends on image quality and lighting conditions.
- Parking-slot coordinates require proper calibration.
- Incorrect vehicle detection may affect parking-slot classification.
- The current implementation is a software-based simulation.
- Physical robot movement and real-world control are not implemented.
- Navigation depends on the obstacle information available to the planning environment.

## Future Enhancements

- Integration with real-time CCTV cameras.
- Deployment on a physical robotic vehicle.
- Real-time obstacle detection and avoidance.
- IoT-based parking availability monitoring.
- Mobile application integration.
- Improved detection under different environmental conditions.
- Live parking-space availability updates.

## Project Outcome

The project demonstrates the integration of YOLO-based vehicle detection, parking-slot occupancy classification, automatic and manual destination selection, and A*-based path planning in a single software application.

It provides an interactive environment for understanding how computer vision and intelligent search algorithms can be applied to smart parking management and autonomous navigation.


## Author

**Bhagyalakshmi**
Final Year Student – Information Science and Engineering  
Presidency University, Bengaluru, India

