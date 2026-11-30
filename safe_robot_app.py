
import streamlit as st
import cv2
import numpy as np
import json
import math
import heapq
import time
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Parking Robot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Smart Parking Robot — Obstacle Avoidance")
st.write("Vehicle detection, parking selection and A* path planning simulation.")

VIDEO_PATH = "data/videos/parking_vid.mp4"
SLOT_PATH = "parking_slots.json"
DISPLAY_WIDTH = 1000
GRID_SIZE = 20
OBSTACLE_RADIUS = 45

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

def slot_center(polygon):
    m = cv2.moments(polygon)
    if m["m00"]:
        return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
    return int(np.mean(polygon[:, 0])), int(np.mean(polygon[:, 1]))

def is_blocked(point, obstacles):
    x, y = point
    return any(
        math.hypot(x - ox, y - oy) < radius
        for ox, oy, radius in obstacles
    )

def astar(start, goal, width, height, obstacles):
    cols = width // GRID_SIZE
    rows = height // GRID_SIZE

    def to_grid(p):
        return (
            max(0, min(cols, round(p[0] / GRID_SIZE))),
            max(0, min(rows, round(p[1] / GRID_SIZE)))
        )

    def to_pixel(p):
        return (
            min(width - 1, p[0] * GRID_SIZE),
            min(height - 1, p[1] * GRID_SIZE)
        )

    start_g = to_grid(start)
    goal_g = to_grid(goal)

    blocked = set()
    for gx in range(cols + 1):
        for gy in range(rows + 1):
            if is_blocked(to_pixel((gx, gy)), obstacles):
                blocked.add((gx, gy))

    # The robot starts and target cell must be checked separately.
    if start_g in blocked or goal_g in blocked:
        return None

    directions = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]

    queue = [(0, start_g)]
    came_from = {}
    costs = {start_g: 0}
    visited = set()

    while queue:
        _, current = heapq.heappop(queue)

        if current in visited:
            continue
        visited.add(current)

        if current == goal_g:
            cells = [current]
            while current in came_from:
                current = came_from[current]
                cells.append(current)
            cells.reverse()

            path = [start]
            path.extend(to_pixel(p) for p in cells[1:-1])
            path.append(goal)

            # Validate the returned route against safety zones.
            for point in path[1:-1]:
                if is_blocked(point, obstacles):
                    return None

            return path

        for dx, dy in directions:
            nxt = (current[0] + dx, current[1] + dy)

            if not (0 <= nxt[0] <= cols and 0 <= nxt[1] <= rows):
                continue
            if nxt in blocked or nxt in visited:
                continue

            # Do not cut diagonally across blocked corners.
            if dx and dy:
                if ((current[0] + dx, current[1]) in blocked or
                    (current[0], current[1] + dy) in blocked):
                    continue

            step_cost = math.sqrt(2) if dx and dy else 1
            new_cost = costs[current] + step_cost

            if new_cost < costs.get(nxt, float("inf")):
                costs[nxt] = new_cost
                came_from[nxt] = current
                heuristic = math.hypot(
                    goal_g[0] - nxt[0],
                    goal_g[1] - nxt[1]
                )
                heapq.heappush(queue, (new_cost + heuristic, nxt))

    return None

# Load calibration and model.
try:
    with open(SLOT_PATH, "r") as f:
        parking_slots = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    st.error("parking_slots.json is missing or invalid. Run select_slots.py again.")
    st.stop()

if not parking_slots:
    st.error("No parking slots are saved in parking_slots.json.")
    st.stop()

model = load_model()

st.sidebar.header("Robot Controls")
mode = st.sidebar.radio("Navigation mode", ["Automatic", "Manual"])
manual_slot = None

if mode == "Manual":
    manual_slot = st.sidebar.number_input(
        "Select slot number",
        min_value=1,
        max_value=len(parking_slots),
        value=1,
        step=1
    )

radius = st.sidebar.slider(
    "Vehicle safety radius (pixels)",
    min_value=25,
    max_value=80,
    value=OBSTACLE_RADIUS,
    step=5
)
animation_speed = st.sidebar.slider(
    "Animation delay",
    min_value=0.5,
    max_value=0.8,
    value=0.20,
    step=0.15
)

run = st.sidebar.button("▶️ Detect and Plan Route")

if not run:
    st.info("Choose a navigation mode and click **Detect and Plan Route**.")
    st.write("The robot will analyze the first video frame, choose a free slot and plan a route.")
    st.stop()

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    st.error("Could not open data/videos/parking_vid.mp4.")
    st.stop()

ret, frame = cap.read()
cap.release()

if not ret:
    st.error("Could not read a frame from the video.")
    st.stop()

height0, width0 = frame.shape[:2]
scale = DISPLAY_WIDTH / width0
display_height = int(height0 * scale)
frame = cv2.resize(frame, (DISPLAY_WIDTH, display_height))
height, width = frame.shape[:2]

# Starting position is clamped to the actual displayed video.
robot_start = (
    min(500, width - 1),
    min(700, height - 1)
)

# Detect vehicles.
results = model(frame, conf=0.20, verbose=False)
vehicle_centers = []
obstacles = []

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        if class_id not in (2, 5, 7):
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        vehicle_centers.append((cx, cy))
        obstacles.append((cx, cy, radius))

        label = {2: "CAR", 5: "BUS", 7: "TRUCK"}[class_id]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame, label, (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

# Classify parking slots.
free_slots = []
occupied_count = 0

for i, slot in enumerate(parking_slots):
    polygon = np.array(slot, dtype=np.int32)
    occupied = any(
        cv2.pointPolygonTest(polygon, center, False) >= 0
        for center in vehicle_centers
    )
    center = slot_center(polygon)

    if occupied:
        occupied_count += 1
        color = (0, 0, 255)
        status = "OCCUPIED"
    else:
        free_slots.append((i + 1, center[0], center[1]))
        color = (0, 255, 0)
        status = "FREE"

    cv2.polylines(frame, [polygon], True, color, 3)
    cv2.putText(
        frame, f"S{i + 1} {status}",
        (center[0] - 35, center[1]),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2
    )

# Choose a target.
if mode == "Automatic":
    target = min(
        free_slots,
        key=lambda s: math.hypot(
            s[1] - robot_start[0], s[2] - robot_start[1]
        ),
        default=None
    )
else:
    target = next(
        (s for s in free_slots if s[0] == manual_slot),
        None
    )

c1, c2, c3 = st.columns(3)
c1.metric("Free slots", len(free_slots))
c2.metric("Occupied slots", occupied_count)
c3.metric("Detected vehicles", len(vehicle_centers))

if target is None:
    st.error("No valid free target. In Manual mode, choose an unoccupied slot.")
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
    st.stop()

slot_number, tx, ty = target

# A* path planning.
path = astar(
    robot_start,
    (tx, ty),
    width,
    height,
    obstacles
)

if path is None:
    st.error(
        f"No route found to S{slot_number} with the current safety radius. "
        "Try another free slot or adjust the radius."
    )
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
    st.stop()

# Draw safety zones and planned path.
preview = frame.copy()
for ox, oy, r in obstacles:
    cv2.circle(preview, (ox, oy), r, (0, 165, 255), 2)

if len(path) > 1:
    cv2.polylines(
        preview,
        [np.array(path, dtype=np.int32)],
        False,
        (255, 0, 255),
        4
    )

cv2.circle(preview, robot_start, 10, (255, 255, 0), -1)
cv2.circle(preview, (tx, ty), 9, (255, 0, 255), -1)

cv2.putText(
    preview, "START",
    (robot_start[0], max(20, robot_start[1] - 15)),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
)
cv2.putText(
    preview, f"TARGET S{slot_number}",
    (tx, max(20, ty - 15)),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2
)

distance = sum(
    math.hypot(path[i][0] - path[i - 1][0],
               path[i][1] - path[i - 1][1])
    for i in range(1, len(path))
)

st.metric("Planned path length", f"{distance:.0f} pixels")
st.caption("Orange circles = estimated vehicle safety zones; purple = planned route.")

image_area = st.empty()
progress = st.progress(0)
status = st.empty()

# Animate the simulated robot.
for i, position in enumerate(path):
    current = preview.copy()

    if i > 0:
        cv2.polylines(
            current,
            [np.array(path[:i + 1], dtype=np.int32)],
            False,
            (255, 0, 255),
            5
        )

    cv2.circle(current, position, 12, (255, 255, 0), -1)
    cv2.circle(current, position, 16, (255, 255, 255), 2)

    image_area.image(
    cv2.cvtColor(current, cv2.COLOR_BGR2RGB),
    channels="RGB",
    use_container_width=True
)

    pct = int((i + 1) / len(path) * 100)
    progress.progress(pct)
    status.write(f"Robot navigating to S{slot_number}: {pct}%")
    time.sleep(animation_speed)

status.success(f"Simulation reached target slot S{slot_number}.")
st.warning(
    "Simulation limitation: detection and planning use one video frame. "
    "This does not guarantee collision avoidance in real-world conditions."
)