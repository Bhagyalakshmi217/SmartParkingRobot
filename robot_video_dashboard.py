import streamlit as st
import cv2
import numpy as np
import json
import math
import heapq
import time
from ultralytics import YOLO

# ---------------------------------------------------------
# SMART PARKING ROBOT - VIDEO DETECTION + ROBOT NAVIGATION
# Keep this file in the SmartParkingRobot project folder.
# ---------------------------------------------------------

st.set_page_config(
    page_title="Smart Parking Robot",
    page_icon="🤖",
    layout="wide"
)

VIDEO_PATH = "data/videos/parking_vid.mp4"
SLOT_PATH = "parking_slots.json"
MODEL_PATH = "yolo11n.pt"
DISPLAY_WIDTH = 1000
GRID_SIZE = 25
VEHICLE_CLASSES = {2: "CAR", 5: "BUS", 7: "TRUCK"}


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


def resize_frame(frame):
    h, w = frame.shape[:2]
    new_h = int(h * DISPLAY_WIDTH / w)
    return cv2.resize(frame, (DISPLAY_WIDTH, new_h))


def get_slot_center(polygon):
    moments = cv2.moments(polygon)
    if moments["m00"] != 0:
        return (
            int(moments["m10"] / moments["m00"]),
            int(moments["m01"] / moments["m00"])
        )
    return (
        int(np.mean(polygon[:, 0])),
        int(np.mean(polygon[:, 1]))
    )


def detect_vehicles(frame, model, confidence):
    results = model.predict(frame, conf=confidence, verbose=False)
    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            if class_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detections.append({
                "box": (x1, y1, x2, y2),
                "center": (cx, cy),
                "label": VEHICLE_CLASSES[class_id],
                "confidence": float(box.conf[0])
            })

    return detections


def classify_slots(slots, detections):
    centers = [d["center"] for d in detections]
    states = []

    for index, slot in enumerate(slots, start=1):
        polygon = np.array(slot, dtype=np.int32)
        occupied = any(
            cv2.pointPolygonTest(
                polygon, (float(point[0]), float(point[1])), False
            ) >= 0
            for point in centers
        )
        states.append({
            "number": index,
            "occupied": occupied,
            "center": get_slot_center(polygon),
            "polygon": polygon
        })

    return states


def point_is_blocked(point, obstacles):
    x, y = point
    return any(
        math.hypot(x - ox, y - oy) <= radius
        for ox, oy, radius in obstacles
    )


def astar(start, goal, width, height, obstacles):
    cols = max(1, width // GRID_SIZE)
    rows = max(1, height // GRID_SIZE)

    def to_grid(point):
        return (
            max(0, min(cols, round(point[0] / GRID_SIZE))),
            max(0, min(rows, round(point[1] / GRID_SIZE)))
        )

    def to_pixel(cell):
        return (
            min(width - 1, cell[0] * GRID_SIZE),
            min(height - 1, cell[1] * GRID_SIZE)
        )

    start_cell = to_grid(start)
    goal_cell = to_grid(goal)

    blocked = set()
    for gx in range(cols + 1):
        for gy in range(rows + 1):
            if point_is_blocked(to_pixel((gx, gy)), obstacles):
                blocked.add((gx, gy))

    # Permit the robot's current cell and selected goal cell.
    blocked.discard(start_cell)
    blocked.discard(goal_cell)

    directions = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]

    frontier = [(0.0, start_cell)]
    came_from = {}
    cost_so_far = {start_cell: 0.0}
    visited = set()

    while frontier:
        _, current = heapq.heappop(frontier)

        if current in visited:
            continue
        visited.add(current)

        if current == goal_cell:
            cells = [current]
            while current in came_from:
                current = came_from[current]
                cells.append(current)
            cells.reverse()

            route = [tuple(map(int, start))]
            route.extend(to_pixel(cell) for cell in cells[1:-1])
            route.append(tuple(map(int, goal)))
            return route

        for dx, dy in directions:
            nxt = (current[0] + dx, current[1] + dy)

            if not (0 <= nxt[0] <= cols and 0 <= nxt[1] <= rows):
                continue
            if nxt in blocked or nxt in visited:
                continue

            # Prevent diagonal movement through blocked corners.
            if dx and dy:
                if ((current[0] + dx, current[1]) in blocked or
                        (current[0], current[1] + dy) in blocked):
                    continue

            step_cost = math.sqrt(2) if dx and dy else 1.0
            new_cost = cost_so_far[current] + step_cost

            if new_cost < cost_so_far.get(nxt, float("inf")):
                cost_so_far[nxt] = new_cost
                came_from[nxt] = current
                heuristic = math.hypot(
                    goal_cell[0] - nxt[0],
                    goal_cell[1] - nxt[1]
                )
                heapq.heappush(
                    frontier, (new_cost + heuristic, nxt)
                )

    return None


def route_length(route):
    if not route or len(route) < 2:
        return 0.0
    return sum(
        math.hypot(
            route[i][0] - route[i - 1][0],
            route[i][1] - route[i - 1][1]
        )
        for i in range(1, len(route))
    )


def draw_dashboard_frame(frame, detections, slot_states, route,
                         robot_position, target_number, obstacles):
    output = frame.copy()

    # Draw estimated vehicle safety zones.
    for ox, oy, radius in obstacles:
        cv2.circle(output, (ox, oy), radius, (0, 165, 255), 2)

    # Draw vehicle boxes and labels.
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        label = detection["label"]
        confidence = detection["confidence"]
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 80, 30), 2)
        cv2.putText(
            output, f"{label} {confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 30), 2
        )

    # Draw parking-slot status.
    for state in slot_states:
        color = (0, 0, 255) if state["occupied"] else (0, 220, 0)
        cv2.polylines(output, [state["polygon"]], True, color, 2)
        cx, cy = state["center"]
        label = f"S{state['number']} " + (
            "OCCUPIED" if state["occupied"] else "FREE"
        )
        cv2.putText(
            output, label, (max(0, cx - 40), cy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 2
        )

    # Draw planned route.
    if route and len(route) > 1:
        cv2.polylines(
            output, [np.array(route, dtype=np.int32)],
            False, (255, 0, 255), 3
        )

    # Draw target and robot.
    if target_number is not None:
        target_state = next(
            (s for s in slot_states if s["number"] == target_number),
            None
        )
        if target_state:
            cv2.circle(output, target_state["center"], 9, (255, 0, 255), -1)
            cv2.putText(
                output, f"TARGET S{target_number}",
                (target_state["center"][0], max(20, target_state["center"][1] - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2
            )

    cv2.circle(output, robot_position, 11, (255, 255, 0), -1)
    cv2.circle(output, robot_position, 15, (255, 255, 255), 2)
    cv2.putText(
        output, "ROBOT",
        (robot_position[0] + 12, max(20, robot_position[1] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2
    )

    return output


# ----------------------- PAGE HEADER -----------------------

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {
    background: #f4f7fb;
    border: 1px solid #e2e8f0;
    padding: 12px 14px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🤖 Smart Parking Robot")
st.caption("Vision-based vehicle detection • Parking-slot monitoring • Robot navigation")

# ----------------------- LOAD PROJECT DATA -----------------------

try:
    with open(SLOT_PATH, "r", encoding="utf-8") as file:
        parking_slots = json.load(file)
except FileNotFoundError:
    st.error(f"Cannot find {SLOT_PATH}. Keep it in the project root folder.")
    st.stop()
except json.JSONDecodeError:
    st.error("parking_slots.json is not valid JSON. Please recalibrate the parking slots.")
    st.stop()

if not parking_slots:
    st.error("No parking slots were found in parking_slots.json.")
    st.stop()

# ----------------------- SIDEBAR CONTROLS -----------------------

st.sidebar.header("🎮 Robot Controls")
mode = st.sidebar.radio(
    "Navigation mode",
    ["Automatic", "Manual"],
    help="Automatic selects the nearest free slot. Manual lets you choose a slot."
)

manual_slot = st.sidebar.selectbox(
    "Target parking slot",
    options=list(range(1, len(parking_slots) + 1)),
    disabled=(mode == "Automatic")
)

st.sidebar.divider()
confidence = st.sidebar.slider(
    "YOLO confidence",
    min_value=0.10, max_value=0.90, value=0.25, step=0.05
)
safety_radius = st.sidebar.slider(
    "Vehicle safety radius (pixels)",
    min_value=20, max_value=90, value=45, step=5
)
detection_interval = st.sidebar.select_slider(
    "Run YOLO every N frames",
    options=[1, 2, 3, 5, 8],
    value=3
)
max_frames = st.sidebar.slider(
    "Video frames to process",
    min_value=50, max_value=600, value=240, step=10
)
animation_delay = st.sidebar.slider(
    "Playback delay (seconds)",
    min_value=0.00, max_value=0.10, value=0.02, step=0.01
)

st.sidebar.info(
    "Use the calibrated parking_slots.json created for this same video view."
)

start_button = st.sidebar.button(
    "▶ Start Video Detection & Navigation",
    type="primary",
    use_container_width=True
)

# ----------------------- DASHBOARD LAYOUT -----------------------

metric1, metric2, metric3, metric4, metric5 = st.columns(5)
free_metric = metric1.empty()
occupied_metric = metric2.empty()
vehicle_metric = metric3.empty()
target_metric = metric4.empty()
robot_metric = metric5.empty()

left_panel, right_panel = st.columns([1.7, 1])

with left_panel:
    st.subheader("📹 Live Parking Video & Robot Route")
    video_placeholder = st.empty()
    progress_placeholder = st.empty()
    status_placeholder = st.empty()

with right_panel:
    st.subheader("🅿️ Parking Slot Monitor")
    slot_table_placeholder = st.empty()
    st.subheader("📍 Navigation Details")
    target_details_placeholder = st.empty()
    robot_details_placeholder = st.empty()
    route_details_placeholder = st.empty()

st.divider()
st.caption(
    "Legend: Blue boxes = detected vehicles | Green slots = FREE | "
    "Red slots = OCCUPIED | Orange circles = estimated safety zones | "
    "Purple line = planned route | Yellow marker = robot"
)

# ----------------------- RUN VIDEO SIMULATION -----------------------

if start_button:
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        st.error(
            f"Cannot open {VIDEO_PATH}. Check that the video exists in data/videos."
        )
        st.stop()

    try:
        model = load_model()
    except Exception as error:
        cap.release()
        st.error(f"Could not load YOLO model: {error}")
        st.stop()

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        st.error("The video opened, but no frames could be read.")
        st.stop()

    first_frame = resize_frame(first_frame)
    frame_height, frame_width = first_frame.shape[:2]

    # Starting point follows the earlier project setup, bounded to the frame.
    robot_position = (
        min(500, frame_width - 1),
        min(700, frame_height - 1)
    )

    latest_detections = []
    route = None
    target_number = None
    route_index = 0
    frame_number = 0
    reached_target = False
    last_replan_frame = -999

    # Process the first frame and then continue through the video.
    current_frame = first_frame

    while ret and frame_number < max_frames:
        if frame_number % detection_interval == 0 or frame_number == 0:
            latest_detections = detect_vehicles(
                current_frame, model, confidence
            )

        slot_states = classify_slots(parking_slots, latest_detections)
        free_states = [s for s in slot_states if not s["occupied"]]
        occupied_states = [s for s in slot_states if s["occupied"]]

        obstacles = [
            (
                d["center"][0],
                d["center"][1],
                safety_radius
            )
            for d in latest_detections
        ]

        # Pick or update the target.
        if mode == "Automatic":
            existing_target = next(
                (s for s in free_states if s["number"] == target_number),
                None
            )
            if existing_target is None:
                if free_states:
                    selected = min(
                        free_states,
                        key=lambda s: math.hypot(
                            s["center"][0] - robot_position[0],
                            s["center"][1] - robot_position[1]
                        )
                    )
                    target_number = selected["number"]
                else:
                    target_number = None
        else:
            selected = next(
                (s for s in slot_states if s["number"] == manual_slot),
                None
            )
            target_number = (
                manual_slot
                if selected is not None and not selected["occupied"]
                else None
            )

        target_state = next(
            (s for s in slot_states if s["number"] == target_number),
            None
        )

        # Replan periodically as new video detections arrive.
        should_replan = (
            target_state is not None and
            (
                route is None or
                frame_number - last_replan_frame >= 10 or
                route_index >= len(route) - 1
            )
        )

        if should_replan:
            route = astar(
                robot_position,
                target_state["center"],
                frame_width,
                frame_height,
                obstacles
            )
            route_index = 0
            reached_target = False
            last_replan_frame = frame_number

        # Move the simulated robot one route point at a time.
        if route:
            if route_index < len(route) - 1:
                route_index += 1
                robot_position = tuple(map(int, route[route_index]))
            else:
                reached_target = True

        annotated = draw_dashboard_frame(
            current_frame,
            latest_detections,
            slot_states,
            route,
            robot_position,
            target_number,
            obstacles
        )

        # Update top-level live metrics.
        free_metric.metric("Free slots", len(free_states))
        occupied_metric.metric("Occupied slots", len(occupied_states))
        vehicle_metric.metric("Detected vehicles", len(latest_detections))
        target_metric.metric(
            "Target slot", f"S{target_number}" if target_number else "Not available"
        )
        robot_metric.metric(
            "Robot coordinates", f"({robot_position[0]}, {robot_position[1]})"
        )

        # Update parking slot status table.
        slot_rows = [
            {
                "Slot": f"S{s['number']}",
                "Status": "OCCUPIED" if s["occupied"] else "FREE",
                "X": s["center"][0],
                "Y": s["center"][1]
            }
            for s in slot_states
        ]
        slot_table_placeholder.dataframe(
            slot_rows,
            hide_index=True,
            use_container_width=True,
            height=300
        )

        if target_state:
            target_details_placeholder.markdown(
                f"**Selected target:** S{target_number}\n\n"
                f"**Target coordinates:** {target_state['center']}\n\n"
                f"**Selection mode:** {mode}"
            )
        else:
            target_details_placeholder.warning(
                "No free target is currently available for the selected mode."
            )

        robot_details_placeholder.markdown(
            f"**Robot position:** ({robot_position[0]}, {robot_position[1]})\n\n"
            f"**Video frame:** {frame_number + 1} / {max_frames}"
        )

        if route:
            route_details_placeholder.markdown(
                f"**Route status:** {'Target reached' if reached_target else 'Navigating'}\n\n"
                f"**Route distance:** {route_length(route):.1f} pixels\n\n"
                f"**Route points:** {len(route)}"
            )
        else:
            route_details_placeholder.warning(
                "No safe grid route found with the current obstacle estimates."
            )

        video_placeholder.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width=850
        )

        progress_placeholder.progress(
            min(1.0, (frame_number + 1) / max_frames)
        )

        if target_state is None:
            status_placeholder.warning(
                "Waiting: no available target slot in the selected mode."
            )
        elif route is None:
            status_placeholder.warning(
                "Route unavailable. The next detection cycle will try again."
            )
        elif reached_target:
            status_placeholder.success(
                f"Robot reached target slot S{target_number} in this simulation."
            )
        else:
            status_placeholder.info(
                f"Robot navigating toward S{target_number} — frame {frame_number + 1}"
            )

        frame_number += 1
        if animation_delay:
            time.sleep(animation_delay)

        ret, next_frame = cap.read()
        if ret:
            current_frame = resize_frame(next_frame)

    cap.release()

    if frame_number >= max_frames:
        status_placeholder.success(
            f"Video simulation finished after processing {frame_number} frames."
        )
    else:
        status_placeholder.success(
            f"Video ended. Processed {frame_number} frames."
        )

    st.info(
        "This is a software simulation. YOLO detections are refreshed at the "
        "selected interval and the route is periodically replanned. It is not "
        "a certified real-world collision-avoidance system."
    )
else:
    st.info(
        "Choose Automatic or Manual mode in Robot Controls, set the options, "
        "then click **Start Video Detection & Navigation**."
    )
    st.markdown("""
    **Dashboard features**
    - Video-based vehicle detection with YOLO bounding boxes
    - Automatic nearest-free-slot selection
    - Manual parking-slot selection
    - Live free/occupied slot counts and slot table
    - Robot coordinates, target slot and route distance
    - A* route planning with periodic replanning from video detections
    """)
