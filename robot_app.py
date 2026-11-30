import streamlit as st
import cv2
import numpy as np
import json
import math
import heapq
import time
from ultralytics import YOLO


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="Smart Parking Robot Navigation",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Smart Parking Robot Navigation")

st.write(
    "Vision-based autonomous parking robot simulation "
    "with YOLO vehicle detection and lane-based navigation."
)

st.divider()


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


model = load_model()


# =========================================================
# LOAD PARKING SLOTS
# =========================================================

try:

    with open("parking_slots.json", "r") as file:
        parking_slots = json.load(file)

except FileNotFoundError:

    st.error("parking_slots.json not found.")

    st.stop()


# =========================================================
# SETTINGS
# =========================================================

ROBOT_START = (500, 700)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Robot Control")

mode = st.sidebar.radio(
    "Navigation Mode",
    ["Automatic", "Manual"]
)


manual_slot = None

if mode == "Manual":

    manual_slot = st.sidebar.number_input(
        "Parking Slot",
        min_value=1,
        max_value=len(parking_slots),
        value=1,
        step=1
    )


start_navigation = st.sidebar.button(
    "🤖 Start Robot Navigation"
)


# =========================================================
# LANE GRAPH
# =========================================================

lane_nodes = {

    "START": (500, 700),

    "B1": (350, 700),
    "B2": (250, 700),
    "B3": (150, 700),

    "L1": (250, 620),
    "L2": (350, 620),
    "L3": (450, 620),
    "L4": (600, 620),

    "C1": (350, 500),
    "C2": (350, 400),
    "C3": (450, 400),
    "C4": (550, 400),
    "C5": (700, 400),

    "U1": (350, 350),
    "U2": (450, 350),
    "U3": (550, 350),
    "U4": (700, 350),

    "R1": (800, 600),
    "R2": (800, 500),
    "R3": (800, 400),
    "R4": (800, 300),
    "R5": (800, 200)
}


lane_connections = [

    ("START", "B1"),

    ("B1", "B2"),
    ("B2", "B3"),

    ("B1", "L2"),

    ("L2", "L1"),
    ("L2", "L3"),
    ("L3", "L4"),

    ("L1", "C1"),
    ("L2", "C2"),
    ("L3", "C3"),
    ("L4", "R1"),

    ("C1", "C2"),
    ("C2", "C3"),
    ("C3", "C4"),
    ("C4", "C5"),

    ("C2", "U1"),
    ("C3", "U2"),
    ("C4", "U3"),
    ("C5", "U4"),

    ("U1", "U2"),
    ("U2", "U3"),
    ("U3", "U4"),

    ("R1", "R2"),
    ("R2", "R3"),
    ("R3", "R4"),
    ("R4", "R5"),

    ("U4", "R4")
]


# =========================================================
# GRAPH
# =========================================================

graph = {
    node: []
    for node in lane_nodes
}


for node1, node2 in lane_connections:

    x1, y1 = lane_nodes[node1]

    x2, y2 = lane_nodes[node2]

    distance = math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )

    graph[node1].append(
        (node2, distance)
    )

    graph[node2].append(
        (node1, distance)
    )


# =========================================================
# DIJKSTRA
# =========================================================

def shortest_lane_path(start_node, goal_node):

    distances = {
        node: float("inf")
        for node in graph
    }

    previous = {}

    distances[start_node] = 0

    queue = [
        (0, start_node)
    ]


    while queue:

        current_distance, current_node = heapq.heappop(
            queue
        )


        if current_node == goal_node:
            break


        if current_distance > distances[current_node]:
            continue


        for neighbor, weight in graph[current_node]:

            new_distance = (
                current_distance + weight
            )


            if new_distance < distances[neighbor]:

                distances[neighbor] = new_distance

                previous[neighbor] = current_node

                heapq.heappush(
                    queue,
                    (new_distance, neighbor)
                )


    path = []

    current = goal_node


    while current in previous:

        path.append(current)

        current = previous[current]


    path.append(start_node)

    path.reverse()

    return path


# =========================================================
# NEAREST LANE NODE
# =========================================================

def nearest_lane_node(target):

    best_node = None

    best_distance = float("inf")


    for node, point in lane_nodes.items():

        distance = math.sqrt(
            (point[0] - target[0]) ** 2 +
            (point[1] - target[1]) ** 2
        )


        if distance < best_distance:

            best_distance = distance

            best_node = node


    return best_node


# =========================================================
# MAKE SEGMENT
# =========================================================

def make_segment(start, end, step=10):

    points = []

    x1, y1 = start

    x2, y2 = end


    while x1 != x2:

        if x2 > x1:

            x1 = min(
                x1 + step,
                x2
            )

        else:

            x1 = max(
                x1 - step,
                x2
            )

        points.append(
            (x1, y1)
        )


    while y1 != y2:

        if y2 > y1:

            y1 = min(
                y1 + step,
                y2
            )

        else:

            y1 = max(
                y1 - step,
                y2
            )

        points.append(
            (x1, y1)
        )


    return points


# =========================================================
# FIND TARGET FROM FIRST VIDEO FRAME
# =========================================================

cap = cv2.VideoCapture(
    "data/videos/parking_vid.mp4"
)


if not cap.isOpened():

    st.error("Could not open video.")

    st.stop()


ret, frame = cap.read()

cap.release()


if not ret:

    st.error("Could not read video.")

    st.stop()


# =========================================================
# RESIZE
# =========================================================

display_width = 1000

original_height, original_width = frame.shape[:2]

scale = display_width / original_width

display_height = int(
    original_height * scale
)

frame = cv2.resize(
    frame,
    (
        display_width,
        display_height
    )
)


# =========================================================
# YOLO
# =========================================================

results = model(
    frame,
    conf=0.20,
    verbose=False
)


vehicle_centers = []


for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id not in [2, 5, 7]:
            continue


        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )


        center_x = int(
            (x1 + x2) / 2
        )

        center_y = int(
            (y1 + y2) / 2
        )


        vehicle_centers.append(
            (
                center_x,
                center_y
            )
        )


        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )


# =========================================================
# FIND FREE SLOTS
# =========================================================

free_slots = []

occupied_slots = []


for i, slot in enumerate(parking_slots):

    polygon = np.array(
        slot,
        dtype=np.int32
    )


    occupied = False


    for vehicle_x, vehicle_y in vehicle_centers:

        inside = cv2.pointPolygonTest(
            polygon,
            (
                vehicle_x,
                vehicle_y
            ),
            False
        )


        if inside >= 0:

            occupied = True

            break


    moments = cv2.moments(
        polygon
    )


    if moments["m00"] != 0:

        center_x = int(
            moments["m10"] /
            moments["m00"]
        )

        center_y = int(
            moments["m01"] /
            moments["m00"]
        )

    else:

        center_x = int(
            np.mean(polygon[:, 0])
        )

        center_y = int(
            np.mean(polygon[:, 1])
        )


    if occupied:

        occupied_slots.append(
            i + 1
        )

        color = (0, 0, 255)

    else:

        free_slots.append(
            (
                i + 1,
                center_x,
                center_y
            )
        )

        color = (0, 255, 0)


    cv2.polylines(
        frame,
        [polygon],
        True,
        color,
        3
    )


# =========================================================
# SELECT TARGET
# =========================================================

target = None


if mode == "Automatic":

    best_distance = float("inf")


    for slot_number, x, y in free_slots:

        distance = math.sqrt(
            (x - ROBOT_START[0]) ** 2 +
            (y - ROBOT_START[1]) ** 2
        )


        if distance < best_distance:

            best_distance = distance

            target = (
                slot_number,
                x,
                y
            )


else:

    for slot_number, x, y in free_slots:

        if slot_number == manual_slot:

            target = (
                slot_number,
                x,
                y
            )

            break


# =========================================================
# CREATE ROBOT PATH
# =========================================================

robot_path = []

route_distance = 0


if target is not None:

    target_slot = target[0]

    target_x = target[1]

    target_y = target[2]


    target_lane = nearest_lane_node(
        (
            target_x,
            target_y
        )
    )


    lane_path_nodes = shortest_lane_path(
        "START",
        target_lane
    )


    for node in lane_path_nodes:

        point = lane_nodes[node]


        if len(robot_path) == 0:

            robot_path.append(point)

        else:

            segment = make_segment(
                robot_path[-1],
                point,
                step=10
            )

            robot_path.extend(
                segment
            )


    final_segment = make_segment(
        robot_path[-1],
        (
            target_x,
            target_y
        ),
        step=10
    )


    robot_path.extend(
        final_segment
    )


    for i in range(
        1,
        len(robot_path)
    ):

        x1, y1 = robot_path[i - 1]

        x2, y2 = robot_path[i]


        route_distance += math.sqrt(
            (x2 - x1) ** 2 +
            (y2 - y1) ** 2
        )


# =========================================================
# DASHBOARD
# =========================================================

col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "🟢 Free Slots",
    len(free_slots)
)


col2.metric(
    "🔴 Occupied Slots",
    len(occupied_slots)
)


if target is not None:

    col3.metric(
        "🎯 Target",
        f"S{target[0]}"
    )

else:

    col3.metric(
        "🎯 Target",
        "None"
    )


col4.metric(
    "📏 Route",
    f"{route_distance:.0f} px"
)


# =========================================================
# NAVIGATION
# =========================================================

if target is None:

    st.error(
        "❌ No valid free parking slot selected."
    )

else:

    st.success(
        f"🎯 Robot target selected: Slot S{target[0]}"
    )


    # =====================================================
    # STATIC PATH PREVIEW
    # =====================================================

    preview = frame.copy()


    # Draw robot start

    cv2.circle(
        preview,
        ROBOT_START,
        10,
        (255, 255, 0),
        -1
    )


    cv2.putText(
        preview,
        "START",
        (
            ROBOT_START[0] - 25,
            ROBOT_START[1] - 20
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )


    # Draw route

    if len(robot_path) > 1:

        path_points = np.array(
            robot_path,
            dtype=np.int32
        )


        cv2.polylines(
            preview,
            [path_points],
            False,
            (255, 0, 255),
            5
        )


    # Draw target

    target_polygon = np.array(
        parking_slots[
            target[0] - 1
        ],
        dtype=np.int32
    )


    cv2.polylines(
        preview,
        [target_polygon],
        True,
        (255, 0, 255),
        5
    )


    preview_placeholder = st.empty()


    # =====================================================
    # START ANIMATION
    # =====================================================

    if start_navigation:

        progress_bar = st.progress(0)

        status_placeholder = st.empty()


        total_points = len(robot_path)


        for i, robot_position in enumerate(
            robot_path
        ):

            animation_frame = preview.copy()


            # ---------------------------------------------
            # Draw travelled path
            # ---------------------------------------------

            if i > 0:

                travelled = np.array(
                    robot_path[:i + 1],
                    dtype=np.int32
                )


                cv2.polylines(
                    animation_frame,
                    [travelled],
                    False,
                    (255, 0, 255),
                    6
                )


            # ---------------------------------------------
            # Robot
            # ---------------------------------------------

            cv2.circle(
                animation_frame,
                robot_position,
                12,
                (255, 255, 0),
                -1
            )


            cv2.circle(
                animation_frame,
                robot_position,
                16,
                (255, 255, 255),
                2
            )


            cv2.putText(
                animation_frame,
                "🤖",
                (
                    robot_position[0] - 12,
                    robot_position[1] - 18
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            # ---------------------------------------------
            # Status
            # ---------------------------------------------

            progress = int(
                ((i + 1) / total_points) * 100
            )


            status_placeholder.write(
                f"🤖 Robot navigating to "
                f"**Slot S{target[0]}** — "
                f"{progress}%"
            )


            progress_bar.progress(
                progress
            )


            # ---------------------------------------------
            # Display
            # ---------------------------------------------

            animation_rgb = cv2.cvtColor(
                animation_frame,
                cv2.COLOR_BGR2RGB
            )


            preview_placeholder.image(
                animation_rgb,
                channels="RGB",
                width="stretch"
            )


            time.sleep(0.02)


        status_placeholder.success(
            f"✅ Robot successfully reached "
            f"parking slot S{target[0]}!"
        )


    else:

        preview_rgb = cv2.cvtColor(
            preview,
            cv2.COLOR_BGR2RGB
        )


        preview_placeholder.image(
            preview_rgb,
            channels="RGB",
            width="stretch"
        )


        st.info(
            "👈 Click **Start Robot Navigation** "
            "from the sidebar to move the robot."
        )