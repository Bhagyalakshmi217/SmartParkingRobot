import streamlit as st
import cv2
import numpy as np
import json
import math
import heapq
from ultralytics import YOLO


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="Smart Parking Robot",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Vision-Based Smart Parking Robot")

st.write(
    "AI-powered parking slot detection, vehicle detection "
    "and intelligent robot navigation."
)

st.divider()


# =========================================================
# LOAD YOLO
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

    st.error(
        "parking_slots.json not found. "
        "Run select_slots.py first."
    )

    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Control Panel")

mode = st.sidebar.radio(
    "Navigation Mode",
    ["Automatic", "Manual"]
)

manual_slot = None

if mode == "Manual":

    manual_slot = st.sidebar.number_input(
        "Enter Parking Slot",
        min_value=1,
        max_value=len(parking_slots),
        value=1,
        step=1
    )

start_button = st.sidebar.button(
    "▶️ Start Parking Detection"
)


# =========================================================
# ROBOT SETTINGS
# =========================================================

robot_start = (500, 700)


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
# CREATE GRAPH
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
# SHORTEST LANE PATH
# =========================================================

def shortest_lane_path(start_node, goal_node):

    distances = {
        node: float("inf")
        for node in graph
    }

    previous = {}

    distances[start_node] = 0

    priority_queue = [
        (0, start_node)
    ]


    while priority_queue:

        current_distance, current_node = heapq.heappop(
            priority_queue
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
                    priority_queue,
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
# FIND NEAREST LANE NODE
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
# CREATE LINE SEGMENT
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
# DASHBOARD
# =========================================================

col1, col2, col3, col4, col5 = st.columns(5)

free_placeholder = col1.empty()
occupied_placeholder = col2.empty()
vehicle_placeholder = col3.empty()
target_placeholder = col4.empty()
distance_placeholder = col5.empty()

video_placeholder = st.empty()


# =========================================================
# INITIAL SCREEN
# =========================================================

if not start_button:

    st.info(
        "👈 Select Automatic or Manual mode and click "
        "**Start Parking Detection**."
    )

    st.subheader("Project Features")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:

        st.info(
            "🚘 Vehicle Detection\n\n"
            "YOLO-based vehicle detection"
        )

    with feature2:

        st.info(
            "🅿️ Parking Detection\n\n"
            "FREE / OCCUPIED classification"
        )

    with feature3:

        st.info(
            "🤖 Robot Navigation\n\n"
            "Lane-based shortest path planning"
        )


# =========================================================
# START PROCESSING
# =========================================================

if start_button:

    cap = cv2.VideoCapture(
        "data/videos/parking_vid.mp4"
    )


    if not cap.isOpened():

        st.error(
            "❌ Could not open parking video."
        )

        st.stop()


    # =====================================================
    # PROCESS VIDEO
    # =====================================================

    while True:

        ret, frame = cap.read()

        if not ret:
            break


        # =================================================
        # RESIZE
        # =================================================

        display_width = 1000

        original_height, original_width = frame.shape[:2]

        scale = (
            display_width /
            original_width
        )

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


        # =================================================
        # YOLO
        # =================================================

        results = model(
            frame,
            conf=0.20,
            verbose=False
        )


        vehicle_centers = []


        for result in results:

            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )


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


                if class_id == 2:
                    label = "CAR"

                elif class_id == 5:
                    label = "BUS"

                else:
                    label = "TRUCK"


                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 0, 0),
                    2
                )


        # =================================================
        # PARKING SLOT DETECTION
        # =================================================

        free_slots = []

        free_count = 0

        occupied_count = 0


        for i, slot in enumerate(
            parking_slots
        ):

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


            # ---------------------------------------------
            # SLOT STATUS
            # ---------------------------------------------

            if occupied:

                color = (0, 0, 255)

                status = "OCCUPIED"

                occupied_count += 1

            else:

                color = (0, 255, 0)

                status = "FREE"

                free_count += 1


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
                        np.mean(
                            polygon[:, 0]
                        )
                    )

                    center_y = int(
                        np.mean(
                            polygon[:, 1]
                        )
                    )


                free_slots.append(
                    (
                        i + 1,
                        center_x,
                        center_y
                    )
                )


            # ---------------------------------------------
            # DRAW SLOT
            # ---------------------------------------------

            cv2.polylines(
                frame,
                [polygon],
                True,
                color,
                3
            )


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
                    np.mean(
                        polygon[:, 0]
                    )
                )

                center_y = int(
                    np.mean(
                        polygon[:, 1]
                    )
                )


            cv2.putText(
                frame,
                f"S{i + 1}",
                (
                    center_x - 20,
                    center_y - 10
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )


            cv2.putText(
                frame,
                status,
                (
                    center_x - 55,
                    center_y + 18
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2
            )


        # =================================================
        # SELECT TARGET
        # =================================================

        best_slot = None

        best_distance = float("inf")


        if mode == "Automatic":

            for slot_number, x, y in free_slots:

                distance = math.sqrt(
                    (x - robot_start[0]) ** 2 +
                    (y - robot_start[1]) ** 2
                )


                if distance < best_distance:

                    best_distance = distance

                    best_slot = (
                        slot_number,
                        x,
                        y
                    )


        else:

            for slot_number, x, y in free_slots:

                if slot_number == manual_slot:

                    best_slot = (
                        slot_number,
                        x,
                        y
                    )

                    break


        # =================================================
        # ROBOT NAVIGATION
        # =================================================

        route_distance = 0

        robot_path = []


        if best_slot is not None:

            target_slot_number = best_slot[0]

            target_x = best_slot[1]

            target_y = best_slot[2]


            # ---------------------------------------------
            # FIND NEAREST LANE NODE
            # ---------------------------------------------

            target_lane = nearest_lane_node(
                (
                    target_x,
                    target_y
                )
            )


            # ---------------------------------------------
            # CALCULATE LANE PATH
            # ---------------------------------------------

            lane_path_nodes = shortest_lane_path(
                "START",
                target_lane
            )


            # ---------------------------------------------
            # CREATE ROBOT PATH
            # ---------------------------------------------

            for node in lane_path_nodes:

                point = lane_nodes[node]


                if len(robot_path) == 0:

                    robot_path.append(
                        point
                    )

                else:

                    previous_point = (
                        robot_path[-1]
                    )


                    segment = make_segment(
                        previous_point,
                        point,
                        step=10
                    )


                    robot_path.extend(
                        segment
                    )


            # ---------------------------------------------
            # FINAL SEGMENT INTO SLOT
            # ---------------------------------------------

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


            # ---------------------------------------------
            # ROUTE DISTANCE
            # ---------------------------------------------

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


            # =================================================
            # DRAW LANE NODES
            # =================================================

            for node, point in lane_nodes.items():

                cv2.circle(
                    frame,
                    point,
                    4,
                    (0, 255, 255),
                    -1
                )


            # =================================================
            # DRAW ROBOT PATH
            # =================================================

            if len(robot_path) > 1:

                path_points = np.array(
                    robot_path,
                    dtype=np.int32
                )


                cv2.polylines(
                    frame,
                    [path_points],
                    False,
                    (255, 0, 255),
                    5
                )


            # =================================================
            # DRAW ROBOT START
            # =================================================

            cv2.circle(
                frame,
                robot_start,
                10,
                (255, 255, 0),
                -1
            )


            cv2.putText(
                frame,
                "ROBOT",
                (
                    robot_start[0] - 30,
                    robot_start[1] - 20
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )


            # =================================================
            # HIGHLIGHT TARGET
            # =================================================

            target_polygon = np.array(
                parking_slots[
                    target_slot_number - 1
                ],
                dtype=np.int32
            )


            cv2.polylines(
                frame,
                [target_polygon],
                True,
                (255, 0, 255),
                5
            )


            cv2.circle(
                frame,
                (
                    target_x,
                    target_y
                ),
                8,
                (255, 0, 255),
                -1
            )


            cv2.putText(
                frame,
                "TARGET",
                (
                    target_x - 35,
                    target_y - 25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2
            )


            target_text = (
                f"S{target_slot_number}"
            )


        else:

            target_text = "No Free Slot"


        # =================================================
        # UPDATE DASHBOARD
        # =================================================

        free_placeholder.metric(
            "🟢 Free Slots",
            free_count
        )


        occupied_placeholder.metric(
            "🔴 Occupied Slots",
            occupied_count
        )


        vehicle_placeholder.metric(
            "🚘 Vehicles",
            len(vehicle_centers)
        )


        target_placeholder.metric(
            "🎯 Target",
            target_text
        )


        distance_placeholder.metric(
            "📏 Route",
            f"{route_distance:.0f} px"
        )


        # =================================================
        # DISPLAY
        # =================================================

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        video_placeholder.image(
            frame,
            channels="RGB",
            width=700
)


    # =====================================================
    # FINISH
    # =====================================================

    cap.release()

    st.success(
        "✅ Parking detection and robot navigation completed."
    )