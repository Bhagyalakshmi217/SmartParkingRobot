import cv2
import numpy as np
import json
import math
import heapq
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ==========================================
# LOAD YOLO
# ==========================================

model = YOLO("yolo11n.pt")


# ==========================================
# LOAD VIDEO
# ==========================================

video_path = "data/videos/parking_vid.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Video could not be opened.")
    exit()


# ==========================================
# READ FIRST FRAME
# ==========================================

ret, frame = cap.read()

cap.release()

if not ret:
    print("ERROR: Could not read video.")
    exit()


# ==========================================
# DISPLAY SIZE
# ==========================================

display_width = 1000

original_height, original_width = frame.shape[:2]

scale = display_width / original_width

display_height = int(
    original_height * scale
)

frame = cv2.resize(
    frame,
    (display_width, display_height)
)


# ==========================================
# LOAD PARKING SLOTS
# ==========================================

try:

    with open("parking_slots.json", "r") as file:

        parking_slots = json.load(file)

except FileNotFoundError:

    print("ERROR: parking_slots.json not found.")
    exit()


print(
    f"{len(parking_slots)} parking slots loaded."
)


# ==========================================
# YOLO DETECTION
# ==========================================

results = model(
    frame,
    conf=0.20,
    verbose=False
)


car_centers = []


# ==========================================
# DETECT VEHICLES
# ==========================================

for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])

        # Car, bus, truck

        if class_id in [2, 5, 7]:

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

            car_centers.append(
                (center_x, center_y)
            )


# ==========================================
# FIND FREE SLOTS
# ==========================================

free_slots = []

occupied_slots = []


for i, slot in enumerate(parking_slots):

    polygon = np.array(
        slot,
        dtype=np.int32
    )

    occupied = False


    for car_x, car_y in car_centers:

        inside = cv2.pointPolygonTest(
            polygon,
            (car_x, car_y),
            False
        )

        if inside >= 0:

            occupied = True
            break


    # Slot center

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

    else:

        free_slots.append(
            (
                i + 1,
                center_x,
                center_y
            )
        )


# ==========================================
# ROBOT START
# ==========================================

robot_start = (500, 700)


# ==========================================
# SELECT BEST FREE SLOT
# ==========================================

if len(free_slots) == 0:

    print("NO FREE PARKING SLOT.")

    exit()


best_slot = None

best_distance = float("inf")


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


selected_slot = best_slot[0]

selected_target = (
    best_slot[1],
    best_slot[2]
)


print("\n================================")
print("SMART PARKING ROBOT")
print("================================")

print(
    "Free slots     :",
    [slot[0] for slot in free_slots]
)

print(
    "Occupied slots :",
    occupied_slots
)

print(
    "Selected slot  :",
    selected_slot
)

print(
    "Target         :",
    selected_target
)

print(
    "Distance       :",
    round(best_distance, 2)
)

print("================================")


# ==========================================
# LANE NODES
# ==========================================

lane_nodes = {

    "START": (500, 700),

    "B1": (400, 700),

    "B2": (300, 700),

    "B3": (200, 700),

    "L1": (250, 620),

    "L2": (350, 620),

    "L3": (450, 620),

    "L4": (600, 620),

    "C1": (350, 520),

    "C2": (450, 520),

    "C3": (550, 520),

    "C4": (650, 520),

    "U1": (350, 400),

    "U2": (450, 400),

    "U3": (550, 400),

    "U4": (650, 400),

    "R1": (800, 600),

    "R2": (800, 500),

    "R3": (800, 400),

    "R4": (800, 300),

    "R5": (800, 200)
}


# ==========================================
# FIND NEAREST LANE NODE
# ==========================================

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


# ==========================================
# CREATE GRAPH
# ==========================================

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

    ("C2", "U1"),

    ("C3", "U2"),

    ("C4", "U3"),

    ("C4", "U4"),

    ("U1", "U2"),

    ("U2", "U3"),

    ("U3", "U4"),

    ("R1", "R2"),

    ("R2", "R3"),

    ("R3", "R4"),

    ("R4", "R5"),

    ("U4", "R4")
]


graph = {
    node: []
    for node in lane_nodes
}


# ==========================================
# ADD CONNECTIONS
# ==========================================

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


# ==========================================
# DIJKSTRA
# ==========================================

def shortest_lane_path(
    start_node,
    goal_node
):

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
                    (
                        new_distance,
                        neighbor
                    )
                )


    path = []

    current = goal_node


    while current in previous:

        path.append(current)

        current = previous[current]


    path.append(start_node)

    path.reverse()


    return path


# ==========================================
# CREATE STRAIGHT SEGMENT
# ==========================================

def make_segment(
    start,
    end,
    step=10
):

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


# ==========================================
# FIND TARGET LANE
# ==========================================

target_lane = nearest_lane_node(
    selected_target
)


print(
    "Target lane node :",
    target_lane
)


# ==========================================
# FIND LANE PATH
# ==========================================

lane_path_nodes = shortest_lane_path(
    "START",
    target_lane
)


print(
    "Lane path        :",
    lane_path_nodes
)


# ==========================================
# CREATE ROBOT PATH
# ==========================================

robot_path = []


for node in lane_path_nodes:

    point = lane_nodes[node]


    if len(robot_path) == 0:

        robot_path.append(point)

    else:

        previous_point = robot_path[-1]

        segment = make_segment(
            previous_point,
            point,
            step=10
        )

        robot_path.extend(segment)


# ==========================================
# FINAL MOVEMENT TO PARKING SLOT
# ==========================================

final_segment = make_segment(
    robot_path[-1],
    selected_target,
    step=10
)


robot_path.extend(
    final_segment
)


# ==========================================
# CALCULATE DISTANCE
# ==========================================

total_distance = 0


for i in range(
    1,
    len(robot_path)
):

    x1, y1 = robot_path[i - 1]

    x2, y2 = robot_path[i]


    total_distance += math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


print("\n================================")
print("ROBOT NAVIGATION")
print("================================")

print(
    "Start       :",
    robot_start
)

print(
    "Target Slot :",
    selected_slot
)

print(
    "Target      :",
    selected_target
)

print(
    "Path Points :",
    len(robot_path)
)

print(
    "Distance    :",
    round(total_distance, 2)
)

print(
    "Navigation  : SAFE LANE BASED"
)

print("================================")


# ==========================================
# VISUALIZATION
# ==========================================

image_rgb = cv2.cvtColor(
    frame,
    cv2.COLOR_BGR2RGB
)


fig, ax = plt.subplots(
    figsize=(13, 9)
)


ax.imshow(
    image_rgb
)


# ==========================================
# DRAW PARKING SLOTS
# ==========================================

for i, slot in enumerate(parking_slots):

    polygon = np.array(
        slot
    )

    if i + 1 in occupied_slots:

        ax.plot(
            polygon[:, 0],
            polygon[:, 1],
            color="red",
            linewidth=3
        )

    else:

        ax.plot(
            polygon[:, 0],
            polygon[:, 1],
            color="green",
            linewidth=3
        )


# ==========================================
# DRAW YOLO VEHICLES
# ==========================================

for result in results:

    for box in result.boxes:

        class_id = int(
            box.cls[0]
        )


        if class_id in [2, 5, 7]:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )


            rectangle = plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="blue",
                linewidth=2
            )


            ax.add_patch(
                rectangle
            )


# ==========================================
# DRAW ROBOT PATH
# ==========================================

path_x = [
    point[0]
    for point in robot_path
]

path_y = [
    point[1]
    for point in robot_path
]


ax.plot(
    path_x,
    path_y,
    "--",
    color="magenta",
    linewidth=3
)


# ==========================================
# DRAW TARGET
# ==========================================

ax.scatter(
    selected_target[0],
    selected_target[1],
    s=180,
    marker="*",
    color="yellow",
    edgecolors="black",
    zorder=10
)


ax.text(
    selected_target[0],
    selected_target[1] - 25,
    f"TARGET S{selected_slot}",
    fontsize=12,
    fontweight="bold"
)


# ==========================================
# DRAW LANE NODES
# ==========================================

for node in lane_path_nodes:

    point = lane_nodes[node]


    ax.scatter(
        point[0],
        point[1],
        s=35,
        color="yellow",
        edgecolors="black",
        zorder=5
    )


# ==========================================
# ROBOT
# ==========================================

robot, = ax.plot(
    [],
    [],
    "o",
    markersize=12,
    color="magenta"
)


robot_label = ax.text(
    robot_start[0],
    robot_start[1] - 25,
    "ROBOT",
    fontsize=10,
    fontweight="bold"
)


# ==========================================
# TITLE
# ==========================================

ax.set_title(
    f"VISION-BASED SMART PARKING ROBOT\n"
    f"Target: Slot {selected_slot} | "
    f"Free: {len(free_slots)} | "
    f"Occupied: {len(occupied_slots)}",
    fontsize=14,
    fontweight="bold"
)


ax.axis("off")


# ==========================================
# ANIMATION
# ==========================================

def update(frame_number):

    current_x = robot_path[
        frame_number
    ][0]

    current_y = robot_path[
        frame_number
    ][1]


    robot.set_data(
        [current_x],
        [current_y]
    )


    robot_label.set_position(
        (
            current_x,
            current_y - 25
        )
    )


    return robot, robot_label


animation = FuncAnimation(
    fig,
    update,
    frames=len(robot_path),
    interval=60,
    repeat=False
)


plt.show()
