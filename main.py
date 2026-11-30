import heapq
from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math

# --------------------------------------------------
# 1. Load YOLO model
# --------------------------------------------------

model = YOLO("yolo11n.pt")

# --------------------------------------------------
# 2. Load image
# --------------------------------------------------

image = cv2.imread("data/images/parking.jpg")

if image is None:
    print("Error: Image not found")
    exit()

image = cv2.resize(image, (1000, 750))

# Convert image for matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# --------------------------------------------------
# 3. Parking slots
# --------------------------------------------------

parking_slots = [
    [(702, 333), (765, 353), (728, 475), (663, 452)],
    [(452, 260), (508, 276), (471, 390), (407, 372)],
    [(374, 111), (436, 127), (391, 234), (331, 219)],
    [(314, 93), (265, 202), (210, 184), (256, 74)],
    [(299, 464), (366, 484), (318, 609), (255, 588)],
    [(175, 424), (113, 401), (59, 526), (123, 546)],
    [(329, 223), (279, 331), (224, 318), (264, 201)],
    [(797, 234), (858, 253), (827, 372), (769, 350)],
    [(737, 7), (796, 25), (766, 113), (704, 101)],
    [(493, 525), (562, 543), (520, 673), (450, 646)]
]

# --------------------------------------------------
# 4. YOLO vehicle detection
# --------------------------------------------------

results = model(image, conf=0.20)

cars = []

for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id == 2:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            cars.append((center_x, center_y))

# --------------------------------------------------
# 5. Detect FREE / OCCUPIED slots
# --------------------------------------------------

free_slots = []
occupied_slots = []

for i, points in enumerate(parking_slots):

    polygon = np.array(points, dtype=np.int32)

    occupied = False

    for car_x, car_y in cars:

        inside = cv2.pointPolygonTest(
            polygon,
            (float(car_x), float(car_y)),
            False
        )

        if inside >= 0:
            occupied = True
            break

    center_x = int(np.mean([p[0] for p in points]))
    center_y = int(np.mean([p[1] for p in points]))

    if occupied:
        occupied_slots.append(i + 1)

    else:
        free_slots.append(
            (i + 1, center_x, center_y)
        )

# --------------------------------------------------
# 6. Robot starting position
# --------------------------------------------------

robot_start = (100, 700)


# --------------------------------------------------
# SMART PARKING SLOT RANKING
# --------------------------------------------------

robot_start = (500, 700)

print("\n================================")
print("SMART PARKING SLOT SELECTION")
print("================================")

if len(free_slots) == 0:
    print("No free parking slots available.")
    exit()

slot_scores = []

for slot_number, x, y in free_slots:

    distance = math.sqrt(
        (x - robot_start[0]) ** 2 +
        (y - robot_start[1]) ** 2
    )

    # Lower distance = better slot
    score = distance

    slot_scores.append(
        (slot_number, x, y, distance, score)
    )

# Sort slots according to score
slot_scores.sort(key=lambda item: item[4])

print("\nFREE SLOT RANKING")
print("----------------------------")

for rank, slot in enumerate(slot_scores, start=1):

    slot_number, x, y, distance, score = slot

    print(
        f"{rank}. Slot {slot_number} "
        f"| Distance: {distance:.2f} "
        f"| Score: {score:.2f}"
    )

# Select the best-ranked slot
best_slot = slot_scores[0]

selected_slot = best_slot[0]
selected_target = (best_slot[1], best_slot[2])

print("\nBEST SLOT SELECTED")
print("----------------------------")
print("Slot   :", selected_slot)
print("Target :", selected_target)
print("Score  :", round(best_slot[4], 2))
print("----------------------------")


# --------------------------------------------------
# 8. LANE-BASED PATH PLANNING
# --------------------------------------------------

import heapq
import math
# --------------------------------------------------
# CREATE HORIZONTAL / VERTICAL ROAD SEGMENT
# --------------------------------------------------

def make_segment(start, end, step=10):

    points = []

    x1, y1 = start
    x2, y2 = end

    # Move horizontally
    while x1 != x2:

        if x2 > x1:
            x1 = min(x1 + step, x2)
        else:
            x1 = max(x1 - step, x2)

        points.append((x1, y1))

    # Move vertically
    while y1 != y2:

        if y2 > y1:
            y1 = min(y1 + step, y2)
        else:
            y1 = max(y1 - step, y2)

        points.append((x1, y1))

    return points


# --------------------------------------------------
# Robot starting position
# --------------------------------------------------

robot_start = (500, 700)


# --------------------------------------------------
# Parking slot centers
# --------------------------------------------------

slot_centers = {}

for i, points in enumerate(parking_slots):

    polygon = np.array(points)

    center_x = int(np.mean(polygon[:, 0]))
    center_y = int(np.mean(polygon[:, 1]))

    slot_centers[i + 1] = (center_x, center_y)


# --------------------------------------------------
# SAFE DRIVING LANE NETWORK
#
# IMPORTANT:
# These points represent ROAD positions,
# NOT parking-space positions.
# --------------------------------------------------

lane_nodes = {

    # Bottom driving road
    "START": (500, 700),

    "B1": (350, 700),
    "B2": (250, 700),
    "B3": (150, 700),

    # Lower central road
    "L1": (250, 620),
    "L2": (350, 620),
    "L3": (450, 620),
    "L4": (600, 620),

    # Central driving lane
    "C1": (350, 500),
    "C2": (350, 400),
    "C3": (450, 400),
    "C4": (550, 400),
    "C5": (700, 400),

    # Upper driving lane
    "U1": (350, 350),
    "U2": (450, 350),
    "U3": (550, 350),
    "U4": (700, 350),

    # Right-side driving road
    "R1": (800, 600),
    "R2": (800, 500),
    "R3": (800, 400),
    "R4": (800, 300),
    "R5": (800, 200)
}


# --------------------------------------------------
# ROAD CONNECTIONS
# --------------------------------------------------

lane_connections = [

    # Bottom road
    ("START", "B1"),
    ("B1", "B2"),
    ("B2", "B3"),

    # Bottom → lower road
    ("B1", "L2"),
    ("L2", "L1"),
    ("L2", "L3"),
    ("L3", "L4"),

    # Lower → central lane
    ("L1", "C1"),
    ("L2", "C2"),
    ("L3", "C3"),
    ("L4", "R1"),

    # Central lane
    ("C1", "C2"),
    ("C2", "C3"),
    ("C3", "C4"),
    ("C4", "C5"),

    # Central → upper lane
    ("C2", "U1"),
    ("C3", "U2"),
    ("C4", "U3"),
    ("C5", "U4"),

    # Upper lane
    ("U1", "U2"),
    ("U2", "U3"),
    ("U3", "U4"),

    # Right road
    ("R1", "R2"),
    ("R2", "R3"),
    ("R3", "R4"),
    ("R4", "R5"),

    # Upper lane → right road
    ("U4", "R4"),
]


# --------------------------------------------------
# BUILD GRAPH
# --------------------------------------------------

graph = {}

for node in lane_nodes:

    graph[node] = []


for a, b in lane_connections:

    x1, y1 = lane_nodes[a]
    x2, y2 = lane_nodes[b]

    distance = math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )

    graph[a].append((b, distance))
    graph[b].append((a, distance))


# --------------------------------------------------
# SHORTEST PATH ON ROAD NETWORK
# --------------------------------------------------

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

    # Reconstruct path

    path = []

    current = goal_node

    while current in previous:

        path.append(current)

        current = previous[current]

    path.append(start_node)

    path.reverse()

    return path


# --------------------------------------------------
# FIND BEST LANE NODE FOR TARGET SLOT
# --------------------------------------------------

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


# --------------------------------------------------
# SELECT FREE SLOT
# --------------------------------------------------

print("\nAvailable FREE slots:")

for slot_number, x, y in free_slots:

    print(
        f"Slot {slot_number}"
    )


while True:

    try:

        selected_slot = int(
            input(
                "\nEnter the FREE slot number "
                "you want the robot to reach: "
            )
        )

        selected_target = None

        for slot_number, x, y in free_slots:

            if slot_number == selected_slot:

                selected_target = (x, y)

                break

        if selected_target is not None:

            break

        print(
            "That slot is not FREE. "
            "Please choose a FREE slot."
        )

    except ValueError:

        print(
            "Please enter a valid slot number."
        )


target_x, target_y = selected_target


# --------------------------------------------------
# FIND NEAREST ROAD NODE
# --------------------------------------------------

target_lane = nearest_lane_node(
    selected_target
)


# --------------------------------------------------
# CALCULATE SHORTEST ROAD ROUTE
# --------------------------------------------------

lane_path_nodes = shortest_lane_path(
    "START",
    target_lane
)


# --------------------------------------------------
# CONVERT NODE PATH INTO ROBOT PATH
# --------------------------------------------------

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


# --------------------------------------------------
# FINAL MOVEMENT INTO PARKING SLOT
# --------------------------------------------------

final_segment = make_segment(
    robot_path[-1],
    selected_target,
    step=10
)

robot_path.extend(
    final_segment
)


# --------------------------------------------------
# DISTANCE
# --------------------------------------------------

total_distance = 0

for i in range(1, len(robot_path)):

    x1, y1 = robot_path[i - 1]
    x2, y2 = robot_path[i]

    total_distance += math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# --------------------------------------------------
# PRINT NAVIGATION INFORMATION
# --------------------------------------------------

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
    "Road Node   :",
    target_lane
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


# --------------------------------------------------
# 11. Prepare image
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(13, 9)
)

ax.imshow(image_rgb)

ax.set_title(
    f"VISION-BASED SMART PARKING ROBOT\n"
    f"Target: Slot {selected_slot} | "
    f"Free: {len(free_slots)} | "
    f"Occupied: {len(occupied_slots)}",
    fontsize=14,
    fontweight="bold"
)

ax.axis("off")


# --------------------------------------------------
# 12. Draw parking slots
# --------------------------------------------------

for i, points in enumerate(parking_slots):

    polygon = np.array(points)

    if i + 1 in occupied_slots:

        color = "red"
        status = "OCCUPIED"

    else:

        color = "lime"
        status = "FREE"

    polygon_closed = np.vstack(
        [polygon, polygon[0]]
    )

    ax.plot(
        polygon_closed[:, 0],
        polygon_closed[:, 1],
        color=color,
        linewidth=2
    )

    center_x = int(
        np.mean(polygon[:, 0])
    )

    center_y = int(
        np.mean(polygon[:, 1])
    )

    ax.text(
        center_x,
        center_y,
        f"S{i + 1}\n{status}",
        color=color,
        fontsize=8,
        fontweight="bold",
        ha="center"
    )
    
    # --------------------------------------------------
# Draw detected vehicles
# --------------------------------------------------

for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id == 2:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            # Vehicle bounding box
            ax.add_patch(
                plt.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor="blue",
                    linewidth=2
                )
            )

            # Vehicle label
            ax.text(
                x1,
                y1 - 5,
                "CAR",
                color="blue",
                fontsize=8,
                fontweight="bold"
            )


# --------------------------------------------------
# 13. Draw planned lane route
# --------------------------------------------------

# --------------------------------------------------
# 13. Draw planned lane route
# --------------------------------------------------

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
    linewidth=3,
    alpha=0.9
)

# Draw lane waypoints
for node in lane_path_nodes:

    point = lane_nodes[node]

    ax.scatter(
        point[0],
        point[1],
        s=30,
        color="yellow",
        edgecolors="black",
        zorder=5
    )

# --------------------------------------------------
# 14. Draw TARGET
# --------------------------------------------------

ax.scatter(
    target_x,
    target_y,
    s=250,
    marker="*",
    color="yellow",
    edgecolors="black",
    zorder=6
)

ax.text(
    target_x,
    target_y - 25,
    "TARGET",
    color="yellow",
    fontsize=12,
    fontweight="bold",
    ha="center"
)


# --------------------------------------------------
# 15. Robot
# --------------------------------------------------

robot, = ax.plot(
    [robot_start[0]],
    [robot_start[1]],
    marker="o",
    markersize=16,
    color="magenta"
)

robot_label = ax.text(
    robot_start[0],
    robot_start[1] - 25,
    "ROBOT",
    color="magenta",
    fontsize=12,
    fontweight="bold",
    ha="center"
)


# --------------------------------------------------
# 16. Animation
# --------------------------------------------------

def update(frame):

    current_x = robot_path[frame][0]
    current_y = robot_path[frame][1]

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