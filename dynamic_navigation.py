import cv2
import numpy as np
import json
import math
import heapq
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ==========================================
# SETTINGS
# ==========================================

VIDEO_PATH = "data/videos/parking_vid.mp4"
SLOT_FILE = "parking_slots.json"

DISPLAY_WIDTH = 1000

# Robot starting position
ROBOT_START = (500, 700)

# Grid size
GRID_SIZE = 20

# Extra safety distance around cars
OBSTACLE_RADIUS = 45


# ==========================================
# LOAD YOLO
# ==========================================

model = YOLO("yolo11n.pt")


# ==========================================
# LOAD VIDEO FRAME
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()

ret, frame = cap.read()

cap.release()

if not ret:
    print("ERROR: Could not read video.")
    exit()


# ==========================================
# RESIZE FRAME
# ==========================================

original_height, original_width = frame.shape[:2]

scale = DISPLAY_WIDTH / original_width

display_height = int(
    original_height * scale
)

frame = cv2.resize(
    frame,
    (DISPLAY_WIDTH, display_height)
)


print(
    "Frame size:",
    frame.shape[1],
    "x",
    frame.shape[0]
)


# ==========================================
# LOAD PARKING SLOTS
# ==========================================

try:

    with open(SLOT_FILE, "r") as file:

        parking_slots = json.load(file)

except FileNotFoundError:

    print("ERROR: parking_slots.json not found.")
    exit()


# ==========================================
# YOLO DETECTION
# ==========================================

print("\nDetecting vehicles...")

results = model(
    frame,
    conf=0.20,
    verbose=False
)


vehicles = []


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

            vehicles.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "cx": center_x,
                    "cy": center_y
                }
            )


print(
    "Vehicles detected:",
    len(vehicles)
)


# ==========================================
# FIND FREE PARKING SLOTS
# ==========================================

free_slots = []

occupied_slots = []


for i, slot in enumerate(parking_slots):

    polygon = np.array(
        slot,
        dtype=np.int32
    )

    occupied = False


    for vehicle in vehicles:

        inside = cv2.pointPolygonTest(
            polygon,
            (
                vehicle["cx"],
                vehicle["cy"]
            ),
            False
        )

        if inside >= 0:

            occupied = True
            break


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


print(
    "Free slots:",
    [slot[0] for slot in free_slots]
)

print(
    "Occupied slots:",
    occupied_slots
)


# ==========================================
# SELECT NEAREST FREE SLOT
# ==========================================

if len(free_slots) == 0:

    print("No free parking slots available.")

    exit()


best_slot = None

best_distance = float("inf")


for slot_number, x, y in free_slots:

    distance = math.sqrt(
        (x - ROBOT_START[0]) ** 2 +
        (y - ROBOT_START[1]) ** 2
    )

    if distance < best_distance:

        best_distance = distance

        best_slot = (
            slot_number,
            x,
            y
        )


selected_slot = best_slot[0]

target = (
    best_slot[1],
    best_slot[2]
)


print("\n================================")
print("TARGET SELECTION")
print("================================")

print(
    "Selected slot:",
    selected_slot
)

print(
    "Target:",
    target
)

print("================================")


# ==========================================
# GRID FUNCTIONS
# ==========================================

frame_width = frame.shape[1]

frame_height = frame.shape[0]


grid_width = frame_width // GRID_SIZE

grid_height = frame_height // GRID_SIZE


def world_to_grid(point):

    x, y = point

    gx = int(x / GRID_SIZE)

    gy = int(y / GRID_SIZE)

    gx = max(
        0,
        min(
            gx,
            grid_width - 1
        )
    )

    gy = max(
        0,
        min(
            gy,
            grid_height - 1
        )
    )

    return gx, gy


def grid_to_world(point):

    gx, gy = point

    return (
        gx * GRID_SIZE + GRID_SIZE // 2,
        gy * GRID_SIZE + GRID_SIZE // 2
    )


# ==========================================
# CREATE OBSTACLE GRID
# ==========================================

obstacle_grid = np.zeros(
    (
        grid_height,
        grid_width
    ),
    dtype=np.uint8
)


# ==========================================
# ADD VEHICLES AS OBSTACLES
# ==========================================

for vehicle in vehicles:

    cx = vehicle["cx"]

    cy = vehicle["cy"]


    radius = OBSTACLE_RADIUS


    min_x = max(
        0,
        int((cx - radius) / GRID_SIZE)
    )

    max_x = min(
        grid_width - 1,
        int((cx + radius) / GRID_SIZE)
    )


    min_y = max(
        0,
        int((cy - radius) / GRID_SIZE)
    )

    max_y = min(
        grid_height - 1,
        int((cy + radius) / GRID_SIZE)
    )


    for gy in range(
        min_y,
        max_y + 1
    ):

        for gx in range(
            min_x,
            max_x + 1
        ):

            world_x, world_y = grid_to_world(
                (gx, gy)
            )


            distance = math.sqrt(
                (world_x - cx) ** 2 +
                (world_y - cy) ** 2
            )


            if distance <= radius:

                obstacle_grid[
                    gy,
                    gx
                ] = 1


# ==========================================
# IMPORTANT:
# DO NOT BLOCK TARGET SLOT
# ==========================================

target_grid = world_to_grid(target)

obstacle_grid[
    target_grid[1],
    target_grid[0]
] = 0


# ==========================================
# A* HEURISTIC
# ==========================================

def heuristic(a, b):

    return abs(
        a[0] - b[0]
    ) + abs(
        a[1] - b[1]
    )


# ==========================================
# A* PATH FINDING
# ==========================================

def astar(start, goal):

    open_set = []

    heapq.heappush(
        open_set,
        (
            0,
            start
        )
    )


    came_from = {}


    cost_so_far = {
        start: 0
    }


    directions = [

        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1)

    ]


    while open_set:

        _, current = heapq.heappop(
            open_set
        )


        if current == goal:

            path = []

            while current in came_from:

                path.append(current)

                current = came_from[current]


            path.append(start)

            path.reverse()

            return path


        for dx, dy in directions:

            neighbor = (
                current[0] + dx,
                current[1] + dy
            )


            if neighbor[0] < 0:
                continue

            if neighbor[0] >= grid_width:
                continue

            if neighbor[1] < 0:
                continue

            if neighbor[1] >= grid_height:
                continue


            # Skip obstacle
            if obstacle_grid[
                neighbor[1],
                neighbor[0]
            ] == 1:

                continue


            new_cost = (
                cost_so_far[current] + 1
            )


            if (
                neighbor not in cost_so_far
                or
                new_cost <
                cost_so_far[neighbor]
            ):

                cost_so_far[
                    neighbor
                ] = new_cost


                priority = (
                    new_cost
                    +
                    heuristic(
                        neighbor,
                        goal
                    )
                )


                heapq.heappush(
                    open_set,
                    (
                        priority,
                        neighbor
                    )
                )


                came_from[
                    neighbor
                ] = current


    return None


# ==========================================
# START AND GOAL GRID
# ==========================================

start_grid = world_to_grid(
    ROBOT_START
)

goal_grid = world_to_grid(
    target
)


print("\n================================")
print("A* PATH PLANNING")
print("================================")

print(
    "Start grid:",
    start_grid
)

print(
    "Goal grid:",
    goal_grid
)


# ==========================================
# FIND PATH
# ==========================================

grid_path = astar(
    start_grid,
    goal_grid
)


if grid_path is None:

    print(
        "\nWARNING: No safe path found."
    )

    print(
        "Try reducing OBSTACLE_RADIUS."
    )

    exit()


print(
    "Safe path found!"
)

print(
    "Path nodes:",
    len(grid_path)
)


# ==========================================
# CONVERT GRID TO WORLD
# ==========================================

robot_path = [

    grid_to_world(point)

    for point in grid_path

]


# ==========================================
# PATH DISTANCE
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


print(
    "Path distance:",
    round(
        total_distance,
        2
    )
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
# DRAW VEHICLES
# ==========================================

for vehicle in vehicles:

    rectangle = plt.Rectangle(

        (
            vehicle["x1"],
            vehicle["y1"]
        ),

        vehicle["x2"] - vehicle["x1"],

        vehicle["y2"] - vehicle["y1"],

        fill=False,

        edgecolor="blue",

        linewidth=2

    )

    ax.add_patch(
        rectangle
    )


# ==========================================
# DRAW PARKING SLOTS
# ==========================================

for i, slot in enumerate(
    parking_slots
):

    polygon = np.array(
        slot
    )


    if i + 1 in occupied_slots:

        color = "red"

    else:

        color = "green"


    ax.plot(
        polygon[:, 0],
        polygon[:, 1],
        color=color,
        linewidth=3
    )


# ==========================================
# DRAW OBSTACLE AREAS
# ==========================================

for vehicle in vehicles:

    circle = plt.Circle(

        (
            vehicle["cx"],
            vehicle["cy"]
        ),

        OBSTACLE_RADIUS,

        fill=False,

        edgecolor="orange",

        linewidth=2,

        linestyle="--"

    )

    ax.add_patch(
        circle
    )


# ==========================================
# DRAW SAFE A* PATH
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

    color="magenta",

    linewidth=3,

    linestyle="--"

)


# ==========================================
# DRAW START
# ==========================================

ax.scatter(

    ROBOT_START[0],

    ROBOT_START[1],

    s=180,

    marker="o",

    color="cyan",

    edgecolors="black",

    zorder=10

)


ax.text(

    ROBOT_START[0],

    ROBOT_START[1] - 25,

    "ROBOT START",

    fontsize=10,

    fontweight="bold"

)


# ==========================================
# DRAW TARGET
# ==========================================

ax.scatter(

    target[0],

    target[1],

    s=200,

    marker="*",

    color="yellow",

    edgecolors="black",

    zorder=10

)


ax.text(

    target[0],

    target[1] - 25,

    f"TARGET S{selected_slot}",

    fontsize=11,

    fontweight="bold"

)


# ==========================================
# TITLE
# ==========================================

ax.set_title(

    f"DYNAMIC OBSTACLE AVOIDANCE\n"
    f"Target: Slot {selected_slot} | "
    f"Vehicles: {len(vehicles)} | "
    f"A* Safe Path",

    fontsize=14,

    fontweight="bold"

)


ax.axis("off")


# ==========================================
# ROBOT ANIMATION
# ==========================================

robot, = ax.plot(

    [],

    [],

    "o",

    markersize=12,

    color="magenta"

)


robot_label = ax.text(

    ROBOT_START[0],

    ROBOT_START[1] - 25,

    "ROBOT",

    fontsize=10,

    fontweight="bold"

)


def update(frame_number):

    x, y = robot_path[
        frame_number
    ]


    robot.set_data(
        [x],
        [y]
    )


    robot_label.set_position(
        (
            x,
            y - 25
        )
    )


    return (
        robot,
        robot_label
    )


animation = FuncAnimation(

    fig,

    update,

    frames=len(robot_path),

    interval=50,

    repeat=False

)


plt.show()