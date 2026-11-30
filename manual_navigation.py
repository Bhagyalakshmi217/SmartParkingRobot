
import cv2
import numpy as np
import json
import math
import heapq
from ultralytics import YOLO


# ==========================================
# SETTINGS
# ==========================================

VIDEO_PATH = "data/videos/parking_vid.mp4"
SLOT_FILE = "parking_slots.json"

DISPLAY_WIDTH = 1000

ROBOT_START = (500, 700)

GRID_SIZE = 20

OBSTACLE_RADIUS = 45


# ==========================================
# LOAD YOLO
# ==========================================

print("Loading YOLO model...")

model = YOLO("yolo11n.pt")

print("YOLO loaded successfully.")


# ==========================================
# LOAD PARKING SLOTS
# ==========================================

try:

    with open(SLOT_FILE, "r") as file:
        parking_slots = json.load(file)

except FileNotFoundError:

    print("ERROR: parking_slots.json not found.")
    exit()


print(
    f"{len(parking_slots)} parking slots loaded."
)


# ==========================================
# OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("ERROR: Could not open video.")
    exit()


print("Video opened successfully.")


# ==========================================
# ROBOT STATE
# ==========================================

robot_position = ROBOT_START

selected_slot = None

selected_target = None

robot_path = []

path_index = 0

frame_count = 0


# ==========================================
# MOUSE STATE
# ==========================================

mouse_x = 0
mouse_y = 0

manual_selection_requested = False


# ==========================================
# A* FUNCTIONS
# ==========================================

def world_to_grid(
    point,
    grid_size,
    grid_width,
    grid_height
):

    x, y = point

    gx = int(x / grid_size)

    gy = int(y / grid_size)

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


def grid_to_world(
    point,
    grid_size
):

    gx, gy = point

    return (
        gx * grid_size + grid_size // 2,
        gy * grid_size + grid_size // 2
    )


def heuristic(a, b):

    return (
        abs(a[0] - b[0])
        +
        abs(a[1] - b[1])
    )


def astar(
    start,
    goal,
    obstacle_grid,
    grid_width,
    grid_height
):

    open_set = []

    heapq.heappush(
        open_set,
        (0, start)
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


            # Vehicle obstacle
            if obstacle_grid[
                neighbor[1],
                neighbor[0]
            ] == 1:

                continue


            new_cost = (
                cost_so_far[current]
                + 1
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
# MOUSE CALLBACK
# ==========================================

def mouse_callback(
    event,
    x,
    y,
    flags,
    param
):

    global mouse_x
    global mouse_y
    global manual_selection_requested

    if event == cv2.EVENT_MOUSEMOVE:

        mouse_x = x
        mouse_y = y


    if event == cv2.EVENT_LBUTTONDOWN:

        mouse_x = x
        mouse_y = y

        manual_selection_requested = True


# ==========================================
# CREATE WINDOW
# ==========================================

window_name = "Manual Smart Parking Robot"

cv2.namedWindow(window_name)

cv2.setMouseCallback(
    window_name,
    mouse_callback
)


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("\nVideo finished.")

        break


    frame_count += 1


    # ======================================
    # RESIZE
    # ======================================

    original_height, original_width = (
        frame.shape[:2]
    )


    scale = (
        DISPLAY_WIDTH
        /
        original_width
    )


    display_height = int(
        original_height * scale
    )


    frame = cv2.resize(
        frame,
        (
            DISPLAY_WIDTH,
            display_height
        )
    )


    frame_height, frame_width = (
        frame.shape[:2]
    )


    # ======================================
    # GRID
    # ======================================

    grid_width = (
        frame_width // GRID_SIZE
    )

    grid_height = (
        frame_height // GRID_SIZE
    )


    # ======================================
    # YOLO VEHICLE DETECTION
    # ======================================

    results = model(
        frame,
        conf=0.20,
        verbose=False
    )


    vehicles = []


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


            # Vehicle box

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


    # ======================================
    # PARKING SLOT STATUS
    # ======================================

    free_slots = []

    occupied_slots = []


    slot_centers = {}


    for i, slot in enumerate(
        parking_slots
    ):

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


        # Calculate slot center

        moments = cv2.moments(
            polygon
        )


        if moments["m00"] != 0:

            center_x = int(
                moments["m10"]
                /
                moments["m00"]
            )

            center_y = int(
                moments["m01"]
                /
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


        slot_number = i + 1


        slot_centers[
            slot_number
        ] = (
            center_x,
            center_y
        )


        # ==================================
        # SLOT STATUS
        # ==================================

        if occupied:

            occupied_slots.append(
                slot_number
            )

            color = (0, 0, 255)

            status = "OCCUPIED"

        else:

            free_slots.append(
                slot_number
            )

            color = (0, 255, 0)

            status = "FREE"


        # ==================================
        # SELECTED SLOT
        # ==================================

        if selected_slot == slot_number:

            color = (255, 0, 255)

            status = "TARGET"


        # ==================================
        # DRAW SLOT
        # ==================================

        cv2.polylines(
            frame,
            [polygon],
            True,
            color,
            3
        )


        cv2.putText(
            frame,
            f"S{slot_number}",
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


    # ======================================
    # MANUAL SLOT SELECTION
    # ======================================

    if manual_selection_requested:

        manual_selection_requested = False


        clicked_slot = None


        for i, slot in enumerate(
            parking_slots
        ):

            polygon = np.array(
                slot,
                dtype=np.int32
            )


            inside = cv2.pointPolygonTest(
                polygon,
                (
                    mouse_x,
                    mouse_y
                ),
                False
            )


            if inside >= 0:

                clicked_slot = i + 1

                break


        if clicked_slot is not None:

            # ==============================
            # CHECK OCCUPIED
            # ==============================

            if clicked_slot in occupied_slots:

                print(
                    f"\nS{clicked_slot} is OCCUPIED."
                )

                print(
                    "Please select a FREE slot."
                )


                selected_slot = None

                selected_target = None

                robot_path = []

                path_index = 0


            else:

                # ==========================
                # ACCEPT TARGET
                # ==========================

                selected_slot = (
                    clicked_slot
                )


                selected_target = (
                    slot_centers[
                        clicked_slot
                    ]
                )


                robot_path = []

                path_index = 0


                print(
                    f"\nManual target selected: "
                    f"S{selected_slot}"
                )


                print(
                    "Target:",
                    selected_target
                )


        else:

            print(
                "\nYou clicked outside a "
                "parking slot."
            )


    # ======================================
    # BUILD OBSTACLE GRID
    # ======================================

    obstacle_grid = np.zeros(
        (
            grid_height,
            grid_width
        ),
        dtype=np.uint8
    )


    for vehicle in vehicles:

        cx = vehicle["cx"]

        cy = vehicle["cy"]


        radius = OBSTACLE_RADIUS


        min_x = max(
            0,
            int(
                (cx - radius)
                /
                GRID_SIZE
            )
        )


        max_x = min(
            grid_width - 1,
            int(
                (cx + radius)
                /
                GRID_SIZE
            )
        )


        min_y = max(
            0,
            int(
                (cy - radius)
                /
                GRID_SIZE
            )
        )


        max_y = min(
            grid_height - 1,
            int(
                (cy + radius)
                /
                GRID_SIZE
            )
        )


        for gy in range(
            min_y,
            max_y + 1
        ):

            for gx in range(
                min_x,
                max_x + 1
            ):

                world_x, world_y = (
                    grid_to_world(
                        (
                            gx,
                            gy
                        ),
                        GRID_SIZE
                    )
                )


                distance = math.sqrt(

                    (
                        world_x - cx
                    ) ** 2

                    +

                    (
                        world_y - cy
                    ) ** 2

                )


                if distance <= radius:

                    obstacle_grid[
                        gy,
                        gx
                    ] = 1


    # ======================================
    # A* PATH PLANNING
    # ======================================

    if selected_target is not None:

        start_grid = world_to_grid(

            robot_position,

            GRID_SIZE,

            grid_width,

            grid_height

        )


        goal_grid = world_to_grid(

            selected_target,

            GRID_SIZE,

            grid_width,

            grid_height

        )


        # Allow robot to enter target slot

        obstacle_grid[
            goal_grid[1],
            goal_grid[0]
        ] = 0


        grid_path = astar(

            start_grid,

            goal_grid,

            obstacle_grid,

            grid_width,

            grid_height

        )


        if grid_path is not None:

            robot_path = [

                grid_to_world(
                    point,
                    GRID_SIZE
                )

                for point in grid_path

            ]


        else:

            robot_path = []

            path_index = 0


    # ======================================
    # MOVE ROBOT
    # ======================================

    if len(robot_path) > 0:

        if path_index < len(robot_path):

            robot_position = (
                robot_path[path_index]
            )

            path_index += 1


    # ======================================
    # DRAW ROBOT PATH
    # ======================================

    if len(robot_path) > 1:

        for i in range(
            1,
            len(robot_path)
        ):

            cv2.line(

                frame,

                robot_path[i - 1],

                robot_path[i],

                (255, 0, 255),

                2

            )


    # ======================================
    # DRAW OBSTACLE SAFETY ZONES
    # ======================================

    for vehicle in vehicles:

        cv2.circle(

            frame,

            (
                vehicle["cx"],
                vehicle["cy"]
            ),

            OBSTACLE_RADIUS,

            (0, 165, 255),

            2

        )


    # ======================================
    # DRAW ROBOT
    # ======================================

    cv2.circle(

        frame,

        robot_position,

        12,

        (255, 0, 255),

        -1

    )


    cv2.circle(

        frame,

        robot_position,

        17,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        "ROBOT",

        (
            robot_position[0] - 30,
            robot_position[1] - 20
        ),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 0, 255),

        2

    )


    # ======================================
    # TARGET MARKER
    # ======================================

    if selected_target is not None:

        cv2.drawMarker(

            frame,

            selected_target,

            (0, 255, 255),

            cv2.MARKER_STAR,

            30,

            3

        )


        cv2.putText(

            frame,

            f"TARGET S{selected_slot}",

            (
                selected_target[0] - 50,
                selected_target[1] - 25
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (0, 255, 255),

            2

        )


    # ======================================
    # INFORMATION PANEL
    # ======================================

    cv2.rectangle(

        frame,

        (10, 10),

        (370, 180),

        (0, 0, 0),

        -1

    )


    cv2.putText(

        frame,

        f"FREE: {len(free_slots)}",

        (25, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (0, 255, 0),

        2

    )


    cv2.putText(

        frame,

        f"OCCUPIED: {len(occupied_slots)}",

        (25, 70),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 0, 255),

        2

    )


    cv2.putText(

        frame,

        f"VEHICLES: {len(vehicles)}",

        (25, 100),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2

    )


    if selected_slot is not None:

        target_text = (
            f"TARGET: S{selected_slot}"
        )

    else:

        target_text = "TARGET: NONE"


    cv2.putText(

        frame,

        target_text,

        (25, 130),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 255, 255),

        2

    )


    cv2.putText(

        frame,

        "CLICK FREE SLOT | Q = QUIT",

        (25, 160),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    # ======================================
    # DISPLAY
    # ======================================

    cv2.imshow(
        window_name,
        frame
    )


    key = cv2.waitKey(1) & 0xFF


    if key == ord("q"):

        break


# ==========================================
# CLEANUP
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("\nManual navigation finished.")