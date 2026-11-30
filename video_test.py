import cv2
import numpy as np
import json
import math
from ultralytics import YOLO


# ==========================================
# LOAD YOLO MODEL
# ==========================================

model = YOLO("yolo11n.pt")


# ==========================================
# OPEN VIDEO
# ==========================================

video_path = "data/videos/parking_vid.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Video could not be opened.")
    exit()

print("Video opened successfully.")


# ==========================================
# LOAD PARKING SLOTS
# ==========================================

try:

    with open("parking_slots.json", "r") as file:

        parking_slots = json.load(file)

except FileNotFoundError:

    print("ERROR: parking_slots.json not found.")

    print("Run select_slots.py first.")

    cap.release()

    exit()


print(
    f"{len(parking_slots)} parking slots loaded."
)


# ==========================================
# ROBOT START POSITION
# ==========================================

robot_start = (500, 700)


# ==========================================
# MAIN VIDEO LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Video finished.")

        break


    # ======================================
    # RESIZE VIDEO
    # ======================================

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


    # ======================================
    # YOLO DETECTION
    # ======================================

    results = model(
        frame,
        conf=0.20,
        verbose=False
    )


    car_centers = []


    # ======================================
    # DETECT VEHICLES
    # ======================================

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            # Car, bus and truck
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


                # Draw vehicle box

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )


                label = "CAR"

                if class_id == 5:
                    label = "BUS"

                elif class_id == 7:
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
    # FIND FREE / OCCUPIED SLOTS
    # ======================================

    free_slots = []

    occupied_slots = []


    for i, slot in enumerate(parking_slots):

        polygon = np.array(
            slot,
            dtype=np.int32
        )


        occupied = False


        # Check vehicle centers

        for car_x, car_y in car_centers:

            inside = cv2.pointPolygonTest(
                polygon,
                (car_x, car_y),
                False
            )


            if inside >= 0:

                occupied = True

                break


        # ==================================
        # FIND SLOT CENTER
        # ==================================

        center_x = int(
            np.mean(polygon[:, 0])
        )

        center_y = int(
            np.mean(polygon[:, 1])
        )


        # ==================================
        # SLOT STATUS
        # ==================================

        if occupied:

            color = (0, 0, 255)

            status = "OCCUPIED"

            occupied_slots.append(i + 1)

        else:

            color = (0, 255, 0)

            status = "FREE"

            free_slots.append(
                (
                    i + 1,
                    center_x,
                    center_y
                )
            )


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


        # Slot number

        cv2.putText(
            frame,
            f"S{i + 1}",
            (
                center_x - 15,
                center_y - 10
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )


        # Status

        cv2.putText(
            frame,
            status,
            (
                center_x - 55,
                center_y + 20
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2
        )


    # ==========================================
    # AUTOMATIC BEST SLOT SELECTION
    # ==========================================

    best_slot = None

    best_distance = float("inf")


    if len(free_slots) > 0:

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


    # ==========================================
    # DISPLAY BEST SLOT
    # ==========================================

    if best_slot is not None:

        selected_slot = best_slot[0]

        target_x = best_slot[1]

        target_y = best_slot[2]


        # Highlight selected slot

        selected_polygon = np.array(
            parking_slots[selected_slot - 1],
            dtype=np.int32
        )


        cv2.polylines(
            frame,
            [selected_polygon],
            True,
            (255, 0, 255),
            6
        )


        # Draw target point

        cv2.circle(
            frame,
            (target_x, target_y),
            10,
            (255, 0, 255),
            -1
        )


        # Display selection

        cv2.putText(
            frame,
            f"BEST SLOT: S{selected_slot}",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 255),
            2
        )


        cv2.putText(
            frame,
            f"Distance: {best_distance:.1f}",
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2
        )


    else:

        cv2.putText(
            frame,
            "NO FREE PARKING SLOT",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # ==========================================
    # DISPLAY COUNTS
    # ==========================================

    cv2.rectangle(
        frame,
        (10, 10),
        (300, 105),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        f"FREE: {len(free_slots)}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"OCCUPIED: {len(occupied_slots)}",
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    # ==========================================
    # DISPLAY VIDEO
    # ==========================================

    cv2.imshow(
        "Smart Parking - Automatic Slot Selection",
        frame
    )


    # ==========================================
    # PRESS Q TO EXIT
    # ==========================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ==========================================
# RELEASE
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("Program finished.")