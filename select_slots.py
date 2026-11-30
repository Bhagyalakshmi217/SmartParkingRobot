import cv2
import json

# ==========================================
# VIDEO
# ==========================================

video_path = "data/videos/parking_vid.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Video could not be opened.")
    exit()

# Read first frame
ret, frame = cap.read()

cap.release()

if not ret:
    print("ERROR: Could not read video frame.")
    exit()


# ==========================================
# RESIZE FRAME
# ==========================================

display_width = 1000

height, width = frame.shape[:2]

scale = display_width / width

display_height = int(height * scale)

frame = cv2.resize(
    frame,
    (display_width, display_height)
)


# ==========================================
# VARIABLES
# ==========================================

points = []

parking_slots = []

slot_number = 1


# ==========================================
# MOUSE FUNCTION
# ==========================================

def mouse_callback(event, x, y, flags, param):

    global points
    global parking_slots
    global slot_number

    # Left mouse click
    if event == cv2.EVENT_LBUTTONDOWN:

        points.append((x, y))

        print(
            f"Point {len(points)}: ({x}, {y})"
        )

        # Draw clicked point
        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 255),
            -1
        )

        # Draw temporary lines
        if len(points) > 1:

            cv2.line(
                frame,
                points[-2],
                points[-1],
                (0, 255, 255),
                2
            )

        # Four points completed
        if len(points) == 4:

            # Close polygon
            cv2.line(
                frame,
                points[3],
                points[0],
                (0, 255, 255),
                2
            )

            parking_slots.append(points.copy())

            print(
                f"Slot {slot_number} saved!"
            )

            slot_number += 1

            points.clear()


# ==========================================
# WINDOW
# ==========================================

cv2.namedWindow(
    "Parking Slot Selection"
)

cv2.setMouseCallback(
    "Parking Slot Selection",
    mouse_callback
)


# ==========================================
# INSTRUCTIONS
# ==========================================

print("\n======================================")
print("PARKING SLOT CALIBRATION")
print("======================================")

print("\nClick 4 corners for each parking space.")

print("\nIMPORTANT:")
print("Click ONLY on the ground parking spaces.")
print("Do NOT click on the sky or buildings.")

print("\nOrder:")
print("1 -> Top-left")
print("2 -> Top-right")
print("3 -> Bottom-right")
print("4 -> Bottom-left")

print("\nAfter selecting all slots:")
print("Press S to SAVE")

print("\nPress R to RESET current slot")

print("Press Q to QUIT")

print("======================================\n")


# ==========================================
# DISPLAY
# ==========================================

while True:

    cv2.imshow(
        "Parking Slot Selection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF


    # ======================================
    # SAVE
    # ======================================

    if key == ord("s"):

        with open(
            "parking_slots.json",
            "w"
        ) as file:

            json.dump(
                parking_slots,
                file
            )

        print("\n======================================")
        print("SUCCESS!")
        print(
            f"{len(parking_slots)} parking slots saved."
        )
        print("File: parking_slots.json")
        print("======================================")

        break


    # ======================================
    # RESET CURRENT SLOT
    # ======================================

    elif key == ord("r"):

        points.clear()

        print(
            "Current slot reset."
        )


    # ======================================
    # QUIT
    # ======================================

    elif key == ord("q"):

        print(
            "Calibration cancelled."
        )

        break


cv2.destroyAllWindows()