# -----------------------------------------
# Terrain Detection + Data Collection + Visualization
# -----------------------------------------

#visual analytics of surface data


import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
import time

# -----------------------------
# Compute Texture Score
# -----------------------------
def compute_texture(frame_gray):
    laplacian = cv2.Laplacian(frame_gray, cv2.CV_64F)
    texture_score = np.var(laplacian)
    return texture_score

# -----------------------------
# Detect & Label Terrains (Persistent Small Text)
# -----------------------------
def detect_and_label_terrain(frame, memory, memory_duration=2.0, update_interval=0.8):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    current_time = time.time()

    color_ranges = {
        "Road": ((0, 0, 70), (180, 50, 160)),
        "Grass": ((35, 60, 60), (85, 255, 255)),
        "Sand": ((15, 80, 80), (30, 255, 255)),
        "Water": ((95, 60, 60), (130, 255, 255)),
        "Tree": ((40, 40, 20), (85, 255, 160))
    }

    color_map = {
        "Road": (200, 200, 200),
        "Grass": (0, 255, 0),
        "Sand": (0, 255, 255),
        "Water": (255, 0, 0),
        "Tree": (0, 150, 0)
    }

    overlay = frame.copy()
    detected_labels = []

    for label, (lower, upper) in color_ranges.items():
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.medianBlur(mask, 5)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 1500]

        if len(valid_contours) > 0:
            detected_labels.append(label)

            # Update only if enough time passed
            if (label not in memory) or (current_time - memory[label]["time"] > update_interval):
                region_points = []
                for cnt in valid_contours:
                    region_mask = np.zeros_like(mask)
                    cv2.drawContours(region_mask, [cnt], -1, 255, -1)
                    ys, xs = np.where(region_mask > 0)
                    if len(xs) > 0:
                        points = [(xs[i], ys[i]) for i in np.random.choice(len(xs), min(40, len(xs)), replace=False)]
                        region_points.extend(points)
                memory[label] = {"points": region_points, "time": current_time}

    # Draw memory points
    for label in list(memory.keys()):
        if current_time - memory[label]["time"] < memory_duration:
            for (x, y) in memory[label]["points"]:
                cv2.putText(overlay, label.lower(), (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_map[label], 1, cv2.LINE_AA)
        else:
            del memory[label]


    texture_score = compute_texture(gray)
    if texture_score < 100:
        texture_type = "Smooth"
    elif texture_score < 400:
        texture_type = "Medium"
    else:
        texture_type = "Rough"

    return overlay, detected_labels, texture_score, memory

# -----------------------------
# Video Capture + Data Storage
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

memory = {}
frame_number = 0

# Data storage
terrain_history = {"Grass": [], "Road": [], "Sand": [], "Water": [], "Tree": []}
texture_history = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    result_frame, labels, tex_score, memory = detect_and_label_terrain(frame, memory)

    # Update terrain counts for this frame
    counts = {k: 1 if k in labels else 0 for k in terrain_history.keys()}
    for key in terrain_history.keys():
        terrain_history[key].append(counts[key])
    texture_history.append(tex_score)

    # Display info
    text = "Detected: " + ", ".join(labels) if labels else "No terrain detected"
    cv2.putText(result_frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    cv2.putText(result_frame, f"Texture: {int(tex_score)}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

    cv2.imshow("DADV Terrain Detection", result_frame)

    frame_number += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# -----------------------------
# Data Visualization
# -----------------------------
# 1️⃣ Bar Chart: Total frames each terrain detected
total_counts = {k: sum(v) for k,v in terrain_history.items()}
plt.figure(figsize=(7,5))
plt.bar(total_counts.keys(), total_counts.values(), color=['green','gray','yellow','blue','darkgreen'])
plt.title("Total Terrain Detection Frequency")
plt.xlabel("Terrain Type")
plt.ylabel("Number of Frames Detected")
plt.show()

# 2️⃣ Pie Chart: Percentage of frames
plt.figure(figsize=(6,6))
plt.pie(total_counts.values(), labels=total_counts.keys(),
        colors=['green','gray','yellow','blue','darkgreen'], autopct='%1.1f%%')
plt.title("Terrain Coverage Percentage")
plt.show()

# 3️⃣ Line Chart: Texture Score Over Time
plt.figure(figsize=(10,5))
plt.plot(texture_history, color='purple')
plt.title("Texture Score Over Frames")
plt.xlabel("Frame Number")
plt.ylabel("Texture Score")
plt.show()
