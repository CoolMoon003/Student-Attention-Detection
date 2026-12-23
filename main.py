import cv2
import mediapipe as mp
import time
import winsound
import matplotlib.pyplot as plt
from openpyxl import Workbook

cap = cv2.VideoCapture(0)

# Fullscreen
cv2.namedWindow("Student Attention Detection", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Student Attention Detection", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

attention_score = 70.0

distraction_start = None
warning_active = False

attention_data = []
time_data = []
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = face_mesh.process(rgb)

    attentive = True
    direction = "Forward"

    if result.multi_face_landmarks:

        face = result.multi_face_landmarks[0]

        nose = face.landmark[1]
        left_eye = face.landmark[33]
        right_eye = face.landmark[263]

        nose_x = int(nose.x * w)
        nose_y = int(nose.y * h)

        left_eye_x = int(left_eye.x * w)
        right_eye_x = int(right_eye.x * w)

        dist_left = abs(nose_x - left_eye_x)
        dist_right = abs(nose_x - right_eye_x)

        if dist_left < dist_right - 15:
            direction = "Looking Right"
            attentive = False
        elif dist_right < dist_left - 15:
            direction = "Looking Left"
            attentive = False
        elif nose_y > h * 0.65:
            direction = "Looking Down"
            attentive = False
        else:
            direction = "Looking Forward"

        cv2.circle(frame, (nose_x, nose_y), 5, (0,255,255), -1)

    else:
        attentive = False
        direction = "No Face"

    # ⚡ IMPROVED SPEED (balanced)
    if attentive:
        attention_score += 0.8
    else:
        attention_score -= 1.2

    attention_score = max(0, min(100, attention_score))
    display_score = int(attention_score)

    # STATUS
    if display_score > 70:
        status = "ATTENTIVE"
        color = (0,255,0)
    elif display_score > 40:
        status = "MODERATE"
        color = (0,255,255)
    else:
        status = "DISTRACTED"
        color = (0,0,255)

    # WARNING
    if not attentive:
        if distraction_start is None:
            distraction_start = time.time()

        if time.time() - distraction_start > 5:
            warning_active = True
    else:
        distraction_start = None
        warning_active = False

    # STORE DATA
    current_time = int(time.time() - start_time)
    attention_data.append(display_score)
    time_data.append(current_time)

    # ------------------ UI ------------------
    y_base = h - 150

    cv2.putText(frame, f"Status: {status}", (20, y_base),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, f"Direction: {direction}", (20, y_base + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Score: {display_score}%", (20, y_base + 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    # ------------------ PROGRESS BAR ------------------
    bar_x = 20
    bar_y = y_base + 110
    bar_width = 300
    bar_height = 20

    filled_width = int((display_score / 100) * bar_width)

    # Border
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_width, bar_y + bar_height),
                  (255,255,255), 2)

    # Fill color based on score
    if display_score > 70:
        bar_color = (0,255,0)
    elif display_score > 40:
        bar_color = (0,255,255)
    else:
        bar_color = (0,0,255)

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + filled_width, bar_y + bar_height),
                  bar_color, -1)

    # WARNING DISPLAY
    if warning_active:
        cv2.putText(frame, "WARNING: PAY ATTENTION!",
                    (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0,0,255),
                    3)
        winsound.Beep(1000, 300)

    cv2.imshow("Student Attention Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# GRAPH
plt.plot(time_data, attention_data)
plt.xlabel("Time (seconds)")
plt.ylabel("Attention Score")
plt.title("Student Attention Graph")
plt.show()

# EXCEL
wb = Workbook()
ws = wb.active
ws.title = "Attention Data"

ws.append(["Time (seconds)", "Attention Score"])

for t, s in zip(time_data, attention_data):
    ws.append([t, s])

wb.save("attention_data.xlsx")

print("✅ Excel file saved as attention_data.xlsx")