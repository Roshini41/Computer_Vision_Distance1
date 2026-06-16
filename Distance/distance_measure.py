import cv2
import mediapipe as mp
import math

# MediaPipe Setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                img,
                handLms,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, c = img.shape

            # Thumb tip (Landmark 4)
            x1 = int(handLms.landmark[4].x * w)
            y1 = int(handLms.landmark[4].y * h)

            # Index finger tip (Landmark 8)
            x2 = int(handLms.landmark[8].x * w)
            y2 = int(handLms.landmark[8].y * h)

            # Draw points
            cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)

            # Draw line
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # Distance Formula
            distance = int(math.sqrt((x2 - x1)**2 + (y2 - y1)**2))

            # Display distance
            cv2.putText(
                img,
                f"Distance: {distance}px",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow("Hand Distance Measurement", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()