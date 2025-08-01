import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time

# Initialize MediaPipe and PyAutoGUI
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)

drag_mode = False
click_timer = 0

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)

            lms = lm.landmark
            h, w, _ = img.shape

            # Fingertip positions
            index_finger = (int(lms[8].x * w), int(lms[8].y * h))
            thumb = (int(lms[4].x * w), int(lms[4].y * h))
            middle_finger = (int(lms[12].x * w), int(lms[12].y * h))
            ring_finger = (int(lms[16].x * w), int(lms[16].y * h))

            # Move mouse
            screen_x = np.interp(index_finger[0], (0, w), (0, screen_w))
            screen_y = np.interp(index_finger[1], (0, h), (0, screen_h))
            pyautogui.moveTo(screen_x, screen_y)

            # Single Click (Thumb + Index)
            if distance(index_finger, thumb) < 40:
                if time.time() - click_timer > 0.5:
                    pyautogui.click()
                    click_timer = time.time()

            # Double Click (Thumb + Middle)
            elif distance(thumb, middle_finger) < 40:
                if time.time() - click_timer > 0.5:
                    pyautogui.doubleClick()
                    click_timer = time.time()

            # Right Click (Index + Ring)
            elif distance(index_finger, ring_finger) < 40:
                if time.time() - click_timer > 0.5:
                    pyautogui.rightClick()
                    click_timer = time.time()

            # Drag & Drop (Thumb + Index close for continuous frames)
            if distance(index_finger, thumb) < 40:
                if not drag_mode:
                    pyautogui.mouseDown()
                    drag_mode = True
            else:
                if drag_mode:
                    pyautogui.mouseUp()
                    drag_mode = False

            # Draw circles
            cv2.circle(img, index_finger, 8, (255, 0, 255), cv2.FILLED)

    cv2.imshow("Virtual Mouse - Full Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
