import pickle
import numpy as np
import cv2
import mediapipe as mp


with open("model.p", "rb") as f:
    obj = pickle.load(f)
model = obj["model"]
index_to_label = obj["index_to_label"]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open camera")
    raise SystemExit

def features_from_frame(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    if not results.multi_hand_landmarks:
        return None, None

    hand = results.multi_hand_landmarks[0]

    xs, ys = [], []
    for lm in hand.landmark:
        xs.append(lm.x); ys.append(lm.y)

    min_x, min_y = min(xs), min(ys)

    feats = []
    for lm in hand.landmark:
        feats.append(lm.x - min_x)
        feats.append(lm.y - min_y)

    return feats, hand

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    feats, hand = features_from_frame(frame)
    if feats is not None and len(feats) == 42:
        X = np.array([feats], dtype=np.float32)
        pred_idx = int(model.predict(X)[0])

        
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            conf = float(np.max(proba))
        else:
            conf = None

        label = index_to_label[pred_idx]
        text = f"{label}" if conf is None else f"{label} ({conf*100:.1f}%)"
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0,255,0), 3, cv2.LINE_AA)

        
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("A-Z Sign Inference", frame)
    if cv2.waitKey(1) & 0xFF == 27:  
        break

cap.release()
cv2.destroyAllWindows()
