
import cv2
import os


DATA_DIR = "data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

print("✅ Camera opened. Press 'q' to quit.")
print("➡ Press any letter key (A-Z) to capture images for that class.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    cv2.imshow("Dataset Collector", frame)

    key = cv2.waitKey(1) & 0xFF

    
    if key == ord('q'):
        break

    
    if 65 <= key <= 90:  
        label = chr(key)
        label_dir = os.path.join(DATA_DIR, label)
        os.makedirs(label_dir, exist_ok=True)

        filename = os.path.join(label_dir, f"{len(os.listdir(label_dir))}.jpg")
        cv2.imwrite(filename, frame)
        print(f"✅ Saved: {filename}")

cap.release()
cv2.destroyAllWindows()
