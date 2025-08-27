import os
import cv2

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

LETTERS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
SAMPLES_PER_LETTER = 300  

cap = cv2.VideoCapture(0)  
if not cap.isOpened():
    print("❌ Could not open camera")
    raise SystemExit

for letter in LETTERS:
    letter_dir = os.path.join(DATA_DIR, letter)
    os.makedirs(letter_dir, exist_ok=True)

    print(f"\n=== Get ready for letter '{letter}' ===")
    print("Show the sign, adjust framing/lighting.")
    print("Press 'q' to START capture, 's' to SKIP this letter, 'ESC' to quit.")

    
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        msg1 = f"Letter: {letter} — Press 'q' to START, 's' to SKIP, ESC to QUIT"
        cv2.putText(frame, msg1, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
        cv2.imshow("Collecting Data", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == 27:  
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit
        if k == ord('s'):
            print(f"↩ Skipped {letter}")
            break
        if k == ord('q'):
            
            count = 0
            while count < SAMPLES_PER_LETTER:
                ret2, frame2 = cap.read()
                if not ret2 or frame2 is None:
                    continue

                cv2.putText(frame2, f"Capturing {letter}: {count+1}/{SAMPLES_PER_LETTER}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
                cv2.imshow("Collecting Data", frame2)

                
                path = os.path.join(letter_dir, f"{count:04d}.jpg")
                cv2.imwrite(path, frame2)
                count += 1

                
                if cv2.waitKey(1) & 0xFF == 27:  
                    break
            print(f"✅ Collected {count} images for {letter}")
            break

print("\n✅ Finished collecting images for all letters.")
cap.release()
cv2.destroyAllWindows()
