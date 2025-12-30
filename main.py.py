import os
import cv2 as cv
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(base_dir, "stop_sign_dataset")
output_dir = os.path.join(base_dir, "outputs")
os.makedirs(output_dir, exist_ok=True)


valid_images = [".jpg", ".png", ".jpeg"]

for f in os.listdir(path):
    ext = os.path.splitext(f)[1].lower()
    if ext not in valid_images:
        continue

    img = cv.imread(os.path.join(path, f))
    if img is None:
        print(f"Hata: {f} okunamadı.")
        continue

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 50, 20])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 50, 20])
    upper_red2 = np.array([179, 255, 255])

    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)
    mask = cv.bitwise_or(mask1, mask2)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    possible_signs = []
    image_area = img.shape[0] * img.shape[1]

    for c in contours:
        area = cv.contourArea(c)
        if area < image_area * 0.001:
            continue
        x, y, w, h = cv.boundingRect(c)
        if 0.7 < w/h < 1.3:
            possible_signs.append((x, y, w, h))

    if possible_signs:
        best = max(possible_signs, key=lambda r: r[2]*r[3])
        x, y, w, h = best
        cv.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)
        print(f"{f} -> Merkez (x, y): ({x+w//2}, {y+h//2})")
    else:
        print(f"{f} -> STOP tabelasi bulunamadi")

    cv.imwrite(os.path.join(output_dir, "detected_" + f), img)
