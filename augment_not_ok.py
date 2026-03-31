import cv2
import numpy as np
import os

input_folder  = r"C:\Users\khaou\Documents\projet_7seg - cnn\dataset\defective"
output_folder = r"C:\Users\khaou\Documents\projet_7seg - cnn\dataset\augmented\not_ok"
os.makedirs(output_folder, exist_ok=True)

# Vider le dossier avant
for f in os.listdir(output_folder):
    os.remove(os.path.join(output_folder, f))

angles = [-10, -5, 0, 5, 10]
count = 0

for img_name in os.listdir(input_folder):
    path = os.path.join(input_folder, img_name)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    img = cv2.resize(img, (64, 64))

    for angle in angles:
        M = cv2.getRotationMatrix2D((32, 32), angle, 1)
        rot = cv2.warpAffine(img, M, (64, 64))

        # 10 techniques
        zoom    = cv2.resize(cv2.resize(rot, None, fx=1.1, fy=1.1), (64, 64))
        noise   = np.clip(rot.astype(np.float32) + np.random.normal(0, 5,  rot.shape), 0, 255).astype(np.uint8)
        noise2  = np.clip(rot.astype(np.float32) + np.random.normal(0, 10, rot.shape), 0, 255).astype(np.uint8)
        bright  = cv2.convertScaleAbs(rot, alpha=1.1, beta=10)
        bright2 = cv2.convertScaleAbs(rot, alpha=1.2, beta=20)
        dark    = cv2.convertScaleAbs(rot, alpha=0.9, beta=-10)
        dark2   = cv2.convertScaleAbs(rot, alpha=0.8, beta=-20)
        blur    = cv2.GaussianBlur(rot, (3, 3), 0)
        sharp   = cv2.addWeighted(rot, 1.5, cv2.GaussianBlur(rot, (3,3), 0), -0.5, 0)
        zoom2   = cv2.resize(cv2.resize(rot, None, fx=0.9, fy=0.9), (64, 64))

        base = os.path.splitext(img_name)[0]
        techs = [("zoom",zoom),("noise",noise),("noise2",noise2),
                 ("bright",bright),("bright2",bright2),
                 ("dark",dark),("dark2",dark2),
                 ("blur",blur),("sharp",sharp),("zoom2",zoom2)]

        for name, aug in techs:
            cv2.imwrite(os.path.join(output_folder, f"{base}_a{angle}_{name}.jpg"), aug)
            count += 1

print(f"✅ NOK terminé — {count} images → {output_folder}")
# 11 images × 5 angles × 10 techniques = 550 images
