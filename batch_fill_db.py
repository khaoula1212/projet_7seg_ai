import os
import cv2
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import random
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_PATH = r"C:\Users\khaou\Documents\projet_7seg - cnn\model\cnn_7seg.keras"
DB_PATH    = r"C:\Users\khaou\Documents\projet_7seg - cnn\results\detections.db"

OK_DIR  = r"C:\Users\khaou\Documents\projet_7seg - cnn\dataset\augmented\ok"
NOK_DIR = r"C:\Users\khaou\Documents\projet_7seg - cnn\dataset\augmented\not_ok"

# Supprimer ancienne DB
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)
    print("🗑 Ancienne DB supprimée")

# ─────────────────────────────────────────────
# 1. Init DB
# ─────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS detections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    date_test  TEXT NOT NULL,
    image      TEXT NOT NULL,
    confidence REAL NOT NULL,
    resultat   TEXT NOT NULL
)''')
conn.commit()

# ─────────────────────────────────────────────
# 2. Charger modèle
# ─────────────────────────────────────────────
model = load_model(MODEL_PATH)
print("✅ Modèle chargé")

# ─────────────────────────────────────────────
# 3. Tester toutes les images + remplir DB
# ─────────────────────────────────────────────
base_date = datetime.now() - timedelta(days=7)
total = ok_count = nok_count = 0

for folder, expected in [(OK_DIR, "OK"), (NOK_DIR, "NOK")]:
    files = [f for f in os.listdir(folder)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    for fname in files:
        path = os.path.join(folder, fname)
        img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img_r = cv2.resize(img, (64, 64)).astype('float32') / 255.0
        inp   = img_r.reshape(1, 64, 64, 1)
        prob  = float(model.predict(inp, verbose=0)[0][0])

        resultat   = "NOK" if prob > 0.5 else "OK"
        confidence = prob if resultat == "NOK" else 1 - prob

        rand_seconds = random.randint(0, 7 * 24 * 3600)
        sim_date = (base_date + timedelta(seconds=rand_seconds)).strftime("%Y-%m-%d %H:%M:%S")

        c.execute('INSERT INTO detections (date_test, image, confidence, resultat) VALUES (?,?,?,?)',
                  (sim_date, fname, round(confidence, 4), resultat))
        total += 1
        if resultat == "OK":
            ok_count += 1
        else:
            nok_count += 1

        if total % 50 == 0:
            print(f"  {total} images traitées...")

conn.commit()
conn.close()

print(f"\n✅ Base de données remplie :")
print(f"   Total  : {total}")
print(f"   OK     : {ok_count}")
print(f"   NOK    : {nok_count}")
print(f"   Taux défaut : {nok_count/total*100:.1f}%")
