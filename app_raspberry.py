#!/usr/bin/env python3
"""
Système de contrôle qualité temps réel — Raspberry Pi 4
Caméra PiCamera2 + CNN TensorFlow Lite
"""
import cv2
import numpy as np
import sqlite3
import os
from datetime import datetime
from picamera2 import Picamera2
import tkinter as tk
from tkinter import ttk
import threading
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR   = "/home/pi/projet_7seg"
MODEL_PATH = f"{BASE_DIR}/model/cnn_7seg.keras"
DB_PATH    = f"{BASE_DIR}/results/detections.db"
os.makedirs(f"{BASE_DIR}/results", exist_ok=True)

IMG_SIZE   = 64
SEUIL      = 0.5

# ─────────────────────────────────────────────
# 1. BASE DE DONNÉES
# ─────────────────────────────────────────────
def init_db():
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
    conn.close()

def insert_detection(image_name, confidence, resultat):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO detections (date_test, image, confidence, resultat) VALUES (?,?,?,?)',
              (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               image_name, round(confidence, 4), resultat))
    conn.commit()
    conn.close()

def fetch_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM detections")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE resultat='OK'")
    ok = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE resultat='NOK'")
    nok = c.fetchone()[0]
    conn.close()
    return total, ok, nok

# ─────────────────────────────────────────────
# 2. CAMÉRA + MODÈLE
# ─────────────────────────────────────────────
def init_camera():
    cam = Picamera2()
    config = cam.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"})
    cam.configure(config)
    cam.start()
    return cam

def predict_frame(model, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    img  = cv2.resize(gray, (IMG_SIZE, IMG_SIZE)).astype('float32') / 255.0
    inp  = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    prob = float(model.predict(inp, verbose=0)[0][0])
    resultat   = "NOK" if prob > SEUIL else "OK"
    confidence = prob if resultat == "NOK" else 1 - prob
    return resultat, confidence, prob

# ─────────────────────────────────────────────
# 3. APPLICATION TEMPS RÉEL
# ─────────────────────────────────────────────
class AppTempsReel:
    def __init__(self, root):
        self.root = root
        self.root.title("Contrôle Qualité — Temps Réel")
        self.root.configure(bg="#1e2a38")
        self.root.attributes('-fullscreen', True)

        self.model   = load_model(MODEL_PATH)
        self.camera  = init_camera()
        init_db()

        self.running  = True
        self.auto_test = False  # Mode automatique ON/OFF
        self.frame_count = 0

        self._build_ui()
        self._update_camera()

    def _build_ui(self):
        # Header
        header = tk.Frame(self.root, bg="#16a085", pady=6)
        header.pack(fill="x")
        tk.Label(header, text="🔍 Contrôle Qualité Temps Réel — CNN",
                 font=("Arial", 14, "bold"), bg="#16a085", fg="white").pack()

        main = tk.Frame(self.root, bg="#1e2a38")
        main.pack(fill="both", expand=True, padx=8, pady=8)

        # ── Gauche : flux caméra ──
        left = tk.Frame(main, bg="#2c3e50", relief="ridge", bd=2)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))

        tk.Label(left, text="Flux Caméra", font=("Arial", 11, "bold"),
                 bg="#2c3e50", fg="white").pack(pady=5)

        self.cam_label = tk.Label(left, bg="#1a252f")
        self.cam_label.pack(padx=8, pady=5, fill="both", expand=True)

        # Boutons
        btn_frame = tk.Frame(left, bg="#2c3e50")
        btn_frame.pack(pady=8)

        tk.Button(btn_frame, text="📸 Capturer & Tester",
                  command=self._capture_test,
                  bg="#27ae60", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6).pack(side="left", padx=5)

        self.auto_btn = tk.Button(btn_frame, text="▶ Auto",
                  command=self._toggle_auto,
                  bg="#2980b9", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6)
        self.auto_btn.pack(side="left", padx=5)

        tk.Button(btn_frame, text="✖ Quitter",
                  command=self._quit,
                  bg="#c0392b", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6).pack(side="left", padx=5)

        # ── Droite : résultat + stats ──
        right = tk.Frame(main, bg="#2c3e50", relief="ridge", bd=2)
        right.pack(side="right", fill="y", padx=(5, 0), ipadx=20)

        tk.Label(right, text="Résultat", font=("Arial", 11, "bold"),
                 bg="#2c3e50", fg="white").pack(pady=8)

        self.result_label = tk.Label(right, text="─── En attente ───",
                                      font=("Arial", 16, "bold"),
                                      bg="#2c3e50", fg="#aab7b8",
                                      width=18)
        self.result_label.pack(pady=5)

        self.conf_label = tk.Label(right, text="",
                                    font=("Arial", 12), bg="#2c3e50", fg="#aab7b8")
        self.conf_label.pack()

        # Image capturée
        tk.Label(right, text="Dernière capture", font=("Arial", 10),
                 bg="#2c3e50", fg="#aab7b8").pack(pady=(15, 3))
        self.cap_label = tk.Label(right, bg="#1a252f", width=200, height=160)
        self.cap_label.pack(padx=10)

        # Stats
        tk.Label(right, text="Statistiques", font=("Arial", 10, "bold"),
                 bg="#2c3e50", fg="white").pack(pady=(15, 3))
        self.stats_frame = tk.Frame(right, bg="#2c3e50")
        self.stats_frame.pack(fill="x", padx=8)
        self._update_stats()

        # Mode auto label
        self.auto_label = tk.Label(right, text="Mode : Manuel",
                                    font=("Arial", 9), bg="#2c3e50", fg="#aab7b8")
        self.auto_label.pack(pady=5)

    def _update_camera(self):
        if not self.running:
            return
        try:
            frame = self.camera.capture_array()
            self.current_frame = frame

            # Afficher flux
            img_pil = Image.fromarray(frame).resize((480, 360))
            self.tk_cam = ImageTk.PhotoImage(img_pil)
            self.cam_label.configure(image=self.tk_cam)

            # Mode automatique — teste toutes les 30 frames
            self.frame_count += 1
            if self.auto_test and self.frame_count % 30 == 0:
                self._run_prediction(frame)

        except Exception as e:
            print(f"Erreur caméra : {e}")

        self.root.after(33, self._update_camera)  # ~30 FPS

    def _capture_test(self):
        if not hasattr(self, 'current_frame'):
            return
        self._run_prediction(self.current_frame)

    def _run_prediction(self, frame):
        resultat, confidence, prob = predict_frame(self.model, frame)

        # Afficher résultat
        color = "#e74c3c" if resultat == "NOK" else "#2ecc71"
        icon  = "⚠  NOK — DÉFAUT" if resultat == "NOK" else "✓  OK — NORMAL"
        self.result_label.configure(text=icon, fg=color,
                                     bg="#3d1515" if resultat == "NOK" else "#1a3a1a")
        self.conf_label.configure(text=f"Confiance : {confidence*100:.1f}%", fg=color)

        # Afficher dernière capture
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        img_pil = Image.fromarray(gray).resize((200, 160))
        self.tk_cap = ImageTk.PhotoImage(img_pil)
        self.cap_label.configure(image=self.tk_cap)

        # Sauvegarder en DB
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"capture_{ts}.jpg"
        save_path = f"{BASE_DIR}/results/{fname}"
        cv2.imwrite(save_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        insert_detection(fname, confidence, resultat)
        self._update_stats()

        print(f"[{ts}] {resultat} | Confiance: {confidence*100:.1f}%")

    def _toggle_auto(self):
        self.auto_test = not self.auto_test
        if self.auto_test:
            self.auto_btn.configure(text="⏹ Stop Auto", bg="#e67e22")
            self.auto_label.configure(text="Mode : Automatique (1/s)", fg="#f39c12")
        else:
            self.auto_btn.configure(text="▶ Auto", bg="#2980b9")
            self.auto_label.configure(text="Mode : Manuel", fg="#aab7b8")

    def _update_stats(self):
        for w in self.stats_frame.winfo_children():
            w.destroy()
        total, ok, nok = fetch_stats()
        for label, val, color in [("Total", total, "#3498db"),
                                    ("OK",    ok,    "#2ecc71"),
                                    ("NOK",   nok,   "#e74c3c")]:
            f = tk.Frame(self.stats_frame, bg=color, padx=8, pady=5)
            f.pack(side="left", expand=True, fill="x", padx=3)
            tk.Label(f, text=str(val), font=("Arial", 14, "bold"),
                     bg=color, fg="white").pack()
            tk.Label(f, text=label, font=("Arial", 8),
                     bg=color, fg="white").pack()

    def _quit(self):
        self.running = False
        self.camera.stop()
        self.root.destroy()

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = AppTempsReel(root)
    root.mainloop()
