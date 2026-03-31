import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import sqlite3
import os
from datetime import datetime

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_PATH = r"C:\Users\khaou\Documents\projet_7seg - cnn\model\cnn_7seg.keras"
DB_PATH    = r"C:\Users\khaou\Documents\projet_7seg - cnn\results\detections.db"
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# ─────────────────────────────────────────────
# BASE DE DONNÉES
# ─────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS detections (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        date_test  TEXT NOT NULL,
        reference  TEXT NOT NULL,
        image      TEXT NOT NULL,
        confidence REAL NOT NULL,
        resultat   TEXT NOT NULL
    )''')
    conn.commit()
    conn.close()

def insert_detection(fname, confidence, resultat, reference=""):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO detections (date_test,reference,image,confidence,resultat) VALUES (?,?,?,?,?)',
              (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               reference, fname, round(confidence, 4), resultat))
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
# APPLICATION
# ─────────────────────────────────────────────
class CameraApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Contrôle Qualité — Caméra Temps Réel")
        self.root.configure(bg="#1e2a38")
        self.root.update()
        w = self.root.winfo_screenwidth()
        h = self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}+0+0")

        # Charger modèle
        self.model = load_model(MODEL_PATH)
        init_db()

        # Chercher automatiquement la Tagarno (résolution 1920x1080)
        self.cap = None
        for idx in range(4):
            cap_test = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap_test.isOpened():
                cap_test.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap_test.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                w = cap_test.get(cv2.CAP_PROP_FRAME_WIDTH)
                h = cap_test.get(cv2.CAP_PROP_FRAME_HEIGHT)
                if w == 1920 and h == 1080:
                    self.cap = cap_test
                    print(f"✅ Tagarno détectée index {idx}")
                    break
                cap_test.release()

        if self.cap is None:
            import tkinter.messagebox as mb
            mb.showerror("Erreur", "Caméra Tagarno non trouvée — vérifier branchement USB")
            self.root.destroy()
            return

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running       = True
        self.auto          = False
        self.frame_count   = 0
        self.current_frame = None
        self.analyzing     = False

        # ── ROI ──
        self.roi = None  # (x, y, w, h)
        self._load_roi()

        # ── Multi-image early stop ──
        self.TOTAL_IMAGES  = 11        # عدد الصور للكارت الواحدة
        self.card_active   = False     # هل دورة الكارت شغّالة
        self.card_img_count = 0        # عداد الصور الحالية
        self.card_nok_found = False    # هل لقينا NOK
        self.card_reference = ""       # مرجع الكارت

        self._build_ui()
        self._update_camera()

    # ── Interface ──
    def _build_ui(self):
        # Header
        header = tk.Frame(self.root, bg="#16a085", pady=8)
        header.pack(fill="x")
        tk.Label(header,
                 text="🔍 Contrôle Qualité Afficheurs 7-Segments — Temps Réel",
                 font=("Arial", 15, "bold"), bg="#16a085", fg="white").pack()
        tk.Label(header, text="CNN | Seuil : 0.5 | Eleonetech",
                 font=("Arial", 9), bg="#16a085", fg="#d5f5e3").pack()

        main = tk.Frame(self.root, bg="#1e2a38")
        main.pack(fill="both", expand=True, padx=10, pady=10)

        # ── Gauche : flux caméra ──
        left = tk.Frame(main, bg="#2c3e50", relief="ridge", bd=2)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        tk.Label(left, text="📷 Flux Caméra",
                 font=("Arial", 12, "bold"), bg="#2c3e50", fg="white").pack(pady=6)

        self.cam_label = tk.Label(left, bg="#1a252f")
        self.cam_label.pack(fill="both", expand=True, padx=8, pady=5)

        # ── Scan code-barres ──
        scan_frame = tk.Frame(left, bg="#2c3e50")
        scan_frame.pack(fill="x", padx=10, pady=(0, 5))

        tk.Label(scan_frame, text="📦 Référence :",
                 font=("Arial", 10, "bold"), bg="#2c3e50", fg="white").pack(side="left", padx=5)

        self.ref_var = tk.StringVar()
        self.ref_entry = tk.Entry(scan_frame, textvariable=self.ref_var,
                                   font=("Arial", 12, "bold"),
                                   bg="#1a252f", fg="#f39c12",
                                   insertbackground="white",
                                   width=22, relief="flat")
        self.ref_entry.pack(side="left", padx=5, ipady=4)
        self.ref_entry.focus()  # focus auto pour scanner USB

        tk.Button(scan_frame, text="✖",
                  command=lambda: self.ref_var.set(""),
                  bg="#c0392b", fg="white", font=("Arial", 9),
                  relief="flat", padx=5).pack(side="left")

        tk.Label(scan_frame, text="← Scanner ici",
                 font=("Arial", 8, "italic"), bg="#2c3e50", fg="#aab7b8").pack(side="left", padx=5)

        # Bind Enter — scanner envoie Enter après le code
        self.ref_entry.bind("<Return>", lambda e: self._capture_test())

        # ── Boutons ──
        btn_frame = tk.Frame(left, bg="#2c3e50")
        btn_frame.pack(pady=6)

        tk.Button(btn_frame, text="🎯 Calibrer ROI",
                  command=self._calibrate_roi,
                  bg="#e67e22", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6).pack(side="left", padx=6)

        tk.Button(btn_frame, text="▶ NOUVELLE CARTE",
                  command=self._start_card,
                  bg="#8e44ad", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6).pack(side="left", padx=6)

        tk.Button(btn_frame, text="📸 IMAGE SUIVANTE",
                  command=self._capture_test,
                  bg="#27ae60", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6).pack(side="left", padx=6)

        tk.Button(btn_frame, text="✖ Quitter",
                  command=self._quit,
                  bg="#c0392b", fg="white", font=("Arial", 11, "bold"),
                  relief="flat", padx=12, pady=6).pack(side="left", padx=6)

        # ── Barre de progression ──
        prog_frame = tk.Frame(left, bg="#2c3e50")
        prog_frame.pack(fill="x", padx=10, pady=(0, 5))
        tk.Label(prog_frame, text="Progression :",
                 font=("Arial", 9), bg="#2c3e50", fg="#aab7b8").pack(side="left", padx=5)
        self.progress_var = tk.StringVar(value="─── En attente nouvelle carte ───")
        tk.Label(prog_frame, textvariable=self.progress_var,
                 font=("Arial", 10, "bold"), bg="#2c3e50", fg="#f39c12").pack(side="left")

        # ── Droite : résultat ──
        right = tk.Frame(main, bg="#2c3e50", relief="ridge", bd=2, width=320)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)

        tk.Label(right, text="Résultat", font=("Arial", 12, "bold"),
                 bg="#2c3e50", fg="white").pack(pady=8)

        self.result_frame = tk.Frame(right, bg="#2c3e50", pady=10)
        self.result_frame.pack(fill="x", padx=10)

        self.result_label = tk.Label(self.result_frame,
                                      text="─── En attente ───",
                                      font=("Arial", 18, "bold"),
                                      bg="#2c3e50", fg="#aab7b8",
                                      relief="ridge", padx=10, pady=15,
                                      width=18)
        self.result_label.pack()

        self.conf_label = tk.Label(right, text="",
                                    font=("Arial", 10), bg="#2c3e50", fg="#aab7b8")
        self.conf_label.pack(pady=5)

        # Référence affichée
        self.ref_label = tk.Label(right, text="",
                                   font=("Arial", 10, "bold"), bg="#2c3e50", fg="#f39c12")
        self.ref_label.pack(pady=2)

        tk.Label(right, text="Dernière capture",
                 font=("Arial", 10, "bold"), bg="#2c3e50", fg="#aab7b8").pack(pady=(15, 3))
        self.cap_label = tk.Label(right, bg="#1a252f", width=250, height=190)
        self.cap_label.pack(padx=10)

        tk.Label(right, text="Statistiques",
                 font=("Arial", 10, "bold"), bg="#2c3e50", fg="white").pack(pady=(15, 5))
        self.stats_frame = tk.Frame(right, bg="#2c3e50")
        self.stats_frame.pack(fill="x", padx=8)
        self._update_stats()

    # ── Flux caméra ──
    def _update_camera(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # رسم مستطيل الـ ROI على الفلوكس
            if self.roi and self.roi[2] > 0:
                x, y, w, h = self.roi
                cv2.rectangle(frame_rgb, (x, y), (x+w, y+h), (0, 200, 160), 3)
                cv2.putText(frame_rgb, "ROI", (x+4, y+24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 160), 2)

            img_pil = Image.fromarray(frame_rgb).resize((580, 430))
            self.tk_cam = ImageTk.PhotoImage(img_pil)
            self.cam_label.configure(image=self.tk_cam)

            self.frame_count += 1
            if self.auto and self.frame_count % 30 == 0 and not self.analyzing:
                self.analyzing = True
                self._analyze_multi_frame()
                self.analyzing = False

        self.root.after(33, self._update_camera)

    # ── ROI : charger / sauvegarder ──
    ROI_PATH = r"C:\Users\khaou\Documents\projet_7seg - cnn\model\roi.npy"

    def _load_roi(self):
        if os.path.exists(self.ROI_PATH):
            self.roi = tuple(np.load(self.ROI_PATH).astype(int))
            print(f"✅ ROI chargée : {self.roi}")
        else:
            self.roi = None
            print("⚠ Pas de ROI — utiliser 🎯 Calibrer ROI")

    def _calibrate_roi(self):
        if self.current_frame is None:
            return
        import tkinter.messagebox as mb
        mb.showinfo("ROI",
            "Une fenêtre va s'ouvrir.\n"
            "➡ Dessine un rectangle autour de l'afficheur\n"
            "➡ Appuie sur ESPACE ou ENTRÉE pour valider\n"
            "➡ Appuie sur C pour annuler")
        frame_copy = self.current_frame.copy()
        roi = cv2.selectROI("Selectionner ROI — ESPACE pour valider",
                             frame_copy, fromCenter=False, showCrosshair=True)
        cv2.destroyAllWindows()
        if roi[2] > 0 and roi[3] > 0:
            self.roi = roi  # (x, y, w, h)
            np.save(self.ROI_PATH, np.array(roi))
            print(f"✅ ROI sauvegardée : {roi}")
            self.progress_var.set(f"✅ ROI calibrée : x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}")
        else:
            self.progress_var.set("⚠ ROI annulée")

    def _apply_roi(self, frame):
        """Applique le crop ROI sur le frame avant prédiction"""
        if self.roi is None or self.roi[2] == 0 or self.roi[3] == 0:
            return frame
        x, y, w, h = self.roi
        # Sécurité limites
        x = max(0, x); y = max(0, y)
        x2 = min(frame.shape[1], x + w)
        y2 = min(frame.shape[0], y + h)
        cropped = frame[y:y2, x:x2]
        return cropped if cropped.size > 0 else frame

    # ── بداية كارت جديدة ──
    def _start_card(self):
        if self.analyzing:
            return
        reference = self.ref_var.get().strip() or "SANS_REF"
        self.card_active    = True
        self.card_img_count = 0
        self.card_nok_found = False
        self.card_reference = reference
        self.progress_var.set(f"0 / {self.TOTAL_IMAGES} — REF: {reference}")
        self.result_label.configure(text="⟳  EN COURS...", fg="#f39c12", bg="#2c3e50")
        self.conf_label.configure(text=f"REF: {reference} — Prêt pour image 1", fg="#f39c12")
        self.ref_label.configure(text=f"Réf : {reference}")
        print(f"\n{'='*40}")
        print(f"▶ NOUVELLE CARTE : {reference}")
        print(f"{'='*40}")

    # ── Capture image suivante ──
    def _capture_test(self):
        if self.current_frame is None or self.analyzing:
            return

        # Si pas de carte active → démarrer automatiquement
        if not self.card_active:
            self._start_card()
            return

        # Si NOK déjà trouvé → ignorer les prochaines images
        if self.card_nok_found:
            self.progress_var.set(f"⚠ NOK détecté — ignorer les images suivantes")
            return

        self.analyzing = True
        self._run_prediction(self.current_frame)
        self.analyzing = False

    def _run_prediction(self, frame):
        # ✅ Appliquer ROI avant prédiction
        frame_roi = self._apply_roi(frame)

        # Preprocessing amélioré
        gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)

        # ✅ CLAHE — améliore le contraste (réduit effet background)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)

        img = cv2.resize(gray, (64, 64)).astype('float32') / 255.0
        inp = img.reshape(1, 64, 64, 1)

        prob       = float(self.model.predict(inp, verbose=0)[0][0])
        resultat   = "NOK" if prob > 0.5 else "OK"
        confidence = prob if resultat == "NOK" else 1 - prob

        self.card_img_count += 1
        print(f"  Image {self.card_img_count}/{self.TOTAL_IMAGES} → {resultat} | P={prob:.3f}")

        if resultat == "NOK":
            # ✅ EARLY STOP — NOK فوري
            self.card_nok_found = True
            self.card_active    = False
            print(f"  ⚠ DÉFAUT image {self.card_img_count} → STOP → CARTE NOK")
            self.progress_var.set(f"⚠ NOK détecté image {self.card_img_count}/{self.TOTAL_IMAGES} — ARRÊT")
            self._show_result("NOK", confidence, prob, frame)

        elif self.card_img_count >= self.TOTAL_IMAGES:
            # ✅ Toutes les images OK → CARTE OK
            self.card_active = False
            print(f"  ✓ {self.TOTAL_IMAGES}/{self.TOTAL_IMAGES} images OK → CARTE CONFORME")
            self.progress_var.set(f"✓ {self.TOTAL_IMAGES}/{self.TOTAL_IMAGES} — CARTE OK")
            self._show_result("OK", confidence, prob, frame)

        else:
            # Image OK → continuer
            self.progress_var.set(
                f"✓ {self.card_img_count}/{self.TOTAL_IMAGES} OK — Image suivante...")
            self.result_label.configure(
                text=f"✓  {self.card_img_count}/{self.TOTAL_IMAGES} OK",
                fg="#2ecc71", bg="#1a3a1a")
            self.conf_label.configure(
                text=f"Image {self.card_img_count} OK — P={prob:.3f}",
                fg="#2ecc71")
            # Afficher capture
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil   = Image.fromarray(frame_rgb).resize((250, 190))
            self.tk_cap = ImageTk.PhotoImage(img_pil)
            self.cap_label.configure(image=self.tk_cap)

    def _show_result(self, resultat, confidence, prob, frame):
        if resultat == "NOK":
            color = "#e74c3c"
            bg    = "#3d1515"
            icon  = f"⚠  DÉFAUT img{self.card_img_count} — NOK"
        else:
            color = "#2ecc71"
            bg    = "#1a3a1a"
            icon  = f"✓  CARTE CONFORME — OK"

        self.result_label.configure(text=icon, fg=color, bg=bg)
        self.conf_label.configure(
            text=f"Confiance : {confidence*100:.1f}%  |  P={prob:.3f}  |  Img {self.card_img_count}/{self.TOTAL_IMAGES}",
            fg=color)

        # Afficher capture
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil   = Image.fromarray(frame_rgb).resize((250, 190))
        self.tk_cap = ImageTk.PhotoImage(img_pil)
        self.cap_label.configure(image=self.tk_cap)

        # Référence
        reference = self.card_reference or self.ref_var.get().strip() or "SANS_REF"
        self.ref_label.configure(text=f"Réf : {reference}")

        # Sauvegarder
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"cap_{reference}_img{self.card_img_count}_{ts}.jpg"
        save_dir = r"C:\Users\khaou\Documents\projet_7seg - cnn\results\captures"
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(save_dir, fname), frame)

        insert_detection(fname, confidence, resultat, reference)
        self._update_stats()

        # Vider champ + focus pour prochain scan si carte terminée
        if not self.card_active:
            self.ref_var.set("")
            self.ref_entry.focus()

        print(f"[{datetime.now().strftime('%H:%M:%S')}] REF:{reference} | {resultat} | img{self.card_img_count} | {confidence*100:.1f}%")

    # ── Stats ──
    def _update_stats(self):
        for w in self.stats_frame.winfo_children():
            w.destroy()
        total, ok, nok = fetch_stats()
        for label, val, color in [("Total", total, "#3498db"),
                                    ("OK",    ok,    "#2ecc71"),
                                    ("NOK",   nok,   "#e74c3c")]:
            f = tk.Frame(self.stats_frame, bg=color, padx=10, pady=8)
            f.pack(side="left", expand=True, fill="x", padx=3)
            tk.Label(f, text=str(val), font=("Arial", 16, "bold"),
                     bg=color, fg="white").pack()
            tk.Label(f, text=label, font=("Arial", 8),
                     bg=color, fg="white").pack()

    # ── Quitter ──
    def _quit(self):
        self.running = False
        self.cap.release()
        self.root.destroy()

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = CameraApp(root)
    root.mainloop()