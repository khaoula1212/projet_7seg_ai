import os
import cv2
import numpy as np
import sqlite3
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_PATH = r"C:\Users\khaou\Documents\projet_7seg - cnn\model\cnn_7seg.keras"
DB_PATH    = r"C:\Users\khaou\Documents\projet_7seg - cnn\results\detections.db"
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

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
              (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_name,
               round(confidence, 4), resultat))
    conn.commit()
    conn.close()

def fetch_all():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM detections ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def delete_all():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM detections")
    conn.commit()
    conn.close()

def fetch_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM detections")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE resultat='NOK'")
    nok = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE resultat='OK'")
    ok = c.fetchone()[0]
    conn.close()
    return total, ok, nok

def fetch_by_date():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT date(date_test) as jour,
                        SUM(CASE WHEN resultat='OK'  THEN 1 ELSE 0 END) as ok,
                        SUM(CASE WHEN resultat='NOK' THEN 1 ELSE 0 END) as nok
                 FROM detections GROUP BY jour ORDER BY jour""")
    rows = c.fetchall()
    conn.close()
    return rows

def fetch_by_hour():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT strftime('%H', date_test) as heure,
                        SUM(CASE WHEN resultat='NOK' THEN 1 ELSE 0 END) as nok
                 FROM detections GROUP BY heure ORDER BY heure""")
    rows = c.fetchall()
    conn.close()
    return rows

# ─────────────────────────────────────────────
# 2. MODÈLE CNN
# ─────────────────────────────────────────────
def load_cnn():
    return load_model(MODEL_PATH)

def predict_image(model, img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None, None
    img_resized = cv2.resize(img, (64, 64)).astype('float32') / 255.0
    img_input   = img_resized.reshape(1, 64, 64, 1)
    prob        = float(model.predict(img_input, verbose=0)[0][0])
    resultat    = "NOK" if prob > 0.5 else "OK"
    confidence  = prob if resultat == "NOK" else 1 - prob
    diff        = np.abs(img_resized - img_resized.mean())
    return confidence, resultat, diff

# ─────────────────────────────────────────────
# 3. APPLICATION
# ─────────────────────────────────────────────
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Contrôle Qualité Afficheurs 7-Segments — CNN")
        self.root.update()
        w = self.root.winfo_screenwidth()
        h = self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}+0+0")
        self.root.configure(bg="#1e2a38")

        self.model = load_cnn()
        init_db()
        self.current_img_path = None

        self._build_header()
        self._build_tabs()
        self.root.after(500, self._refresh_table)

    # ── Header ──
    def _build_header(self):
        header = tk.Frame(self.root, bg="#16a085", pady=8)
        header.pack(fill="x")
        tk.Label(header, text="🔍 Contrôle Qualité Afficheurs 7-Segments — CNN",
                 font=("Arial", 15, "bold"), bg="#16a085", fg="white").pack()
        tk.Label(header, text="Modèle CNN  |  Seuil : 0.5  |  Eleonetech",
                 font=("Arial", 9), bg="#16a085", fg="#d5f5e3").pack()

    # ── Onglets ──
    def _build_tabs(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",        background="#1e2a38", borderwidth=0)
        style.configure("TNotebook.Tab",    background="#2c3e50", foreground="white",
                         padding=[15, 6], font=("Arial", 10, "bold"))
        style.map("TNotebook.Tab",          background=[("selected", "#16a085")])
        style.configure("Treeview",         background="#1a252f", foreground="white",
                         fieldbackground="#1a252f", rowheight=22)
        style.configure("Treeview.Heading", background="#16a085", foreground="white",
                         font=("Arial", 9, "bold"))
        style.map("Treeview",               background=[("selected", "#2980b9")])

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        # Tab 1 — Détection
        self.tab_detection = tk.Frame(self.notebook, bg="#1e2a38")
        self.notebook.add(self.tab_detection, text="🔍  Détection")
        self._build_detection_tab()

        # Tab 2 — Dashboard
        self.tab_dashboard = tk.Frame(self.notebook, bg="#1e2a38")
        self.notebook.add(self.tab_dashboard, text="📊  Dashboard")
        self._build_dashboard_tab()

        # Tab 3 — Historique
        self.tab_history = tk.Frame(self.notebook, bg="#1e2a38")
        self.notebook.add(self.tab_history, text="📋  Historique")
        self._build_history_tab()

        # Refresh dashboard quand on clique dessus
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_change)

    # ── TAB 1 : Détection ──
    def _build_detection_tab(self):
        main = tk.Frame(self.tab_detection, bg="#1e2a38")
        main.pack(fill="both", expand=True, padx=8, pady=8)

        # Gauche
        left = tk.Frame(main, bg="#2c3e50", relief="ridge", bd=2)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))

        tk.Label(left, text="Image testée", font=("Arial", 11, "bold"),
                 bg="#2c3e50", fg="white").pack(pady=5)

        self.img_label = tk.Label(left, bg="#1a252f", width=300, height=240)
        self.img_label.pack(padx=10, pady=5)

        self.fig_bar, self.ax_bar = plt.subplots(figsize=(3.2, 1.4))
        self.fig_bar.patch.set_facecolor('#2c3e50')
        self.ax_bar.set_facecolor('#2c3e50')
        self.ax_bar.axis('off')
        self.canvas_bar = FigureCanvasTkAgg(self.fig_bar, master=left)
        self.canvas_bar.get_tk_widget().pack(padx=10)

        self.result_label = tk.Label(left, text="─── Aucune image ───",
                                      font=("Arial", 13, "bold"),
                                      bg="#2c3e50", fg="#aab7b8")
        self.result_label.pack(pady=5)
        self.conf_label = tk.Label(left, text="", font=("Arial", 10),
                                    bg="#2c3e50", fg="#aab7b8")
        self.conf_label.pack()

        btn_frame = tk.Frame(left, bg="#2c3e50")
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="📂 Charger", command=self._load_image,
                  bg="#2980b9", fg="white", font=("Arial", 10, "bold"),
                  relief="flat", padx=10, pady=5).pack(side="left", padx=5)
        tk.Button(btn_frame, text="▶ Tester", command=self._test_image,
                  bg="#27ae60", fg="white", font=("Arial", 10, "bold"),
                  relief="flat", padx=10, pady=5).pack(side="left", padx=5)

        # Droite — stats rapides
        right = tk.Frame(main, bg="#2c3e50", relief="ridge", bd=2)
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))

        tk.Label(right, text="Statistiques rapides", font=("Arial", 11, "bold"),
                 bg="#2c3e50", fg="white").pack(pady=8)

        self.stats_frame = tk.Frame(right, bg="#2c3e50")
        self.stats_frame.pack(fill="x", padx=10)
        self._update_stats()

        tk.Label(right, text="Dernières détections", font=("Arial", 10, "bold"),
                 bg="#2c3e50", fg="#aab7b8").pack(pady=(15, 3))

        mini_frame = tk.Frame(right, bg="#2c3e50")
        mini_frame.pack(fill="both", expand=True, padx=10, pady=5)

        cols = ("Image", "Confiance", "Résultat")
        self.mini_table = ttk.Treeview(mini_frame, columns=cols,
                                        show="headings", height=10)
        for col, w in zip(cols, [200, 90, 80]):
            self.mini_table.heading(col, text=col)
            self.mini_table.column(col, width=w, anchor="center")
        self.mini_table.tag_configure("nok", foreground="#e74c3c")
        self.mini_table.tag_configure("ok",  foreground="#2ecc71")
        self.mini_table.pack(fill="both", expand=True)

    # ── TAB 2 : Dashboard ──
    def _build_dashboard_tab(self):
        self.fig_dash = plt.figure(figsize=(12, 6), facecolor='#1e2a38')
        self.canvas_dash = FigureCanvasTkAgg(self.fig_dash, master=self.tab_dashboard)
        self.canvas_dash.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        tk.Button(self.tab_dashboard, text="🔄 Actualiser",
                  command=self._update_dashboard,
                  bg="#16a085", fg="white", font=("Arial", 10, "bold"),
                  relief="flat", padx=12, pady=5).pack(pady=5)

    def _update_dashboard(self):
        self.fig_dash.clear()
        total, ok, nok = fetch_stats()
        taux = (nok / total * 100) if total > 0 else 0

        gs = gridspec.GridSpec(2, 3, figure=self.fig_dash,
                               hspace=0.5, wspace=0.4)

        # ── KPI cards (texte) ──
        ax_kpi = self.fig_dash.add_subplot(gs[0, 0])
        ax_kpi.set_facecolor('#2c3e50')
        ax_kpi.axis('off')
        ax_kpi.text(0.5, 0.85, "TOTAL",      ha='center', va='center',
                    fontsize=11, color='#aab7b8', transform=ax_kpi.transAxes)
        ax_kpi.text(0.5, 0.65, str(total),   ha='center', va='center',
                    fontsize=28, color='#3498db', fontweight='bold', transform=ax_kpi.transAxes)
        ax_kpi.text(0.2, 0.35, "✓ OK",       ha='center', va='center',
                    fontsize=13, color='#2ecc71', fontweight='bold', transform=ax_kpi.transAxes)
        ax_kpi.text(0.2, 0.15, str(ok),      ha='center', va='center',
                    fontsize=20, color='#2ecc71', fontweight='bold', transform=ax_kpi.transAxes)
        ax_kpi.text(0.75, 0.35, "⚠ NOK",    ha='center', va='center',
                    fontsize=13, color='#e74c3c', fontweight='bold', transform=ax_kpi.transAxes)
        ax_kpi.text(0.75, 0.15, str(nok),    ha='center', va='center',
                    fontsize=20, color='#e74c3c', fontweight='bold', transform=ax_kpi.transAxes)
        ax_kpi.set_title("Compteurs", color='white', fontsize=11, pad=8)

        # ── Camembert OK/NOK ──
        ax_pie = self.fig_dash.add_subplot(gs[0, 1])
        ax_pie.set_facecolor('#2c3e50')
        if total > 0:
            ax_pie.pie([ok, nok],
                       labels=['OK', 'NOK'],
                       colors=['#2ecc71', '#e74c3c'],
                       autopct='%1.1f%%',
                       startangle=90,
                       textprops={'color': 'white', 'fontsize': 10})
        ax_pie.set_title("Taux de défauts", color='white', fontsize=11)

        # ── Jauge taux défaut ──
        ax_gauge = self.fig_dash.add_subplot(gs[0, 2])
        ax_gauge.set_facecolor('#2c3e50')
        ax_gauge.axis('off')
        color_gauge = '#e74c3c' if taux > 20 else '#f39c12' if taux > 10 else '#2ecc71'
        ax_gauge.barh([''], [taux],       color=color_gauge, height=0.4)
        ax_gauge.barh([''], [100 - taux], color='#2c3e50',   height=0.4, left=taux)
        ax_gauge.set_xlim(0, 100)
        ax_gauge.text(0.5, 0.6, f"{taux:.1f}%", ha='center', va='center',
                      fontsize=24, color=color_gauge, fontweight='bold',
                      transform=ax_gauge.transAxes)
        ax_gauge.text(0.5, 0.2, "Taux de défauts", ha='center', va='center',
                      fontsize=10, color='#aab7b8', transform=ax_gauge.transAxes)
        ax_gauge.set_title("Taux NOK", color='white', fontsize=11)

        # ── Défauts par jour ──
        ax_day = self.fig_dash.add_subplot(gs[1, :2])
        ax_day.set_facecolor('#1a252f')
        rows_day = fetch_by_date()
        if rows_day:
            jours = [r[0] for r in rows_day]
            oks   = [r[1] for r in rows_day]
            noks  = [r[2] for r in rows_day]
            x     = range(len(jours))
            ax_day.bar(x, oks,  label='OK',  color='#2ecc71', alpha=0.8)
            ax_day.bar(x, noks, label='NOK', color='#e74c3c', alpha=0.8,
                       bottom=oks)
            ax_day.set_xticks(list(x))
            ax_day.set_xticklabels(jours, rotation=30, ha='right',
                                   color='white', fontsize=8)
            ax_day.tick_params(colors='white')
            ax_day.legend(facecolor='#2c3e50', labelcolor='white', fontsize=9)
        else:
            ax_day.text(0.5, 0.5, 'Pas de données', ha='center', va='center',
                        color='#aab7b8', transform=ax_day.transAxes)
        ax_day.set_title("Détections par jour", color='white', fontsize=11)
        ax_day.set_facecolor('#1a252f')
        for spine in ax_day.spines.values():
            spine.set_color('#2c3e50')

        # ── Défauts par heure ──
        ax_hour = self.fig_dash.add_subplot(gs[1, 2])
        ax_hour.set_facecolor('#1a252f')
        rows_hr = fetch_by_hour()
        if rows_hr:
            heures = [f"{r[0]}h" for r in rows_hr]
            noks_h = [r[1]       for r in rows_hr]
            ax_hour.bar(heures, noks_h, color='#e74c3c', alpha=0.8)
            ax_hour.set_xticklabels(heures, rotation=45, ha='right',
                                    color='white', fontsize=8)
            ax_hour.tick_params(colors='white')
        else:
            ax_hour.text(0.5, 0.5, 'Pas de données', ha='center', va='center',
                         color='#aab7b8', transform=ax_hour.transAxes)
        ax_hour.set_title("Défauts par heure", color='white', fontsize=11)
        for spine in ax_hour.spines.values():
            spine.set_color('#2c3e50')

        self.fig_dash.patch.set_facecolor('#1e2a38')
        self.canvas_dash.draw()

    # ── TAB 3 : Historique ──
    def _build_history_tab(self):
        top = tk.Frame(self.tab_history, bg="#1e2a38")
        top.pack(fill="both", expand=True, padx=8, pady=8)

        cols = ("ID", "Date", "Image", "Confiance", "Résultat")
        self.table = ttk.Treeview(top, columns=cols, show="headings")
        for col, w in zip(cols, [50, 150, 200, 100, 100]):
            self.table.heading(col, text=col)
            self.table.column(col, width=w, anchor="center")
        self.table.tag_configure("nok", foreground="#e74c3c")
        self.table.tag_configure("ok",  foreground="#2ecc71")

        scrollbar = ttk.Scrollbar(top, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        btn_row = tk.Frame(self.tab_history, bg="#1e2a38")
        btn_row.pack(pady=6)
        tk.Button(btn_row, text="🔄 Actualiser", command=self._refresh_table,
                  bg="#16a085", fg="white", font=("Arial", 9),
                  relief="flat", padx=8, pady=4).pack(side="left", padx=5)
        tk.Button(btn_row, text="🗑 Vider", command=self._clear_history,
                  bg="#c0392b", fg="white", font=("Arial", 9),
                  relief="flat", padx=8, pady=4).pack(side="left", padx=5)

    # ── Actions ──
    def _on_tab_change(self, event):
        tab = self.notebook.index(self.notebook.select())
        if tab == 1:
            self._update_dashboard()

    def _update_stats(self):
        for w in self.stats_frame.winfo_children():
            w.destroy()
        total, ok, nok = fetch_stats()
        for label, val, color in [("Total", total, "#3498db"),
                                    ("OK",    ok,    "#2ecc71"),
                                    ("NOK",   nok,   "#e74c3c")]:
            f = tk.Frame(self.stats_frame, bg=color, padx=12, pady=8)
            f.pack(side="left", expand=True, fill="x", padx=4)
            tk.Label(f, text=str(val), font=("Arial", 18, "bold"),
                     bg=color, fg="white").pack()
            tk.Label(f, text=label,    font=("Arial", 9),
                     bg=color, fg="white").pack()

    def _load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        self.current_img_path = path
        img = Image.open(path).resize((300, 240))
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.configure(image=self.tk_img)
        self.result_label.configure(text="Image chargée — cliquer Tester", fg="#f39c12")
        self.conf_label.configure(text="")

    def _test_image(self):
        if not self.current_img_path:
            messagebox.showwarning("Attention", "Charger une image d'abord !")
            return
        confidence, resultat, diff = predict_image(self.model, self.current_img_path)
        if confidence is None:
            messagebox.showerror("Erreur", "Impossible de lire l'image.")
            return

        color = "#e74c3c" if resultat == "NOK" else "#2ecc71"
        icon  = "⚠" if resultat == "NOK" else "✓"
        self.result_label.configure(text=f"{icon}  {resultat}", fg=color)
        self.conf_label.configure(text=f"Confiance : {confidence*100:.1f}%", fg="#aab7b8")

        self.ax_bar.clear()
        self.ax_bar.barh([""], [confidence * 100], color=color, height=0.5)
        self.ax_bar.set_xlim(0, 100)
        self.ax_bar.set_xlabel("Confiance (%)", color='white', fontsize=8)
        self.ax_bar.tick_params(colors='white', labelsize=8)
        self.ax_bar.set_facecolor('#1a252f')
        self.fig_bar.patch.set_facecolor('#2c3e50')
        self.canvas_bar.draw()

        img_name = os.path.basename(self.current_img_path)
        insert_detection(img_name, confidence, resultat)
        self._refresh_table()
        self._update_stats()
        self._refresh_mini_table()

    def _refresh_table(self):
        for row in self.table.get_children():
            self.table.delete(row)
        for row in fetch_all():
            id_, date, img, conf, res = row
            tag = "nok" if res == "NOK" else "ok"
            self.table.insert("", "end",
                               values=(id_, date, img, f"{conf*100:.1f}%", res),
                               tags=(tag,))

    def _refresh_mini_table(self):
        for row in self.mini_table.get_children():
            self.mini_table.delete(row)
        for row in fetch_all()[:10]:
            _, _, img, conf, res = row
            tag = "nok" if res == "NOK" else "ok"
            self.mini_table.insert("", "end",
                                    values=(img, f"{conf*100:.1f}%", res),
                                    tags=(tag,))

    def _clear_history(self):
        if messagebox.askyesno("Confirmer", "Vider tout l'historique ?"):
            delete_all()
            self._refresh_table()
            self._update_stats()

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
