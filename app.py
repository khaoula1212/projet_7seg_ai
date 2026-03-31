"""
app.py — Dashboard Contrôle Qualité 7-Segments
Logique : plusieurs digits par carte → résultat final par carte
"""

from flask import Flask, render_template, jsonify, request, send_file, Response
import sqlite3, os, io, threading, time
from datetime import datetime

try:
    import cv2, numpy as np
    CV2_OK = True
except ImportError:
    CV2_OK = False
    print("⚠️  opencv non installé")

try:
    import openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    XLSX_OK = True
except ImportError:
    XLSX_OK = False
    print("⚠️  openpyxl non installé")

# ── Config ───────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DB_PATH    = os.path.join(BASE_DIR, "resultats.db")
SAVE_DIR   = os.path.join(BASE_DIR, "captures")
MODEL_PATH = os.path.join(BASE_DIR, "model", "cnn_7seg.keras")
os.makedirs(SAVE_DIR, exist_ok=True)

app = Flask(__name__)

# ════════════════════════════════════════════
# CAMÉRA
# ════════════════════════════════════════════
camera_frame = None
camera_lock  = threading.Lock()
camera_ready = False

def camera_loop():
    global camera_frame, camera_ready
    if not CV2_OK: return
    cap = None
    for idx in range(6):
        try:
            c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not c.isOpened(): c.release(); continue
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            for _ in range(3): c.read()
            if c.get(cv2.CAP_PROP_FRAME_WIDTH) == 1920:
                cap = c; print(f"✅ Tagarno index {idx}"); break
            c.release()
        except: continue
    if cap is None:
        for idx in range(4):
            try:
                c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if c.isOpened():
                    ret, _ = c.read()
                    if ret: cap = c; print(f"✅ Caméra fallback index {idx}"); break
                c.release()
            except: continue
    if cap is None: print("❌ Aucune caméra"); return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    while True:
        ret, frame = cap.read()
        if ret:
            with camera_lock:
                camera_frame = frame.copy()
                camera_ready = True
        time.sleep(0.01)

threading.Thread(target=camera_loop, daemon=True).start()

# ── Modèle CNN ────────────────────────────────────────────
model = None
if os.path.exists(MODEL_PATH):
    try:
        from tensorflow.keras.models import load_model
        model = load_model(MODEL_PATH)
        print("✅ Modèle CNN chargé")
    except Exception as e:
        print(f"⚠️  Modèle : {e}")
else:
    print(f"⚠️  Modèle non trouvé : {MODEL_PATH}")

# ════════════════════════════════════════════
# BASE DE DONNÉES
# ════════════════════════════════════════════
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    # Table cartes : une ligne = une carte complète
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cartes (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            date_test       TEXT    NOT NULL,
            reference       TEXT    NOT NULL DEFAULT '',
            nb_digits       INTEGER NOT NULL DEFAULT 0,
            nb_ok           INTEGER NOT NULL DEFAULT 0,
            nb_nok          INTEGER NOT NULL DEFAULT 0,
            resultat_final  TEXT    NOT NULL,
            conf_moyenne    REAL    NOT NULL DEFAULT 0
        )
    """)
    # Table digits : détail de chaque digit d'une carte
    conn.execute("""
        CREATE TABLE IF NOT EXISTS digits (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            carte_id    INTEGER NOT NULL,
            num_digit   INTEGER NOT NULL,
            image       TEXT    NOT NULL DEFAULT '',
            confidence  REAL    NOT NULL DEFAULT 0,
            resultat    TEXT    NOT NULL,
            FOREIGN KEY (carte_id) REFERENCES cartes(id)
        )
    """)
    conn.commit()
    conn.close()

# ════════════════════════════════════════════
# PAGES HTML
# ════════════════════════════════════════════
@app.route("/")
def page_dashboard(): return render_template("dashboard.html")

@app.route("/camera")
def page_camera(): return render_template("camera.html")

@app.route("/historique")
def page_historique(): return render_template("historique.html")

# ════════════════════════════════════════════
# API — Stats globales
# ════════════════════════════════════════════
@app.route("/api/stats")
def api_stats():
    conn  = get_db()
    total = conn.execute("SELECT COUNT(*) FROM cartes").fetchone()[0]
    ok    = conn.execute("SELECT COUNT(*) FROM cartes WHERE resultat_final='OK'").fetchone()[0]
    nok   = conn.execute("SELECT COUNT(*) FROM cartes WHERE resultat_final='NOK'").fetchone()[0]
    avg   = conn.execute("SELECT AVG(conf_moyenne) FROM cartes").fetchone()[0] or 0
    last  = conn.execute("SELECT date_test,resultat_final FROM cartes ORDER BY id DESC LIMIT 1").fetchone()
    # Total digits testés
    td    = conn.execute("SELECT SUM(nb_digits) FROM cartes").fetchone()[0] or 0
    conn.close()
    return jsonify({
        "total_cartes":  total,
        "ok":            ok,
        "nok":           nok,
        "taux_defaut":   round(nok/total*100, 1) if total else 0,
        "avg_conf":      round(avg*100, 1),
        "total_digits":  td,
        "last_date":     last["date_test"]      if last else "—",
        "last_result":   last["resultat_final"] if last else "—",
    })

@app.route("/api/chart/daily")
def api_chart_daily():
    conn = get_db()
    rows = conn.execute("""
        SELECT substr(date_test,1,10)       AS day,
               SUM(resultat_final='OK')     AS ok,
               SUM(resultat_final='NOK')    AS nok
        FROM   cartes
        WHERE  date_test >= date('now','-14 days')
        GROUP  BY day ORDER BY day
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

# ════════════════════════════════════════════
# API — Historique cartes (pour la page historique)
# ════════════════════════════════════════════
@app.route("/api/cartes")
def api_cartes():
    page      = int(request.args.get("page",   1))
    limit     = int(request.args.get("limit", 20))
    filtre    = request.args.get("filtre",  "")
    search    = request.args.get("search",  "")
    date_from = request.args.get("date_from","")
    date_to   = request.args.get("date_to",  "")

    where, params = [], []
    if filtre in ("OK","NOK"):
        where.append("resultat_final=?"); params.append(filtre)
    if search:
        where.append("reference LIKE ?"); params.append(f"%{search}%")
    if date_from:
        where.append("date_test>=?"); params.append(date_from)
    if date_to:
        where.append("date_test<=?"); params.append(date_to+" 23:59:59")

    clause = ("WHERE "+" AND ".join(where)) if where else ""
    offset = (page-1)*limit
    conn   = get_db()
    total  = conn.execute(f"SELECT COUNT(*) FROM cartes {clause}", params).fetchone()[0]
    rows   = conn.execute(
        f"SELECT * FROM cartes {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
        params+[limit, offset]).fetchall()
    conn.close()
    return jsonify({
        "total": total, "pages": (total+limit-1)//limit,
        "page": page, "data": [dict(r) for r in rows],
    })

@app.route("/api/cartes/<int:carte_id>/digits")
def api_digits_carte(carte_id):
    """Détail des digits d'une carte (pour le popup dans l'historique)."""
    conn  = get_db()
    rows  = conn.execute(
        "SELECT * FROM digits WHERE carte_id=? ORDER BY num_digit", (carte_id,)
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/carte/<int:carte_id>", methods=["DELETE"])
def api_delete_carte(carte_id):
    conn = get_db()
    conn.execute("DELETE FROM digits WHERE carte_id=?", (carte_id,))
    conn.execute("DELETE FROM cartes WHERE id=?",       (carte_id,))
    conn.commit(); conn.close()
    return jsonify({"status":"deleted"})

# ════════════════════════════════════════════
# API — Logique session carte (caméra)
# ════════════════════════════════════════════

# Session en cours (en mémoire — une seule carte à la fois)
session_courante = {
    "reference": None,
    "digits":    [],     # liste de {num, image, confidence, resultat}
}
session_lock = threading.Lock()

@app.route("/api/session/status")
def api_session_status():
    """État de la session en cours (carte ouverte ou non)."""
    with session_lock:
        s = session_courante.copy()
        digits = list(s["digits"])
    return jsonify({
        "active":    s["reference"] is not None,
        "reference": s["reference"] or "",
        "nb_digits": len(digits),
        "nb_ok":     sum(1 for d in digits if d["resultat"]=="OK"),
        "nb_nok":    sum(1 for d in digits if d["resultat"]=="NOK"),
        "digits":    digits,
    })

@app.route("/api/session/start", methods=["POST"])
def api_session_start():
    """Ouvre une nouvelle session carte."""
    ref = (request.get_json() or {}).get("reference","").strip()
    if not ref:
        return jsonify({"error":"Référence obligatoire"}), 400
    with session_lock:
        session_courante["reference"] = ref
        session_courante["digits"]    = []
    return jsonify({"status":"started", "reference": ref})

@app.route("/api/session/cancel", methods=["POST"])
def api_session_cancel():
    """Annule la session en cours sans enregistrer."""
    with session_lock:
        session_courante["reference"] = None
        session_courante["digits"]    = []
    return jsonify({"status":"cancelled"})

@app.route("/api/session/finish", methods=["POST"])
def api_session_finish():
    """Clôture la session : calcule le résultat final et enregistre en BD."""
    with session_lock:
        ref    = session_courante["reference"]
        digits = list(session_courante["digits"])

    if not ref:
        return jsonify({"error":"Aucune session active"}), 400
    if not digits:
        return jsonify({"error":"Aucun digit testé"}), 400

    nb_ok  = sum(1 for d in digits if d["resultat"]=="OK")
    nb_nok = len(digits) - nb_ok
    # Résultat final : OK seulement si TOUS les digits sont OK
    final  = "OK" if nb_nok == 0 else "NOK"
    avg_c  = sum(d["confidence"] for d in digits) / len(digits)

    conn = get_db()
    cur  = conn.execute(
        "INSERT INTO cartes (date_test,reference,nb_digits,nb_ok,nb_nok,resultat_final,conf_moyenne)"
        " VALUES (?,?,?,?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         ref, len(digits), nb_ok, nb_nok, final, round(avg_c,4))
    )
    carte_id = cur.lastrowid
    for d in digits:
        conn.execute(
            "INSERT INTO digits (carte_id,num_digit,image,confidence,resultat) VALUES (?,?,?,?,?)",
            (carte_id, d["num"], d["image"], d["confidence"], d["resultat"])
        )
    conn.commit(); conn.close()

    # Réinitialiser la session
    with session_lock:
        session_courante["reference"] = None
        session_courante["digits"]    = []

    return jsonify({
        "status":         "saved",
        "carte_id":       carte_id,
        "reference":      ref,
        "nb_digits":      len(digits),
        "nb_ok":          nb_ok,
        "nb_nok":         nb_nok,
        "resultat_final": final,
        "conf_moyenne":   round(avg_c*100, 1),
    })

# ════════════════════════════════════════════
# API — Capture CNN (ajoute un digit à la session)
# ════════════════════════════════════════════
@app.route("/api/capture", methods=["POST"])
def api_capture():
    with session_lock:
        ref    = session_courante["reference"]
        num    = len(session_courante["digits"]) + 1

    if not ref:
        return jsonify({"error":"Démarrer une carte d'abord"}), 400
    if not camera_ready:
        return jsonify({"error":"Caméra non disponible"}), 400
    if model is None:
        return jsonify({"error":"Modèle CNN non chargé"}), 400

    with camera_lock:
        frame = camera_frame.copy()

    # Prédiction CNN
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    arr  = cv2.resize(gray, (64,64)).astype("float32") / 255.0
    prob = float(model.predict(arr.reshape(1,64,64,1), verbose=0)[0][0])
    res  = "NOK" if prob >= 0.5 else "OK"
    conf = prob if res=="NOK" else 1.0-prob

    # Sauvegarder l'image
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{ref}_d{num}_{ts}.jpg"
    cv2.imwrite(os.path.join(SAVE_DIR, fname), frame)

    # Ajouter à la session
    digit = {"num": num, "image": fname, "confidence": round(conf,4), "resultat": res}
    with session_lock:
        session_courante["digits"].append(digit)

    return jsonify({
        "num_digit":  num,
        "resultat":   res,
        "confidence": round(conf*100, 1),
        "prob":       round(prob, 3),
        "image":      fname,
    })

# ════════════════════════════════════════════
# CAMÉRA — Stream MJPEG
# ════════════════════════════════════════════
def gen_frames():
    while True:
        with camera_lock:
            frame = camera_frame.copy() if camera_ready else None
        if frame is not None:
            h,w  = frame.shape[:2]
            nw   = min(w, 800)
            f    = cv2.resize(frame, (nw, int(h*nw/w)))
            ok,buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + buf.tobytes() + b"\r\n")
        time.sleep(0.05)

@app.route("/video_feed")
def video_feed():
    if not CV2_OK: return "OpenCV non installé", 500
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/camera/status")
def api_cam_status():
    return jsonify({"ready": camera_ready, "cv2": CV2_OK, "model": model is not None})

# ════════════════════════════════════════════
# EXPORT EXCEL
# ════════════════════════════════════════════
@app.route("/api/export/excel")
def export_excel():
    if not XLSX_OK: return "openpyxl non installé", 500

    conn   = get_db()
    cartes = conn.execute("SELECT * FROM cartes ORDER BY id DESC").fetchall()
    digits = conn.execute("SELECT * FROM digits ORDER BY carte_id, num_digit").fetchall()
    conn.close()

    total = len(cartes)
    ok    = sum(1 for c in cartes if c["resultat_final"]=="OK")
    nok   = total - ok
    taux  = round(nok/total*100,1) if total else 0

    wb = openpyxl.Workbook()
    def fill(h): return PatternFill("solid", fgColor=h)
    def font(h,bold=False,sz=11): return Font(color=h,bold=bold,size=sz,name="Calibri")
    def mid(): return Alignment(horizontal="center",vertical="center")
    def brd():
        s=Side(style="thin",color="2a2a2a")
        return Border(left=s,right=s,top=s,bottom=s)

    BG="1E2A38";BG2="253545";TEAL="16A085";GRN="27AE60"
    RED="C0392B";BLU="2980B9";ORG="E67E22";WHT="FFFFFF";GRY="8B949E"

    # ── Feuille 1 : Résumé cartes ──
    ws=wb.active; ws.title="Résumé Cartes"
    ws.sheet_view.showGridLines=False
    for r in ws.iter_rows(1,50,1,12):
        for c in r: c.fill=fill(BG)

    ws.merge_cells("B2:K3"); c=ws["B2"]
    c.value="RAPPORT CONTRÔLE QUALITÉ — CARTES 7-SEGMENTS"
    c.font=Font(name="Calibri",bold=True,size=16,color=WHT)
    c.fill=fill(TEAL); c.alignment=mid()
    ws.row_dimensions[2].height=ws.row_dimensions[3].height=24

    ws.merge_cells("B4:K4"); c=ws["B4"]
    c.value=f"Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}  |  CNN 64×64  |  Seuil 0.5"
    c.font=Font(name="Calibri",size=10,color=GRY)
    c.fill=fill("1C2B3A"); c.alignment=mid(); ws.row_dimensions[4].height=16

    for col,(lbl,val,color) in enumerate(
        [("Cartes testées",total,BLU),("Cartes OK",ok,GRN),("Cartes NOK",nok,RED),("Taux défaut",f"{taux}%",ORG)],
        start=0):
        ci=col*3+2
        for ri in range(6,10):
            for ci2 in range(ci,ci+3): ws.cell(ri,ci2).fill=fill(color)
        v=ws.cell(7,ci+1); v.value=val
        v.font=Font(name="Calibri",bold=True,size=22,color=WHT); v.alignment=mid()
        ws.row_dimensions[7].height=32
        l=ws.cell(8,ci+1); l.value=lbl
        l.font=Font(name="Calibri",size=9,color=WHT); l.alignment=mid()
        ws.row_dimensions[8].height=18

    # Tableau cartes
    ws.merge_cells("B11:K11"); h=ws["B11"]
    h.value="RÉSULTATS PAR CARTE"
    h.font=Font(name="Calibri",bold=True,size=12,color=WHT)
    h.fill=fill("1C2B3A"); h.alignment=mid(); ws.row_dimensions[11].height=18

    hdrs=[("Date",TEAL),("Référence",BLU),("Digits",GRY),("OK",GRN),("NOK",RED),("Résultat",ORG),("Conf. moy.",GRY)]
    for ci,(txt,color) in enumerate(hdrs,start=2):
        c=ws.cell(12,ci); c.value=txt; c.font=font(WHT,True,11)
        c.fill=fill(color); c.alignment=mid(); c.border=brd()
    ws.row_dimensions[12].height=20

    for i,r in enumerate(cartes,start=13):
        isok=r["resultat_final"]=="OK"; rbg="1A3A1A" if isok else "3D1515"
        rclr=GRN if isok else RED; ws.row_dimensions[i].height=18
        vals=[r["date_test"],r["reference"],r["nb_digits"],r["nb_ok"],r["nb_nok"],
              r["resultat_final"],f"{round(r['conf_moyenne']*100,1)}%"]
        for ci,val in enumerate(vals,start=2):
            c=ws.cell(i,ci); c.value=val; c.fill=fill(rbg)
            c.font=font(rclr if ci==7 else WHT,ci==7,10); c.alignment=mid(); c.border=brd()

    for col,w in [("A",2),("B",22),("C",18),("D",10),("E",8),("F",8),("G",14),("H",14),("I",2)]:
        ws.column_dimensions[col].width=w

    # ── Feuille 2 : Détail digits ──
    ws2=wb.create_sheet("Détail Digits")
    ws2.sheet_view.showGridLines=False
    for r in ws2.iter_rows(1,len(digits)+4,1,8):
        for c in r: c.fill=fill(BG)

    ws2.merge_cells("A1:H1"); t=ws2["A1"]
    t.value="Détail de chaque digit testé"
    t.font=Font(name="Calibri",bold=True,size=13,color=WHT)
    t.fill=fill(TEAL); t.alignment=mid(); ws2.row_dimensions[1].height=22

    for ci,(h2,color) in enumerate(zip(
        ["ID Carte","Référence Carte","N° Digit","Image","Confiance (%)","Résultat","Statut"],
        [BLU,TEAL,ORG,GRY,GRN,RED,"1C2B3A"]),start=1):
        c=ws2.cell(2,ci); c.value=h2; c.font=font(WHT,True,11)
        c.fill=fill(color); c.alignment=mid(); c.border=brd()
    ws2.row_dimensions[2].height=20

    # Récupérer la référence de la carte pour chaque digit
    cartes_dict = {c["id"]: c["reference"] for c in cartes}
    for i,d in enumerate(digits,start=3):
        isok=d["resultat"]=="OK"; rbg="1A3A1A" if isok else "3D1515"
        rclr=GRN if isok else RED; ws2.row_dimensions[i].height=18
        ref_carte=cartes_dict.get(d["carte_id"],"?")
        for ci,val in enumerate([d["carte_id"],ref_carte,d["num_digit"],d["image"],
            round(d["confidence"]*100,1),d["resultat"],"Conforme" if isok else "Défaut"],start=1):
            c=ws2.cell(i,ci); c.value=val; c.fill=fill(rbg)
            c.font=font(rclr,False,10); c.alignment=mid(); c.border=brd()

    for ci,w in [(1,10),(2,20),(3,10),(4,30),(5,14),(6,12),(7,12)]:
        ws2.column_dimensions[get_column_letter(ci)].width=w

    buf=io.BytesIO(); wb.save(buf); buf.seek(0)
    fname=f"rapport_7seg_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return send_file(buf,as_attachment=True,download_name=fname,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ════════════════════════════════════════════
if __name__ == "__main__":
    init_db()
    print("="*50)
    print("✅  Dashboard  → http://localhost:5000")
    print("📷  Caméra     → http://localhost:5000/camera")
    print("📋  Historique → http://localhost:5000/historique")
    print("="*50)
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
