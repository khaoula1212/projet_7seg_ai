import cv2

print("=== Détection des caméras disponibles ===\n")

found = []
for i in range(6):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ Caméra index {i} — fonctionne ({frame.shape[1]}x{frame.shape[0]})")
            found.append(i)

            # Afficher aperçu 3 secondes
            cv2.imshow(f"Camera {i} — appuyer Q pour continuer", frame)
            cv2.waitKey(3000)
            cv2.destroyAllWindows()
        else:
            print(f"⚠️  Caméra index {i} — détectée mais pas de flux")
        cap.release()
    else:
        print(f"❌ Index {i} — aucune caméra")

print(f"\n=== Résultat ===")
if found:
    print(f"Caméras trouvées aux index : {found}")
    print(f"→ Utilise index {found[-1]} pour la Tagarno (dernière détectée)")
else:
    print("Aucune caméra trouvée")
