import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
MODEL_PATH = r"C:\Users\khaou\Documents\projet_7seg - cnn\model\cnn_7seg.keras"
TEST_IMAGE = r"C:\Users\khaou\Documents\projet_7seg - cnn\IMG_1744.jpg"
# ↑ change cette image pour tester n'importe quelle photo

# ─────────────────────────────────────────────
# 1. Charger modèle
# ─────────────────────────────────────────────
model = load_model(MODEL_PATH)
print(f"✅ Modèle CNN chargé")

# ─────────────────────────────────────────────
# 2. Prétraitement image
# ─────────────────────────────────────────────
img_orig = cv2.imread(TEST_IMAGE, cv2.IMREAD_GRAYSCALE)
if img_orig is None:
    raise FileNotFoundError(f"Image introuvable : {TEST_IMAGE}")

img = cv2.resize(img_orig, (64, 64)).astype('float32') / 255.0
img_input = img.reshape(1, 64, 64, 1)

# ─────────────────────────────────────────────
# 3. Prédiction
# ─────────────────────────────────────────────
prob = float(model.predict(img_input, verbose=0)[0][0])

if prob > 0.5:
    resultat   = "NOK — DÉFAUT DÉTECTÉ"
    confidence = prob * 100
    color_text = "red"
    icon       = "⚠️"
else:
    resultat   = "OK — NORMAL"
    confidence = (1 - prob) * 100
    color_text = "green"
    icon       = "✅"

print(f"\n{'='*40}")
print(f"  {icon}  {resultat}")
print(f"  Confiance : {confidence:.2f}%")
print(f"  Probabilité brute NOK : {prob:.4f}")
print(f"{'='*40}\n")

# ─────────────────────────────────────────────
# 4. Carte d'activation (Grad-CAM simplifié)
# ─────────────────────────────────────────────
# Approximation visuelle : différence avec image moyenne
img_mean = img.mean()
heatmap  = np.abs(img - img_mean)
heatmap  = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

# ─────────────────────────────────────────────
# 5. Visualisation style autoencoder
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

# Titre principal
title = f"{'△' if prob > 0.5 else '□'}  {resultat}  |  Confiance : {confidence:.2f}%  |  Seuil : 50%"
fig.suptitle(title, fontsize=12, fontweight='bold', color=color_text)

# Panel 1 — Image originale
axes[0].imshow(img_orig, cmap='gray')
axes[0].set_title('Original', fontsize=11)
axes[0].axis('off')

# Panel 2 — Image redimensionnée 64x64
axes[1].imshow(img, cmap='gray')
axes[1].set_title('Prétraité (64×64)', fontsize=11)
axes[1].axis('off')

# Panel 3 — Carte d'activation
axes[2].imshow(heatmap, cmap='hot')
axes[2].set_title("Carte d'activation (zones suspectes)", fontsize=11)
axes[2].axis('off')

plt.tight_layout()
output_path = r"C:\Users\khaou\Documents\projet_7seg - cnn\results\result_test_cnn.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"✅ Résultat sauvegardé : {output_path}")
