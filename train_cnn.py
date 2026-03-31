import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import tensorflow as tf

# ── Reproductibilité totale ──
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
OK_DIR      = r"C:\Users\khaou\Documents\projet_7seg - cnn\dataset\augmented\ok"
NOK_DIR     = r"C:\Users\khaou\Documents\projet_7seg - cnn\dataset\augmented\not_ok"
MODEL_DIR   = r"C:\Users\khaou\Documents\projet_7seg - cnn\model"
RESULTS_DIR = r"C:\Users\khaou\Documents\projet_7seg - cnn\results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_SIZE = 64

# ─────────────────────────────────────────────
# 1. Chargement dataset
# ─────────────────────────────────────────────
def load_images(folder, label):
    images, labels = [], []
    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype('float32') / 255.0
        images.append(np.expand_dims(img, axis=-1))
        labels.append(label)
    return images, labels

print("--- Chargement dataset ---")
X_ok,  y_ok  = load_images(OK_DIR,  label=0)  # 0 = OK
X_nok, y_nok = load_images(NOK_DIR, label=1)  # 1 = NOK

print(f"Images OK  : {len(X_ok)}")
print(f"Images NOK : {len(X_nok)}")

X = np.array(X_ok + X_nok)
y = np.array(y_ok + y_nok)

# ─────────────────────────────────────────────
# 2. Split Train / Val / Test
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

print(f"\nTrain : {X_train.shape[0]} | Val : {X_val.shape[0]} | Test : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3. Architecture CNN
# ─────────────────────────────────────────────
model = Sequential([
    # Bloc 1
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    MaxPooling2D(2,2),
    Dropout(0.25),

    # Bloc 2
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    MaxPooling2D(2,2),
    Dropout(0.25),

    # Bloc 3
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    # Classifieur
    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # 0=OK, 1=NOK
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ─────────────────────────────────────────────
# 4. Entraînement
# ─────────────────────────────────────────────
callbacks = [
    EarlyStopping(patience=15, restore_best_weights=True, monitor='val_accuracy'),
    ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "best_cnn.keras"),
        save_best_only=True,
        monitor='val_accuracy'
    )
]

# Calcul automatique class_weight pour dataset déséquilibré
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight = dict(zip(classes, weights))
print(f"\nClass weights : {class_weight}")

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    shuffle=True,
    class_weight=class_weight
)

model.save(os.path.join(MODEL_DIR, "cnn_7seg.keras"))
print("\n✅ Modèle sauvegardé")

# ─────────────────────────────────────────────
# 5. Évaluation complète
# ─────────────────────────────────────────────
print("\n--- Évaluation sur Test set ---")
y_pred_prob = model.predict(X_test).flatten()
y_pred      = (y_pred_prob > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()

accuracy    = (TP + TN) / (TP + TN + FP + FN)
precision   = TP / (TP + FP) if (TP + FP) > 0 else 0
recall      = TP / (TP + FN) if (TP + FN) > 0 else 0
f1          = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc     = auc(fpr, tpr)

print("════════════════════════════════")
print("       RÉSULTATS CNN            ")
print("════════════════════════════════")
print(f"  Accuracy     : {accuracy*100:.2f}%")
print(f"  Precision    : {precision*100:.2f}%")
print(f"  Recall       : {recall*100:.2f}%")
print(f"  F1-Score     : {f1*100:.2f}%")
print(f"  Specificity  : {specificity*100:.2f}%")
print(f"  AUC-ROC      : {roc_auc:.4f}")
print(f"  TP={TP}  TN={TN}  FP={FP}  FN={FN}")
print("════════════════════════════════\n")

# ─────────────────────────────────────────────
# 6. Visualisation complète
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
fig.suptitle("Évaluation CNN — Détection de défauts 7-segments",
             fontsize=14, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# Courbes loss/accuracy
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(history.history['accuracy'],     label='Train Accuracy', color='steelblue')
ax1.plot(history.history['val_accuracy'], label='Val Accuracy',   color='orange')
ax1.set_title('Accuracy')
ax1.set_xlabel('Epoch')
ax1.legend()

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(history.history['loss'],     label='Train Loss', color='steelblue')
ax2.plot(history.history['val_loss'], label='Val Loss',   color='orange')
ax2.set_title('Loss')
ax2.set_xlabel('Epoch')
ax2.legend()

# Courbe ROC
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
ax3.plot([0,1],[0,1], color='navy', linestyle='--', lw=1)
ax3.set_title('Courbe ROC')
ax3.set_xlabel('FPR')
ax3.set_ylabel('TPR')
ax3.legend(loc='lower right')

# Matrice de confusion
ax4 = fig.add_subplot(gs[1, 0])
ConfusionMatrixDisplay(cm, display_labels=['OK','NOK']).plot(
    ax=ax4, colorbar=False, cmap='Blues')
ax4.set_title('Matrice de Confusion')

# Tableau métriques
ax5 = fig.add_subplot(gs[1, 1])
ax5.axis('off')
metrics_data = [
    ['Accuracy',    f'{accuracy*100:.2f}%'],
    ['Precision',   f'{precision*100:.2f}%'],
    ['Recall',      f'{recall*100:.2f}%'],
    ['F1-Score',    f'{f1*100:.2f}%'],
    ['Specificity', f'{specificity*100:.2f}%'],
    ['AUC-ROC',     f'{roc_auc:.4f}'],
]
table = ax5.table(cellText=metrics_data, colLabels=['Métrique','Valeur'],
                  cellLoc='center', loc='center', bbox=[0,0,1,1])
table.auto_set_font_size(False)
table.set_fontsize(11)
for (r,c), cell in table.get_celld().items():
    if r == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#ecf0f1')
ax5.set_title('Tableau des métriques')

# Exemples de prédiction
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
ax6.set_title('Exemples de prédiction', fontsize=11)

sample_idx = np.random.choice(len(X_test), 6, replace=False)
for i, idx in enumerate(sample_idx):
    ax_ex = fig.add_axes([0.67 + (i%3)*0.11, 0.08 if i>=3 else 0.20, 0.09, 0.12])
    ax_ex.imshow(X_test[idx].squeeze(), cmap='gray')
    pred  = y_pred[idx]
    true  = y_test[idx]
    color = 'green' if pred == true else 'red'
    label = f"{'NOK' if pred==1 else 'OK'}\n({'✓' if pred==true else '✗'})"
    ax_ex.set_title(label, fontsize=7, color=color)
    ax_ex.axis('off')

plt.savefig(os.path.join(RESULTS_DIR, "evaluation_cnn.png"), dpi=150, bbox_inches='tight')
plt.show()
print(f"✅ Rapport sauvegardé : {RESULTS_DIR}\\evaluation_cnn.png")

# ─────────────────────────────────────────────
# 7. Rapport texte
# ─────────────────────────────────────────────
with open(os.path.join(RESULTS_DIR, "rapport_cnn.txt"), 'w', encoding='utf-8') as f:
    f.write("════════════════════════════════════════════\n")
    f.write("   RAPPORT CNN — DÉTECTION DÉFAUTS 7-SEG\n")
    f.write("════════════════════════════════════════════\n\n")
    f.write(f"Images OK   : {len(X_ok)}\n")
    f.write(f"Images NOK  : {len(X_nok)}\n")
    f.write(f"Train/Val/Test : {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}\n\n")
    f.write(f"Accuracy     : {accuracy*100:.2f}%\n")
    f.write(f"Precision    : {precision*100:.2f}%\n")
    f.write(f"Recall       : {recall*100:.2f}%\n")
    f.write(f"F1-Score     : {f1*100:.2f}%\n")
    f.write(f"Specificity  : {specificity*100:.2f}%\n")
    f.write(f"AUC-ROC      : {roc_auc:.4f}\n\n")
    f.write(f"TP={TP}  FP={FP}\nFN={FN}  TN={TN}\n\n")
    f.write(classification_report(y_test, y_pred, target_names=['OK','NOK']))

print(f"✅ Rapport texte : {RESULTS_DIR}\\rapport_cnn.txt")
