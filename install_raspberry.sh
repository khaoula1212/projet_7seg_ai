#!/bin/bash
# ─────────────────────────────────────────────
# Installation sur Raspberry Pi 4
# ─────────────────────────────────────────────

echo "=== Installation des dépendances ==="

# Mise à jour système
sudo apt-get update -y

# picamera2
sudo apt-get install -y python3-picamera2

# OpenCV
sudo apt-get install -y python3-opencv

# TensorFlow pour Raspberry Pi
pip3 install tensorflow --break-system-packages

# Autres dépendances
pip3 install pillow numpy --break-system-packages

echo ""
echo "=== Création structure dossiers ==="
mkdir -p /home/pi/projet_7seg/model
mkdir -p /home/pi/projet_7seg/results

echo ""
echo "✅ Installation terminée"
echo ""
echo "=== Étapes suivantes ==="
echo "1. Copier cnn_7seg.keras vers /home/pi/projet_7seg/model/"
echo "2. Lancer : python3 app_raspberry.py"
