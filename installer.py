#!/usr/bin/env python3
"""
CrowdGPT GUI installer (pywebview).

Platform backends for the INSTALLER window:
  - Windows:  EdgeChromium (native WebView2 via pythonnet; no Qt)
  - macOS:    cocoa (bundled with pywebview; no Qt)
  - Linux:    Qt (PyQt6-WebEngine) or GTK fallback

Platform backends for the INSTALLED CLIENT:
  - Windows:  EdgeChromium via pywebview (pythonnet pulled transitively)
  - macOS:    cocoa (bundled with pywebview)
  - Linux:    GTK if PyGObject is present, else PyQt6-WebEngine

All install logic mirrors the v12 bash installer / v13 batch installer.
Every step streams to the GUI in real time (batched every 150 ms).

Install modes:
  - Flash: Rust Burn trainer (under 1 GB installed), minimal Python deps, and on Linux with NVIDIA the
    CUDA 12 NVRTC and cuBLAS for crowdgpt-rs (about 600 MB more).
  - Full: PyTorch with CUDA, ROCm, XPU, MPS or CPU.

Windows AMD:
  - detect_amd_gpu.ps1 is located by ABSOLUTE path (repo dir first, installer
    dir second). When it identifies a ROCm-capable gfx target, the installer
    uses the AMD TheRock index (torch[device-gfxXXXX]==2.13.0+rocm10.1.0).
    Otherwise AMD falls back to CPU PyTorch.
  - --backend rocm forces the ROCm path.
  - finalize() deep-verifies HIP on the installed torch.
"""

import argparse
import base64
import importlib.util
import json
import ntpath
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

GITHUB_REPO_URL = "https://github.com/Vxtzq/CrowdGPT"
GITHUB_SOURCE_URL = GITHUB_REPO_URL + "/archive/refs/heads/release.zip"   # `release` holds the signed releases; `main` is development
BURN_RELEASE_TAG = "burn-latest"   # rolling prerelease holding the latest Burn binaries, independent of client releases
BURN_DOWNLOAD_URL = GITHUB_REPO_URL + "/releases/download/" + BURN_RELEASE_TAG

INSTALLER_LANG_NAMES = [
    ("en", "English"), ("fr", "Français"), ("de", "Deutsch"),
    ("es", "Español"), ("pt", "Português"), ("ja", "日本語"), ("zh", "中文"),
]
INSTALLER_I18N = {
    "en": {
        "title": "CrowdGPT Installer",
        "heading": "Install CrowdGPT",
        "welcome": "Welcome to the CrowdGPT installation wizard",
        "choose_title": "Choose how to install CrowdGPT",
        "seneca_title": "Install SENECA test suite",
        "seneca_hint": "Launcher only (under 1 MB). You decide when to download test data or share results.",
        "choose_sub": "You can run the installer again later to change this.",
        "flash_title": "Flash",
        "flash_desc": "Rust trainer. Up to 1 GB installed, about 600 MB more on Linux with an NVIDIA card. Training is slower than Full.",
        "full_title": "Full",
        "full_desc": "PyTorch trainer. About 6 GB installed. Training is faster with CUDA or ROCm.",
        "unavailable_device": "Unavailable on your device",
        "install_everything": "install everything", "not_recommended": "(not recommended)",
        "mode_everything": "Everything (Burn + PyTorch)", "everything_short": "Everything",
        "launch_burn": "Launch CrowdGPT Burn",
        "what_button": "What is this?",
        "what_title": "Flash or Full",
        "what_body": "Both options train CrowdGPT.\n\nFlash installs the Rust Burn trainer, a single program of about 210 MB before compression, plus the interface. The total install stays under 1 GB, plus about 600 MB of CUDA libraries on Linux with an NVIDIA card, but training is slower.\n\nFull installs PyTorch with the CUDA or ROCm libraries. It takes about 6 GB, and training is faster on a compatible GPU.\n\nModel weights (about 2 GB) are downloaded when training starts in both options.",
        "close": "Close", "cancel": "Cancel", "cancel_confirm": "Cancel the installation?",
        "existing_title": "CrowdGPT is already installed",
        "existing_body": "Installed in {dir}\nCurrent mode: {mode}",
        "repair": "Repair", "uninstall": "Uninstall",
        "repair_mode": "Repair ({mode})",
        "repair_hint": "Repair reinstalls the current mode and keeps your checkpoints. Reinstall lets you choose Flash or Full.",
        "reinstall": "Reinstall", "back": "Back",
        "reinstall_hint": "Choose the new mode. Checkpoints are kept; the app files and virtual environment will be replaced.",
        "uninstall_confirm": "Uninstall CrowdGPT and remove its files?",
        "step_uninstall": "Uninstalling CrowdGPT", "sub_uninstall": "Uninstalling CrowdGPT…",
        "uninstalled_title": "CrowdGPT was uninstalled", "uninstalled_body": "Removed from {dir}",
        "uninstall_failed_title": "Uninstall failed",
        "copy_error": "Copy error", "copied": "Copied",
        "show_log": "Show log ▾", "hide_log": "Hide log ▴", "launch": "Launch CrowdGPT", "retry": "Retry",
        "preparing": "Choose an installation type.",
        "step_check": "Checking system", "step_git": "Syncing repository", "step_detect": "Detecting hardware",
        "step_venv": "Creating virtual environment", "step_burn": "Installing Burn trainer",
        "step_torch": "Installing PyTorch", "step_reqs": "Installing dependencies",
        "step_extras": "Installing extras (bitsandbytes, transformers)", "step_webview": "Installing GUI backend",
        "step_integrate": "Installing desktop integration", "step_finalize": "Finalizing",
        "sub_check": "Checking system…", "sub_git": "Syncing repository…", "sub_detect": "Detecting hardware…",
        "sub_venv": "Creating virtual environment…", "sub_burn": "Installing Burn trainer…",
        "sub_torch": "Installing PyTorch (a few minutes)…", "sub_reqs": "Installing project dependencies…",
        "sub_extras": "Installing extras…", "sub_webview": "Installing GUI backend…",
        "sub_integrate": "Installing desktop integration…", "sub_finalize": "Finalizing…", "sub_complete": "Installation complete",
        "ready_title": "CrowdGPT is ready", "failed_title": "Installation failed", "cancelled_title": "Cancelled",
        "ready_body": "Installed to {dir}\nMode: {mode}\nBackend: {backend}\n{detail}\nLaunch: {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "Trainer: Rust Burn", "detail_torch": "Torch: {ver}",
    },
    "fr": {
        "title": "Installateur CrowdGPT", "heading": "Installer CrowdGPT",
        "welcome": "Bienvenue dans l'assistant d'installation CrowdGPT",
        "choose_title": "Choisissez comment installer CrowdGPT",
        "seneca_title": "Installer la suite de tests SENECA",
        "seneca_hint": "Lanceur seul (moins de 1 Mo). Vous décidez quand télécharger les données et partager les résultats.",
        "choose_sub": "Vous pourrez relancer l'installateur plus tard pour changer ce choix.",
        "flash_title": "Flash", "flash_desc": "Entraîneur Rust. Jusqu'à 1 Go installé, environ 600 Mo de plus sous Linux avec une carte NVIDIA. L'entraînement est plus lent que Full.",
        "full_title": "Full", "full_desc": "Entraîneur PyTorch. Environ 6 Go installés. L'entraînement est plus rapide avec CUDA ou ROCm.",
        "unavailable_device": "Indisponible sur votre appareil",
        "install_everything": "tout installer", "not_recommended": "(non recommandé)",
        "mode_everything": "Tout (Burn + PyTorch)", "everything_short": "Tout",
        "launch_burn": "Lancer CrowdGPT Burn",
        "what_button": "C'est quoi ?", "what_title": "Flash ou Full",
        "what_body": "Les deux options entraînent CrowdGPT.\n\nFlash installe l'entraîneur Rust Burn, un seul programme d'environ 210 Mo avant compression, avec l'interface. L'installation complète reste sous 1 Go, plus environ 600 Mo de bibliothèques CUDA sous Linux avec une carte NVIDIA, mais l'entraînement est plus lent.\n\nFull installe PyTorch avec les bibliothèques CUDA ou ROCm. Il faut environ 6 Go, et l'entraînement est plus rapide sur un GPU compatible.\n\nLes poids du modèle (environ 2 Go) sont téléchargés au début de l'entraînement dans les deux cas.",
        "close": "Fermer", "cancel": "Annuler", "cancel_confirm": "Annuler l'installation ?",
        "existing_title": "CrowdGPT est déjà installé",
        "existing_body": "Installé dans {dir}\nMode actuel : {mode}",
        "repair": "Réparer", "uninstall": "Désinstaller",
        "repair_mode": "Réparer ({mode})",
        "repair_hint": "Réparer réinstalle le mode actuel et conserve les checkpoints. Réinstaller permet de choisir Flash ou Full.",
        "reinstall": "Réinstaller", "back": "Retour",
        "reinstall_hint": "Choisissez le nouveau mode. Les checkpoints sont conservés ; les fichiers de l'application et l'environnement virtuel seront remplacés.",
        "uninstall_confirm": "Désinstaller CrowdGPT et supprimer ses fichiers ?",
        "step_uninstall": "Désinstallation de CrowdGPT", "sub_uninstall": "Désinstallation de CrowdGPT…",
        "uninstalled_title": "CrowdGPT a été désinstallé", "uninstalled_body": "Supprimé de {dir}",
        "uninstall_failed_title": "Échec de la désinstallation",
        "copy_error": "Copier l'erreur", "copied": "Copié",
        "show_log": "Afficher le journal ▾", "hide_log": "Masquer le journal ▴", "launch": "Lancer CrowdGPT", "retry": "Réessayer",
        "preparing": "Choisissez un type d'installation.",
        "step_check": "Vérification du système", "step_git": "Synchronisation du dépôt", "step_detect": "Détection du matériel",
        "step_venv": "Création de l'environnement virtuel", "step_burn": "Installation de l'entraîneur Burn",
        "step_torch": "Installation de PyTorch", "step_reqs": "Installation des dépendances",
        "step_extras": "Installation des extras (bitsandbytes, transformers)", "step_webview": "Installation de l'interface graphique",
        "step_integrate": "Intégration au bureau", "step_finalize": "Finalisation",
        "sub_check": "Vérification du système…", "sub_git": "Synchronisation du dépôt…", "sub_detect": "Détection du matériel…",
        "sub_venv": "Création de l'environnement virtuel…", "sub_burn": "Installation de l'entraîneur Burn…",
        "sub_torch": "Installation de PyTorch (quelques minutes)…", "sub_reqs": "Installation des dépendances du projet…",
        "sub_extras": "Installation des extras…", "sub_webview": "Installation de l'interface graphique…",
        "sub_integrate": "Intégration au bureau…", "sub_finalize": "Finalisation…", "sub_complete": "Installation terminée",
        "ready_title": "CrowdGPT est prêt", "failed_title": "Échec de l'installation", "cancelled_title": "Annulé",
        "ready_body": "Installé dans {dir}\nMode : {mode}\nBackend : {backend}\n{detail}\nLancement : {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "Entraîneur : Rust Burn", "detail_torch": "Torch : {ver}",
    },
    "de": {
        "title": "CrowdGPT Installationsprogramm", "heading": "CrowdGPT installieren",
        "welcome": "Willkommen beim CrowdGPT-Installationsassistenten",
        "choose_title": "Installationsart für CrowdGPT wählen",
        "seneca_title": "SENECA-Testsuite installieren",
        "seneca_hint": "Nur der Starter (unter 1 MB). Du entscheidest später, ob du Testdaten lädst oder Ergebnisse teilst.",
        "choose_sub": "Du kannst das Installationsprogramm später erneut starten, um dies zu ändern.",
        "flash_title": "Flash", "flash_desc": "Rust-Trainer. Bis zu 1 GB installiert, unter Linux mit einer NVIDIA-Karte etwa 600 MB mehr. Das Training ist langsamer als bei Full.",
        "full_title": "Full", "full_desc": "PyTorch-Trainer. Etwa 6 GB installiert. Das Training ist mit CUDA oder ROCm schneller.",
        "unavailable_device": "Auf deinem Gerät nicht verfügbar",
        "install_everything": "alles installieren", "not_recommended": "(nicht empfohlen)",
        "mode_everything": "Alles (Burn + PyTorch)", "everything_short": "Alles",
        "launch_burn": "CrowdGPT Burn starten",
        "what_button": "Was ist das?", "what_title": "Flash oder Full",
        "what_body": "Beide Optionen trainieren CrowdGPT.\n\nFlash installiert den Rust-Trainer Burn, ein einzelnes Programm von etwa 210 MB vor der Komprimierung, zusammen mit der Oberfläche. Die gesamte Installation bleibt unter 1 GB, unter Linux mit einer NVIDIA-Karte kommen etwa 600 MB CUDA-Bibliotheken hinzu, aber das Training ist langsamer.\n\nFull installiert PyTorch mit den CUDA- oder ROCm-Bibliotheken. Es benötigt etwa 6 GB, und das Training ist auf einer kompatiblen GPU schneller.\n\nDie Modellgewichte (etwa 2 GB) werden bei beiden Optionen zu Beginn des Trainings heruntergeladen.",
        "close": "Schließen", "cancel": "Abbrechen", "cancel_confirm": "Installation abbrechen?",
        "existing_title": "CrowdGPT ist bereits installiert",
        "existing_body": "Installiert in {dir}\nAktueller Modus: {mode}",
        "repair": "Reparieren", "uninstall": "Deinstallieren",
        "repair_mode": "Reparieren ({mode})",
        "repair_hint": "Reparieren installiert den aktuellen Modus neu und behält die Checkpoints. Neu installieren lässt dich Flash oder Full wählen.",
        "reinstall": "Neu installieren", "back": "Zurück",
        "reinstall_hint": "Wähle den neuen Modus. Checkpoints bleiben erhalten; App-Dateien und virtuelle Umgebung werden ersetzt.",
        "uninstall_confirm": "CrowdGPT deinstallieren und seine Dateien entfernen?",
        "step_uninstall": "CrowdGPT deinstallieren", "sub_uninstall": "CrowdGPT wird deinstalliert…",
        "uninstalled_title": "CrowdGPT wurde deinstalliert", "uninstalled_body": "Entfernt aus {dir}",
        "uninstall_failed_title": "Deinstallation fehlgeschlagen",
        "copy_error": "Fehler kopieren", "copied": "Kopiert",
        "show_log": "Protokoll anzeigen ▾", "hide_log": "Protokoll ausblenden ▴", "launch": "CrowdGPT starten", "retry": "Erneut versuchen",
        "preparing": "Installationsart wählen.",
        "step_check": "System prüfen", "step_git": "Repository synchronisieren", "step_detect": "Hardware erkennen",
        "step_venv": "Virtuelle Umgebung erstellen", "step_burn": "Burn-Trainer installieren",
        "step_torch": "PyTorch installieren", "step_reqs": "Abhängigkeiten installieren",
        "step_extras": "Extras installieren (bitsandbytes, transformers)", "step_webview": "GUI-Backend installieren",
        "step_integrate": "Desktop-Integration installieren", "step_finalize": "Abschließen",
        "sub_check": "System wird geprüft…", "sub_git": "Repository wird synchronisiert…", "sub_detect": "Hardware wird erkannt…",
        "sub_venv": "Virtuelle Umgebung wird erstellt…", "sub_burn": "Burn-Trainer wird installiert…",
        "sub_torch": "PyTorch wird installiert (einige Minuten)…", "sub_reqs": "Projektabhängigkeiten werden installiert…",
        "sub_extras": "Extras werden installiert…", "sub_webview": "GUI-Backend wird installiert…",
        "sub_integrate": "Desktop-Integration wird installiert…", "sub_finalize": "Abschluss…", "sub_complete": "Installation abgeschlossen",
        "ready_title": "CrowdGPT ist bereit", "failed_title": "Installation fehlgeschlagen", "cancelled_title": "Abgebrochen",
        "ready_body": "Installiert in {dir}\nModus: {mode}\nBackend: {backend}\n{detail}\nStart: {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "Trainer: Rust Burn", "detail_torch": "Torch: {ver}",
    },
    "es": {
        "title": "Instalador de CrowdGPT", "heading": "Instalar CrowdGPT",
        "welcome": "Bienvenido al asistente de instalación de CrowdGPT",
        "choose_title": "Elige cómo instalar CrowdGPT",
        "seneca_title": "Instalar las pruebas de SENECA",
        "seneca_hint": "Solo el iniciador (menos de 1 MB). Tú decides cuándo descargar datos o compartir resultados.",
        "choose_sub": "Puedes volver a ejecutar el instalador más tarde para cambiar esta opción.",
        "flash_title": "Flash", "flash_desc": "Entrenador Rust. Hasta 1 GB instalado, unos 600 MB más en Linux con una tarjeta NVIDIA. El entrenamiento es más lento que en Full.",
        "full_title": "Full", "full_desc": "Entrenador PyTorch. Unos 6 GB instalados. El entrenamiento es más rápido con CUDA o ROCm.",
        "unavailable_device": "No disponible en tu dispositivo",
        "install_everything": "instalar todo", "not_recommended": "(no recomendado)",
        "mode_everything": "Todo (Burn + PyTorch)", "everything_short": "Todo",
        "launch_burn": "Iniciar CrowdGPT Burn",
        "what_button": "¿Qué es esto?", "what_title": "Flash o Full",
        "what_body": "Ambas opciones entrenan CrowdGPT.\n\nFlash instala el entrenador Rust Burn, un solo programa de unos 210 MB sin comprimir, junto con la interfaz. La instalación completa queda por debajo de 1 GB, más unos 600 MB de bibliotecas CUDA en Linux con una tarjeta NVIDIA, pero el entrenamiento es más lento.\n\nFull instala PyTorch con las bibliotecas CUDA o ROCm. Ocupa unos 6 GB y el entrenamiento es más rápido en una GPU compatible.\n\nLos pesos del modelo (unos 2 GB) se descargan al empezar el entrenamiento en ambas opciones.",
        "close": "Cerrar", "cancel": "Cancelar", "cancel_confirm": "¿Cancelar la instalación?",
        "existing_title": "CrowdGPT ya está instalado",
        "existing_body": "Instalado en {dir}\nModo actual: {mode}",
        "repair": "Reparar", "uninstall": "Desinstalar",
        "repair_mode": "Reparar ({mode})",
        "repair_hint": "Reparar reinstala el modo actual y conserva los checkpoints. Reinstalar permite elegir Flash o Full.",
        "reinstall": "Reinstalar", "back": "Volver",
        "reinstall_hint": "Elige el nuevo modo. Los checkpoints se conservan; los archivos de la app y el entorno virtual se reemplazarán.",
        "uninstall_confirm": "¿Desinstalar CrowdGPT y eliminar sus archivos?",
        "step_uninstall": "Desinstalando CrowdGPT", "sub_uninstall": "Desinstalando CrowdGPT…",
        "uninstalled_title": "CrowdGPT se desinstaló", "uninstalled_body": "Eliminado de {dir}",
        "uninstall_failed_title": "La desinstalación falló",
        "copy_error": "Copiar error", "copied": "Copiado",
        "show_log": "Mostrar registro ▾", "hide_log": "Ocultar registro ▴", "launch": "Iniciar CrowdGPT", "retry": "Reintentar",
        "preparing": "Elige un tipo de instalación.",
        "step_check": "Comprobando el sistema", "step_git": "Sincronizando el repositorio", "step_detect": "Detectando el hardware",
        "step_venv": "Creando el entorno virtual", "step_burn": "Instalando el entrenador Burn",
        "step_torch": "Instalando PyTorch", "step_reqs": "Instalando dependencias",
        "step_extras": "Instalando extras (bitsandbytes, transformers)", "step_webview": "Instalando la interfaz gráfica",
        "step_integrate": "Instalando la integración de escritorio", "step_finalize": "Finalizando",
        "sub_check": "Comprobando el sistema…", "sub_git": "Sincronizando el repositorio…", "sub_detect": "Detectando el hardware…",
        "sub_venv": "Creando el entorno virtual…", "sub_burn": "Instalando el entrenador Burn…",
        "sub_torch": "Instalando PyTorch (unos minutos)…", "sub_reqs": "Instalando las dependencias del proyecto…",
        "sub_extras": "Instalando extras…", "sub_webview": "Instalando la interfaz gráfica…",
        "sub_integrate": "Instalando la integración de escritorio…", "sub_finalize": "Finalizando…", "sub_complete": "Instalación completada",
        "ready_title": "CrowdGPT está listo", "failed_title": "La instalación falló", "cancelled_title": "Cancelado",
        "ready_body": "Instalado en {dir}\nModo: {mode}\nBackend: {backend}\n{detail}\nInicio: {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "Entrenador: Rust Burn", "detail_torch": "Torch: {ver}",
    },
    "pt": {
        "title": "Instalador do CrowdGPT", "heading": "Instalar o CrowdGPT",
        "welcome": "Bem-vindo ao assistente de instalação do CrowdGPT",
        "choose_title": "Escolha como instalar o CrowdGPT",
        "seneca_title": "Instalar os testes do SENECA",
        "seneca_hint": "Apenas o inicializador (menos de 1 MB). Você decide quando baixar dados ou compartilhar resultados.",
        "choose_sub": "Você pode executar o instalador novamente depois para mudar esta opção.",
        "flash_title": "Flash", "flash_desc": "Treinador Rust. Até 1 GB instalado, cerca de 600 MB a mais no Linux com uma placa NVIDIA. O treinamento é mais lento que no Full.",
        "full_title": "Full", "full_desc": "Treinador PyTorch. Cerca de 6 GB instalados. O treinamento é mais rápido com CUDA ou ROCm.",
        "unavailable_device": "Indisponível no seu dispositivo",
        "install_everything": "instalar tudo", "not_recommended": "(não recomendado)",
        "mode_everything": "Tudo (Burn + PyTorch)", "everything_short": "Tudo",
        "launch_burn": "Iniciar CrowdGPT Burn",
        "what_button": "O que é isso?", "what_title": "Flash ou Full",
        "what_body": "As duas opções treinam o CrowdGPT.\n\nFlash instala o treinador Rust Burn, um único programa de cerca de 210 MB antes da compressão, junto com a interface. A instalação completa fica abaixo de 1 GB, mais cerca de 600 MB de bibliotecas CUDA no Linux com uma placa NVIDIA, mas o treinamento é mais lento.\n\nFull instala o PyTorch com as bibliotecas CUDA ou ROCm. Ocupa cerca de 6 GB, e o treinamento é mais rápido em uma GPU compatível.\n\nOs pesos do modelo (cerca de 2 GB) são baixados no início do treinamento nas duas opções.",
        "close": "Fechar", "cancel": "Cancelar", "cancel_confirm": "Cancelar a instalação?",
        "existing_title": "O CrowdGPT já está instalado",
        "existing_body": "Instalado em {dir}\nModo atual: {mode}",
        "repair": "Reparar", "uninstall": "Desinstalar",
        "repair_mode": "Reparar ({mode})",
        "repair_hint": "Reparar reinstala o modo atual e mantém os checkpoints. Reinstalar permite escolher Flash ou Full.",
        "reinstall": "Reinstalar", "back": "Voltar",
        "reinstall_hint": "Escolha o novo modo. Os checkpoints são mantidos; os arquivos do app e o ambiente virtual serão substituídos.",
        "uninstall_confirm": "Desinstalar o CrowdGPT e remover seus arquivos?",
        "step_uninstall": "Desinstalando o CrowdGPT", "sub_uninstall": "Desinstalando o CrowdGPT…",
        "uninstalled_title": "O CrowdGPT foi desinstalado", "uninstalled_body": "Removido de {dir}",
        "uninstall_failed_title": "Falha na desinstalação",
        "copy_error": "Copiar erro", "copied": "Copiado",
        "show_log": "Mostrar registro ▾", "hide_log": "Ocultar registro ▴", "launch": "Iniciar CrowdGPT", "retry": "Tentar novamente",
        "preparing": "Escolha um tipo de instalação.",
        "step_check": "Verificando o sistema", "step_git": "Sincronizando o repositório", "step_detect": "Detectando o hardware",
        "step_venv": "Criando o ambiente virtual", "step_burn": "Instalando o treinador Burn",
        "step_torch": "Instalando o PyTorch", "step_reqs": "Instalando dependências",
        "step_extras": "Instalando extras (bitsandbytes, transformers)", "step_webview": "Instalando a interface gráfica",
        "step_integrate": "Instalando a integração com a área de trabalho", "step_finalize": "Finalizando",
        "sub_check": "Verificando o sistema…", "sub_git": "Sincronizando o repositório…", "sub_detect": "Detectando o hardware…",
        "sub_venv": "Criando o ambiente virtual…", "sub_burn": "Instalando o treinador Burn…",
        "sub_torch": "Instalando o PyTorch (alguns minutos)…", "sub_reqs": "Instalando as dependências do projeto…",
        "sub_extras": "Instalando extras…", "sub_webview": "Instalando a interface gráfica…",
        "sub_integrate": "Instalando a integração com a área de trabalho…", "sub_finalize": "Finalizando…", "sub_complete": "Instalação concluída",
        "ready_title": "CrowdGPT está pronto", "failed_title": "Falha na instalação", "cancelled_title": "Cancelado",
        "ready_body": "Instalado em {dir}\nModo: {mode}\nBackend: {backend}\n{detail}\nInício: {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "Treinador: Rust Burn", "detail_torch": "Torch: {ver}",
    },
    "ja": {
        "title": "CrowdGPT インストーラー", "heading": "CrowdGPT をインストール",
        "welcome": "CrowdGPT インストールウィザードへようこそ",
        "choose_title": "CrowdGPT のインストール方法を選択",
        "seneca_title": "SENECA テストスイートをインストール",
        "seneca_hint": "ランチャーのみ（1 MB未満）。テストデータの取得や結果の共有は後で選べます。",
        "choose_sub": "後でインストーラーを再実行して変更できます。",
        "flash_title": "Flash", "flash_desc": "Rust トレーナー。インストールサイズは最大 1 GB（NVIDIA カードの Linux では約 600 MB 増えます）。トレーニングは Full より遅いです。",
        "full_title": "Full", "full_desc": "PyTorch トレーナー。インストールサイズは約 6 GB。CUDA または ROCm でトレーニングが速くなります。",
        "unavailable_device": "お使いのデバイスでは利用できません",
        "install_everything": "すべてインストール", "not_recommended": "（非推奨）",
        "mode_everything": "すべて (Burn + PyTorch)", "everything_short": "すべて",
        "launch_burn": "CrowdGPT Burn を起動",
        "what_button": "これは何ですか？", "what_title": "Flash と Full",
        "what_body": "どちらも CrowdGPT をトレーニングします。\n\nFlash は Rust 製の Burn トレーナーをインストールします。圧縮前で約 210 MB の単体プログラムにインターフェースを加えた構成です。インストール全体は 1 GB 未満（NVIDIA カードの Linux では CUDA ライブラリで約 600 MB 増えます）ですが、トレーニングは遅くなります。\n\nFull は PyTorch と CUDA または ROCm のライブラリをインストールします。約 6 GB が必要ですが、対応 GPU ではトレーニングが速くなります。\n\nモデルの重み（約 2 GB）は、どちらの場合もトレーニング開始時にダウンロードされます。",
        "close": "閉じる", "cancel": "キャンセル", "cancel_confirm": "インストールをキャンセルしますか？",
        "existing_title": "CrowdGPT はすでにインストールされています",
        "existing_body": "{dir} にインストール済み\n現在のモード: {mode}",
        "repair": "修復", "uninstall": "アンインストール",
        "repair_mode": "修復 ({mode})",
        "repair_hint": "修復は現在のモードを再インストールし、チェックポイントを保持します。再インストールでは Flash または Full を選べます。",
        "reinstall": "再インストール", "back": "戻る",
        "reinstall_hint": "新しいモードを選択してください。チェックポイントは保持され、アプリのファイルと仮想環境は置き換えられます。",
        "uninstall_confirm": "CrowdGPT をアンインストールしてファイルを削除しますか？",
        "step_uninstall": "CrowdGPT をアンインストール中", "sub_uninstall": "CrowdGPT をアンインストールしています…",
        "uninstalled_title": "CrowdGPT をアンインストールしました", "uninstalled_body": "{dir} から削除しました",
        "uninstall_failed_title": "アンインストールに失敗しました",
        "copy_error": "エラーをコピー", "copied": "コピーしました",
        "show_log": "ログを表示 ▾", "hide_log": "ログを隠す ▴", "launch": "CrowdGPT を起動", "retry": "再試行",
        "preparing": "インストールの種類を選択してください。",
        "step_check": "システムを確認中", "step_git": "リポジトリを同期中", "step_detect": "ハードウェアを検出中",
        "step_venv": "仮想環境を作成中", "step_burn": "Burn トレーナーをインストール中",
        "step_torch": "PyTorch をインストール中", "step_reqs": "依存関係をインストール中",
        "step_extras": "追加パッケージをインストール中 (bitsandbytes, transformers)", "step_webview": "GUI バックエンドをインストール中",
        "step_integrate": "デスクトップ統合をインストール中", "step_finalize": "仕上げ中",
        "sub_check": "システムを確認しています…", "sub_git": "リポジトリを同期しています…", "sub_detect": "ハードウェアを検出しています…",
        "sub_venv": "仮想環境を作成しています…", "sub_burn": "Burn トレーナーをインストールしています…",
        "sub_torch": "PyTorch をインストールしています（数分かかります）…", "sub_reqs": "プロジェクトの依存関係をインストールしています…",
        "sub_extras": "追加パッケージをインストールしています…", "sub_webview": "GUI バックエンドをインストールしています…",
        "sub_integrate": "デスクトップ統合をインストールしています…", "sub_finalize": "仕上げています…", "sub_complete": "インストール完了",
        "ready_title": "CrowdGPT の準備ができました", "failed_title": "インストールに失敗しました", "cancelled_title": "キャンセルされました",
        "ready_body": "{dir} にインストールしました\nモード: {mode}\nバックエンド: {backend}\n{detail}\n起動方法: {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "トレーナー: Rust Burn", "detail_torch": "Torch: {ver}",
    },
    "zh": {
        "title": "CrowdGPT 安装程序", "heading": "安装 CrowdGPT",
        "welcome": "欢迎使用 CrowdGPT 安装向导",
        "choose_title": "选择如何安装 CrowdGPT",
        "seneca_title": "安装 SENECA 测试套件",
        "seneca_hint": "仅下载启动器（不到 1 MB）。你可以稍后选择是否下载测试数据或分享结果。",
        "choose_sub": "之后可以再次运行安装程序来更改此选项。",
        "flash_title": "Flash", "flash_desc": "Rust 训练器。安装大小最多 1 GB（在使用 NVIDIA 显卡的 Linux 上约多 600 MB）。训练速度比 Full 慢。",
        "full_title": "Full", "full_desc": "PyTorch 训练器。安装大小约 6 GB。使用 CUDA 或 ROCm 时训练更快。",
        "unavailable_device": "你的设备上不可用",
        "install_everything": "安装全部", "not_recommended": "（不推荐）",
        "mode_everything": "全部 (Burn + PyTorch)", "everything_short": "全部",
        "launch_burn": "启动 CrowdGPT Burn",
        "what_button": "这是什么？", "what_title": "Flash 还是 Full",
        "what_body": "两种方式都会训练 CrowdGPT。\n\nFlash 安装 Rust 编写的 Burn 训练器，一个压缩前约 210 MB 的独立程序，加上界面。完整安装保持在 1 GB 以下（在使用 NVIDIA 显卡的 Linux 上，CUDA 库约多 600 MB），但训练速度较慢。\n\nFull 安装 PyTorch 以及 CUDA 或 ROCm 库。需要约 6 GB，在兼容的 GPU 上训练更快。\n\n两种方式都会在开始训练时下载模型权重（约 2 GB）。",
        "close": "关闭", "cancel": "取消", "cancel_confirm": "取消安装吗？",
        "existing_title": "CrowdGPT 已安装",
        "existing_body": "已安装到 {dir}\n当前模式: {mode}",
        "repair": "修复", "uninstall": "卸载",
        "repair_mode": "修复 ({mode})",
        "repair_hint": "修复会重新安装当前模式并保留检查点。重新安装可以选择 Flash 或 Full。",
        "reinstall": "重新安装", "back": "返回",
        "reinstall_hint": "选择新模式。检查点会保留；应用文件和虚拟环境将被替换。",
        "uninstall_confirm": "卸载 CrowdGPT 并删除其文件吗？",
        "step_uninstall": "正在卸载 CrowdGPT", "sub_uninstall": "正在卸载 CrowdGPT…",
        "uninstalled_title": "CrowdGPT 已卸载", "uninstalled_body": "已从 {dir} 移除",
        "uninstall_failed_title": "卸载失败",
        "copy_error": "复制错误", "copied": "已复制",
        "show_log": "显示日志 ▾", "hide_log": "隐藏日志 ▴", "launch": "启动 CrowdGPT", "retry": "重试",
        "preparing": "请选择安装类型。",
        "step_check": "检查系统", "step_git": "同步仓库", "step_detect": "检测硬件",
        "step_venv": "创建虚拟环境", "step_burn": "安装 Burn 训练器",
        "step_torch": "安装 PyTorch", "step_reqs": "安装依赖",
        "step_extras": "安装额外组件 (bitsandbytes, transformers)", "step_webview": "安装图形界面后端",
        "step_integrate": "安装桌面集成", "step_finalize": "完成",
        "sub_check": "正在检查系统…", "sub_git": "正在同步仓库…", "sub_detect": "正在检测硬件…",
        "sub_venv": "正在创建虚拟环境…", "sub_burn": "正在安装 Burn 训练器…",
        "sub_torch": "正在安装 PyTorch（需要几分钟）…", "sub_reqs": "正在安装项目依赖…",
        "sub_extras": "正在安装额外组件…", "sub_webview": "正在安装图形界面后端…",
        "sub_integrate": "正在安装桌面集成…", "sub_finalize": "正在完成…", "sub_complete": "安装完成",
        "ready_title": "CrowdGPT 已就绪", "failed_title": "安装失败", "cancelled_title": "已取消",
        "ready_body": "已安装到 {dir}\n模式: {mode}\n后端: {backend}\n{detail}\n启动: {launch}",
        "mode_flash": "Flash (Rust Burn)", "mode_full": "Full (PyTorch)",
        "detail_burn": "训练器: Rust Burn", "detail_torch": "Torch: {ver}",
    },
}


def _detect_installer_lang() -> str:
    raw = (os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES")
           or os.environ.get("LANG") or "en").lower()
    code = re.split(r"[_.-]", raw)[0]
    return code if code in INSTALLER_I18N else "en"


def _tr(lang: str, key: str, **kwargs) -> str:
    text = INSTALLER_I18N.get(lang, {}).get(key) or INSTALLER_I18N["en"].get(key, key)
    return text.format(**kwargs) if kwargs else text
DEFAULT_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 144 144">'
    '<rect width="144" height="144" rx="34" fill="#fff"/>'
    '<g transform="translate(15 30) scale(1.5)">'
    '<path fill="#00a0dc" d="M16 0h16v56H16L0 28z"/>'
    '<path fill="#ffd600" d="M44 0h16l16 28-16 28H44z"/>'
    '<path fill="#008600" d="M28 0h20l16 28-16 28H28L12 28z"/>'
    '</g></svg>'
)

try:
    import webview
except ImportError:
    # Headless installs skip pywebview.
    webview = None


# ============================================================
# HTML
# ============================================================
HTML = r"""<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>

:root{--bg:#fafaf9;--bg-soft:#fff;--bg-softer:#f0f0ee;--text:#111113;--text-dim:#3a3a40;--text-muted:#6b6b73;--border:#e4e4e1;--border-strong:#d0d0cb;--accent:#16a34a;--accent-dim:#15803d;--warn:#b45309;--err:#dc2626;--err-soft:rgba(220,38,38,.06);--err-border:rgba(220,38,38,.28);--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,Menlo,monospace;--r:6px}
body.dark{color-scheme:dark;--bg:#1a1a1e;--bg-soft:#242428;--bg-softer:#2e2e33;--text:#e8e8ec;--text-dim:#b8b8be;--text-muted:#888890;--border:#3a3a40;--border-strong:#505058;--accent:#22c55e;--accent-dim:#4ade80;--warn:#fbbf24;--err:#f87171;--err-soft:rgba(248,113,113,.08);--err-border:rgba(248,113,113,.35)}
*{margin:0;padding:0;box-sizing:border-box}
html,body{height:100%;width:100%}
body{background:var(--bg);color:var(--text);font-family:var(--sans);display:flex;flex-direction:column;overflow:hidden;font-size:14px;line-height:1.5}
header{flex:0 0 auto;height:54px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;padding:0 20px;gap:10px}
.logo{display:flex;align-items:center;gap:9px;min-width:0}
.logo-img{height:22px;width:auto;display:block}
.logo-fallback{width:24px;height:24px;border:1px solid var(--border-strong);display:none;place-items:center;font-size:13px;font-weight:600}
.logo-text{font-size:15px;font-weight:600;white-space:nowrap}
.logo-ver{font-family:var(--mono);font-size:10px;color:var(--text-muted);border:1px solid var(--border);padding:1px 5px;border-radius:3px}
.theme-toggle{width:30px;height:30px;display:flex;align-items:center;justify-content:center;background:var(--bg-soft);color:var(--text);border:1px solid var(--border);border-radius:4px;cursor:pointer;font-size:14px;padding:0}
.theme-toggle:hover{border-color:var(--border-strong)}
.theme-toggle .icon-sun{display:none}
body.dark .theme-toggle .icon-sun{display:inline}
body.dark .theme-toggle .icon-moon{display:none}
main{flex:1 1 auto;min-height:0;overflow-y:auto;padding:16px 20px;display:flex;flex-direction:column;align-items:center;gap:12px}
.card{width:100%;max-width:640px;background:var(--bg-soft);border:1px solid var(--border);border-radius:8px;padding:24px 28px;display:flex;flex-direction:column;gap:18px}
h1{font-size:20px;font-weight:600}
.welcome{font-size:13px;color:var(--text-dim);margin-top:4px}
h1 .em{color:var(--accent);font-weight:700}
.subtitle{font-size:13px;color:var(--text-dim);margin-top:-8px;min-height:18px}
.bar-track{height:6px;background:var(--bg-softer);border:1px solid var(--border);border-radius:3px;overflow:hidden;position:relative}
.bar-fill{height:100%;width:0%;background:var(--accent);transition:width .3s ease}
.bar-track.indet .bar-fill{width:35%;transition:none;animation:indet 1.15s ease-in-out infinite}
@keyframes indet{0%{transform:translateX(-100%)}100%{transform:translateX(300%)}}
.steps{display:flex;flex-direction:column;gap:2px;font-family:var(--mono);font-size:12px}
.step{display:flex;align-items:center;gap:10px;padding:7px 10px;border-radius:4px;color:var(--text-muted);border:1px solid transparent}
.step .icon{width:16px;text-align:center;flex-shrink:0}
.step .label{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.step .detail{font-size:10.5px;color:var(--text-muted);max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:var(--mono)}
.step.pending .icon::before{content:"○"}
.step.running{color:var(--text);background:var(--bg-softer);border-color:var(--border)}
.step.running .icon::before{content:"◐";color:var(--accent);animation:spin 1s linear infinite;display:inline-block}
.step.done{color:var(--text-dim)}
.step.done .icon::before{content:"✓";color:var(--accent);font-weight:700}
.step.failed{color:var(--err);background:var(--err-soft);border-color:var(--err-border)}
.step.failed .icon::before{content:"✕";color:var(--err);font-weight:700}
@keyframes spin{to{transform:rotate(360deg)}}
.log-toggle{background:transparent;border:1px solid var(--border);color:var(--text-muted);padding:5px 10px;border-radius:4px;font-family:var(--mono);font-size:11px;cursor:pointer;align-self:flex-start}
.log-toggle:hover{border-color:var(--border-strong);color:var(--text)}
.log-panel{display:none;max-height:280px;overflow-y:auto;background:#0f0f12;color:#e8e8ec;border:1px solid var(--border);border-radius:4px;padding:10px 12px;font-family:var(--mono);font-size:11px;line-height:1.55}
body.dark .log-panel{background:#0a0a0d}
.log-panel.show{display:block}
.log-line{white-space:pre-wrap;word-break:break-all}
.log-line.err{color:#f87171}
.log-line.warn{color:#fbbf24}
.log-line.ok{color:#4ade80}
.actions{display:flex;gap:8px;justify-content:flex-end;margin-top:4px;flex-wrap:wrap}
button{font-family:inherit;font-size:12.5px;font-weight:500;cursor:pointer;border-radius:4px;padding:9px 14px}
button:disabled{opacity:.4;cursor:not-allowed}
.btn-primary{background:var(--text);color:var(--bg);border:1px solid var(--text)}
.btn-primary:hover:not(:disabled){opacity:.85}
body.dark .btn-primary{background:var(--bg-softer)!important;color:var(--text)!important;border-color:var(--border-strong)!important}
.btn-danger{background:transparent;color:var(--err);border:1px solid var(--err)}
.btn-danger:hover:not(:disabled){background:var(--err);color:#fff}
.btn-secondary{background:transparent;color:var(--text);border:1px solid var(--border)}
.btn-secondary:hover:not(:disabled){border-color:var(--border-strong)}
.result-card{display:none;flex-direction:column;gap:10px;padding:14px;border-radius:6px;border:1px solid}
.result-card.show{display:flex}
.result-card.success{background:rgba(22,163,74,.05);border-color:rgba(22,163,74,.28)}
.result-card.failure{background:var(--err-soft);border-color:var(--err-border)}
.result-title{font-size:15px;font-weight:600}
.result-card.success .result-title{color:var(--accent-dim)}
.result-card.failure .result-title{color:var(--err)}
.result-body{font-family:var(--mono);font-size:11.5px;color:var(--text-dim);white-space:pre-wrap;word-break:break-word;max-height:180px;overflow-y:auto}
.log-panel,.log-line,.result-title,.result-body{user-select:text;-webkit-user-select:text;cursor:text}

.header-right{display:flex;align-items:center;gap:8px}
.lang-select{background:var(--bg-soft);color:var(--text);border:1px solid var(--border);border-radius:4px;padding:5px 7px;font-family:inherit;font-size:12px;cursor:pointer}
.chooser{display:flex;flex-direction:column;gap:18px}
.mode-screen{display:flex;flex-direction:column;gap:16px}
.seneca-option{display:flex;gap:9px;align-items:flex-start;font-size:13px;font-weight:600;cursor:pointer}
.seneca-option input{margin-top:3px;accent-color:var(--accent);cursor:pointer}
.seneca-option small{display:block;color:var(--text-dim);font-size:12px;font-weight:400}
.existing-hint,.reinstall-hint{font-size:12.5px;color:var(--text-dim);line-height:1.55}
.existing{display:flex;flex-direction:column;gap:10px;padding:14px 16px;border:1px solid var(--border-strong);border-radius:6px;background:var(--bg)}
.existing-title{font-size:14px;font-weight:600}
.existing-body{font-family:var(--mono);font-size:11.5px;color:var(--text-dim);white-space:pre-wrap;word-break:break-word;user-select:text;-webkit-user-select:text}
.choices{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:560px){.choices{grid-template-columns:1fr}}
.choice{display:flex;flex-direction:column;align-items:flex-start;gap:10px;text-align:left;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:18px;min-height:132px}
.choice:hover:not(:disabled){border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.choice:disabled{opacity:.65;cursor:not-allowed}
.choice-unavailable{font-size:12px;font-weight:600;color:var(--err)}
.everything-row{margin-top:-8px;text-align:center;font-size:12px;line-height:1.5}
.link-btn{background:none;border:0;border-radius:0;padding:0;font:inherit;color:var(--accent);cursor:pointer;text-decoration:underline;text-underline-offset:2px}
.link-btn:hover{color:var(--accent-dim)}
.link-note{color:var(--text-dim)}
.choice-title{font-size:15px;font-weight:600}
.choice-desc{font-size:12.5px;font-weight:400;color:var(--text-dim);line-height:1.55}
.hidden{display:none!important}
.modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.38);align-items:center;justify-content:center;padding:20px;z-index:10}
.modal.show{display:flex}
.modal-card{width:100%;max-width:520px;background:var(--bg-soft);border:1px solid var(--border);border-radius:8px;padding:20px 22px;display:flex;flex-direction:column;gap:12px}
.modal-title{font-size:16px;font-weight:600}
.modal-body{font-size:13px;color:var(--text-dim);white-space:pre-line;line-height:1.55}
footer{flex:0 0 auto;border-top:1px solid var(--border);background:var(--bg-soft);padding:10px 20px;display:flex;justify-content:center}
.footer-actions{width:100%;max-width:640px;display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap;align-items:center}
.footer-actions.split{justify-content:space-between}
#result-actions{display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap;width:100%}
</style></head>
<body>
<header>
  <div class="logo">
    __LOGO_WRAP__
    <span class="logo-text">CrowdGPT</span>
    <span class="logo-ver" id="ver">installer</span>
  </div>
  <div class="header-right">
    <select class="lang-select" id="lang-select" aria-label="Language"></select>
    <button class="theme-toggle" id="theme-toggle">
      <span class="icon-moon">🌙</span><span class="icon-sun">☀️</span>
    </button>
  </div>
</header>
<main>
  <div class="card">
    <div>
      <h1 data-i18n="heading">Install CrowdGPT</h1>
      <p class="welcome" data-i18n="welcome">Welcome to the CrowdGPT installation wizard</p>
    </div>

    <div class="chooser" id="choose">
      <div class="existing hidden" id="existing-screen">
        <div class="existing-title" data-i18n="existing_title"></div>
        <div class="existing-body" id="existing-body"></div>
        <div class="existing-hint" data-i18n="repair_hint"></div>
      </div>
      <div class="mode-screen" id="mode-screen">
        <div class="reinstall-hint hidden" id="reinstall-hint" data-i18n="reinstall_hint"></div>
        <label class="seneca-option__SENECA_HIDDEN__">
          <input type="checkbox" id="install-seneca" checked>
          <span><span data-i18n="seneca_title"></span><small data-i18n="seneca_hint"></small></span>
        </label>
        <div class="choices">
          <button class="choice" id="choose-flash" onclick="chooseMode('flash')">
            <span class="choice-title" data-i18n="flash_title"></span>
            <span class="choice-desc" data-i18n="flash_desc"></span>
            <span class="choice-unavailable hidden" id="flash-unavailable" data-i18n="unavailable_device"></span>
          </button>
          <button class="choice" id="choose-full" onclick="chooseMode('full')">
            <span class="choice-title" data-i18n="full_title"></span>
            <span class="choice-desc" data-i18n="full_desc"></span>
            <span class="choice-unavailable hidden" id="full-unavailable" data-i18n="unavailable_device"></span>
          </button>
        </div>
        <div class="everything-row">
          <button type="button" class="link-btn" id="btn-everything" data-i18n="install_everything"></button>
          <span class="link-note" data-i18n="not_recommended"></span>
        </div>
      </div>
    </div>

    <div id="progress-area" class="hidden">
      <p class="subtitle" id="subtitle"></p>
      <div class="bar-track indet" id="bar-track"><div class="bar-fill" id="bar-fill"></div></div>
      <div class="steps" id="steps"></div>
      <button class="log-toggle" id="log-toggle"></button>
      <div class="log-panel" id="log-panel"></div>
      <div class="result-card" id="result">
        <div class="result-title" id="result-title"></div>
        <div class="result-body" id="result-body"></div>
      </div>
    </div>
  </div>
</main>
<footer>
  <div class="footer-actions hidden" id="footer-existing">
    <button class="btn-primary" id="btn-repair"></button>
    <button class="btn-secondary" id="btn-reinstall" data-i18n="reinstall"></button>
    <button class="btn-danger" id="btn-uninstall" data-i18n="uninstall"></button>
  </div>
  <div class="footer-actions split" id="footer-mode">
    <button class="btn-secondary hidden" id="btn-back" data-i18n="back"></button>
    <button class="btn-secondary" id="what-btn" data-i18n="what_button"></button>
  </div>
  <div class="footer-actions hidden" id="footer-progress">
    <button class="btn-danger" id="btn-cancel" disabled></button>
  </div>
  <div class="footer-actions hidden" id="footer-result">
    <div id="result-actions"></div>
  </div>
</footer>
<div class="modal" id="what-modal">
  <div class="modal-card">
    <div class="modal-title" data-i18n="what_title"></div>
    <div class="modal-body" data-i18n="what_body"></div>
    <div class="actions">
      <button class="btn-primary" id="what-close" data-i18n="close"></button>
    </div>
  </div>
</div>
<script>
const I18N = __I18N_JSON__;
const LANG_NAMES = __LANG_NAMES_JSON__;
let LANG = __LANG_JSON__;
const STEPS_FULL = [
  ["check", "step_check"], ["git", "step_git"], ["detect", "step_detect"], ["venv", "step_venv"],
  ["torch", "step_torch"], ["reqs", "step_reqs"], ["extras", "step_extras"],
  ["webview", "step_webview"], ["integrate", "step_integrate"], ["finalize", "step_finalize"],
];
const STEPS_FLASH = [
  ["check", "step_check"], ["git", "step_git"], ["detect", "step_detect"], ["venv", "step_venv"],
  ["burn", "step_burn"], ["reqs", "step_reqs"], ["webview", "step_webview"], ["integrate", "step_integrate"], ["finalize", "step_finalize"],
];
const STEPS_EVERYTHING = [
  ["check", "step_check"], ["git", "step_git"], ["detect", "step_detect"], ["venv", "step_venv"],
  ["torch", "step_torch"], ["reqs", "step_reqs"], ["extras", "step_extras"], ["burn", "step_burn"],
  ["webview", "step_webview"], ["integrate", "step_integrate"], ["finalize", "step_finalize"],
];
const STEPS_UNINSTALL = [
  ["check", "step_check"], ["uninstall", "step_uninstall"], ["finalize", "step_finalize"],
];
let STEPS = STEPS_FULL;
let existingInfo = null;
const state = { steps: {}, done: false, failed: false, canRelaunch: false, mode: "full", started: false };

function t(key) {
  return (I18N[LANG] && I18N[LANG][key]) || I18N.en[key] || key;
}

function renderSteps() {
  const box = document.getElementById('steps');
  box.innerHTML = '';
  for (const [id, labelKey] of STEPS) {
    const s = state.steps[id] || { status: 'pending', detail: '' };
    const div = document.createElement('div');
    div.className = 'step ' + s.status;
    div.innerHTML = '<span class="icon"></span>'
                  + '<span class="label">' + esc(t(labelKey)) + '</span>'
                  + (s.detail ? '<span class="detail">' + esc(s.detail) + '</span>' : '');
    box.appendChild(div);
  }
}

function setSubtitle(text) { document.getElementById('subtitle').textContent = text; }
function setIndeterminate(on) { document.getElementById('bar-track').classList.toggle('indet', !!on); }
function setProgress(pct) {
  setIndeterminate(false);
  document.getElementById('bar-fill').style.width = Math.min(100, Math.max(0, pct)) + '%';
}

function applyI18n(lang) {
  if (!I18N[lang]) lang = 'en';
  LANG = lang;
  document.documentElement.lang = lang;
  document.title = t('title');
  document.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
  const sel = document.getElementById('lang-select');
  if (sel) sel.value = lang;
  const logBtn = document.getElementById('log-toggle');
  const panel = document.getElementById('log-panel');
  if (logBtn) logBtn.textContent = panel.classList.contains('show') ? t('hide_log') : t('show_log');
  const cancel = document.getElementById('btn-cancel');
  if (cancel) cancel.textContent = t('cancel');
  renderExisting();
  renderSteps();
}

function setWindowSize(width, height) {
  try { window.pywebview.api.resize_window(width, height); } catch (e) {}
}

function setFooter(name) {
  for (const key of ['existing', 'mode', 'progress', 'result']) {
    document.getElementById('footer-' + key).classList.toggle('hidden', key !== name);
  }
}

function applyDeviceAvailability(info) {
  if (!info) return;
  const setMode = (mode, available) => {
    if (available !== false) return;
    const card = document.getElementById('choose-' + mode);
    if (card) card.disabled = true;
    const badge = document.getElementById(mode + '-unavailable');
    if (badge) badge.classList.remove('hidden');
  };
  setMode('flash', info.flashAvailable);
  setMode('full', info.fullAvailable);
}

function renderExisting() {
  if (!existingInfo) return;
  const modeKey = existingInfo.mode === 'flash' ? 'mode_flash'
    : existingInfo.mode === 'everything' ? 'mode_everything' : 'mode_full';
  const modeLabel = t(modeKey);
  document.getElementById('existing-body').textContent =
    t('existing_body').split('{dir}').join(existingInfo.dir).split('{mode}').join(modeLabel);
  const repairBtn = document.getElementById('btn-repair');
  if (repairBtn) {
    const shortMode = existingInfo.mode === 'flash' ? 'Flash'
      : existingInfo.mode === 'everything' ? t('everything_short') : 'Full';
    repairBtn.textContent = t('repair_mode').split('{mode}').join(shortMode);
  }
}

function showExisting(info) {
  existingInfo = info;
  document.getElementById('existing-screen').classList.remove('hidden');
  document.getElementById('mode-screen').classList.add('hidden');
  renderExisting();
  setFooter('existing');
  setWindowSize(620, 520);
}

function showModeChooser() {
  document.getElementById('existing-screen').classList.add('hidden');
  document.getElementById('mode-screen').classList.remove('hidden');
  const hasExisting = !!existingInfo;
  document.getElementById('reinstall-hint').classList.toggle('hidden', !hasExisting);
  document.getElementById('btn-back').classList.toggle('hidden', !hasExisting);
  setFooter('mode');
  setWindowSize(620, hasExisting ? 620 : 550);
}

function chooseUninstall() {
  if (!confirm(t('uninstall_confirm'))) return;
  state.mode = 'uninstall';
  state.started = true;
  STEPS = STEPS_UNINSTALL;
  state.steps = {};
  document.getElementById('choose').classList.add('hidden');
  document.getElementById('progress-area').classList.remove('hidden');
  document.getElementById('btn-cancel').disabled = false;
  setFooter('progress');
  setSubtitle(t('sub_uninstall'));
  renderSteps();
  window.pywebview.api.start_uninstall(LANG);
}

function populateLanguages() {
  const sel = document.getElementById('lang-select');
  sel.innerHTML = '';
  for (const [code, name] of LANG_NAMES) {
    const opt = document.createElement('option');
    opt.value = code;
    opt.textContent = name;
    sel.appendChild(opt);
  }
  sel.value = LANG;
}

function chooseMode(mode) {
  const seneca = document.getElementById('install-seneca');
  // A repair goes straight from the existing-install screen to progress.
  state.seneca = seneca.checked && seneca.getClientRects().length > 0;
  state.mode = mode === 'flash' ? 'flash' : (mode === 'everything' ? 'everything' : 'full');
  state.started = true;
  STEPS = state.mode === 'flash' ? STEPS_FLASH
    : state.mode === 'everything' ? STEPS_EVERYTHING : STEPS_FULL;
  state.steps = {};
  document.getElementById('choose').classList.add('hidden');
  document.getElementById('progress-area').classList.remove('hidden');
  document.getElementById('btn-cancel').disabled = false;
  setFooter('progress');
  setSubtitle(t(state.mode === 'flash' ? 'sub_burn' : 'sub_check'));
  renderSteps();
  window.pywebview.api.start_install(state.mode, LANG, state.seneca);
}

window.onStep = function(id, status, detail) {
  state.steps[id] = { status, detail: detail || '' };
  renderSteps();
};

window.onLog = function(line, kind) {
  window.onLogBatch([[line, kind || ""]]);
};

window.onLogBatch = function(batch) {
  const panel = document.getElementById('log-panel');
  for (let i = 0; i < batch.length; i++) {
    const [line, kind] = batch[i];
    const div = document.createElement('div');
    div.className = 'log-line' + (kind ? ' ' + kind : '');
    div.textContent = line;
    panel.appendChild(div);
  }
  while (panel.children.length > 2000) panel.removeChild(panel.firstChild);
  panel.scrollTop = panel.scrollHeight;
};

window.onSubtitle = function(text) { setSubtitle(text); };
window.onProgress = function(pct) { setProgress(pct); };

window.onFinish = function(ok, title, body, canRelaunch) {
  state.done = true;
  state.failed = !ok;
  state.canRelaunch = !!canRelaunch;
  document.getElementById('bar-track').classList.remove('indet');
  document.getElementById('bar-fill').style.width = ok ? '100%' : '0%';
  document.getElementById('btn-cancel').disabled = true;
  setFooter('result');
  const rc = document.getElementById('result');
  rc.classList.remove('success', 'failure');
  rc.classList.add('show', ok ? 'success' : 'failure');
  document.getElementById('result-title').textContent = title;
  document.getElementById('result-body').textContent = body || '';
  const acts = document.getElementById('result-actions');
  acts.innerHTML = '';
  if (ok && canRelaunch) {
    const b = document.createElement('button');
    b.className = 'btn-primary';
    b.textContent = t('launch');
    b.onclick = () => window.pywebview.api.launch_client();
    acts.appendChild(b);
  }
  if (!ok) {
    const copyBtn = document.createElement('button');
    copyBtn.className = 'btn-secondary';
    copyBtn.textContent = t('copy_error');
    copyBtn.onclick = async () => {
      const logEl = document.getElementById('log-panel');
      const logs = Array.from(logEl.children).map(el => el.textContent).join('\n');
      const payload = [title, body || '', logs].filter(Boolean).join('\n\n');
      let copied = false;
      try { copied = await window.pywebview.api.copy_to_clipboard(payload); } catch (e) {}
      if (!copied && navigator.clipboard) {
        try { await navigator.clipboard.writeText(payload); copied = true; } catch (e) {}
      }
      if (copied) {
        copyBtn.textContent = t('copied');
        setTimeout(() => { copyBtn.textContent = t('copy_error'); }, 1500);
      }
    };
    acts.appendChild(copyBtn);
    const retry = document.createElement('button');
    retry.className = 'btn-secondary';
    retry.textContent = t('retry');
    retry.onclick = () => {
      rc.classList.remove('show');
      document.getElementById('btn-cancel').disabled = false;
      setFooter('progress');
      for (const id of Object.keys(state.steps)) state.steps[id] = { status: 'pending', detail: '' };
      state.done = false; state.failed = false;
      renderSteps();
      setSubtitle(t(state.mode === 'uninstall' ? 'sub_uninstall' : (state.mode === 'flash' ? 'sub_burn' : 'sub_check')));
      if (state.mode === 'uninstall') {
        window.pywebview.api.start_uninstall(LANG);
      } else {
        window.pywebview.api.start_install(state.mode || 'full', LANG, state.seneca);
      }
    };
    acts.appendChild(retry);
  }
  const closeBtn = document.createElement('button');
  closeBtn.className = ok ? 'btn-secondary' : 'btn-primary';
  closeBtn.textContent = t('close');
  closeBtn.onclick = () => window.pywebview.api.close_window();
  acts.appendChild(closeBtn);
};

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function updateLogo() {
  const img = document.getElementById('logo-img');
  if (!img) return;
  const isDark = document.body.classList.contains('dark');
  const next = isDark ? img.dataset.dark : img.dataset.light;
  if (next && img.src !== next) img.src = next;
}

(function(){
  try {
    const saved = localStorage.getItem('crowdgpt-installer-theme');
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    if (saved === 'dark' || (!saved && prefersDark)) document.body.classList.add('dark');
  } catch(e) {}
  updateLogo();
  document.getElementById('theme-toggle').addEventListener('click', () => {
    document.body.classList.toggle('dark');
    try { localStorage.setItem('crowdgpt-installer-theme', document.body.classList.contains('dark') ? 'dark' : 'light'); } catch(e) {}
    updateLogo();
  });
})();

document.getElementById('log-toggle').addEventListener('click', () => {
  const panel = document.getElementById('log-panel');
  const shown = panel.classList.toggle('show');
  document.getElementById('log-toggle').textContent = shown ? t('hide_log') : t('show_log');
});

document.getElementById('btn-cancel').addEventListener('click', () => {
  if (state.done) return;
  if (confirm(t('cancel_confirm'))) window.pywebview.api.cancel_install();
});

document.getElementById('btn-repair').addEventListener('click', () => {
  if (existingInfo) chooseMode(existingInfo.mode || 'full');
});

document.getElementById('btn-reinstall').addEventListener('click', showModeChooser);

document.getElementById('btn-everything').addEventListener('click', () => chooseMode('everything'));

document.getElementById('btn-back').addEventListener('click', () => {
  if (existingInfo) showExisting(existingInfo);
});

document.getElementById('btn-uninstall').addEventListener('click', chooseUninstall);

document.getElementById('what-btn').addEventListener('click', () => {
  document.getElementById('what-modal').classList.add('show');
});

document.getElementById('what-close').addEventListener('click', () => {
  document.getElementById('what-modal').classList.remove('show');
});

document.getElementById('what-modal').addEventListener('click', (e) => {
  if (e.target === e.currentTarget) e.currentTarget.classList.remove('show');
});

document.getElementById('lang-select').addEventListener('change', (e) => {
  const lang = e.target.value;
  applyI18n(lang);
  try { window.pywebview.api.set_language(lang); } catch (err) {}
});

window.addEventListener('pywebviewready', () => {
  populateLanguages();
  applyI18n(LANG);
  renderSteps();
  try {
    window.pywebview.api.get_install_state().then(info => {
      if (!info) return;
      applyDeviceAvailability(info);
      if (info.installed) showExisting(info);
    }).catch(() => {});
  } catch (e) {}
});

window.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    const modal = document.getElementById('what-modal');
    if (modal.classList.contains('show')) {
      modal.classList.remove('show');
      return;
    }
    window.pywebview.api.close_window();
  }
});
</script>
</body></html>
"""


# ============================================================
# Logo + window icon
# ============================================================

def _source_cache_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "CrowdGPT" / "installer-source"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "CrowdGPT" / "installer-source"
    return Path.home() / ".cache" / "crowdgpt" / "installer-source"


def _installer_cache_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "CrowdGPT" / "installer-cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "CrowdGPT"
    return Path.home() / ".cache" / "crowdgpt"


def _download_to_file(url: str, dest: Path, log=None, label="file", timeout=60) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "CrowdGPT-Installer/1.0"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    last_pct = -1
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if log and total:
                pct = int(done * 100 / total)
                if pct >= last_pct + 10:
                    last_pct = pct
                    log(f"{label}: {pct}% ({done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    return done


def _safe_zip_member(rel: Path) -> bool:
    return bool(rel.parts) and not rel.is_absolute() and ".." not in rel.parts


def download_github_source(dest, log=None, url: str = GITHUB_SOURCE_URL):
    """Download the CrowdGPT source archive and extract its tree into dest.

    Standalone runs need no git checkout: the zip is the same release branch that
    the shell and batch bootstraps clone.
    """
    dest = Path(dest)
    log = log or (lambda _line: None)
    cache = _installer_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".zip", prefix="crowdgpt-source-", dir=str(cache))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        log(f"Downloading CrowdGPT source from {url} …")
        size = _download_to_file(url, tmp, log=log, label="Source")
        if size <= 0:
            raise RuntimeError("GitHub returned an empty source archive")
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp) as zf:
            infos = zf.infolist()
            roots = {Path(i.filename).parts[0] for i in infos if Path(i.filename).parts}
            root = next(iter(roots)) if len(roots) == 1 else ""
            extracted = 0
            for info in infos:
                parts = Path(info.filename).parts
                if root:
                    if not parts or parts[0] != root:
                        continue
                    rel = Path(*parts[1:])
                else:
                    rel = Path(*parts)
                if not _safe_zip_member(rel):
                    continue
                target = dest / rel
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    try:
                        target.chmod(mode)
                    except OSError:
                        pass
                extracted += 1
        if not (dest / "client.py").exists():
            raise RuntimeError("Downloaded source archive did not contain client.py")
        log(f"Source extracted: {extracted} files in {dest}", "ok")
        return dest
    finally:
        tmp.unlink(missing_ok=True)


def ensure_uv(log=None):
    """Return a usable uv executable, downloading the standalone build if needed."""
    log = log or (lambda _line: None)
    found = shutil.which("uv")
    if found:
        return found
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    system = platform.system()
    if system == "Windows":
        asset = f"uv-{arch}-pc-windows-msvc.zip"
    elif system == "Darwin":
        asset = f"uv-{arch}-apple-darwin.tar.gz"
    else:
        asset = f"uv-{arch}-unknown-linux-gnu.tar.gz"
    cache = _installer_cache_dir() / "uv"
    exe_name = "uv.exe" if system == "Windows" else "uv"
    target = cache / exe_name
    if target.is_file():
        return str(target)
    cache.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/astral-sh/uv/releases/latest/download/{asset}"
    fd, tmp_name = tempfile.mkstemp(suffix=Path(asset).suffix, prefix="uv-", dir=str(cache))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _download_to_file(url, tmp, log=log, label="uv")
        if asset.endswith(".zip"):
            with zipfile.ZipFile(tmp) as zf:
                member = next((n for n in zf.namelist() if Path(n).name == exe_name), None)
                if not member:
                    raise RuntimeError("uv archive did not contain uv.exe")
                with zf.open(member) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
        else:
            with tarfile.open(tmp, "r:gz") as tf:
                member = next((m for m in tf.getmembers() if m.isfile() and Path(m.name).name == exe_name), None)
                if not member:
                    raise RuntimeError("uv archive did not contain uv")
                with tf.extractfile(member) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
        target.chmod(0o755)
        log(f"Downloaded uv to {target}", "ok")
        return str(target)
    finally:
        tmp.unlink(missing_ok=True)


def _copy_text_to_clipboard(text: str) -> bool:
    text = str(text)
    for mod_name in ("PyQt6.QtWidgets", "PyQt5.QtWidgets", "PySide6.QtWidgets"):
        try:
            widgets = importlib.import_module(mod_name)
            app = widgets.QApplication.instance()
            if app is not None:
                app.clipboard().setText(text)
                return True
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            user32 = ctypes.windll.user32
            user32.OpenClipboard.argtypes = [wintypes.HWND]
            user32.OpenClipboard.restype = wintypes.BOOL
            user32.EmptyClipboard.restype = wintypes.BOOL
            user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
            user32.SetClipboardData.restype = wintypes.HANDLE
            user32.CloseClipboard.restype = wintypes.BOOL
            kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
            kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
            kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
            kernel32.GlobalLock.restype = wintypes.LPVOID
            kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
            kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
            if not user32.OpenClipboard(None):
                return False
            try:
                user32.EmptyClipboard()
                size = (len(text) + 1) * ctypes.sizeof(ctypes.c_wchar)
                handle = kernel32.GlobalAlloc(0x0002, size)
                if not handle:
                    return False
                ptr = kernel32.GlobalLock(handle)
                if not ptr:
                    kernel32.GlobalFree(handle)
                    return False
                ctypes.memmove(ptr, ctypes.create_unicode_buffer(text), size)
                kernel32.GlobalUnlock(handle)
                if not user32.SetClipboardData(13, handle):
                    kernel32.GlobalFree(handle)
                    return False
                return True
            finally:
                user32.CloseClipboard()
        except Exception:
            pass
    if sys.platform == "darwin" and shutil.which("pbcopy"):
        try:
            return subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=5).returncode == 0
        except Exception:
            pass
    if not sys.platform == "darwin" and os.name != "nt":
        for cmd in (["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"], ["wl-copy"]):
            if shutil.which(cmd[0]):
                try:
                    return subprocess.run(cmd, input=text.encode("utf-8"), timeout=5).returncode == 0
                except Exception:
                    pass
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True
    except Exception:
        return False


def _normalize_mode(value) -> str:
    value = str(value or "").strip().lower()
    if value in ("flash", "everything"):
        return value
    return "full"


def _is_windows_store_alias(path: str) -> bool:
    return "\\microsoft\\windowsapps\\" in ntpath.normcase(path.replace("/", "\\"))


def _python_from_venv_cfg(venv_dir) -> str:
    """Resolve the real base Python interpreter recorded in <venv_dir>/pyvenv.cfg."""
    if not venv_dir:
        return ""
    venv_path = Path(venv_dir)
    cfg = venv_path / "pyvenv.cfg"
    if not cfg.is_file():
        return ""
    entries = {}
    try:
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            entries[k.strip().lower()] = v.strip()
    except OSError:
        return ""
    try:
        target = venv_path.resolve()
    except OSError:
        target = venv_path
    try:
        self_exe = Path(sys.executable).resolve() if getattr(sys, "frozen", False) else None
    except OSError:
        self_exe = None

    def _usable(cand: Path) -> str:
        if not cand.is_file() or _is_windows_store_alias(str(cand)):
            return ""
        try:
            resolved = cand.resolve()
            if resolved == target or target in resolved.parents or target in cand.absolute().parents:
                return ""
            if self_exe is not None and resolved == self_exe:
                return ""
        except OSError:
            return ""
        return str(cand)

    for key in ("base-executable", "executable"):
        val = entries.get(key, "")
        if val:
            found = _usable(Path(val))
            if found:
                return found

    home_dir = entries.get("home", "")
    if home_dir:
        home_path = Path(home_dir)
        names = ("python.exe", "python3", "python") if os.name == "nt" else ("python3", "python", "python.exe")
        for name in names:
            found = _usable(home_path / name)
            if found:
                return found
    return ""


def _find_external_python(venv_dir=None) -> str:
    """Find a standalone Python interpreter outside venv_dir when running inside a PyInstaller binary."""
    try:
        self_exe = Path(sys.executable).resolve()
    except OSError:
        self_exe = None
    target = None
    if venv_dir:
        try:
            target = Path(venv_dir).resolve()
        except OSError:
            target = Path(venv_dir)

    def _ok(cand: str) -> str:
        if not cand or _is_windows_store_alias(cand):
            return ""
        p = Path(cand)
        if not p.is_file():
            return ""
        try:
            resolved = p.resolve()
            if self_exe is not None and resolved == self_exe:
                return ""
            if target is not None and (
                resolved == target or target in resolved.parents or target in p.absolute().parents
            ):
                return ""
        except OSError:
            return ""
        return str(p)

    uv_name = "uv.exe" if os.name == "nt" else "uv"
    uv_candidates = [
        which("uv"),
        _installer_cache_dir() / "uv" / uv_name,
        Path.home() / ".local" / "bin" / uv_name,
        Path.home() / ".cargo" / "bin" / uv_name,
    ]
    seen_uv = set()
    clean_env = _child_launch_env()
    for uv_bin in uv_candidates:
        if not uv_bin:
            continue
        uv_path = Path(uv_bin)
        if not uv_path.is_file():
            continue
        try:
            uv_key = str(uv_path.resolve())
        except OSError:
            uv_key = str(uv_path)
        if uv_key in seen_uv:
            continue
        seen_uv.add(uv_key)
        for args in (["python", "find", "--no-project", "3.11"], ["python", "find", "--no-project"]):
            rc, out = run_capture([str(uv_path), *args], env=clean_env)
            if rc == 0:
                for line in out.splitlines():
                    found = _ok(line.strip())
                    if found:
                        return found

    names = ("python", "python3") if os.name == "nt" else ("python3", "python")
    for name in names:
        found = _ok(which(name) or "")
        if found:
            return found
    return ""


def _venv_base_python(venv_dir: Path) -> str:
    """Pick an interpreter outside venv_dir so removing venv_dir cannot break the creator."""
    if getattr(sys, "frozen", False):
        found = _python_from_venv_cfg(venv_dir) or _find_external_python(venv_dir)
        if found:
            return found
        raise RuntimeError(
            "Could not find a Python interpreter outside the standalone installer to run uninstall.py"
        )
    target = venv_dir.resolve()
    exe = Path(sys.executable)
    try:
        inside = Path(sys.prefix).resolve() == target or target in exe.absolute().parents
    except Exception:
        inside = False
    if inside:
        base = getattr(sys, "_base_executable", "") or ""
        if base and Path(base).is_file():
            return base
        resolved = exe.resolve()
        if resolved.is_file():
            return str(resolved)
    return sys.executable


def _child_launch_env():
    """Environment for the installed client, scrubbed of PyInstaller's runtime paths."""
    env = os.environ.copy()
    if not getattr(sys, "frozen", False):
        return env
    for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH"):
        orig = env.pop(key + "_ORIG", None)
        if orig:
            env[key] = orig
        else:
            env.pop(key, None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    mei = getattr(sys, "_MEIPASS", "")
    if os.name == "nt" and mei:
        try:
            root = os.path.abspath(mei).lower()
            parts = [p for p in env.get("PATH", "").split(os.pathsep)
                     if p and not os.path.abspath(p).lower().startswith(root)]
            env["PATH"] = os.pathsep.join(parts)
        except Exception:
            pass
    return env


def _popen_detached(cmd, cwd=None):
    env = _child_launch_env()
    kwargs = dict(cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.name == "nt":
        kwargs["creationflags"] = (getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                                  | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen([str(c) for c in cmd], **kwargs)


def _svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _logo_data_uri(path: str) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    mime = "image/png" if p.suffix.lower() == ".png" else "image/svg+xml"
    try:
        data = p.read_bytes()
    except OSError as e:
        print(f"[installer] Could not read logo {p}: {e}", flush=True)
        return ""
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _seneca_supported():
    return sys.platform in ("win32", "linux") and platform.machine().lower() in ("amd64", "x86_64")


def _render_installer_html(logo_light_uri: str, logo_dark_uri: str, lang: str | None = None) -> str:
    if not logo_light_uri:
        wrap = '<div class="logo-fallback" style="display:grid">C</div>'
    else:
        dark = logo_dark_uri or logo_light_uri
        wrap = (
            f'<img id="logo-img" src="{logo_light_uri}" '
            f'data-light="{logo_light_uri}" '
            f'data-dark="{dark}" '
            'class="logo-img" alt="" '
            "onerror=\"this.style.display='none';this.nextElementSibling.style.display='grid';\">"
            '<div class="logo-fallback">C</div>'
        )
    lang = lang if lang in INSTALLER_I18N else _detect_installer_lang()

    def _js_json(value):
        return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")

    return (HTML.replace("__LOGO_WRAP__", wrap)
                .replace("__SENECA_HIDDEN__", "" if _seneca_supported() else " hidden")
                .replace("__I18N_JSON__", _js_json(INSTALLER_I18N))
                .replace("__LANG_NAMES_JSON__", _js_json(INSTALLER_LANG_NAMES))
                .replace("__LANG_JSON__", _js_json(lang)))


def _prepare_qt_icon_early(source_path):
    """Pre-create QApplication with a crisp multi-size QIcon BEFORE webview.start().
    Only used on Linux where pywebview picks Qt. Harmless if the backend ends up
    being GTK — QApplication just sits unused."""
    if not source_path:
        return False
    p = Path(source_path)
    if not p.exists():
        return False
    try:
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtGui import QIcon, QPixmap, QPainter
        from PyQt6.QtCore import Qt
    except ImportError:
        try:
            from PySide6.QtWidgets import QApplication
            from PySide6.QtGui import QIcon, QPixmap, QPainter
            from PySide6.QtCore import Qt
        except ImportError:
            return False
    try:
        app = QApplication.instance() or QApplication(sys.argv[:1])
        app.setApplicationName("CrowdGPT")
        app.setApplicationDisplayName("CrowdGPT")
        try:
            app.setDesktopFileName("crowdgpt")
        except AttributeError:
            pass
        icon = QIcon()
        if p.suffix.lower() == ".svg":
            try:
                from PyQt6.QtSvg import QSvgRenderer
            except ImportError:
                try:
                    from PySide6.QtSvg import QSvgRenderer
                except ImportError:
                    QSvgRenderer = None
            if QSvgRenderer is not None:
                renderer = QSvgRenderer(str(p))
                if renderer.isValid():
                    for size in (16, 24, 32, 48, 64, 128, 256):
                        pm = QPixmap(size, size)
                        pm.fill(Qt.GlobalColor.transparent)
                        painter = QPainter(pm)
                        renderer.render(painter)
                        painter.end()
                        icon.addPixmap(pm)
        if icon.isNull() or not icon.availableSizes():
            icon = QIcon(str(p))
        if icon.isNull():
            return False
        app.setWindowIcon(icon)
        print(f"[installer] Pre-set QApplication window icon from {p.name}", flush=True)
        return True
    except Exception as e:
        print(f"[installer] Early Qt setup failed: {e}", flush=True)
        return False


# ============================================================
# General helpers
# ============================================================

def _rocm_torch_index(rocm_ver: str) -> str:
    """PyTorch wheel index for a detected ROCm version.

    PyTorch publishes one index per ROCm minor (6.1, 6.2, 6.3, 7.0, 7.1, 7.2).
    Map the detected stack to the newest published index at or below it: pinning
    every 7.x box to rocm7.0 silently installed an older torch on ROCm 7.2
    machines, and gfx1150 needs the 7.2 build.
    """
    parts = (rocm_ver or "").split(".")
    try: vmaj = int(parts[0])
    except Exception: vmaj = 0
    try: vmin = int(parts[1])
    except Exception: vmin = 0
    if vmaj == 7:
        if vmin >= 2: return "https://download.pytorch.org/whl/rocm7.2"
        if vmin == 1: return "https://download.pytorch.org/whl/rocm7.1"
        return "https://download.pytorch.org/whl/rocm7.0"
    if vmaj == 6:
        if vmin >= 3: return "https://download.pytorch.org/whl/rocm6.3"
        if vmin == 2: return "https://download.pytorch.org/whl/rocm6.2"
        return "https://download.pytorch.org/whl/rocm6.1"
    if vmaj == 5: return "https://download.pytorch.org/whl/rocm5.7"
    return "https://download.pytorch.org/whl/rocm6.1"

def _parse_compute_cap_majors(raw: str) -> list[int]:
    """Parse major compute capabilities from ``nvidia-smi --query-gpu=compute_cap``.

    Returns an empty list when output is empty or any non-empty line is unreadable,
    so mixed or partial outputs fall back conservatively to cu124.
    """
    majors: list[int] = []
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(r"(\d+)(?:\.\d+)?", line)
        if not m:
            return []
        majors.append(int(m.group(1)))
    return majors


# Must match the SetCurrentProcessExplicitAppUserModelID() call in client.py.
WINDOWS_APP_ID = "Vxtzq.CrowdGPT.1"


def embedded_ico_bytes(client_py: Path):
    """The multi-size icon embedded in the client (_EMBEDDED_ICO_B64), or None.

    It is in crowdgpt/client/app/icons.py next to client.py; a single-file client has it in client.py.
    """
    client_py = Path(client_py)
    for source in (client_py.parent / "crowdgpt" / "client" / "app" / "icons.py", client_py):
        try:
            src = source.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = re.search(r'^_EMBEDDED_ICO_B64\s*=\s*"([A-Za-z0-9+/=]+)"', src, re.M)
        if m:
            data = base64.b64decode(m.group(1))
            return data if data[:4] == b"\x00\x00\x01\x00" else None   # ICONDIR header
    return None


def _apply_windows_window_icon(title: str, ico_path: str, timeout: float = 15.0) -> bool:
    """Put the CrowdGPT icon on the installer window (title bar + taskbar).

    pywebview's EdgeChromium backend ignores webview.start(icon=...), so the
    window would show python.exe's icon. Same WM_SETICON approach as client.py.
    """
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        u.FindWindowW.restype = wintypes.HWND
        u.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        u.LoadImageW.restype = wintypes.HANDLE
        u.LoadImageW.argtypes = (wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT)
        u.SendMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        hwnd = None
        end = time.time() + timeout
        while not hwnd and time.time() < end:
            hwnd = u.FindWindowW(None, title)
            if not hwnd:
                time.sleep(0.1)
        if not hwnd:
            return False
        IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON = 1, 0x10, 0x0080
        SM_CXICON, SM_CYICON, SM_CXSMICON, SM_CYSMICON = 11, 12, 49, 50
        ok = False
        for which, mx, my in ((1, SM_CXICON, SM_CYICON), (0, SM_CXSMICON, SM_CYSMICON)):  # BIG, SMALL
            h = u.LoadImageW(None, ico_path, IMAGE_ICON, u.GetSystemMetrics(mx),
                             u.GetSystemMetrics(my), LR_LOADFROMFILE)
            if h:
                u.SendMessageW(hwnd, WM_SETICON, which, h)
                ok = True
        return ok
    except Exception as e:
        print(f"[installer] Could not set the window icon: {e}", flush=True)
        return False

# PowerShell snippet: stamp System.AppUserModel.ID onto an existing .lnk
# (WScript.Shell can't set it; needs IPropertyStore on the ShellLink object).
_PS_SET_LNK_APPID = r'''
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
public static class CrowdLnk {
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    struct PROPERTYKEY { public Guid fmtid; public uint pid; }
    [StructLayout(LayoutKind.Explicit, Size = 24)]
    struct PROPVARIANT { [FieldOffset(0)] public ushort vt; [FieldOffset(8)] public IntPtr p; }
    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IPropertyStore {
        void GetCount(out uint c);
        void GetAt(uint i, out PROPERTYKEY k);
        void GetValue(ref PROPERTYKEY k, out PROPVARIANT v);
        void SetValue(ref PROPERTYKEY k, ref PROPVARIANT v);
        void Commit();
    }
    public static void SetAppId(string lnk, string appId) {
        object link = Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("00021401-0000-0000-C000-000000000046")));
        try {
            IPersistFile pf = (IPersistFile)link;
            pf.Load(lnk, 2);
            IPropertyStore ps = (IPropertyStore)link;
            PROPERTYKEY key = new PROPERTYKEY { fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), pid = 5 };
            PROPVARIANT pv = new PROPVARIANT { vt = 31, p = Marshal.StringToCoTaskMemUni(appId) };
            try { ps.SetValue(ref key, ref pv); ps.Commit(); }
            finally { Marshal.FreeCoTaskMem(pv.p); }
            pf.Save(lnk, true);
        } finally { Marshal.ReleaseComObject(link); }
    }
}
"@
'''

def _page_has_wheel(page: str, tag: str, arch_tag: str) -> bool:
    """True if a PyTorch index page lists a torch wheel for this Python and platform.

    Wheel names end in e.g. -cp311-cp311-manylinux_2_28_aarch64.whl or
    -cp311-cp311-win_amd64.whl, so the platform is matched at the end of the name.
    """
    if arch_tag == "win_amd64":
        plat = r"win_amd64"
    else:
        plat = r"[a-z0-9_]*linux[a-z0-9_]*_" + re.escape(arch_tag)
    return re.search(r"-" + re.escape(tag) + r"-[a-z0-9_.]+-" + plat + r"\.whl", page) is not None


def _torch_below_2_6(torch_ver):
    # transformers 5.x needs torch >= 2.6; older torch builds (some older
    # CUDA wheels and CPU builds) must stay on transformers 4.x.
    m = re.match(r"(\d+)\.(\d+)", torch_ver or "")
    if not m:
        return False
    major, minor = int(m.group(1)), int(m.group(2))
    return major < 2 or (major == 2 and minor < 6)


def _fla_core_spec(backend: str, torch_ver: str, triton_ver: str = "") -> str:
    """Return the pip requirement for fla-core, matching gpu_extras.py.

    ROCm (backend in ("amd", "rocm")) on Torch 2.9 + Triton 3.5 stays on 0.5.2
    because 0.6.2 timed out on first kernel use on R9700.
    """
    if (backend in ("amd", "rocm")
            and (torch_ver or "").startswith("2.9.")
            and (triton_ver or "").startswith("3.5.")):
        return "fla-core==0.5.2"
    return "fla-core>=0.6,<0.7"


def _with_no_cache_dir(cmd):
    """pip/uv-pip install commands get --no-cache-dir (see InstallerAPI.run)."""
    cmd = [str(c) for c in cmd]
    if "--no-cache-dir" in cmd:
        return cmd
    for i, part in enumerate(cmd[:-1]):
        if part == "pip" and cmd[i + 1] == "install":
            cmd.insert(i + 2, "--no-cache-dir")
            break
    return cmd


def run_capture(cmd, **kw):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"{' '.join(str(c) for c in cmd)}: timeout"


def which(binary):
    return shutil.which(binary)


def _windows_base_python(venv_dir=None) -> str:
    """The interpreter this Python was made from: for uv's installer venv or frozen installs, uv's Python."""
    if getattr(sys, "frozen", False):
        found = _python_from_venv_cfg(venv_dir) or _find_external_python(venv_dir)
        if found:
            return found
    return getattr(sys, "_base_executable", "") or sys.executable


def _windows_gui_python(base_python: str) -> str:
    """The console-less pythonw next to base_python when present, else base_python."""
    pyw = Path(base_python).with_name("pythonw.exe")
    return str(pyw) if pyw.is_file() else base_python


def _windows_cmd_path(path: str) -> str:
    """Use %APPDATA% and the other known folders so a .cmd line stays ASCII for any user name."""
    full = ntpath.abspath(path)
    norm = ntpath.normcase(full)
    for var in ("APPDATA", "LOCALAPPDATA", "USERPROFILE",
                "PROGRAMFILES", "PROGRAMFILES(X86)"):
        base = os.environ.get(var)
        if not base:
            continue
        base_full = ntpath.abspath(base)
        base_norm = ntpath.normcase(base_full)
        if norm == base_norm:
            return f"%{var}%"
        if norm.startswith(base_norm + "\\"):
            return f"%{var}%\\" + ntpath.relpath(full, base_full)
    return full


def _window_toolkit():
    """Toolkit to ask pywebview for, or None for its own order. On Linux that order tries GTK first and prints a
    traceback when PyGObject is missing, before opening the window with Qt."""
    if (platform.system() == "Linux" and not os.environ.get("PYWEBVIEW_GUI")
            and importlib.util.find_spec("gi") is None):
        return "qt"
    return None


def _webview_backend_ok() -> bool:
    """Return True if any pywebview GUI backend can be imported on this OS."""
    _os = platform.system()
    if _os == "Windows":
        try:
            from webview.platforms import edgechromium  # noqa: F401
            return True
        except Exception:
            pass
    if _os == "Darwin":
        try:
            import webview.platforms.cocoa  # noqa: F401
            return True
        except Exception:
            pass
    try:
        from qtpy import QtCore  # noqa: F401
        from PyQt6 import QtWebEngineWidgets  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import gi  # noqa: F401
        return True
    except Exception:
        return False


# ---------- Windows user PATH ----------
_WINDOWS_USER_ENV_KEY = r"Environment"


def _windows_path_key(entry):
    """Normalise one PATH entry for comparison: case, slashes, quotes, %VARS%, trailing slash."""
    text = re.sub(r"%([^%]+)%", lambda m: os.environ.get(m.group(1), m.group(0)), entry.strip().strip('"'))
    return ntpath.normcase(ntpath.normpath(text))


def _windows_path_with_entry(value, entry):
    """Return (new_value, changed): append entry unless an equivalent one is already in value."""
    raw = value or ""
    parts = raw.split(";")
    key = _windows_path_key(entry)
    if any(p.strip() and _windows_path_key(p) == key for p in parts):
        return raw, False
    body = raw.rstrip(";")
    return (body + ";" if body else "") + entry, True


def _read_windows_user_path():
    """(value, regtype) of HKCU\\Environment Path; ("", None) when the value does not exist."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _WINDOWS_USER_ENV_KEY, 0, winreg.KEY_READ) as k:
            return winreg.QueryValueEx(k, "Path")
    except FileNotFoundError:
        return "", None


def _broadcast_environment_change():
    try:
        import ctypes
        ctypes.windll.user32.SendMessageTimeoutW(
            0xFFFF, 0x001A, 0, ctypes.c_wchar_p("Environment"), 0x0002, 5000, None)
    except Exception:
        pass


def _write_windows_user_path(value, regtype):
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _WINDOWS_USER_ENV_KEY, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "Path", 0, regtype or winreg.REG_EXPAND_SZ, value)
    _broadcast_environment_change()


def _add_windows_user_path(entry):
    """Add entry to HKCU\\Environment Path; return True if written, False if already present."""
    value, regtype = _read_windows_user_path()
    new, changed = _windows_path_with_entry(str(value or ""), entry)
    if not changed:
        return False
    _write_windows_user_path(new, regtype)
    return True


# ============================================================
# InstallerAPI
# ============================================================

class InstallerAPI:
    _install_seneca = False  # Only the visible GUI chooser opts in.

    # Known ROCm-capable gfx targets on Windows via AMD TheRock.
    # Same list the v13 install.bat validates against.
    ROCM_WINDOWS_GFX_TARGETS = {
        "gfx1200", "gfx1201",
        "gfx1100", "gfx1101", "gfx1102",
        "gfx1030", "gfx1031", "gfx1032", "gfx1034",
        "gfx1010",
    }

    def __init__(self, repo_dir, backend_override, launch, integrate, headless,
                 standalone=False, mode="full", lang=None):
        self.repo_dir = Path(repo_dir).resolve()
        self.standalone = standalone
        self.backend_override = (backend_override or "").strip().lower()
        self.launch = launch
        self.integrate = integrate
        self.headless = headless
        self.mode = _normalize_mode(mode)
        self.lang = lang if lang in INSTALLER_I18N else _detect_installer_lang()
        self.burn_bin = None
        self._window = None
        self.cancelled = False
        self.finished = False
        self.ok = False
        self._worker = None
        self._run_lock = threading.Lock()
        self._proc = None
        self._proc_lock = threading.Lock()
        self._wmi_gpu_names_cache = None

        self._log_buffer: list[tuple[str, str]] = []
        self._log_lock = threading.Lock()
        self._log_flusher_started = False

        self.os_name = platform.system()
        self.arch = platform.machine().lower()
        self.backend = None
        self.torch_index = None
        self.wheel_note = ""
        self.torch_ver = ""
        self.rocm_gfx = None          # Windows AMD ROCm target (e.g. "gfx1200")
        self.installed_venv_py = None
        self.installed_app_dir = None
        self._venv_dir = None
        self._venv_staging = None
        self._venv_backup = None
        self._venv_promoted = False

    # ---------- i18n ----------
    def _t(self, key, **kwargs):
        return _tr(self.lang, key, **kwargs)

    def set_language(self, lang):
        if lang in INSTALLER_I18N:
            self.lang = lang

    def _app_dir(self):
        if self.os_name == "Darwin":
            return Path.home() / "Library" / "Application Support" / "CrowdGPT"
        if self.os_name == "Windows":
            base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            return Path(base) / "CrowdGPT"
        return Path.home() / ".local" / "share" / "crowdgpt"

    def _linux_has_amd_gpu(self):
        try:
            for vendor in Path("/sys/class/drm").glob("card*/device/vendor"):
                if vendor.read_text(encoding="utf-8", errors="ignore").strip().lower() == "0x1002":
                    return True
        except Exception:
            pass
        return bool(which("rocminfo") or Path("/dev/kfd").exists())

    def _flash_supported(self):
        if self.os_name == "Darwin":
            return True
        if self.os_name == "Windows":
            if self._find_nvidia_smi():
                return True
            names = self._wmi_gpu_names()
            if any(any(k in n.lower() for k in ("nvidia", "geforce", "quadro", "tesla", "rtx"))
                   for n in names):
                return True
            return any(any(k in n.lower() for k in ("amd", "radeon", "ati ")) for n in names)
        if self.os_name == "Linux":
            return bool(which("nvidia-smi") or self._linux_has_amd_gpu())
        return False

    def _amd_rocm_supported(self):
        if self.os_name == "Windows":
            names = self._wmi_gpu_names()
            amd = [n for n in names if any(k in n.lower() for k in ("amd", "radeon", "ati "))]
            if not amd:
                return True
            return bool(self._detect_amd_rocm_target())
        if self.os_name == "Linux":
            if not self._linux_has_amd_gpu():
                return True
            if not self._detect_amd():
                return False
            archs = sorted(set(re.findall(r"gfx[0-9a-f]+", self._rocminfo())))
            if not archs:
                return True
            supported = {
                "gfx906", "gfx908", "gfx90a", "gfx940", "gfx941", "gfx942", "gfx950",
                "gfx1010", "gfx1030", "gfx1031", "gfx1032", "gfx1034",
                "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201",
            }
            return any(
                arch in supported or arch.startswith(("gfx103", "gfx110", "gfx115", "gfx120"))
                for arch in archs
            )
        return True

    def get_install_state(self):
        app = self._app_dir()
        installed = app.is_dir() and any(
            (app / name).exists()
            for name in (".installed-version", "client.py", "burn_gui.py", ".venv", "venv")
        )
        mode = "full"
        explicit_mode = False
        stamp = app / ".installed-version"
        if stamp.is_file():
            try:
                for line in stamp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip().lower().startswith("mode:"):
                        value = line.split(":", 1)[1].strip().lower()
                        if value in ("flash", "full", "everything"):
                            mode = value
                            explicit_mode = True
            except OSError:
                pass
        if not explicit_mode and any(
            (app / name).is_file() for name in ("crowdgpt-burn", "crowdgpt-burn.exe")
        ):
            mode = "flash"
        return {
            "installed": bool(installed),
            "dir": str(app),
            "mode": mode,
            "hasVenv": (app / ".venv").is_dir(),
            "flashAvailable": bool(self._flash_supported()),
            "fullAvailable": bool(self._amd_rocm_supported()),
        }

    # ---------- GUI callbacks ----------
    def _js(self, code):
        if self.headless or not self._window:
            return
        try:
            self._window.evaluate_js(code)
        except Exception:
            pass

    def log(self, line, kind=""):
        line = str(line).rstrip()
        if not line:
            return
        if self.headless:
            prefix = {"err": "[FAIL] ", "warn": "[WARN] ", "ok": "[ OK ] "}.get(kind, "")
            print(prefix + line, flush=True)
            return
        batch = None
        with self._log_lock:
            self._log_buffer.append((line, kind))
            if len(self._log_buffer) >= 25:
                batch = list(self._log_buffer)
                self._log_buffer.clear()
        if batch:
            self._emit_log_batch(batch)

    def _emit_log_batch(self, batch):
        if not batch or self.headless or not self._window:
            return
        try:
            self._window.evaluate_js("window.onLogBatch(" + json.dumps(batch) + ");")
        except Exception:
            pass

    def _flush_logs(self):
        if self.headless or not self._window:
            return
        with self._log_lock:
            if not self._log_buffer:
                return
            batch = list(self._log_buffer)
            self._log_buffer.clear()
        self._emit_log_batch(batch)

    def _log_flusher_loop(self):
        lock = getattr(self, "_log_lock", None)
        try:
            while True:
                if lock is not None:
                    with lock:
                        if self.finished or self.cancelled:
                            self._log_flusher_started = False
                            return
                elif self.finished or self.cancelled:
                    self._log_flusher_started = False
                    return
                time.sleep(0.15)
                self._flush_logs()
        except BaseException:
            if lock is not None:
                with lock:
                    self._log_flusher_started = False
            else:
                self._log_flusher_started = False
            raise

    def step(self, step_id, status, detail=""):
        self._js(f"window.onStep({json.dumps(step_id)}, {json.dumps(status)}, {json.dumps(detail)})")

    def subtitle(self, text):
        if self.headless:
            print(f"\n== {text} ==", flush=True)
            return
        self._js(f"window.onSubtitle({json.dumps(text)})")

    def progress(self, pct):
        self._js(f"window.onProgress({pct})")

    def finish(self, ok, title, body="", can_relaunch=False):
        self._flush_logs()
        self.ok = bool(ok)
        if self.headless:
            try:
                print(f"\n{'[DONE]' if ok else '[FAILED]'} {title}", flush=True)
                if body:
                    print(body, flush=True)
            finally:
                self.finished = True
            return
        lock = getattr(self, "_log_lock", None)
        if lock is not None:
            with lock:
                self.finished = True
        else:
            self.finished = True
        self._js(f"window.onFinish({str(ok).lower()}, "
                 f"{json.dumps(title)}, {json.dumps(body)}, {str(can_relaunch).lower()})")

    # ---------- Process runner ----------
    def run(self, cmd, cwd=None, env=None, check=True, kind=""):
        # Bypass the package cache for fresh installs. A cached wheel with
        # broken permissions (seen with pywebview's proxy_tools) can abort setup.
        cmd = _with_no_cache_dir(cmd)
        self.log(f"$ {' '.join(cmd)}", kind)
        if self.cancelled:
            raise RuntimeError("Cancelled by user")
        try:
            proc = subprocess.Popen(
                [str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, errors="replace",
            )
        except FileNotFoundError:
            raise RuntimeError(f"Command not found: {cmd[0]}")
        with self._proc_lock:
            self._proc = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if self.cancelled:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    raise RuntimeError("Cancelled by user")
                line = line.rstrip()
                if line:
                    self.log(line)
            rc = proc.wait()
        finally:
            with self._proc_lock:
                self._proc = None
        if check and rc != 0:
            raise RuntimeError(f"Command failed (exit {rc}): {' '.join(str(c) for c in cmd)}")
        return rc

    def _prepare_run(self):
        lock = getattr(self, "_log_lock", None)

        def _reset_and_check():
            self.cancelled = False
            self.finished = False
            self.ok = False
            self._wmi_gpu_names_cache = None
            need_flusher = (
                not getattr(self, "_log_flusher_started", False)
                and not getattr(self, "headless", False)
            )
            if need_flusher:
                self._log_flusher_started = True
            return need_flusher

        if lock is not None:
            with lock:
                start_flusher = _reset_and_check()
        else:
            start_flusher = _reset_and_check()
        if start_flusher:
            try:
                threading.Thread(target=self._log_flusher_loop, daemon=True).start()
            except BaseException:
                if lock is not None:
                    with lock:
                        self._log_flusher_started = False
                else:
                    self._log_flusher_started = False
                raise

    # ---------- Public API ----------
    def _try_start_worker(self, target, setup=None):
        run_lock = getattr(self, "_run_lock", None)

        def _launch():
            existing = getattr(self, "_worker", None)
            if existing is not None and existing.is_alive() is True and not getattr(self, "finished", False):
                return False
            if setup is not None:
                setup()
            self._prepare_run()
            worker = threading.Thread(target=target, daemon=True)
            self._worker = worker
            worker.start()
            return True

        if run_lock is not None:
            with run_lock:
                return _launch()
        return _launch()

    def start_install(self, mode=None, lang=None, seneca=False):
        def _setup():
            self._install_seneca = seneca is True and not self.headless and _seneca_supported()
            if mode:
                self.mode = _normalize_mode(mode)
            if lang:
                self.set_language(lang)

        self._try_start_worker(self._run_install, setup=_setup)

    def resize_window(self, width, height):
        if self.headless or not self._window:
            return
        try:
            self._window.resize(int(width), int(height))
        except Exception:
            pass

    def start_uninstall(self, lang=None):
        def _setup():
            if lang:
                self.set_language(lang)

        self._try_start_worker(self._run_uninstall, setup=_setup)

    def cancel_install(self):
        self.cancelled = True
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass

    def copy_to_clipboard(self, text):
        return _copy_text_to_clipboard(text)

    def close_window(self):
        if not getattr(self, "finished", False):
            self.cancel_install()
        if self._window:
            try:
                self._window.destroy()
            except Exception:
                pass
        # PyQtWebEngine can keep the event loop alive after destroy(); exit hard shortly after.
        threading.Timer(0.2, lambda: os._exit(0)).start()

    def _entry_script(self):
        client = self.installed_app_dir / "client.py"
        if self.mode == "flash" and client.is_file():
            stub = self.installed_app_dir / "crowdgpt" / "client" / "core" / "torch_stub.py"
            fallback = self.installed_app_dir / "burn_gui.py"
            if not stub.is_file() and fallback.is_file():
                return fallback
        return client

    def _launch_entry(self, entry, windows_launcher=None):
        if not (self.installed_venv_py and self.installed_app_dir):
            return
        if self.os_name == "Windows":
            launcher = windows_launcher or (self.installed_app_dir / "CrowdGPT.pyw")
            if launcher.exists():
                pyw = self.installed_venv_py.parent / "pythonw.exe"
                exe = pyw if pyw.exists() else self.installed_venv_py
                _popen_detached([exe, launcher], cwd=str(self.installed_app_dir))
            elif entry.exists():
                _popen_detached([self.installed_venv_py, entry],
                                cwd=str(self.installed_app_dir))
        else:
            if entry.exists():
                _popen_detached([self.installed_venv_py, entry],
                                cwd=str(self.installed_app_dir))

    def launch_client(self):
        self._launch_entry(self._entry_script())
        self.close_window()

    def launch_burn(self):
        entry = self.installed_app_dir / "burn_gui.py" if self.installed_app_dir else None
        if entry:
            self._launch_entry(entry, self.installed_app_dir / "CrowdGPT Burn.pyw")
        self.close_window()

    # ---------- Install flow ----------
    def _run_install(self):
        try:
            self._do_install()
        except RuntimeError as e:
            msg = str(e)
            self.log(msg, "err")
            self._rollback_venv()
            self._mark_current_failed()
            title = self._t("cancelled_title") if msg == "Cancelled by user" else self._t("failed_title")
            self.finish(False, title, msg)
        except Exception as e:
            self.log(f"Unexpected error: {e}", "err")
            self.log(traceback.format_exc(), "err")
            self._rollback_venv()
            self._mark_current_failed()
            self.finish(False, self._t("failed_title"), str(e))

    def _mark_current_failed(self):
        if self.headless:
            return
        try:
            self._js("""
              (function(){
                const box = document.getElementById('steps');
                const last = [...box.querySelectorAll('.step.running')].pop();
                if (last) { last.className = 'step failed'; }
              })();
            """)
        except Exception:
            pass

    def _run_uninstall(self):
        try:
            self._do_uninstall()
        except RuntimeError as e:
            msg = str(e)
            self.log(msg, "err")
            self._mark_current_failed()
            title = self._t("cancelled_title") if msg == "Cancelled by user" else self._t("uninstall_failed_title")
            self.finish(False, title, msg)
        except Exception as e:
            self.log(f"Unexpected error: {e}", "err")
            self.log(traceback.format_exc(), "err")
            self._mark_current_failed()
            self.finish(False, self._t("uninstall_failed_title"), str(e))

    def _do_uninstall(self):
        app = self._app_dir()
        total_steps = 3
        done = 0

        def _begin(sid):
            self.step(sid, "running")
            self.progress(done / total_steps * 100)

        def _end(sid, detail=""):
            nonlocal done
            self.step(sid, "done", detail)
            done += 1
            self.progress(done / total_steps * 100)

        _begin("check")
        self.subtitle(self._t("sub_check"))
        self.log(f"Installed app: {app}")
        _end("check", str(app))

        _begin("uninstall")
        self.subtitle(self._t("sub_uninstall"))
        script = app / "uninstall.py"
        if not script.is_file():
            script = self.repo_dir / "uninstall.py"
        if not script.is_file():
            raise RuntimeError("uninstall.py not found")
        creator = _venv_base_python(app / ".venv")
        self.run([creator, str(script), "--yes"], env=_child_launch_env())
        _end("uninstall")

        _begin("finalize")
        self.subtitle(self._t("sub_finalize"))
        if app.exists():
            self.log(f"App directory still present: {app}", "warn")
        _end("finalize")

        self.finish(
            True,
            self._t("uninstalled_title"),
            self._t("uninstalled_body", dir=str(app)),
            can_relaunch=False,
        )

    def _do_install(self):
        flash = self.mode == "flash"
        everything = self.mode == "everything"
        total_steps = 9 if flash else (11 if everything else 10)
        done = 0

        def _begin(sid):
            self.step(sid, "running")
            self.progress(done / total_steps * 100)

        def _end(sid, detail=""):
            nonlocal done
            self.step(sid, "done", detail)
            done += 1
            self.progress(done / total_steps * 100)

        _begin("check");   self.subtitle(self._t("sub_check"));   self.check_system();  _end("check", f"{self.os_name}/{self.arch}")
        _begin("git");     self.subtitle(self._t("sub_git"));     self.sync_repo();     _end("git")
        _begin("detect");  self.subtitle(self._t("sub_detect"))
        if flash:
            self.detect_burn_hardware()
        else:
            self.detect_backend()
        _end("detect", self.backend or "cpu")
        self.log(f"Install mode: {self.mode}", "ok")
        self.log(f"Backend: {self.backend}", "ok")
        if not flash:
            if self.rocm_gfx:
                self.log(f"ROCm target: {self.rocm_gfx}", "ok")
            self.log(f"Torch index: {self.torch_index or 'PyPI'}", "ok")
            self.log(f"Note: {self.wheel_note}", "ok")

        _begin("venv");    self.subtitle(self._t("sub_venv"));    self.create_venv();   _end("venv")

        if flash:
            _begin("burn"); self.subtitle(self._t("sub_burn")); self.install_burn(); _end("burn", "Rust Burn")
            _begin("reqs"); self.subtitle(self._t("sub_reqs")); self.install_requirements(); _end("reqs")
        else:
            _begin("torch");  self.subtitle(self._t("sub_torch"));  self.install_torch();        _end("torch", self.torch_ver)
            _begin("reqs");   self.subtitle(self._t("sub_reqs"));   self.install_requirements(); _end("reqs")
            _begin("extras"); self.subtitle(self._t("sub_extras")); self.install_extras();       _end("extras")
            if everything:
                _begin("burn"); self.subtitle(self._t("sub_burn")); self.install_burn(); _end("burn", "Rust Burn")

        if self.headless:
            _begin("webview"); self.log("Headless install: skipping GUI backend.", "ok"); _end("webview", "skipped")
        else:
            _begin("webview"); self.subtitle(self._t("sub_webview")); self.install_webview_for_client(); _end("webview")

        self._promote_venv()

        if self.integrate:
            _begin("integrate")
            self.subtitle(self._t("sub_integrate"))
            self.install_integration()
            _end("integrate")
        else:
            self.step("integrate", "done", "skipped")
            done += 1
            self.progress(done / total_steps * 100)

        _begin("finalize")
        self.subtitle(self._t("sub_finalize"))
        self.finalize()
        if self._install_seneca:
            self._cache_seneca()
        _end("finalize")
        self._commit_venv()

        self.subtitle(self._t("sub_complete"))
        self.log("", "ok")
        self.log(f"CrowdGPT installed to {self.installed_app_dir}", "ok")
        self.log(f"   Python: {self.installed_venv_py}", "ok")
        self.log(f"   Mode: {self.mode}", "ok")
        self.log(f"   Backend: {self.backend}", "ok")
        if flash:
            self.log(f"   Trainer: {self.burn_bin}", "ok")
            detail = self._t("detail_burn")
        elif everything:
            self.log(f"   Torch: {self.torch_ver}", "ok")
            self.log(f"   Trainer: {self.burn_bin}", "ok")
            detail = self._t("detail_torch", ver=self.torch_ver) + "\n" + self._t("detail_burn")
        else:
            self.log(f"   Torch: {self.torch_ver}", "ok")
            detail = self._t("detail_torch", ver=self.torch_ver)

        if self.os_name == "Windows":
            launch_hint = "Start Menu > CrowdGPT"
        elif self.os_name == "Darwin":
            launch_hint = "Spotlight > CrowdGPT"
        elif self.integrate:
            launch_hint = "crowdgpt"
        else:
            launch_hint = f"{self.installed_venv_py} {self._entry_script()}"

        mode_key = "mode_flash" if flash else ("mode_everything" if everything else "mode_full")
        body = self._t(
            "ready_body",
            dir=str(self.installed_app_dir),
            mode=self._t(mode_key),
            backend=self.backend or "cpu",
            detail=detail,
            launch=launch_hint,
        )
        self.finish(True, self._t("ready_title"), body, can_relaunch=self.launch)

    # ---------- System ----------
    def check_system(self):
        self.log(f"OS: {self.os_name} {platform.release()}")
        self.log(f"Arch: {self.arch}")
        self.log(f"Python: {sys.version.split()[0]} ({sys.executable})")
        if which("nvidia-smi"):
            rc, out = run_capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
            if rc == 0:
                first = out.strip().splitlines()[0] if out.strip() else "detected"
                self.log(f"nvidia-smi: {first}", "ok")
        if which("rocminfo") or Path("/opt/rocm").exists():
            self.log("ROCm: detected", "ok")

    def sync_repo(self):
        if self.standalone or not (self.repo_dir / "client.py").exists():
            if self.repo_dir.exists() and any(self.repo_dir.iterdir()) and not self.standalone:
                raise RuntimeError(
                    f"{self.repo_dir} is not empty and does not contain client.py"
                )
            self.log(f"Fetching CrowdGPT source from {GITHUB_SOURCE_URL} …")
            download_github_source(self.repo_dir, log=self.log)
            vf = self.repo_dir / "docs" / "version.txt"
            if vf.is_file():
                version = vf.read_text(encoding="utf-8", errors="replace").splitlines()
                if version:
                    self.log(f"Source version: {version[0].strip()}", "ok")
            self.log(f"Source ready in {self.repo_dir}", "ok")
            return
        rc, out = run_capture(["git", "-C", str(self.repo_dir), "log", "-1", "--format=%h %s"])
        if rc == 0:
            self.log(f"HEAD: {out.strip()}", "ok")

    # ============================================================
    # Windows GPU discovery (WMI-based, no PATH dependency)
    # ============================================================

    def _wmi_gpu_names(self) -> list:
        """GPU names via PowerShell CIM. Works even if nvidia-smi is
        missing or on a non-PATH directory. Cached per run after a successful query."""
        if self.os_name != "Windows":
            return []
        cached = getattr(self, "_wmi_gpu_names_cache", None)
        if cached is not None:
            return list(cached)
        rc, out = run_capture([
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
            "Get-CimInstance -ClassName Win32_VideoController | ForEach-Object { $_.Name }"
        ])
        if rc != 0:
            self.log(f"WMI GPU query failed (rc={rc}): {out[:200]}", "warn")
            return []
        names = [ln.strip() for ln in out.splitlines() if ln.strip()]
        self._wmi_gpu_names_cache = list(names)
        return names

    def _find_nvidia_smi(self):
        """Locate nvidia-smi regardless of PATH."""
        p = which("nvidia-smi")
        if p:
            return p
        if self.os_name == "Windows":
            candidates = [
                Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
                Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
                Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                    / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
            ]
            for cand in candidates:
                if cand.is_file():
                    return str(cand)
        return None

    def _detect_nvidia_windows(self) -> bool:
        """NVIDIA on Windows: nvidia-smi (even off-PATH) then WMI fallback."""
        smi = self._find_nvidia_smi()
        if smi:
            self.log(f"nvidia-smi: {smi}")
            rc, out = run_capture([smi, "--query-gpu=driver_version",
                                   "--format=csv,noheader"])
            driver = out.strip().splitlines()[0].strip() if rc == 0 and out.strip() else ""
            try:
                major = int(driver.split(".")[0]) if driver else 0
            except ValueError:
                major = 0

            rc, out = run_capture([smi, "--query-gpu=name", "--format=csv,noheader"])
            names = out.strip() if rc == 0 else ""
            if names:
                self.log(f"nvidia-smi GPUs: {' | '.join(names.splitlines()[:3])}")

            is_bw = bool(re.search(
                r"RTX\s*50\d\d|B100|B200|GB200|GB10(\D|$)|DGX.?Spark|Blackwell",
                names, re.I,
            ))

            if is_bw:
                self.backend = "nvidia"
                if major >= 580:
                    self.torch_index = "https://download.pytorch.org/whl/cu130"
                    self.wheel_note = f"NVIDIA Blackwell -> cu130 (driver {driver})"
                else:
                    self.torch_index = "https://download.pytorch.org/whl/cu128"
                    self.wheel_note = f"NVIDIA Blackwell -> cu128 (driver {driver or 'unknown'})"
                return True

            self.backend = "nvidia"
            if not major:
                self.torch_index = "https://download.pytorch.org/whl/cu124"
                self.wheel_note = "NVIDIA (driver unreadable) -> cu124"
            elif major >= 580 and self._nvidia_all_sm80_plus(smi):
                self.torch_index = "https://download.pytorch.org/whl/cu130"
                self.wheel_note = f"NVIDIA SM 8.0+ (driver {driver}) -> cu130"
            elif major >= 525:
                self.torch_index = "https://download.pytorch.org/whl/cu124"
                self.wheel_note = f"NVIDIA driver {driver} -> cu124"
            elif major >= 470:
                self.torch_index = "https://download.pytorch.org/whl/cu118"
                self.wheel_note = f"NVIDIA driver {driver} -> cu118"
            else:
                raise RuntimeError(f"NVIDIA driver {driver} is too old (need >= 470)")
            return True

        # nvidia-smi missing everywhere → fall back to WMI
        names = self._wmi_gpu_names()
        nv = [n for n in names if any(
            k in n.lower() for k in ("nvidia", "geforce", "quadro", "tesla", "rtx")
        )]
        if not nv:
            return False

        self.log(f"nvidia-smi missing; WMI reports: {nv[0]}")
        joined = " ".join(nv).lower()
        is_bw = bool(re.search(r"rtx\s*50\d\d|b100|b200|gb200|gb10", joined))
        self.backend = "nvidia"
        if is_bw:
            self.torch_index = "https://download.pytorch.org/whl/cu128"
            self.wheel_note = f"NVIDIA Blackwell via WMI ({nv[0]}) -> cu128"
        else:
            self.torch_index = "https://download.pytorch.org/whl/cu124"
            self.wheel_note = f"NVIDIA via WMI ({nv[0]}) -> cu124"
        return True

    # ---- v2: detect_amd_gpu.ps1 helpers (absolute paths, no CWD dep) ----

    def _find_detect_amd_ps1(self):
        """Locate detect_amd_gpu.ps1 by ABSOLUTE path.

        The v13 batch installer looked at %~dp0 (where install.bat lives) and
        failed whenever the batch had been downloaded to Downloads/ while the
        repo was cloned elsewhere. We look in the repo first, then the installer
        directory, and always hand the absolute result to PowerShell.
        """
        candidates = [
            self.repo_dir / "detect_amd_gpu.ps1",
            Path(__file__).resolve().parent / "detect_amd_gpu.ps1",
        ]
        for p in candidates:
            if p.is_file():
                return p
        return None

    # Mirror of detect_amd_gpu.ps1 so standalone installers (before sync_repo) still detect Windows ROCm GPUs.
    _WINDOWS_AMD_ROCM_RULES = (
        (re.compile(r"\b(?:AI\s+)?PRO\s+R9700\b", re.I),              "gfx1201", 9700),
        (re.compile(r"\bRX\s*9070(?:\s*XT)?\b", re.I),                "gfx1201", 9070),
        (re.compile(r"\bRX\s*9060(?:\s*XT)?\b", re.I),                "gfx1200", 9060),
        (re.compile(r"\bPRO\s+W7[89]00\b", re.I),                     "gfx1100", 7900),
        (re.compile(r"\bRX\s*7900\s*(?:XTX|XT|GRE)\b", re.I),         "gfx1100", 7900),
        (re.compile(r"\bRX\s*(?:7800|7700)\s*XT\b", re.I),            "gfx1101", 7800),
        (re.compile(r"\bPRO\s+W7700\b", re.I),                        "gfx1101", 7700),
        (re.compile(r"\bPRO\s+W7[56]00\b", re.I),                     "gfx1102", 7600),
        (re.compile(r"\bRX\s*7600(?:\s*XT)?\b", re.I),                "gfx1102", 7600),
        (re.compile(r"\bRX\s*(?:6950|6900|6800)(?:\s*XT)?\b", re.I),  "gfx1030", 6900),
        (re.compile(r"\bPRO\s+W6800\b", re.I),                        "gfx1030", 6800),
        (re.compile(r"\bRX\s*(?:6750|6700)(?:\s*XT)?\b", re.I),       "gfx1031", 6700),
        (re.compile(r"\bPRO\s+W6600\b", re.I),                        "gfx1032", 6600),
        (re.compile(r"\bRX\s*(?:6650|6600)(?:\s*XT)?\b", re.I),       "gfx1032", 6600),
        (re.compile(r"\bRX\s*6500\s*XT\b", re.I),                     "gfx1034", 6500),
        (re.compile(r"\bRX\s*5700(?:\s*XT)?\b", re.I),                "gfx1010", 5700),
    )

    @classmethod
    def _match_windows_amd_rocm_target(cls, names):
        best_score = -1
        best_gfx = None
        for name in names or ():
            text = str(name or "")
            if not re.search(r"AMD|Radeon", text, re.I):
                continue
            for pat, gfx, score in cls._WINDOWS_AMD_ROCM_RULES:
                if pat.search(text):
                    if score > best_score:
                        best_score = score
                        best_gfx = gfx
                    break
        if best_gfx in cls.ROCM_WINDOWS_GFX_TARGETS:
            return best_gfx
        return None

    def _detect_amd_rocm_target(self):
        """Run detect_amd_gpu.ps1 (or fall back to built-in WMI matching when standalone)
        and return a gfx target string (e.g. 'gfx1200') if ROCm-capable via TheRock, else None."""
        ps1 = self._find_detect_amd_ps1()
        if ps1 is None:
            target = self._match_windows_amd_rocm_target(self._wmi_gpu_names())
            if target:
                self.log(f"Detected AMD ROCm target via WMI -> {target}", "ok")
                return target
            self.log(
                "detect_amd_gpu.ps1 not found and no supported AMD GPU matched via WMI; "
                "AMD ROCm detection skipped",
                "warn",
            )
            return None
        self.log(f"Identifying AMD ROCm target via {ps1.name} ...")
        rc, out = run_capture([
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(ps1),          # absolute path, no cwd dependency
        ])
        if rc != 0:
            self.log(f"detect_amd_gpu.ps1 exited {rc}: {out[:300]}", "warn")
            fallback = self._match_windows_amd_rocm_target(self._wmi_gpu_names())
            if fallback:
                self.log(f"Detected AMD ROCm target via WMI fallback -> {fallback}", "ok")
                return fallback
            return None
        first_line = (out.strip().splitlines() or [""])[0].strip()
        target = first_line.lower()
        if target in self.ROCM_WINDOWS_GFX_TARGETS:
            self.log(f"detect_amd_gpu.ps1 -> {target}", "ok")
            return target
        if first_line:
            self.log(
                f"detect_amd_gpu.ps1 returned unrecognized target {first_line!r}; "
                f"not in {sorted(self.ROCM_WINDOWS_GFX_TARGETS)}",
                "warn",
            )
        return None

    def _detect_amd_windows(self) -> bool:
        """AMD on Windows uses ROCm via TheRock when a supported gfx target is found.
        Otherwise detection returns False and the caller falls back to CPU PyTorch."""
        names = self._wmi_gpu_names()
        amd = [n for n in names if any(
            k in n.lower() for k in ("amd", "radeon", "ati ")
        )]
        if not amd:
            return False

        gfx = self._detect_amd_rocm_target()
        if gfx:
            self.backend = "rocm"
            self.torch_index = "https://stable.repo.amd.com/rocm/whl-next/"
            self.rocm_gfx = gfx
            self.wheel_note = f"AMD {amd[0]} ({gfx}) -> Windows ROCm via TheRock (experimental)"
            return True

        self.log(
            f"AMD {amd[0]} has no supported Windows ROCm target; using CPU PyTorch.",
            "warn",
        )
        return False

    def _detect_intel_windows(self) -> bool:
        names = self._wmi_gpu_names()
        arc = [n for n in names if "intel" in n.lower() and "arc" in n.lower()]
        if not arc:
            return False
        self.backend = "intel"
        self.torch_index = "https://download.pytorch.org/whl/xpu"
        self.wheel_note = f"Intel {arc[0]} -> XPU"
        return True

    # ============================================================
    # Linux GPU detection (unchanged from v12)
    # ============================================================

    def _is_jetson(self) -> bool:
        if Path("/etc/nv_tegra_release").exists():
            return True
        if which("dpkg"):
            rc, out = run_capture(["dpkg", "-l"])
            if rc == 0 and re.search(r"^ii\s+nvidia-l4t-core", out, re.M):
                return True
        if which("nvidia-smi"):
            rc, out = run_capture(["nvidia-smi", "-q"])
            if rc == 0 and re.search(r"Jetson|Orin|Xavier|Tegra", out, re.I):
                return True
        return False

    def _nvidia_all_sm80_plus(self, smi: str = "nvidia-smi") -> bool:
        """True when every reported NVIDIA GPU has compute capability >= 8.0 (Ampere+)."""
        rc, out = run_capture([smi, "--query-gpu=compute_cap", "--format=csv,noheader"])
        if rc != 0 or not out.strip():
            return False
        majors = _parse_compute_cap_majors(out)
        return bool(majors) and min(majors) >= 8

    def _is_blackwell(self) -> bool:
        if not which("nvidia-smi"):
            return False
        rc, out = run_capture(["nvidia-smi", "--query-gpu=compute_cap",
                               "--format=csv,noheader"])
        if rc == 0 and out.strip():
            for cap in out.splitlines():
                cap = cap.strip()
                if not cap:
                    continue
                try:
                    if int(cap.split(".")[0]) >= 12:
                        return True
                except ValueError:
                    continue
            return False
        rc, out = run_capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        if rc == 0 and out:
            if re.search(r"RTX\s*50\d\d|B100|B200|GB200|GB10(\D|$)|DGX.?Spark|Blackwell",
                         out, re.I):
                return True
        return False

    def _rocminfo(self) -> str:
        """Output of `rocminfo`, read once; empty when the tool is missing or fails."""
        if getattr(self, "_rocminfo_out", None) is None:
            out = ""
            if which("rocminfo"):
                rc, text = run_capture(["rocminfo"])
                if rc == 0:
                    out = text
            self._rocminfo_out = out
        return self._rocminfo_out

    def _is_gfx906(self) -> bool:
        return "gfx906" in self._rocminfo()

    def _rocm_arch_hint(self):
        """Tell the user which HSA_OVERRIDE_GFX_VERSION their card may need (Linux ROCm)."""
        archs = sorted(set(re.findall(r"gfx[0-9a-f]+", self._rocminfo())))
        gfx = archs[0] if archs else ""
        if gfx == "gfx906":
            self.log("gfx906 detected (MI50 / Radeon VII): newer ROCm wheels (6.4+) drop its kernels, "
                     "so PyTorch comes from the rocm6.0 index whatever ROCm the host has.", "warn")
            self.log("If torch cannot see the GPU, try: export HSA_OVERRIDE_GFX_VERSION=9.0.6", "warn")
        elif gfx.startswith("gfx103"):
            self.log("RX 6000 (Navi 2x): you may need: export HSA_OVERRIDE_GFX_VERSION=10.3.0", "warn")
        elif gfx.startswith("gfx110"):
            self.log("RX 7000 (Navi 3x): you may need: export HSA_OVERRIDE_GFX_VERSION=11.0.0", "warn")
        elif gfx.startswith("gfx120"):
            pass
        elif not gfx:
            self.log("Could not read the GPU architecture. If torch cannot see the GPU, try "
                     "HSA_OVERRIDE_GFX_VERSION matching your card.", "warn")
        else:
            self.log(f"GPU architecture: {gfx}. Check AMD's ROCm compatibility matrix.", "warn")

    def _detect_nvidia(self, forced):
        """Linux NVIDIA detection."""
        rc, out = run_capture(["nvidia-smi", "--query-gpu=driver_version",
                               "--format=csv,noheader"])
        driver = out.strip().splitlines()[0].strip() if rc == 0 and out.strip() else ""
        try:
            major = int(driver.split(".")[0]) if driver else 0
        except ValueError:
            major = 0

        is_bw = self._is_blackwell()
        is_aarch = self.arch in ("aarch64", "arm64")

        if is_bw and is_aarch:
            if major and major < 525:
                raise RuntimeError(f"Blackwell aarch64 needs driver >= 525 (got {driver})")
            self.backend = "nvidia"
            self.torch_index = "https://download.pytorch.org/whl/nightly/cu128"
            self.wheel_note = "Blackwell aarch64 -> nightly cu128"
            return
        if is_bw:
            if not major:
                self.backend = "nvidia"
                self.torch_index = "https://download.pytorch.org/whl/cu128"
                self.wheel_note = "Blackwell (driver unknown) -> cu128"
            elif major >= 580:
                self.backend = "nvidia"
                self.torch_index = "https://download.pytorch.org/whl/cu130"
                self.wheel_note = f"Blackwell -> cu130 (driver {driver})"
            elif major >= 525:
                self.backend = "nvidia"
                self.torch_index = "https://download.pytorch.org/whl/cu128"
                self.wheel_note = f"Blackwell -> cu128 (driver {driver})"
            else:
                raise RuntimeError(f"Blackwell needs driver >= 525 (got {driver})")
            return

        if is_aarch:
            if self._is_jetson():
                self.backend = "cpu"
                self.torch_index = "https://download.pytorch.org/whl/cpu"
                self.wheel_note = "Jetson (Tegra) — generic CUDA wheels incompatible, using CPU"
                self.log("Jetson detected — PyTorch installs CPU wheel.", "warn")
                return
            self.backend = "nvidia"
            self.torch_index = "https://download.pytorch.org/whl/cu124"
            self.wheel_note = "aarch64 NVIDIA server -> cu124"
            return

        if not driver:
            self.backend = "nvidia"
            self.torch_index = "https://download.pytorch.org/whl/cu124"
            self.wheel_note = "NVIDIA (driver unknown) -> cu124"
        elif major >= 580 and self._nvidia_all_sm80_plus():
            self.backend = "nvidia"
            self.torch_index = "https://download.pytorch.org/whl/cu130"
            self.wheel_note = f"NVIDIA SM 8.0+ (driver {driver}) -> cu130"
        elif major >= 525:
            self.backend = "nvidia"
            self.torch_index = "https://download.pytorch.org/whl/cu124"
            self.wheel_note = f"NVIDIA driver {driver} -> cu124"
        elif major >= 470:
            self.backend = "nvidia"
            self.torch_index = "https://download.pytorch.org/whl/cu118"
            self.wheel_note = f"NVIDIA driver {driver} -> cu118"
        else:
            raise RuntimeError(f"NVIDIA driver {driver} is too old (need >= 470)")

    def _detect_amd(self) -> bool:
        """Linux AMD (ROCm) detection."""
        rocm_ver = ""
        info = Path("/opt/rocm/.info/version")
        if info.exists():
            try:
                rocm_ver = ".".join(info.read_text().strip().split(".")[:2])
            except Exception:
                pass
        if not rocm_ver and which("rocminfo"):
            rc, out = run_capture(["rocminfo"])
            if rc == 0:
                m = re.search(r"ROCm\s+(\d+\.\d+)", out)
                if m:
                    rocm_ver = m.group(1)
        if not rocm_ver and which("hipconfig"):
            rc, out = run_capture(["hipconfig", "--version"])
            if rc == 0:
                m = re.search(r"^(\d+\.\d+)", out)
                if m:
                    rocm_ver = m.group(1)
        if not rocm_ver and not Path("/opt/rocm").exists() and not which("rocm-smi"):
            return False

        self._rocm_arch_hint()
        if self._is_gfx906():
            self.backend = "amd"
            self.torch_index = "https://download.pytorch.org/whl/rocm6.0"
            self.wheel_note = "gfx906 -> rocm6.0"
            return True

        self.backend = "amd"
        self.torch_index = _rocm_torch_index(rocm_ver)
        self.wheel_note = f"AMD ROCm {rocm_ver or 'unknown'} -> {self.torch_index.rsplit('/', 1)[-1]}"
        return True

    # ============================================================
    # Backend dispatch
    # ============================================================

    def detect_backend(self):
        forced = self.backend_override
        if forced:
            self.backend = forced
            if forced == "apple":
                self.torch_index = "https://pypi.org/simple"
                self.wheel_note = "forced: apple/mps"
            elif forced == "intel":
                self.torch_index = "https://download.pytorch.org/whl/xpu"
                self.wheel_note = "forced: intel/xpu"
            elif forced == "cpu":
                self.torch_index = "https://download.pytorch.org/whl/cpu"
                self.wheel_note = "forced: cpu"
            elif forced == "amd":
                if self.os_name == "Windows":
                    self.backend = ""
                    if not self._detect_amd_windows():
                        raise RuntimeError(
                            "--backend amd on Windows needs a ROCm-capable AMD GPU "
                            "(see --backend rocm)"
                        )
                elif self._is_gfx906():
                    self.torch_index = "https://download.pytorch.org/whl/rocm6.0"
                    self.wheel_note = "forced: amd/gfx906 -> rocm6.0"
                else:
                    self.torch_index = "https://download.pytorch.org/whl/rocm6.1"
                    self.wheel_note = "forced: amd/rocm6.1"
            elif forced == "rocm":
                if self.os_name != "Windows":
                    raise RuntimeError(
                        "--backend rocm is Windows-only (TheRock). On Linux use --backend amd."
                    )
                if not self._detect_amd_windows():
                    raise RuntimeError(
                        "--backend rocm: no AMD GPU detected via WMI"
                    )
                if self.backend != "rocm":
                    raise RuntimeError(
                        f"--backend rocm: {self.wheel_note or 'no supported AMD GPU detected'}"
                    )
                return
            elif forced == "nvidia":
                if self.os_name == "Windows":
                    if not self._detect_nvidia_windows():
                        raise RuntimeError(
                            "--backend nvidia: no NVIDIA GPU found "
                            "(nvidia-smi missing and WMI shows no NVIDIA device)"
                        )
                else:
                    self._detect_nvidia(forced=True)
            else:
                raise RuntimeError(f"Unknown --backend: {forced}")
            return

        if self.os_name == "Darwin":
            rc, out = run_capture(["sysctl", "-n", "hw.optional.arm64"])
            if self.arch != "arm64" and rc == 0 and out.strip() == "1":
                # Under Rosetta platform.machine() says x86_64 and there is no MPS torch wheel.
                raise RuntimeError(
                    "This Python runs under Rosetta (x86_64) on an Apple Silicon Mac, so it would "
                    "get a CPU-only install. Open a native (arm64) Terminal and run install.sh again.")
            if self.arch == "arm64":
                self.backend = "apple"
                self.torch_index = "https://pypi.org/simple"
                self.wheel_note = "Apple Silicon (MPS)"
            else:
                self.backend = "cpu"
                self.torch_index = "https://download.pytorch.org/whl/cpu"
                self.wheel_note = "Intel Mac — CPU only"
            return

        # Windows: WMI-based detection (nvidia-smi is not always on PATH)
        if self.os_name == "Windows":
            try:
                if self._detect_nvidia_windows():
                    return
                if self._detect_amd_windows():
                    return
                if self._detect_intel_windows():
                    return
            except RuntimeError as e:
                self.log(f"GPU detection error: {e}", "warn")

            names = self._wmi_gpu_names()
            if names:
                self.log(f"WMI GPUs: {' | '.join(names[:5])}")
            self.backend = "cpu"
            self.torch_index = "https://download.pytorch.org/whl/cpu"
            self.wheel_note = "No usable GPU detected via WMI — CPU wheel"
            return

        # Linux
        if which("nvidia-smi"):
            self._detect_nvidia(forced=False)
            return
        if self._detect_amd():
            return
        if which("sycl-ls") or Path("/opt/intel/oneapi").exists():
            self.backend = "intel"
            self.torch_index = "https://download.pytorch.org/whl/xpu"
            self.wheel_note = "Intel Arc / Data Center GPU -> XPU"
            return
        self.backend = "cpu"
        self.torch_index = "https://download.pytorch.org/whl/cpu"
        self.wheel_note = "No GPU detected — CPU wheel"

    # ---------- venv ----------
    def _venv_python(self, venv_dir):
        sub = "Scripts/python.exe" if self.os_name == "Windows" else "bin/python"
        return venv_dir / sub

    def _uv(self):
        if not getattr(self, "_uv_executable", None):
            self._uv_executable = ensure_uv(self.log)
        return self._uv_executable

    def _uv_pip(self, action, *args, check=True):
        return self.run([
            self._uv(), "pip", action, "--python", str(self.installed_venv_py), *args,
        ], check=check)

    def create_venv(self):
        target_dir = self._app_dir() if self.integrate else self.repo_dir
        venv_dir = target_dir / ".venv"
        staging_dir = venv_dir.with_name(venv_dir.name + ".new")
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(staging_dir, ignore_errors=True)

        self.log(f"Creating venv at {staging_dir}")
        frozen = bool(getattr(sys, "frozen", False))
        if frozen:
            self.log("Standalone installer: creating the client venv with uv (Python 3.11)…")
            uv = self._uv()
            self.run([uv, "venv", "--clear", "--seed",
                      "--python", "3.11", str(staging_dir)])
        else:
            creator = _venv_base_python(staging_dir)
            rc = subprocess.run(
                [creator, "-m", "venv", str(staging_dir)],
                capture_output=True, text=True,
            ).returncode
            if rc != 0:
                self.log("venv failed, falling back to uv...", "warn")
                uv = self._uv()
                self.run([uv, "venv", "--clear", "--seed",
                          "--python", "3.11", str(staging_dir)])
        venv_py = self._venv_python(staging_dir)
        if not venv_py.exists():
            raise RuntimeError(f"venv Python not created: {venv_py}")
        self._venv_dir = venv_dir
        self._venv_staging = staging_dir
        self._venv_backup = None
        self._venv_promoted = False
        self.installed_venv_py = venv_py
        self.installed_app_dir = target_dir
        self.log(f"venv Python staged: {venv_py}", "ok")

    def _promote_venv(self):
        final = self._venv_dir
        staging = self._venv_staging
        if not final or not staging:
            return
        backup = final.with_name(final.name + ".old")
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        if final.exists():
            try:
                final.rename(backup)
                self._venv_backup = backup
            except OSError as exc:
                raise RuntimeError(
                    f"Could not replace existing virtual environment at {final} ({exc}). "
                    "Close any running CrowdGPT process and retry."
                ) from exc
        try:
            staging.rename(final)
        except Exception:
            if self._venv_backup and self._venv_backup.exists() and not final.exists():
                try:
                    self._venv_backup.rename(final)
                except OSError:
                    pass
            raise
        self.installed_venv_py = self._venv_python(final)
        self._venv_staging = None
        self._venv_promoted = True
        self.log(f"Activated new venv at {final}", "ok")

    def _commit_venv(self):
        backup = self._venv_backup
        if backup and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        self._venv_backup = None
        self._venv_promoted = False
        self._venv_dir = None

    def _rollback_venv(self):
        staging = getattr(self, "_venv_staging", None)
        if staging and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        backup = getattr(self, "_venv_backup", None)
        final = getattr(self, "_venv_dir", None)
        if backup and backup.exists() and final:
            if final.exists():
                shutil.rmtree(final, ignore_errors=True)
            try:
                backup.rename(final)
                if final.exists():
                    self.installed_venv_py = self._venv_python(final)
                self.log("Restored the previous installation venv", "warn")
            except OSError as exc:
                self.log(f"Could not restore previous venv: {exc}", "warn")
        elif getattr(self, "_venv_promoted", False) and final and final.exists():
            shutil.rmtree(final, ignore_errors=True)
        self._venv_staging = None
        self._venv_backup = None
        self._venv_promoted = False

    # ---------- Torch ----------
    def _index_has_wheel_for(self) -> bool:
        if not self.torch_index or not self.torch_index.startswith(
                "https://download.pytorch.org/whl/"):
            return True
        py = str(self.installed_venv_py)
        rc, out = run_capture([py, "-c", "import sys; print('%d%d' % sys.version_info[:2])"])
        if rc != 0:
            return True
        tag = f"cp{out.strip()}"
        if self.os_name == "Windows":
            arch_tag = "win_amd64"
        elif self.arch in ("aarch64", "arm64"):
            arch_tag = "aarch64"
        else:
            arch_tag = "x86_64"
        try:
            import urllib.request
            url = self.torch_index.rstrip("/") + "/torch/"
            with urllib.request.urlopen(url, timeout=15) as r:
                page = r.read().decode("utf-8", "replace")
            return _page_has_wheel(page, tag, arch_tag)
        except Exception:
            return True

    def install_torch(self):
        py = str(self.installed_venv_py)
        self._uv_pip("uninstall", "torch", "torchvision", "torchaudio", check=False)

        # ---- Windows AMD ROCm (TheRock) ----
        if self.os_name == "Windows" and self.backend == "rocm":
            gfx = self.rocm_gfx
            if gfx:
                self.log(f"Installing Windows ROCm torch via AMD TheRock ({gfx})...")
                rc = self._uv_pip(
                    "install", "--index-url", "https://stable.repo.amd.com/rocm/whl-next/",
                    f"torch[device-{gfx}]==2.13.0+rocm10.1.0", check=False,
                )
                if rc == 0:
                    check = (
                        "import re, torch\n"
                        "assert torch.version.hip, 'Not a HIP build'\n"
                        "assert torch.cuda.is_available(), 'No HIP devices'\n"
                        "gs = [(i, torch.cuda.get_device_name(i), int(torch.cuda.get_device_properties(i).total_memory))"
                        "       for i in range(torch.cuda.device_count())]\n"
                        "ds = [g for g in gs if re.search(r'radeon(?:\\s*\\(tm\\)|™)?\\s+(?:rx|(?:ai\\s+)?pro)\\b', g[1], re.I)]\n"
                        "assert ds, f'No discrete Radeon RX/PRO visible via HIP (saw: {[g[1] for g in gs]})'\n"
                        "g = max(ds, key=lambda v: v[2])\n"
                        "torch.cuda.set_device(g[0])\n"
                        "x = torch.ones((256, 256), device='cuda:' + str(g[0]))\n"
                        "y = x @ x\n"
                        "torch.cuda.synchronize(g[0])\n"
                        "assert float(y[0, 0].cpu()) == 256.0, 'Wrong matmul result'\n"
                        "print(f'ROCm OK: {g[1]} / hip {torch.version.hip}')"
                    )
                    rc2, out2 = run_capture([py, "-c", check])
                    if rc2 == 0:
                        self.log(out2.strip(), "ok")
                        rc3, out3 = run_capture([py, "-c",
                            "import torch; print(torch.__version__)"])
                        self.torch_ver = out3.strip() if rc3 == 0 else "unknown"
                        return
                    self.log(f"ROCm runtime test failed:\n{out2[:400]}", "warn")
                else:
                    self.log(f"TheRock install failed (exit {rc})", "warn")
            else:
                self.log("backend=rocm but no gfx target set", "warn")

            self.log(
                "ROCm is unavailable; falling back to CPU PyTorch.",
                "warn",
            )
            self.backend = "cpu"
            self.torch_index = "https://download.pytorch.org/whl/cpu"
            self.wheel_note = "ROCm failed; CPU fallback"
            self._uv_pip("uninstall", "torch", "torchvision", "torchaudio", check=False)

        # ---- everything else: normal PyTorch pipeline ----
        if not self._index_has_wheel_for():
            self.log(
                f"{self.torch_index} has no torch wheels for python "
                f"{sys.version.split()[0]} on {self.arch} — switching to Python 3.11",
                "warn",
            )
            uv = self._uv()
            self.run([uv, "python", "install", "3.11"])
            # Rebuild the staged venv, not the live one: the staged venv is the
            # one that gets activated, and the live one must survive a failure.
            venv_dir = self._venv_staging or (self.installed_app_dir / ".venv")
            shutil.rmtree(venv_dir, ignore_errors=True)
            self.run([uv, "venv", "--clear", "--seed",
                      "--python", "3.11", str(venv_dir)])
            sub = "Scripts/python.exe" if self.os_name == "Windows" else "bin/python"
            self.installed_venv_py = venv_dir / sub
            py = str(self.installed_venv_py)

        args = []
        is_nightly = "/nightly/" in self.torch_index
        if is_nightly:
            args += ["torch"]
        else:
            args += ["torch", "torchvision", "torchaudio"]
        args += ["--index-url", self.torch_index]
        if is_nightly:
            args += ["--prerelease", "allow"]
        self._uv_pip("install", *args)

        rc, out = run_capture([py, "-c", "import torch; print(torch.__version__)"])
        self.torch_ver = out.strip() if rc == 0 else "unknown"
        if self.torch_ver == "unknown" or not self.torch_ver[:1].isdigit():
            raise RuntimeError("torch failed to import after install")
        self.log(f"torch {self.torch_ver} installed", "ok")

    def install_requirements(self):
        req = self.repo_dir / "requirements.txt"
        if not req.exists():
            self.log("requirements.txt not found — skipping", "warn")
            return
        lines = req.read_text(encoding="utf-8").splitlines()
        filtered = [
            l for l in lines
            if not re.match(r"^\s*(torch|torchvision|torchaudio)(\s*[<>=!~].*)?$", l)
        ]
        if _torch_below_2_6(self.torch_ver):
            # Pin here, not just in install_extras(): installing transformers
            # 5.x first and downgrading afterwards leaves a broken env if
            # the extras step is skipped/cancelled, and churns tokenizers.
            self.log(f"torch {self.torch_ver} < 2.6 -> pinning transformers 4.x in requirements")
            pinned, found = [], False
            for l in filtered:
                if re.match(r"^\s*transformers\s*(#.*)?$", l):
                    pinned.append("transformers>=4.45,<5.0")
                    found = True
                else:
                    pinned.append(l)
            if not found:
                pinned.append("transformers>=4.45,<5.0")
            filtered = pinned
        tmp = self.repo_dir / ".requirements.stripped"
        tmp.write_text("\n".join(filtered) + "\n", encoding="utf-8")
        try:
            self._uv_pip("install", "-r", str(tmp))
        finally:
            tmp.unlink(missing_ok=True)

    def _windows_triton(self, py):
        """Only add a missing wheel on the CUDA build reported in #407."""
        rc, output = run_capture([py, "-c", (
            "from importlib.util import find_spec; import torch; "
            "print('present' if find_spec('triton') else "
            "('supported' if torch.cuda.is_available() and "
            "torch.cuda.get_device_capability()[0] >= 8 else 'unsupported'))"
        )])
        status = output.strip().splitlines()[-1] if rc == 0 and output.strip() else ""
        if status == "present":
            self.log("Keeping the existing Triton installation.")
            return
        if (status != "supported" or self.torch_ver != "2.14.1+cu130"
                or self.arch not in ("amd64", "x86_64")):
            self.log("No matching Triton wheel selected for this Windows setup. "
                     "Without Triton, Crowd-v1.7 uses slower PyTorch DeltaNet kernels.", "warn")
            return
        self.log("Installing optional Triton for Windows (CUDA 13.0)...")
        rc = self._uv_pip("install", "--only-binary=:all:", "--no-deps",
                          "triton-windows==3.9.0.post30", check=False)
        if rc != 0:
            self.log("Triton for Windows unavailable. Crowd-v1.7 will use PyTorch DeltaNet.", "warn")

    def _triton_version(self, py: str) -> str:
        """Read triton.__version__ inside the target venv, or empty string."""
        rc, out = run_capture([
            py, "-c",
            "import triton; print('TRITON_VER=' + str(getattr(triton, '__version__', '')))",
        ])
        if rc != 0:
            return ""
        for line in out.splitlines():
            if line.startswith("TRITON_VER="):
                return line.split("=", 1)[1].strip()
        return ""

    def install_extras(self):
        py = str(self.installed_venv_py)
        # Safety net: install_requirements already pins for torch < 2.6, but
        # keep the downgrade here in case requirements.txt changes under us.
        if _torch_below_2_6(self.torch_ver):
            self.log(f"torch {self.torch_ver} < 2.6 → pinning transformers 4.x")
            self._uv_pip("install", "transformers>=4.45,<5.0")
        if self.backend in ("nvidia", "amd", "rocm"):
            self.log("Installing bitsandbytes (8-bit optimizer)...")
            rc = self._uv_pip("install", "bitsandbytes", check=False)
            if rc != 0:
                self.log(
                    "bitsandbytes failed (8-bit Adam unavailable). Client will fall back "
                    "to adamw_fp32 — expect cross-check flags in mixed-optimizer pools.",
                    "warn",
                )
            if self.backend == "nvidia" and self.os_name == "Windows":
                self._windows_triton(py)
            triton_ver = (
                self._triton_version(py)
                if self.backend in ("amd", "rocm") and (self.torch_ver or "").startswith("2.9.")
                else ""
            )
            fla_spec = _fla_core_spec(self.backend, self.torch_ver, triton_ver)
            self.log(f"Installing {fla_spec} (fused Gated DeltaNet kernels)...")
            rc = self._uv_pip("install", fla_spec, check=False)
            if rc != 0:
                self.log(
                    "fla-core failed (fused DeltaNet unavailable). Client will fall back "
                    "to pure-PyTorch DeltaNet.",
                    "warn",
                )

    # ---------- Burn (Flash) ----------
    def _burn_exe_name(self):
        return "crowdgpt-burn.exe" if self.os_name == "Windows" else "crowdgpt-burn"

    def _burn_asset_name(self):
        if self.os_name == "Windows":
            return "crowdgpt-burn-windows-x86_64.exe"
        if self.os_name == "Darwin":
            return "crowdgpt-burn-macos-aarch64" if self.arch in ("arm64", "aarch64") else "crowdgpt-burn-macos-x86_64"
        return "crowdgpt-burn-linux-x86_64"

    def detect_burn_hardware(self):
        self.backend = "burn"
        if self.os_name == "Darwin":
            self.backend = "burn-metal"
            self.wheel_note = "Rust Burn (Metal)"
            return
        if which("nvidia-smi"):
            self.backend = "burn-cuda"
            self.wheel_note = "Rust Burn (CUDA)"
            return
        if self.os_name == "Windows":
            names = self._wmi_gpu_names()
            if any("nvidia" in n.lower() for n in names):
                self.backend = "burn-cuda"
                self.wheel_note = "Rust Burn (CUDA)"
                return
        self.backend = "burn-vulkan"
        self.wheel_note = "Rust Burn (Vulkan, or ROCm in the GUI)"

    def _find_local_burn_bin(self):
        name = self._burn_exe_name()
        env_path = os.environ.get("CROWDGPT_BURN_BIN", "").strip()
        candidates = []
        if env_path:
            candidates.append(Path(env_path))
        candidates.extend([
            self.installed_app_dir / name,
            self.repo_dir / "crowdgpt_burn" / "target" / "release" / name,
            self.repo_dir / "crowdgpt_burn" / "target" / "debug" / name,
            self.repo_dir / name,
            Path(__file__).resolve().parent / name,
        ])
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _burn_download_urls(self):
        urls = []
        override = os.environ.get("CROWDGPT_BURN_URL", "").strip()
        if override:
            urls.append(override)
        urls.append(f"{BURN_DOWNLOAD_URL}/{self._burn_asset_name()}")
        return urls

    def install_burn(self):
        name = self._burn_exe_name()
        dst = self.installed_app_dir / name
        self.installed_app_dir.mkdir(parents=True, exist_ok=True)
        local = self._find_local_burn_bin()
        if local is not None:
            if local.resolve() == dst.resolve():
                self.log(f"Reusing installed Burn trainer: {dst}")
            else:
                self.log(f"Copying local Burn trainer from {local}")
                shutil.copy2(local, dst)
        else:
            urls = self._burn_download_urls()
            last_err = None
            for url in urls:
                try:
                    self.log(f"Downloading Burn trainer from {url}")
                    _download_to_file(url, dst, log=self.log, label="Burn trainer")
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    self.log(f"Burn download failed: {exc}", "warn")
            if last_err is not None:
                raise RuntimeError(
                    "Could not download the Burn trainer. Expected the release asset "
                    f"{self._burn_asset_name()} or a local binary via CROWDGPT_BURN_BIN. "
                    f"Last error: {last_err}"
                )

        if not dst.is_file() or dst.stat().st_size < 1_000_000:
            raise RuntimeError(f"Burn trainer is missing or too small: {dst}")
        if self.os_name != "Windows":
            dst.chmod(0o755)
        rc, out = run_capture([str(dst), "--help"])
        if rc != 0:
            raise RuntimeError(f"Burn trainer does not run on this system:\n{out[:500]}")
        self.log(f"Burn trainer ready: {dst}", "ok")
        self.burn_bin = dst

        self.log("Installing minimal Flash dependencies (requests, tokenizers, huggingface_hub)...")
        self._uv_pip("install", "requests", "tokenizers", "huggingface_hub")
        self.log("Minimal Flash dependencies installed", "ok")

        # crowdgpt-rs, which the client downloads at its first start, trains on NVIDIA with the CUDA 12
        # NVRTC and cuBLAS of this venv. Full and Everything get them with PyTorch.
        if (getattr(self, "mode", None) == "flash" and self.os_name == "Linux"
                and self.arch in ("x86_64", "amd64") and which("nvidia-smi")):
            self.log("Installing the CUDA 12 NVRTC and cuBLAS that crowdgpt-rs trains with (about 600 MB)...")
            rc = self._uv_pip("install", "nvidia-cuda-nvrtc-cu12", "nvidia-cublas-cu12", check=False)
            if rc == 0:
                self.log("CUDA libraries for crowdgpt-rs installed", "ok")
            else:
                self.log("Could not install the CUDA libraries for crowdgpt-rs; the client keeps training with Burn", "warn")

    def install_webview_for_client(self):
        if self.headless:
            self.log("Headless install: skipping GUI backend.", "ok")
            return
        py = str(self.installed_venv_py)

        # Windows: native EdgeChromium via pythonnet (pulled by pywebview).
        if self.os_name == "Windows":
            self.log("Installing pywebview + pythonnet (native WebView2, no Qt)...")
            rc = self._uv_pip("install", "pywebview", "pythonnet", check=False)
            if rc == 0:
                rc2, out = run_capture([py, "-c",
                    "from webview.platforms import edgechromium; print('EDGE_OK')"])
                if rc2 == 0 and "EDGE_OK" in out:
                    self.log("EdgeChromium backend OK (no Qt needed)", "ok")
                    return
                self.log(f"EdgeChromium check failed: {out[:200]}", "warn")
            self.log("Falling back to PyQt6 for Windows...", "warn")
            rc = self._uv_pip("install", "QtPy", "PyQt6", "PyQt6-WebEngine", check=False)
            if rc != 0:
                raise RuntimeError("Could not install any webview backend on Windows")
            return

        # macOS: cocoa backend ships with pywebview; no extra packages.
        if self.os_name == "Darwin":
            rc = self._uv_pip("install", "pywebview", check=False)
            if rc == 0:
                self.log("pywebview cocoa backend is built-in (no Qt needed)", "ok")
            else:
                self.log("pywebview install failed (should already be in requirements)", "warn")
            return

        # Linux: try GTK (system PyGObject) first, then Qt fallback.
        rc, out = run_capture([py, "-c", "from gi.repository import Gtk, WebKit2; print('GTK_OK')"])
        if rc == 0 and "GTK_OK" in out:
            self.log("GTK/WebKit2 bindings already available (system PyGObject)", "ok")
            return

        self.log("Installing Qt backend (PyQt6 + WebEngine)...")
        rc = self._uv_pip("install", "QtPy", "PyQt6", "PyQt6-WebEngine", check=False)
        if rc != 0:
            self.log("PyQt6 failed, trying PyQt5 fallback...", "warn")
            rc = self._uv_pip("install", "QtPy", "PyQt5", "PyQtWebEngine", check=False)
            if rc != 0:
                raise RuntimeError("Could not install any Qt backend")

        rc, out = run_capture([py, "-c", "import webview; print('ok')"])
        if rc != 0:
            self.log(f"pywebview import failed: {out}", "warn")
        else:
            self.log("webview backend OK", "ok")

    # ---------- Integration ----------
    def install_integration(self):
        src = self.repo_dir
        dst = self.installed_app_dir
        self.log(f"Copying app files to {dst}")
        self._copy_tree(src, dst)

        if self.mode == "flash":
            for needed in ("client.py", "client.html"):
                if not (dst / needed).is_file():
                    raise RuntimeError(f"Installed app is missing {needed}")

        src_client = src / "client.py"
        dst_client = dst / "client.py"
        if src_client.exists() and dst_client.exists():
            try:
                if src_client.read_bytes() != dst_client.read_bytes():
                    raise RuntimeError(
                        f"Installed client.py does not match source — copy_tree failed.\n"
                        f"  Source:    {src_client}\n"
                        f"  Installed: {dst_client}"
                    )
            except OSError:
                pass

        if self.os_name == "Darwin":
            self._install_macos_integration()
        elif self.os_name == "Windows":
            self._install_windows_integration()
        else:
            self._install_linux_integration()

    def _copy_tree(self, src, dst):
        excludes = {".git", ".venv", ".installer-venv", "checkpoints",
                    "pending_uploads", "__pycache__", ".installed-version", "logs"}
        for item in src.iterdir():
            if item.name in excludes:
                continue
            target = dst / item.name
            if item.is_dir():
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(item, target,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "target"))
            else:
                shutil.copy2(item, target)

        rc, out = run_capture(["git", "-C", str(src), "log", "-1", "--format=%H|%ci|%s"])
        if rc == 0 and out.strip():
            parts = out.strip().split("|", 2)
            stamp = (f"commit: {parts[0]}\n"
                     f"date:   {parts[1] if len(parts) > 1 else '?'}\n"
                     f"subject:{parts[2] if len(parts) > 2 else '?'}\n")
        else:
            version = ""
            vf = dst / "docs" / "version.txt"
            if vf.is_file():
                lines = vf.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines:
                    version = lines[0].strip()
            stamp = (f"version: {version or 'unknown'}\n"
                     f"source:  {GITHUB_SOURCE_URL}\n"
                     f"date:    {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        stamp += f"mode:   {getattr(self, 'mode', 'full')}\n"
        (dst / ".installed-version").write_text(stamp)

    def _pick_icon_src(self):
        for cand in ("docs/logo-app.svg", "docs/logo-app.png",
                     "docs/logo-black.svg", "docs/logo-white.svg"):
            p = self.installed_app_dir / cand
            if p.exists():
                return p, (cand if "logo-app" in cand else f"monochrome fallback: {cand}")
        return None, ""

    def _install_linux_integration(self):
        bin_dir = Path.home() / ".local" / "bin"
        desktop_dir = Path.home() / ".local" / "share" / "applications"
        icon_dir = Path.home() / ".local" / "share" / "icons" / "hicolor" / "256x256" / "apps"
        icon_scalable = Path.home() / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps"
        for d in (bin_dir, desktop_dir, icon_dir, icon_scalable):
            d.mkdir(parents=True, exist_ok=True)

        launcher = bin_dir / "crowdgpt"
        entry = self._entry_script()
        launcher.write_text(
            f'#!/usr/bin/env bash\nexec "{self.installed_venv_py}" '
            f'"{entry}" "$@"\n'
        )
        launcher.chmod(0o755)

        icon_src, note = self._pick_icon_src()
        if icon_src:
            if icon_src.suffix == ".png":
                shutil.copy2(icon_src, icon_dir / "crowdgpt.png")
                self.log(f"Icon installed: {icon_dir/'crowdgpt.png'} ({note})", "ok")
            else:
                png = icon_dir / "crowdgpt.png"
                rc, _ = run_capture(["rsvg-convert", "-a", "-w", "256", "-h", "256",
                                     str(icon_src), "-o", str(png)])
                if rc == 0 and png.exists():
                    self.log(f"Icon installed (rasterised): {png} ({note})", "ok")
                else:
                    shutil.copy2(icon_src, icon_scalable / "crowdgpt.svg")
                    self.log(f"Icon installed (SVG): {icon_scalable/'crowdgpt.svg'} ({note})", "ok")
        else:
            self.log("No icon found under docs/ — generic icon will be used.", "warn")

        desktop = desktop_dir / "crowdgpt.desktop"
        desktop.write_text(f"""[Desktop Entry]
Version=1.0
Type=Application
Name=CrowdGPT
GenericName=Decentralized AI Training Client
Comment=Contribute GPU cycles to the CrowdGPT network
Exec="{launcher}"
Icon=crowdgpt
Terminal=false
Categories=Science;Network;Utility;
Keywords=AI;ML;Training;Distributed;LLM;
StartupNotify=true
""")
        desktop.chmod(0o755)


        uninstall = bin_dir / "crowdgpt-uninstall"
        # Thin wrapper: the logic lives in <app>/uninstall.py so the removal list is the
        # same list this installer wrote, and so it grows when the layout grows. It calls
        # the system python3 rather than the app venv: the uninstaller deletes that venv,
        # and --keep-data leaves the app directory behind for a later second pass.
        uninstall.write_text(
            "#!/usr/bin/env bash\n"
            "# CrowdGPT uninstaller: crowdgpt-uninstall [--yes|--keep-data|--dry-run]\n"
            f'exec python3 "{self.installed_app_dir}/uninstall.py" "$@"\n'
        )
        uninstall.chmod(0o755)

        for cmd in (["update-desktop-database", str(desktop_dir)],
                    ["gtk-update-icon-cache", "-f", "-t",
                     str(Path.home() / ".local" / "share" / "icons" / "hicolor")]):
            run_capture(cmd)

        self.log(f"Desktop entry: {desktop}", "ok")
        self.log(f"Command: {launcher}", "ok")
        if str(bin_dir) not in os.environ.get("PATH", "").split(":"):
            self.log(f"⚠ {bin_dir} not on PATH — add: export PATH=\"$HOME/.local/bin:$PATH\"", "warn")

    def _install_windows_integration(self):
        """Windows: .pyw launcher + commands on PATH + Start Menu + Desktop shortcut + Add/Remove Programs."""
        app_dir = self.installed_app_dir
        venv_py = self.installed_venv_py
        venv_pyw = venv_py.parent / "pythonw.exe"
        if not venv_pyw.exists():
            venv_pyw = venv_py

        # .pyw launcher: no console window, no cwd dependency
        launcher = app_dir / "CrowdGPT.pyw"
        entry = self._entry_script()
        launcher.write_text(
            "import runpy, sys, os\n"
            f"os.chdir({str(app_dir)!r})\n"
            f"sys.argv = [{str(entry)!r}] + sys.argv[1:]\n"
            f"runpy.run_path({str(entry)!r}, run_name='__main__')\n",
            encoding="utf-8",
        )

        # crowdgpt / crowdgpt-uninstall commands: a bin directory added to the user PATH, so
        # the README's `crowdgpt --headless` etc. work in a new terminal. %~dp0 is the bin
        # directory; the .cmd files stay ASCII whatever the user's profile path contains.
        bin_dir = app_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "crowdgpt.cmd").write_bytes(
            b'@echo off\r\n"%~dp0..\\.venv\\Scripts\\python.exe" "%~dp0..\\'
            + entry.name.encode("ascii") + b'" %*\r\n')
        # --keep-data removes the app venv but keeps this command so a later run can
        # finish the job. Fall back to the interpreter that made the venv (uv's Python
        # outlives it), not py/python on PATH where WindowsApps aliases only open the Store.
        (bin_dir / "crowdgpt-uninstall.cmd").write_bytes(
            b'@echo off\r\n'
            b'if not exist "%~dp0..\\.venv\\Scripts\\python.exe" goto no_venv\r\n'
            b'"%~dp0..\\.venv\\Scripts\\python.exe" "%~dp0..\\uninstall.py" %*\r\n'
            b'exit /b %ERRORLEVEL%\r\n'
            b':no_venv\r\n' +
            f'"{_windows_cmd_path(_windows_base_python(venv_py.parent.parent))}" "%~dp0..\\uninstall.py" %*\r\n'.encode("ascii") +
            b'exit /b %ERRORLEVEL%\r\n')
        try:
            _add_windows_user_path(str(bin_dir))
            self.log(f"Command: crowdgpt  ({bin_dir}; open a new terminal to use it)", "ok")
        except Exception as e:
            self.log(f"Could not add {bin_dir} to the user PATH: {e}. "
                     "Add it manually to use the crowdgpt command.", "warn")

        # Icon for the shortcut. A .lnk can only point at .ico/.exe/.dll (a .png
        # silently falls back to the pythonw.exe icon), and the repo ships no .ico,
        # so write the multi-size icon embedded in client.py to <app>/icon.ico.
        # client.py's _find_best_icon() prefers that file too, so window, taskbar,
        # shortcut and Add/Remove Programs all show the same icon.
        ico_src = self._ensure_windows_ico(app_dir)
        if ico_src is None:
            self.log("No .ico icon available — shortcut will use the default icon.", "warn")

        def _ps_quote(value) -> str:
            return "'" + str(value).replace("'", "''") + "'"

        def _ps_shortcut(path):
            launcher_arg = f'"{launcher}"'
            ps = (
                f"$s = (New-Object -COM WScript.Shell).CreateShortcut({_ps_quote(path)})\n"
                f"$s.TargetPath = {_ps_quote(venv_pyw)}\n"
                f"$s.Arguments = {_ps_quote(launcher_arg)}\n"
                f"$s.WorkingDirectory = {_ps_quote(app_dir)}\n"
                '$s.Description = "CrowdGPT - Decentralized AI Training Client"\n'
                '$s.WindowStyle = 1\n'
            )
            if ico_src:
                ps += f"$s.IconLocation = {_ps_quote(f'{ico_src},0')}\n"
            ps += '$s.Save()\n'
            # client.py calls SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID).
            # Without the same ID on the shortcut Windows can't match the running
            # window to it: the taskbar button gets its own group and pinning it
            # pins pythonw.exe (Python icon / blank icon after relaunch).
            ps += _PS_SET_LNK_APPID + f"[CrowdLnk]::SetAppId({_ps_quote(path)}, {_ps_quote(WINDOWS_APP_ID)})\n"
            return run_capture(["powershell", "-NoProfile", "-ExecutionPolicy",
                                "Bypass", "-Command", ps])

        start_menu = Path(os.environ.get("APPDATA", str(Path.home()))) \
                     / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        start_menu.mkdir(parents=True, exist_ok=True)
        lnk = start_menu / "CrowdGPT.lnk"
        rc, out = _ps_shortcut(lnk)
        if rc == 0 and lnk.exists():
            self.log(f"Start Menu shortcut: {lnk}", "ok")
        else:
            self.log(f"Start Menu shortcut failed: {out[:200]}", "warn")

        desktop_lnk = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop" / "CrowdGPT.lnk"
        try:
            desktop = desktop_lnk.parent
            if desktop.exists():
                desk = desktop_lnk
                rc, _ = _ps_shortcut(desk)
                if desk.exists():
                    self.log(f"Desktop shortcut: {desk}", "ok")
        except Exception:
            pass


        try:
            import winreg
            uninstall_key = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\CrowdGPT"
            uninstaller = app_dir / "uninstall.py"
            quiet = app_dir / "uninstall-quiet.bat"
            # A running interpreter cannot delete its own venv, and the uninstaller
            # deletes that venv, so nothing here may depend on it surviving the run.
            # Use the interpreter that made the venv (pythonw next to it when there is
            # one): uv's Python outlives the venv and works when py/python are not on PATH.
            base_pythonw = _windows_gui_python(_windows_base_python(venv_py.parent.parent))
            quiet.write_bytes(
                b'@echo off\r\n' +
                f'start "" "{_windows_cmd_path(base_pythonw)}" "%~dp0uninstall.py" --yes\r\n'.encode("ascii") +
                b'exit /b\r\n'
            )
            # The Add/Remove entry opens the window without a console via pythonw.
            gui_cmd = f'"{base_pythonw}" "{uninstaller}"'
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, uninstall_key) as k:
                winreg.SetValueEx(k, "DisplayName",     0, winreg.REG_SZ,    "CrowdGPT")
                winreg.SetValueEx(k, "DisplayVersion",  0, winreg.REG_SZ,    "1.0")
                winreg.SetValueEx(k, "Publisher",       0, winreg.REG_SZ,    "CrowdGPT Project")
                winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ,    str(app_dir))
                if ico_src:
                    winreg.SetValueEx(k, "DisplayIcon", 0, winreg.REG_SZ,    str(ico_src))
                winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ,    gui_cmd)
                winreg.SetValueEx(k, "QuietUninstallString", 0, winreg.REG_SZ, str(quiet))
                winreg.SetValueEx(k, "NoModify",        0, winreg.REG_DWORD, 1)
                winreg.SetValueEx(k, "NoRepair",        0, winreg.REG_DWORD, 1)
            self.log("Registered in Add/Remove Programs", "ok")
        except Exception as e:
            self.log(f"Registry entry failed (continuing): {e}", "warn")

        self.log(f"Launch: Start Menu > CrowdGPT, or double-click {launcher}", "ok")

    def _ensure_windows_ico(self, app_dir: Path):
        """Return a persistent .ico inside app_dir, writing client.py's embedded one if needed."""
        for cand in ("icon.ico", "docs/icon.ico", "docs/logo-app.ico"):
            p = app_dir / cand
            if p.is_file() and p.stat().st_size > 0:
                return p
        try:
            data = embedded_ico_bytes(app_dir / "client.py")
            if not data:
                return None
            out = app_dir / "icon.ico"
            out.write_bytes(data)
            self.log(f"Icon written: {out}", "ok")
            return out
        except Exception as e:
            self.log(f"Could not write icon.ico: {e}", "warn")
            return None

    def _make_icns(self, src: Path, icns_out: Path) -> bool:
        if not which("iconutil"):
            self.log("iconutil not found (not macOS?) — skipping icns", "warn")
            return False
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            iconset = Path(tmp) / "crowdgpt.iconset"
            iconset.mkdir()
            sizes = [(16, "icon_16x16.png"), (32, "icon_16x16@2x.png"),
                     (32, "icon_32x32.png"), (64, "icon_32x32@2x.png"),
                     (128, "icon_128x128.png"), (256, "icon_128x128@2x.png"),
                     (256, "icon_256x256.png"), (512, "icon_256x256@2x.png"),
                     (512, "icon_512x512.png"), (1024, "icon_512x512@2x.png")]
            try:
                from PyQt6.QtGui import QPixmap, QPainter
                from PyQt6.QtCore import Qt
                if src.suffix.lower() == ".svg":
                    from PyQt6.QtSvg import QSvgRenderer
                    r = QSvgRenderer(str(src))
                    if not r.isValid():
                        return False
                    for size, name in sizes:
                        pm = QPixmap(size, size)
                        pm.fill(Qt.GlobalColor.transparent)
                        p = QPainter(pm)
                        r.render(p)
                        p.end()
                        pm.save(str(iconset / name), "PNG")
                else:
                    base = QPixmap(str(src))
                    for size, name in sizes:
                        scaled = base.scaled(
                            size, size,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                        scaled.save(str(iconset / name), "PNG")
            except Exception as e:
                self.log(f"icns render failed: {e}", "warn")
                return False
            rc, _ = run_capture(["iconutil", "-c", "icns", str(iconset),
                                 "-o", str(icns_out)])
            return rc == 0 and icns_out.exists()

    def _install_macos_integration(self):
        apps_dir = Path.home() / "Applications"
        apps_dir.mkdir(parents=True, exist_ok=True)
        app_bundle = apps_dir / "CrowdGPT.app"

        bin_dir = Path.home() / ".local" / "bin"
        try:
            bin_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            bin_dir = Path("/usr/local/bin")
        launcher = bin_dir / "crowdgpt"
        entry = self._entry_script()
        script = (f'#!/usr/bin/env bash\nexec "{self.installed_venv_py}" '
                  f'"{entry}" "$@"\n')
        try:
            launcher.write_text(script)
            launcher.chmod(0o755)
        except OSError as exc:
            self.log(f"Cannot write {launcher} ({exc}). Add {bin_dir} to PATH manually.", "warn")

        if app_bundle.exists():
            shutil.rmtree(app_bundle)
        (app_bundle / "Contents" / "MacOS").mkdir(parents=True)
        (app_bundle / "Contents" / "Resources").mkdir(parents=True)

        (app_bundle / "Contents" / "Info.plist").write_text("""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>CrowdGPT</string>
  <key>CFBundleDisplayName</key><string>CrowdGPT</string>
  <key>CFBundleIdentifier</key><string>net.crowdgpt.client</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>launcher</string>
  <key>CFBundleIconFile</key><string>icon.icns</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
""")
        exe = app_bundle / "Contents" / "MacOS" / "launcher"
        exe.write_text(f'#!/usr/bin/env bash\nexec "{self.installed_venv_py}" '
                       f'"{entry}"\n')
        exe.chmod(0o755)

        icon_src, note = self._pick_icon_src()
        if icon_src:
            icns = app_bundle / "Contents" / "Resources" / "icon.icns"
            if self._make_icns(icon_src, icns):
                self.log(f"App icon: icon.icns ({note})", "ok")
            else:
                self.log(f"icns generation failed for {icon_src.name}", "warn")
        else:
            self.log("No icon found under docs/ — .app will use default icon.", "warn")

        # Register with LaunchServices so Spotlight/Launchpad see it immediately
        run_capture([
            "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
            "LaunchServices.framework/Support/lsregister",
            "-f", str(app_bundle),
        ])


        uninstall = bin_dir / "crowdgpt-uninstall"
        try:
            uninstall.write_text(
                "#!/usr/bin/env bash\n"
                "# CrowdGPT uninstaller: crowdgpt-uninstall [--yes|--keep-data|--dry-run]\n"
                f'exec python3 "{self.installed_app_dir}/uninstall.py" "$@"\n')
            uninstall.chmod(0o755)
            self.log(f"Uninstall command: {uninstall}", "ok")
        except OSError as exc:
            self.log(f"Cannot write {uninstall} ({exc})", "warn")

        self.log(f"App bundle: {app_bundle}", "ok")

    def _cache_seneca(self):
        # Use the installed client's exact pin and cache, including on standalone installs.
        runner = self.installed_app_dir / "crowdgpt" / "client" / "app" / "lab_preload.py"
        self.subtitle(self._t("seneca_title"))
        try:
            if not runner.is_file() or not runner.with_name("lab_runner.py").is_file():
                raise FileNotFoundError(runner)
            self.run([str(self.installed_venv_py), "-I", "-B", str(runner), "--cache-only"])
        except (OSError, RuntimeError):
            if self.cancelled:
                raise
            self.log("SENECA launcher unavailable. The client can retry when a test starts.", "warn")
        if self.cancelled:
            raise RuntimeError("Cancelled by user")

    def finalize(self):
        py = str(self.installed_venv_py)
        if self.mode in ("flash", "everything"):
            burn = self.burn_bin or (self.installed_app_dir / self._burn_exe_name())
            if not Path(burn).is_file():
                raise RuntimeError(f"Burn trainer not found at {burn}")
            rc, out = run_capture([str(burn), "--help"])
            if rc != 0:
                raise RuntimeError(f"Burn trainer check failed:\n{out[:500]}")
            for needed in ("client.py", "client.html"):
                if not (self.installed_app_dir / needed).is_file():
                    raise RuntimeError(f"{needed} not installed")
            rc, out = run_capture([py, "-c",
                "import tokenizers, huggingface_hub; "
                "print(f'OK tokenizers={tokenizers.__version__} huggingface_hub={huggingface_hub.__version__}')"
            ])
            if rc != 0:
                raise RuntimeError(f"Flash Python dependencies failed to import:\n{out}")
            self.log(out.strip(), "ok")
            self.log("Burn trainer and GUI dependencies OK", "ok")
            if self.mode == "flash":
                return

        rc, out = run_capture([py, "-c",
            "import torch; import transformers; "
            "assert transformers.utils.is_torch_available(); "
            "print(f'OK torch={torch.__version__} transformers={transformers.__version__}')"
        ])
        if rc != 0:
            raise RuntimeError(
                "torch + transformers don't link. Model loading will fail.\n"
                f"{out}\n"
                f"Fix: \"{py}\" -m pip install 'transformers>=4.45,<5.0'"
            )
        self.log(out.strip(), "ok")

        if self.backend == "rocm":
            rc, out = run_capture([py, "-c",
                "import re, torch\n"
                "assert torch.version.hip, 'torch has no HIP support'\n"
                "assert torch.cuda.is_available(), 'HIP is present but no AMD device is visible'\n"
                "gs = [(i, torch.cuda.get_device_name(i), int(torch.cuda.get_device_properties(i).total_memory))"
                "       for i in range(torch.cuda.device_count())]\n"
                "ds = [g for g in gs if re.search(r'radeon(?:\\s*\\(tm\\)|™)?\\s+(?:rx|(?:ai\\s+)?pro)\\b', g[1], re.I)]\n"
                "assert ds, f'No discrete Radeon RX/PRO visible via HIP (saw: {[g[1] for g in gs]})'\n"
                "g = max(ds, key=lambda v: v[2])\n"
                "torch.cuda.set_device(g[0])\n"
                "x = torch.ones((256, 256), device='cuda:' + str(g[0]))\n"
                "y = x @ x\n"
                "torch.cuda.synchronize(g[0])\n"
                "assert float(y[0, 0].cpu()) == 256.0, 'Wrong matmul result'\n"
                "print(f'ROCm OK: {g[1]} / hip {torch.version.hip}')"
            ])
            if rc != 0:
                raise RuntimeError(f"ROCm final check failed:\n{out}")
            self.log(out.strip(), "ok")


# ============================================================
# Headless
# ============================================================

def _join_worker(api, timeout=5.0):
    worker = getattr(api, "_worker", None)
    if worker is not None and worker.is_alive():
        try:
            worker.join(timeout=timeout)
        except KeyboardInterrupt:
            pass


def _wait_headless(api):
    try:
        while not api.finished and not api.cancelled:
            time.sleep(0.2)
    except KeyboardInterrupt:
        api.cancel_install()
        _join_worker(api)
        return 130
    _join_worker(api)
    return 0 if (getattr(api, "ok", False) and not api.cancelled) else 1


def run_headless(api):
    print("\n=== CrowdGPT installer (text mode) ===\n")
    api.start_install()
    return _wait_headless(api)


# ============================================================
# Windows console visibility
# ============================================================

def _set_windows_console_visible(visible: bool) -> bool:
    """Hide the launching CMD while the GUI is open; return whether it worked.

    The console is restored when the GUI closes, so a terminal from which the
    batch file was launched remains usable. This affects only the console
    window, not the installer process or its GUI.
    """
    if platform.system() != "Windows":
        return False
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if not hwnd:
            return False
        # SW_HIDE=0; SW_RESTORE=9 (also restores a previously minimized window).
        ctypes.windll.user32.ShowWindow(hwnd, 9 if visible else 0)
        return True
    except Exception as e:
        print(f"[installer] Could not change console visibility: {e}", flush=True)
        return False


# ============================================================
# Main
# ============================================================

def main():
    p = argparse.ArgumentParser(description="CrowdGPT GUI installer")
    p.add_argument("--repo-dir", default="",
                   help="Local CrowdGPT checkout; omitted downloads the latest release archive")
    p.add_argument("--backend", default="",
                   choices=["", "nvidia", "amd", "rocm", "intel", "apple", "cpu"])
    p.add_argument("--no-launch", action="store_true")
    p.add_argument("--no-integrate", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--logo", default="", help="Path to full-colour logo (SVG or PNG)")
    p.add_argument("--logo-dark", default="", help="Path to dark-theme logo (optional)")
    p.add_argument("--mode", default="full", choices=["flash", "full", "everything"],
                   help="Install mode for headless use (the GUI asks first)")
    p.add_argument("--lang", default="", choices=[""] + [c for c, _ in INSTALLER_LANG_NAMES],
                   help="Installer language (default: from the system locale)")
    args = p.parse_args()
    lang = args.lang if args.lang in INSTALLER_I18N else _detect_installer_lang()

    repo_dir = args.repo_dir
    standalone = False
    if repo_dir:
        standalone = not (Path(repo_dir) / "client.py").exists()
    else:
        local = Path(__file__).resolve().parent
        if (local / "client.py").exists():
            repo_dir = str(local)
        else:
            repo_dir = str(_source_cache_dir())
            standalone = True

    headless = args.headless
    if not headless:
        _os = platform.system()
        # Windows + macOS always have a GUI available — they do NOT set
        # DISPLAY / WAYLAND_DISPLAY (those are X11/Wayland only).
        has_display = (
            _os in ("Windows", "Darwin")
            or os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
        )
        if not has_display:
            print("[installer] No DISPLAY / WAYLAND_DISPLAY — using headless mode.", flush=True)
            headless = True
        elif webview is None or not _webview_backend_ok():
            print("[installer] No pywebview GUI backend available — using headless mode.", flush=True)
            headless = True

    api = InstallerAPI(
        repo_dir=repo_dir,
        backend_override=args.backend,
        launch=not args.no_launch,
        integrate=not args.no_integrate,
        headless=headless,
        standalone=standalone,
        mode=args.mode,
        lang=lang,
    )

    if headless:
        return run_headless(api)

    logo_light_uri = _logo_data_uri(args.logo) or _svg_data_uri(DEFAULT_LOGO_SVG)
    logo_dark_uri  = _logo_data_uri(args.logo_dark)
    if not args.logo:
        print("[installer] No --logo supplied — using the embedded CrowdGPT logo.", flush=True)

    # Linux/Qt: pre-create QApplication with a crisp icon before pywebview.start().
    # Windows: EdgeChromium ignores icon=, so it is set on the window once it
    # exists (below). macOS: the icon comes from Info.plist.
    win_ico = None
    if platform.system() == "Windows":
        data = embedded_ico_bytes(Path(repo_dir) / "client.py")
        if data:
            fd, win_ico = tempfile.mkstemp(suffix=".ico", prefix="crowdgpt-installer-")
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            import atexit
            atexit.register(lambda p=win_ico: os.path.exists(p) and os.remove(p))
        try:
            # Own taskbar group, so the button shows the window icon, not python.exe's.
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Vxtzq.CrowdGPT.Installer")
        except Exception:
            pass
    if platform.system() == "Linux":
        _icon_src = args.logo or args.logo_dark
        if not _icon_src:
            fd, _icon_src = tempfile.mkstemp(suffix=".svg", prefix="crowdgpt-installer-logo-")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(DEFAULT_LOGO_SVG)
            import atexit
            atexit.register(lambda p=_icon_src: os.path.exists(p) and os.remove(p))
        if _icon_src and os.path.exists(_icon_src):
            _prepare_qt_icon_early(_icon_src)

    window_title = _tr(lang, "title")
    window = webview.create_window(
        title=window_title,
        html=_render_installer_html(logo_light_uri, logo_dark_uri, lang),
        width=620,
        height=550,
        resizable=True,
        js_api=api,
    )
    api._window = window

    def _on_closing():
        if not api.finished:
            api.cancel_install()
        return True

    window.events.closing += _on_closing
    if win_ico:
        threading.Thread(target=_apply_windows_window_icon, args=(window_title, win_ico),
                         daemon=True).start()

    # Hide the console only after the GUI window has been created. Keep the
    # process alive and restore the same console when the user closes the GUI.
    console_hidden = _set_windows_console_visible(False)
    rc = 0
    try:
        webview.start(debug=False, gui=_window_toolkit())
    except Exception as e:
        if console_hidden:
            _set_windows_console_visible(True)
            console_hidden = False
        print(f"\n[installer] GUI failed to start: {e}", file=sys.stderr)
        api.headless = True
        api._window = None
        worker = getattr(api, "_worker", None)
        if api.finished:
            rc = 0 if (getattr(api, "ok", False) and not api.cancelled) else 1
        elif api.cancelled:
            _join_worker(api)
            rc = 1
        elif worker is not None:
            if worker.is_alive():
                print("[installer] Continuing install in headless mode...\n", file=sys.stderr)
                rc = _wait_headless(api)
            else:
                rc = 0 if (getattr(api, "ok", False) and not api.cancelled) else 1
        else:
            print("[installer] Falling back to headless mode...\n", file=sys.stderr)
            rc = run_headless(api)
    finally:
        if console_hidden:
            _set_windows_console_visible(True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
