"""Alertes vocales + bip, avec temporisation pour ne pas répéter en boucle.

Version robuste : on n'utilise PLUS pyttsx3 (trop instable).
On passe uniquement par la synthèse vocale du système :
  - Windows  → PowerShell + SAPI (voix française forcée)
  - Linux    → espeak-ng / espeak
  - macOS    → say
"""
import os
import queue
import subprocess
import threading
import time

import config
from alert_network import get_alert_ann

LEVEL_RANK = {"danger": 0, "warning": 1, "info": 2}
DIRECTION_FR = {"left": "à gauche", "center": "devant vous", "right": "à droite"}


def beep():
    try:
        if os.name == "nt":
            import winsound
            winsound.Beep(1100, 180)
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass


def _speak_system(text: str) -> bool:
    """Fait parler le système EN FRANÇAIS. Retourne True si ça a fonctionné."""
    text = text.strip()
    if not text:
        return False

    try:
        if os.name == "nt":  # ---------- Windows ----------
            # Force une voix française (Hortense, Julie, Paul, etc.)
            safe = text.replace('"', "'").replace("\n", " ")
            ps = f'''
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = 0
$s.Volume = 100

# Cherche une voix française
$voixFr = $s.GetInstalledVoices() | Where-Object {{
    $_.VoiceInfo.Culture.Name -like "fr*" -or
    $_.VoiceInfo.Name -match "Hortense|Julie|Paul|French|Français|Francais"
}} | Select-Object -First 1

if ($voixFr) {{
    $s.SelectVoice($voixFr.VoiceInfo.Name)
    Write-Host "Voix FR utilisée :" $voixFr.VoiceInfo.Name
}} else {{
    Write-Host "Aucune voix française trouvée, voix par défaut utilisée"
}}

$s.Speak("{safe}")
'''
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=25,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
            )
            # Affiche quelle voix a été choisie
            out = (r.stdout or b"").decode("utf-8", errors="ignore").strip()
            if out:
                print(f"[voix] {out}")
            if r.returncode == 0:
                return True
            err = (r.stderr or b"").decode("utf-8", errors="ignore").strip()
            if err:
                print(f"[voix] PowerShell erreur : {err}")
            return False

        else:  # ---------- Linux / macOS ----------
            candidates = [
                ["espeak-ng", "-v", "fr", "-s", "150", "-a", "200", text],
                ["espeak", "-v", "fr", "-s", "150", "-a", "200", text],
                ["spd-say", "-l", "fr", "-r", "0", text],
                ["say", "-v", "Amelie", "-r", "180", text],   # macOS
                ["say", "-v", "Thomas", text],
                ["say", text],
            ]
            for cmd in candidates:
                try:
                    subprocess.run(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                        check=True
                    )
                    return True
                except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    continue
            print("[voix] Aucune commande TTS française trouvée (installe espeak-ng)")
            return False

    except Exception as e:
        print(f"[voix] Erreur système : {e}")
        return False


class Speaker:
    """Lit les messages dans un thread séparé pour ne jamais bloquer la vidéo."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.q = queue.Queue(maxsize=5)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        if enabled:
            print("[voix] Moteur système prêt (voix française forcée)")

    def say(self, text, urgent=False):
        if not self.enabled:
            print(f"[ALERTE muette] {text}")
            return
        if urgent:
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
        try:
            self.q.put_nowait((text, urgent))
        except queue.Full:
            pass

    def _worker(self):
        while True:
            try:
                text, urgent = self.q.get(timeout=0.5)
            except queue.Empty:
                continue

            print(f"[ALERTE] {text}")
            if urgent:
                beep()

            ok = _speak_system(text)
            if not ok:
                print("[voix] ÉCHEC : la voix n'a pas pu être lue")


def build_message(det):
    """Construit le message vocal en tenant compte de la fiabilité de la distance."""
    name = config.LABELS_FR.get(det.label.lower(), det.label.replace("_", " "))
    where = DIRECTION_FR.get(det.direction, "devant vous")

    if det.dist is None or not getattr(det, "reliable", True):
        if det.level == "danger":
            return f"Attention, {name} très proche, {where}"
        if det.level == "warning":
            return f"{name} proche, {where}"
        return f"{name} détecté, {where}"

    d = f"{det.dist:.1f}".replace(".", ",")
    unit = "mètre" if det.dist < 2 else "mètres"

    if det.level == "danger":
        return f"Attention ! {name} à {d} {unit}, {where}"
    if det.level == "warning":
        return f"{name} à {d} {unit}, {where}"
    return f"{name} au loin, environ {d} {unit}, {where}"


class AlertManager:
    def __init__(self, speaker):
        self.speaker = speaker
        self.last_by_key = {}
        self.last_spoken = 0.0
        self.ann = get_alert_ann()

    def update(self, detections):
        now = time.time()
        if now - self.last_spoken < config.MIN_GAP_BETWEEN_MESSAGES:
            return

        cands = [d for d in detections if d.level in LEVEL_RANK and d.real is not False]
        if not cands:
            return

        ranked = self.ann.rank(cands)

        for d in ranked:
            key = (d.label, d.direction, d.level)
            cooldown = config.COOLDOWN_URGENT if d.level == "danger" else config.COOLDOWN_NORMAL
            if now - self.last_by_key.get(key, 0.0) >= cooldown:
                self.speaker.say(build_message(d), urgent=(d.level == "danger"))
                self.last_by_key[key] = now
                self.last_spoken = now
                return



                