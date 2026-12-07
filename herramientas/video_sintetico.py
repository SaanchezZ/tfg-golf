"""
Genera un vídeo de prueba a 240 fps con una bola cuya velocidad y ángulo CONOCEMOS.

Sirve para comprobar que el análisis funciona antes de usar vídeos reales: si el cuaderno
no recupera la velocidad y el ángulo de este vídeo, el fallo está en el código y no en la grabación.
Incluye césped con textura, ruido de sensor, desenfoque de movimiento de la bola, un "palo" que
golpea la bola y una mancha oscura que se mueve (como las piernas del jugador) para que el
detector tenga que descartar cosas que no son la bola.

Uso:  python herramientas/video_sintetico.py
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

ANCHO, ALTO, FPS = 1920, 1080, 240
PX_POR_M = 600.0           # escala del plano de la línea de tiro
DIAMETRO_BOLA_M = 0.04267
VELOCIDAD_MS = 50.0        # bola de hierro 7 de un amateur, más o menos
ANGULO_DEG = 18.0
EXPOSICION_S = 1 / 1000    # tiempo de obturación: da la longitud de la estela
IMPACTO = 120              # fotograma del impacto
N_FOTOGRAMAS = 200
BOLA = (700.0, 820.0)      # posición de la bola parada (px)
VARILLA = ((450, 900), (450 + int(1.20 * PX_POR_M), 900))  # varilla de 1,20 m en el suelo


def fondo(semilla=0):
    rng = np.random.default_rng(semilla)
    img = np.zeros((ALTO, ANCHO, 3), np.float32)
    # cielo/red arriba, césped abajo
    img[:500] = (150, 140, 120)
    img[500:] = (60, 120, 70)
    textura = cv2.GaussianBlur(rng.normal(0, 18, (ALTO, ANCHO)).astype(np.float32), (0, 0), 2)
    img += textura[..., None]
    cv2.line(img, VARILLA[0], VARILLA[1], (200, 200, 210), 8)  # varilla clara
    return img


def generar(ruta="videos/prueba_sintetica.mp4"):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    base = fondo()
    d_px = DIAMETRO_BOLA_M * PX_POR_M
    v_px = VELOCIDAD_MS * PX_POR_M / FPS                 # px por fotograma
    vx, vy = v_px * math.cos(math.radians(ANGULO_DEG)), -v_px * math.sin(math.radians(ANGULO_DEG))
    g_px = 9.81 * PX_POR_M / FPS ** 2
    estela = VELOCIDAD_MS * EXPOSICION_S * PX_POR_M

    out = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (ANCHO, ALTO))
    for i in range(N_FOTOGRAMAS):
        img = base.copy()
        # "piernas" del jugador: mancha oscura que se balancea despacio
        px = int(560 + 25 * math.sin(i / 25))
        cv2.rectangle(img, (px - 60, 520), (px + 60, 860), (40, 40, 45), -1)
        # cabeza de palo: llega por un arco, golpea en IMPACTO y sigue más despacio
        dt = i - IMPACTO
        ang = 0.06 * dt if dt < 0 else 0.035 * dt
        cx = BOLA[0] - 45 + 160 * math.sin(ang)
        cy = BOLA[1] + 5 - 160 * (1 - math.cos(ang))
        if abs(dt) < 40:
            cv2.ellipse(img, (int(cx), int(cy)), (38, 14), math.degrees(ang), 0, 360, (90, 90, 95), -1)
        # bola
        if i <= IMPACTO:
            bx, by = BOLA
            cv2.circle(img, (int(bx), int(by)), int(d_px / 2), (235, 235, 235), -1)
        else:
            t = i - IMPACTO
            bx = BOLA[0] + vx * t
            by = BOLA[1] + vy * t + 0.5 * g_px * t ** 2
            ux, uy = vx / v_px, vy / v_px
            p1 = (int(bx - ux * estela / 2), int(by - uy * estela / 2))
            p2 = (int(bx + ux * estela / 2), int(by + uy * estela / 2))
            cv2.line(img, p1, p2, (230, 230, 230), int(d_px), cv2.LINE_AA)
        img += rng.normal(0, 4, img.shape).astype(np.float32)  # ruido de sensor
        out.write(np.clip(img, 0, 255).astype(np.uint8))
    out.release()

    verdad = {
        "ruta": ruta, "fps": FPS, "px_por_m": PX_POR_M, "pos_bola": BOLA,
        "varilla_p1": VARILLA[0], "varilla_p2": VARILLA[1], "varilla_m": 1.20,
        "velocidad_ms": VELOCIDAD_MS, "angulo_deg": ANGULO_DEG, "impacto": IMPACTO,
    }
    with open(Path(ruta).with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(verdad, fh, indent=2)
    return verdad


if __name__ == "__main__":
    print(generar())
