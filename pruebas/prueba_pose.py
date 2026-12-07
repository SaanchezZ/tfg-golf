"""
Prueba 1 — Pose del swing: MediaPipe (BlazePose full) frente a YOLO11-pose (n y s).

Sobre un vídeo real de swing (test_video.mp4 del repositorio GolfDB, 30 fps) mide, para cada modelo:
  - % de fotogramas con persona detectada
  - confianza media de las muñecas (lo que más rápido se mueve)
  - "temblor": cambio brusco de posición entre fotogramas (2ª diferencia), normalizado por la altura del cuerpo
  - tiempo por fotograma en CPU
  - fotograma del "arriba" (manos más altas) y del impacto estimado (manos más bajas tras el arriba)
Guarda CSV por modelo, un resumen JSON y una figura con los esqueletos de 4 momentos del swing.

Uso: python prueba_pose.py <video> <carpeta_salida> <carpeta_pesos>
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VIDEO, SALIDA, PESOS = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
SALIDA.mkdir(parents=True, exist_ok=True)

# Mismos 13 puntos en los dos formatos (orden COCO-17 sin orejas/ojos excepto nariz)
NOMBRES = ["nariz", "hombro_i", "hombro_d", "codo_i", "codo_d", "muneca_i", "muneca_d",
           "cadera_i", "cadera_d", "rodilla_i", "rodilla_d", "tobillo_i", "tobillo_d"]
IDX_COCO = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
IDX_MP = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
ARISTAS = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12)]


def leer_video(ruta):
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def correr_mediapipe(frames):
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                  smooth_landmarks=True, min_detection_confidence=0.5)
    h, w = frames[0].shape[:2]
    pts, conf, tiempos = [], [], []
    for f in frames:
        t0 = time.perf_counter()
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        tiempos.append(time.perf_counter() - t0)
        if r.pose_landmarks:
            lm = r.pose_landmarks.landmark
            pts.append([(lm[i].x * w, lm[i].y * h) for i in IDX_MP])
            conf.append([lm[i].visibility for i in IDX_MP])
        else:
            pts.append([(np.nan, np.nan)] * 13)
            conf.append([np.nan] * 13)
    return np.array(pts), np.array(conf), np.array(tiempos)


def correr_yolo(frames, pesos):
    from ultralytics import YOLO
    modelo = YOLO(str(pesos))
    modelo.predict(frames[0], verbose=False)  # calentamiento
    pts, conf, tiempos = [], [], []
    for f in frames:
        t0 = time.perf_counter()
        r = modelo.predict(f, verbose=False, conf=0.25)[0]
        tiempos.append(time.perf_counter() - t0)
        if r.keypoints is not None and len(r.boxes) > 0:
            k = int(np.argmax(r.boxes.conf.cpu().numpy()))  # persona más segura
            xy = r.keypoints.xy[k].cpu().numpy()
            c = r.keypoints.conf[k].cpu().numpy()
            pts.append([tuple(xy[i]) for i in IDX_COCO])
            conf.append([float(c[i]) for i in IDX_COCO])
        else:
            pts.append([(np.nan, np.nan)] * 13)
            conf.append([np.nan] * 13)
    return np.array(pts), np.array(conf), np.array(tiempos)


def eventos(pts, alto):
    """Eventos del swing a partir de la altura media de las muñecas (y crece hacia abajo).
    inicio = las manos suben >5 % de la altura del cuerpo sobre la preparación;
    arriba = primer máximo de altura de las manos antes de que vuelvan a bajar a la zona de la bola;
    impacto = manos más bajas en esa vuelta; final = manos más altas después del impacto."""
    y = np.nanmean(pts[:, 5:7, 1], axis=1)
    base = np.nanmedian(y[:30])
    sube = np.where(base - y > 0.05 * alto)[0]
    if not len(sube):
        return {"inicio": None, "arriba": None, "impacto": None, "final": None}
    inicio = int(sube[0])
    # vuelta a la zona de la bola: primer fotograma tras el inicio en que las manos están a <10 % de la base
    vuelta = np.where((np.arange(len(y)) > inicio + 5) & (y > base - 0.10 * alto))[0]
    fin_bajada = int(vuelta[0]) if len(vuelta) else len(y) - 1
    arriba = inicio + int(np.nanargmin(y[inicio:fin_bajada]))
    # impacto: manos más bajas en el tramo en que siguen cerca de la zona de la bola
    tramo = fin_bajada
    while tramo + 1 < len(y) and y[tramo + 1] > base - 0.10 * alto:
        tramo += 1
    impacto = fin_bajada + int(np.nanargmax(y[fin_bajada:tramo + 1]))
    final = impacto + int(np.nanargmin(y[impacto:]))
    return {"inicio": inicio, "arriba": arriba, "impacto": impacto, "final": final}


def acuerdo(pa, pb, alto, tramos):
    """Distancia media entre los puntos de dos modelos, en % de la altura del cuerpo, por fase."""
    d = np.linalg.norm(pa - pb, axis=2) / alto * 100  # (n, 13)
    out = {}
    for fase, (a, b) in tramos.items():
        out[fase] = {"cuerpo": round(float(np.nanmean(d[a:b][:, [0, 1, 2, 7, 8]])), 2),
                     "munecas": round(float(np.nanmean(d[a:b][:, [5, 6]])), 2)}
    return out


def metricas(pts, conf, tiempos, fps):
    det = ~np.isnan(pts[:, 0, 0])
    # altura del cuerpo: nariz -> media de tobillos (mediana en el vídeo)
    alto = np.nanmedian(np.abs(pts[:, 0, 1] - np.nanmean(pts[:, 11:13, 1], axis=1)))
    # temblor: 2ª diferencia de la posición, en % de la altura del cuerpo
    acc = np.linalg.norm(pts[2:] - 2 * pts[1:-1] + pts[:-2], axis=2)  # (n-2, 13)
    temblor_cuerpo = np.nanmedian(acc[:, [0, 1, 2, 7, 8]]) / alto * 100   # nariz, hombros, caderas
    temblor_munecas = np.nanmedian(acc[:, [5, 6]]) / alto * 100
    ev = eventos(pts, alto)
    inicio, arriba, impacto = ev["inicio"], ev["arriba"], ev["impacto"]
    return {
        "fotogramas": int(len(pts)),
        "deteccion_pct": round(100 * det.mean(), 1),
        "confianza_munecas": round(float(np.nanmean(conf[:, 5:7])), 3),
        "confianza_media": round(float(np.nanmean(conf)), 3),
        "temblor_cuerpo_pct_altura": round(float(temblor_cuerpo), 2),
        "temblor_munecas_pct_altura": round(float(temblor_munecas), 2),
        "ms_por_fotograma": round(1000 * float(np.median(tiempos)), 1),
        "fotograma_inicio_subida": inicio,
        "fotograma_arriba": arriba,
        "fotograma_impacto": impacto,
        "fotograma_final": ev["final"],
        "alto_cuerpo_px": round(float(alto), 1),
        "tempo_subida_bajada": round((arriba - inicio) / (impacto - arriba), 2) if inicio is not None and impacto and impacto > arriba else None,
    }


def dibujar(frames, resultados, momentos, ruta):
    """Rejilla: filas = modelos, columnas = momentos. Fondo oscurecido para que se vea el esqueleto."""
    colores = {"MediaPipe": (80, 200, 255), "YOLO11n-pose": (120, 255, 120), "YOLO11s-pose": (255, 150, 90)}
    filas = []
    for nombre, (pts, _, _) in resultados.items():
        celdas = []
        for etiqueta, i in momentos:
            img = (frames[i] * 0.45).astype(np.uint8)
            p = pts[i]
            for a, b in ARISTAS:
                if not np.isnan(p[a]).any() and not np.isnan(p[b]).any():
                    cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[b])), colores[nombre], 3, cv2.LINE_AA)
            for q in p:
                if not np.isnan(q).any():
                    cv2.circle(img, tuple(map(int, q)), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(img, f"{nombre} - {etiqueta} (f{i})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            celdas.append(img)
        filas.append(np.hstack(celdas))
    cv2.imwrite(str(ruta), np.vstack(filas))


frames, fps = leer_video(VIDEO)
print(f"{len(frames)} fotogramas a {fps:.2f} fps, {frames[0].shape[1]}x{frames[0].shape[0]}")
resultados = {
    "MediaPipe": correr_mediapipe(frames),
    "YOLO11n-pose": correr_yolo(frames, PESOS / "yolo11n-pose.pt"),
    "YOLO11s-pose": correr_yolo(frames, PESOS / "yolo11s-pose.pt"),
}
resumen = {}
for nombre, (pts, conf, tiempos) in resultados.items():
    resumen[nombre] = metricas(pts, conf, tiempos, fps)
    filas = [{"fotograma": i, **{f"{n}_{e}": pts[i, j, k] for j, n in enumerate(NOMBRES) for k, e in enumerate("xy")}}
             for i in range(len(pts))]
    import csv
    with open(SALIDA / f"pose_{nombre}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=filas[0].keys())
        w.writeheader()
        w.writerows(filas)
print(json.dumps(resumen, indent=2, ensure_ascii=False))
json.dump({"video": VIDEO, "fps": fps, "resumen": resumen}, open(SALIDA / "resumen_pose.json", "w"), indent=2, ensure_ascii=False)

ref = resumen["MediaPipe"]
i0, i1, i2, i3, i4 = 0, ref["fotograma_inicio_subida"], ref["fotograma_arriba"], ref["fotograma_impacto"], ref["fotograma_final"]
tramos = {"preparacion": (i0, i1), "subida": (i1, i2), "bajada": (i2, i3 + 1), "terminacion": (i3 + 1, i4 + 1)}
alto = ref["alto_cuerpo_px"]
pm = resultados["MediaPipe"][0]
comparacion = {"tramos": {k: list(v) for k, v in tramos.items()},
               "MediaPipe_vs_YOLO11n": acuerdo(pm, resultados["YOLO11n-pose"][0], alto, tramos),
               "MediaPipe_vs_YOLO11s": acuerdo(pm, resultados["YOLO11s-pose"][0], alto, tramos),
               "YOLO11n_vs_YOLO11s": acuerdo(resultados["YOLO11n-pose"][0], resultados["YOLO11s-pose"][0], alto, tramos)}
print(json.dumps(comparacion, indent=2, ensure_ascii=False))
json.dump(comparacion, open(SALIDA / "acuerdo_modelos.json", "w"), indent=2, ensure_ascii=False)
momentos = [("preparacion", 40), ("arriba", i2), ("bajada", (i2 + i3) // 2), ("impacto", i3), ("final", i4)]
dibujar(frames, resultados, momentos, SALIDA / "comparativa_pose.png")
print("Figura:", SALIDA / "comparativa_pose.png")
