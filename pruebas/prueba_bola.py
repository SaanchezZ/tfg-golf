"""
Prueba 2 — Bola.
 (a) Método clásico del prototipo (golf_cv.py) sobre vídeos sintéticos con velocidad y ángulo conocidos,
     simulando 240/120/60/30 fps (1 de cada 1/2/4/8 fotogramas). Mide error y tiempo.
 (b) YOLO11 genérico (COCO, clase 32 = "sports ball") sin reentrenar: ¿ve la bola parada y en vuelo?
     - sobre el vídeo sintético (bola de ~26 px parada; estela en vuelo)
     - sobre el vídeo real de GolfDB (bola parada de ~5 px antes del impacto)

Uso: python prueba_bola.py <carpeta_prototipo> <video_golfdb> <carpeta_salida> <carpeta_pesos> [solo_clasico|solo_yolo]
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROTO, GOLFDB, SALIDA, PESOS = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
MODO = sys.argv[5] if len(sys.argv) > 5 else "todo"
SALIDA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROTO))
sys.path.insert(0, str(PROTO / "herramientas"))
import video_sintetico as vs  # noqa: E402

CASOS = [(35.0, 28.0), (50.0, 18.0), (70.0, 12.0)]  # (m/s, grados): wedge/hierro corto, hierro 7, driver


def generar_caso(v, a):
    vs.VELOCIDAD_MS, vs.ANGULO_DEG = v, a
    ruta = str(SALIDA / f"sintetico_{int(v)}ms_{int(a)}g.mp4")
    return vs.generar(ruta)


def clasico():
    import golf_cv as g
    filas = []
    for v, a in CASOS:
        verdad = generar_caso(v, a)
        px_m = g.calibrar(verdad["varilla_p1"], verdad["varilla_p2"], verdad["varilla_m"])
        d_px = vs.DIAMETRO_BOLA_M * px_m
        for paso in [1, 2, 4, 8]:
            t0 = time.perf_counter()
            r, pts = g.analizar_bola(verdad["ruta"], verdad["impacto"], tuple(verdad["pos_bola"]), d_px, px_m,
                                     verdad["fps"], vs.ANCHO, vs.ALTO, sentido="derecha", paso=paso)
            dt = time.perf_counter() - t0
            filas.append({
                "velocidad_real_ms": v, "angulo_real_deg": a, "fps_equivalentes": 240 // paso,
                "fotogramas_con_bola": r["n_fotogramas_con_bola"] if r else 0,
                "velocidad_ms": r["velocidad_ms"] if r else None,
                "angulo_deg": r["angulo_salida_deg"] if r else None,
                "error_velocidad_pct": round(100 * abs(r["velocidad_ms"] - v) / v, 2) if r else None,
                "error_angulo_deg": round(abs(r["angulo_salida_deg"] - a), 2) if r else None,
                "segundos": round(dt, 2),
            })
            print(filas[-1])
    json.dump(filas, open(SALIDA / "clasico_fps.json", "w"), indent=2)


def leer(ruta, indices):
    cap = cv2.VideoCapture(ruta)
    out, i = {}, 0
    while True:
        ok, f = cap.read()
        if not ok or i > max(indices):
            break
        if i in indices:
            out[i] = f
        i += 1
    cap.release()
    return out


def yolo():
    from ultralytics import YOLO
    resultados = {}
    # posiciones verdaderas
    verdad = generar_caso(50.0, 18.0)
    vx = 50 * vs.PX_POR_M / 240 * math.cos(math.radians(18))
    vy = -50 * vs.PX_POR_M / 240 * math.sin(math.radians(18))
    g_px = 9.81 * vs.PX_POR_M / 240 ** 2

    def pos_sint(i):
        if i <= vs.IMPACTO:
            return vs.BOLA
        t = i - vs.IMPACTO
        return (vs.BOLA[0] + vx * t, vs.BOLA[1] + vy * t + 0.5 * g_px * t ** 2)

    sint_parada = list(range(60, 120, 6))
    sint_vuelo = list(range(122, 150, 2))
    fr_sint = leer(verdad["ruta"], set(sint_parada + sint_vuelo))
    real = list(range(40, 140, 4))
    fr_real = leer(GOLFDB, set(real))
    # posición de la bola parada en el vídeo de GolfDB: la busco como el punto blanco pequeño más brillante
    # en la zona de los pies (comprobado a ojo en la hoja de contactos)
    f0 = cv2.cvtColor(fr_real[40], cv2.COLOR_BGR2GRAY)
    zona = f0[400:480, 280:354]
    yb, xb = np.unravel_index(np.argmax(cv2.GaussianBlur(zona, (3, 3), 0)), zona.shape)
    bola_real = (280 + xb, 400 + yb)
    print("Bola GolfDB (px):", bola_real)

    for nombre in ["yolo11n", "yolo11s"]:
        m = YOLO(str(PESOS / f"{nombre}.pt"))
        for imgsz in [640, 1280]:
            clave = f"{nombre}@{imgsz}"
            res = {}
            for etiqueta, frames, verdad_f, radio in [
                ("sintetico_parada", {i: fr_sint[i] for i in sint_parada}, lambda i: vs.BOLA, 30),
                ("sintetico_vuelo", {i: fr_sint[i] for i in sint_vuelo}, pos_sint, 40),
                ("golfdb_parada", {i: fr_real[i] for i in real}, lambda i: bola_real, 12),
            ]:
                aciertos, falsos, confs = 0, 0, []
                for i, f in frames.items():
                    r = m.predict(f, verbose=False, conf=0.05, classes=[32], imgsz=imgsz)[0]
                    bx, by = verdad_f(i)
                    hit = False
                    for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                        if math.hypot(cx - bx, cy - by) < radio:
                            hit = True
                            confs.append(float(c))
                        else:
                            falsos += 1
                    aciertos += hit
                res[etiqueta] = {"fotogramas": len(frames), "con_bola_detectada": aciertos,
                                 "deteccion_pct": round(100 * aciertos / len(frames), 1),
                                 "falsos_positivos": falsos,
                                 "confianza_media": round(float(np.mean(confs)), 3) if confs else None}
            resultados[clave] = res
            print(clave, json.dumps(res))
    json.dump({"bola_golfdb_px": [int(bola_real[0]), int(bola_real[1])], "resultados": resultados},
              open(SALIDA / "yolo_bola.json", "w"), indent=2)
    # recorte ampliado de la bola en ambos vídeos para la memoria
    bx, by = int(vs.BOLA[0]), int(vs.BOLA[1])
    rec_s = fr_sint[90][by - 60:by + 60, bx - 60:bx + 60]
    rec_r = fr_real[80][bola_real[1] - 20:bola_real[1] + 20, bola_real[0] - 20:bola_real[0] + 20]
    cv2.imwrite(str(SALIDA / "recorte_bola_sintetica.png"), cv2.resize(rec_s, (240, 240), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(str(SALIDA / "recorte_bola_golfdb.png"), cv2.resize(rec_r, (240, 240), interpolation=cv2.INTER_NEAREST))


if MODO in ("todo", "solo_clasico"):
    clasico()
if MODO in ("todo", "solo_yolo"):
    yolo()
