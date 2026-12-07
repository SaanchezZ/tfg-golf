"""
analizar_golpe.py — Análisis automático de un golpe real grabado a cámara lenta con el iPhone (vista de cara).

Qué hace, en orden:
  1. Lee el vídeo aplicando la rotación que guarda el iPhone en los metadatos (OpenCV no la aplica sola).
  2. Localiza la bola en reposo (bola amarilla de campo de prácticas) y saca la escala m/píxel
     a partir de su diámetro reglamentario (42,67 mm).
  3. Detecta el impacto: el primer fotograma en que la bola ya no está en su sitio.
  4. Sigue la bola en vuelo y calcula velocidad y ángulo de salida (en el plano de la imagen).
  5. Estima la pose con MediaPipe en cada fotograma y saca los momentos del swing
     (inicio de la subida, arriba, impacto) y el tempo.
  6. Guarda un resumen JSON, la pose en CSV y dos figuras (con otras personas difuminadas).

Ojo con los fps: el archivo que exporta el iPhone se reproduce a 24 fps, pero la captura fue a 240 fps
(cámara lenta). Los tiempos y velocidades se calculan con los fps REALES de captura (--fps).

Uso:
  python analizar_golpe.py <video> <carpeta_salida> [--fps 240] [--pesos-personas modelos/yolo11n.pt]
                           [--difuminar x0,y0,x1,y1]

En las figuras se difumina a cualquier otra persona que aparezca (detectada con YOLO) y, si se indica,
una zona fija de la imagen.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

DIAMETRO_BOLA_M = 0.04267

# Bola amarilla en HSV de OpenCV (H de 0 a 180). Umbrales ajustados con el primer vídeo real:
# el naranja de las marcas de la alfombra queda por debajo de H=24 y la hierba al sol tiene menos saturación y brillo.
AMARILLO_BAJO = (24, 150, 190)
AMARILLO_ALTO = (36, 255, 255)

# Puntos de MediaPipe (BlazePose, 33 puntos) que se guardan
PUNTOS = {"nariz": 0, "hombro_i": 11, "hombro_d": 12, "codo_i": 13, "codo_d": 14, "muneca_i": 15,
          "muneca_d": 16, "cadera_i": 23, "cadera_d": 24, "rodilla_i": 25, "rodilla_d": 26,
          "tobillo_i": 27, "tobillo_d": 28}
ARISTAS = [("hombro_i", "hombro_d"), ("hombro_i", "codo_i"), ("codo_i", "muneca_i"), ("hombro_d", "codo_d"),
           ("codo_d", "muneca_d"), ("hombro_i", "cadera_i"), ("hombro_d", "cadera_d"), ("cadera_i", "cadera_d"),
           ("cadera_i", "rodilla_i"), ("rodilla_i", "tobillo_i"), ("cadera_d", "rodilla_d"), ("rodilla_d", "tobillo_d")]


# ---------------------------------------------------------------- 1. lectura
def leer_video(ruta: str) -> list[np.ndarray]:
    """Devuelve todos los fotogramas ya girados según el metadato de rotación del iPhone."""
    cap = cv2.VideoCapture(ruta)
    giro = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    rotar = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(giro)
    fotogramas = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fotogramas.append(cv2.rotate(f, rotar) if rotar is not None else f)
    cap.release()
    return fotogramas


# ---------------------------------------------------------------- 2-4. bola
def manchas_amarillas(f: np.ndarray, zona=None) -> list[tuple[float, float, float, float]]:
    """Manchas amarillas más o menos redondas: lista de (x, y, diámetro_px, redondez) en coordenadas de la imagen."""
    x0, y0 = 0, 0
    if zona is not None:
        x0, y0, x1, y1 = zona
        f = f[y0:y1, x0:x1]
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv, AMARILLO_BAJO, AMARILLO_ALTO)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    salida = []
    for c in contornos:
        area = cv2.contourArea(c)
        if area < 60:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        redondez = area / (math.pi * r * r)  # 1 = círculo perfecto
        salida.append((cx + x0, cy + y0, 2 * r, redondez))
    return salida


def bola_en_reposo(fotogramas: list[np.ndarray], n: int = 30) -> tuple[float, float, float]:
    """Busca en los primeros fotogramas la mancha amarilla redonda que no se mueve, en la mitad inferior."""
    alto = fotogramas[0].shape[0]
    candidatas = []
    for f in fotogramas[:n]:
        for x, y, d, red in manchas_amarillas(f):
            if y > alto * 0.5 and red > 0.55 and 15 < d < 120:
                candidatas.append((round(x / 10), round(y / 10), x, y, d))
    if not candidatas:
        raise RuntimeError("No encuentro la bola en reposo")
    # la posición que más se repite es la bola (lo demás son reflejos o marcas que aparecen y desaparecen)
    claves = [(a, b) for a, b, *_ in candidatas]
    mejor = max(set(claves), key=claves.count)
    sel = np.array([(x, y, d) for a, b, x, y, d in candidatas if (a, b) == mejor])
    return float(np.median(sel[:, 0])), float(np.median(sel[:, 1])), float(np.median(sel[:, 2]))


def fotograma_impacto(fotogramas, bola, desde: int = 0) -> int:
    """Primer fotograma en que ya no hay bola amarilla en su sitio (tras 3 fotogramas seguidos sin ella)."""
    bx, by, d = bola
    zona = (int(bx - d), int(by - d), int(bx + d), int(by + d))
    seguidos = 0
    for i in range(desde, len(fotogramas)):
        hay = any(math.hypot(x - bx, y - by) < d * 0.35 and red > 0.5
                  for x, y, _, red in manchas_amarillas(fotogramas[i], zona))
        seguidos = 0 if hay else seguidos + 1
        if seguidos == 3:
            return i - 2
    raise RuntimeError("La bola no se mueve en todo el vídeo")


def seguir_bola(fotogramas, bola, impacto: int, max_fotogramas: int = 40):
    """Posiciones (fotograma, x, y) de la bola en vuelo después del impacto.

    En cada fotograma se busca la mancha amarilla redonda más cercana a la posición prevista
    (última posición + velocidad por fotograma × fotogramas transcurridos)."""
    bx, by, d = bola
    alto, ancho = fotogramas[0].shape[:2]
    puntos = [(impacto - 1, bx, by)]
    vx, vy = None, None  # px por fotograma; desconocida hasta tener dos posiciones
    for i in range(impacto, min(len(fotogramas), impacto + max_fotogramas)):
        j, px, py = puntos[-1]
        salto = i - j
        if vx is None:
            prev_x, prev_y, radio = px, py, 10 * d  # primera detección: la bola puede haber salido rápido
        else:
            prev_x, prev_y = px + vx * salto, py + vy * salto
            radio = max(2 * d, 0.5 * math.hypot(vx, vy) * salto)
        cand = [(math.hypot(x - prev_x, y - prev_y), x, y) for x, y, dd, red in manchas_amarillas(fotogramas[i])
                if red > 0.3 and 0.5 * d < dd < 2.0 * d and math.hypot(x - prev_x, y - prev_y) < radio
                and math.hypot(x - bx, y - by) > d * 0.5]  # que no sea el sitio donde estaba la bola
        if not cand:
            if len(puntos) > 3 and salto > 2:
                break  # la bola ha salido del encuadre
            continue
        _, x, y = min(cand)
        if len(puntos) >= 2:  # con el primer punto en vuelo aún no sé si el impacto fue justo en el fotograma anterior
            vx, vy = (x - px) / salto, (y - py) / salto
        puntos.append((i, x, y))
        if len(puntos) == 3 and vx is None:
            vx, vy = (x - puntos[1][1]) / (i - puntos[1][0]), (y - puntos[1][2]) / (i - puntos[1][0])
    return puntos[1:]


def velocidad_y_angulo(puntos, escala_m_px: float, fps: float):
    """Ajuste por mínimos cuadrados: x(t) recta, y(t) recta (en unos pocos fotogramas la gravedad apenas se nota)."""
    if len(puntos) < 2:
        return None
    t = np.array([p[0] for p in puntos], dtype=float) / fps
    x = np.array([p[1] for p in puntos]) * escala_m_px
    y = -np.array([p[2] for p in puntos]) * escala_m_px  # en la imagen y crece hacia abajo
    vx = np.polyfit(t, x, 1)[0]
    vy = np.polyfit(t, y, 1)[0]
    return {"velocidad_ms": float(math.hypot(vx, vy)), "velocidad_kmh": float(math.hypot(vx, vy) * 3.6),
            "angulo_salida_grados": float(math.degrees(math.atan2(vy, abs(vx)))),
            "sentido": "hacia la derecha de la imagen" if vx > 0 else "hacia la izquierda de la imagen",
            "fotogramas_usados": len(puntos)}


def experimento_fps(puntos, escala_m_px: float, fps: float):
    """Simula grabar a menos fps quedándose con 1 de cada k fotogramas (todas las fases posibles).

    Para cada fps dice cuántas posiciones de la bola quedarían y qué velocidad y ángulo saldrían.
    Con menos de 2 posiciones no se puede medir."""
    salida = {}
    for k in (1, 2, 4, 8):
        casos = []
        for fase in range(k):
            sub = [p for p in puntos if (p[0] - puntos[0][0]) % k == fase]
            v = velocidad_y_angulo(sub, escala_m_px, fps) if len(sub) >= 2 else None
            casos.append({"posiciones": len(sub),
                          "velocidad_ms": round(v["velocidad_ms"], 1) if v else None,
                          "angulo_grados": round(v["angulo_salida_grados"], 1) if v else None})
        salida[f"{fps / k:g} fps"] = casos
    return salida


# ---------------------------------------------------------------- 5. pose
def pose_mediapipe(fotogramas, ancho_proceso: int = 960):
    """Pose en cada fotograma. Devuelve una lista de diccionarios {punto: (x, y, visibilidad)} o None."""
    import mediapipe as mp
    alto, ancho = fotogramas[0].shape[:2]
    esc = ancho_proceso / ancho
    resultado = []
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True) as pose:
        for f in fotogramas:
            peq = cv2.resize(f, (ancho_proceso, int(alto * esc)))
            r = pose.process(cv2.cvtColor(peq, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks is None:
                resultado.append(None)
                continue
            lm = r.pose_landmarks.landmark
            resultado.append({k: (lm[i].x * ancho, lm[i].y * alto, lm[i].visibility) for k, i in PUNTOS.items()})
    return resultado


def pose_fiable(pose, alto: int) -> np.ndarray:
    """True en los fotogramas en que la pose es creíble.

    Si una parte del cuerpo sale del encuadre (por ejemplo, las manos arriba del todo), MediaPipe
    "recoloca" el esqueleto entero y deja de tener sentido. Se detecta con dos comprobaciones:
    los tobillos siguen donde estaban al principio (los pies no se mueven hasta el final) y los
    hombros están por encima de las caderas."""
    tob = [(p["tobillo_i"][1] + p["tobillo_d"][1]) / 2 for p in pose[:60] if p]
    tob_ref = float(np.median(tob))
    ok = []
    for p in pose:
        if p is None:
            ok.append(False)
            continue
        tob_y = (p["tobillo_i"][1] + p["tobillo_d"][1]) / 2
        hom_y = (p["hombro_i"][1] + p["hombro_d"][1]) / 2
        cad_y = (p["cadera_i"][1] + p["cadera_d"][1]) / 2
        ok.append(abs(tob_y - tob_ref) < 0.1 * alto and hom_y < cad_y)
    return np.array(ok)


def momentos_swing(pose, impacto: int, alto: int):
    """Inicio de la subida, arriba e impacto a partir de las manos (media de las dos muñecas).

    "Arriba" solo se da si la pose es fiable durante toda la subida; si las manos salen del
    encuadre, se informa del tramo perdido en vez de dar un valor inventado."""
    fiable = pose_fiable(pose, alto)
    manos = np.array([[(p["muneca_i"][0] + p["muneca_d"][0]) / 2, (p["muneca_i"][1] + p["muneca_d"][1]) / 2]
                      if p is not None and f else [np.nan, np.nan] for p, f in zip(pose, fiable)])
    piernas = [math.hypot(p["cadera_i"][0] - p["tobillo_i"][0], p["cadera_i"][1] - p["tobillo_i"][1])
               for p, f in zip(pose[:60], fiable[:60]) if p is not None and f]
    escala = float(np.median(piernas))
    reposo_y = float(np.nanmedian(manos[:60, 1]))
    # 1) un fotograma en que las manos ya están claramente subiendo (un cuarto de pierna por encima del reposo)
    subiendo = next(i for i in range(len(manos)) if manos[i, 1] < reposo_y - 0.25 * escala)
    # 2) desde ahí hacia atrás, el último tramo en que las manos estaban quietas (antes hay "waggle" y ajustes)
    vel = np.hypot(np.diff(manos[:, 0], prepend=np.nan), np.diff(manos[:, 1], prepend=np.nan))
    vel = np.convolve(np.nan_to_num(vel, nan=99.0), np.ones(9) / 9, mode="same")  # px por fotograma, suavizada
    umbral = 0.004 * escala  # unos 2 px por fotograma con el jugador a 3-4 m
    inicio = next(i for i in range(subiendo, 5, -1) if all(vel[i - 5:i] < umbral))
    # tramo con la pose perdida entre el inicio y el impacto
    perdidos = [i for i in range(inicio, impacto) if not fiable[i]]
    momentos = {"inicio_subida": inicio, "impacto": impacto, "arriba": None, "pose_perdida": None}
    if perdidos:
        momentos["pose_perdida"] = [perdidos[0], perdidos[-1]]
    else:
        momentos["arriba"] = int(inicio + np.nanargmin(manos[inicio:impacto, 1]))
    return momentos, manos, fiable


# ---------------------------------------------------------------- 6. salidas
class Anonimizador:
    """Difumina a cualquier persona que no sea el jugador.

    - Otras personas detectadas con YOLO (todas las cajas menos la más grande, que es el jugador).
    - Una zona fija opcional (útil si alguien está detrás del jugador y YOLO no lo ve entero).
    En ambos casos se respeta la silueta del jugador (máscara de segmentación de MediaPipe), para no
    difuminarle a él. El TFG solo puede mostrar al autor."""

    def __init__(self, pesos: str | None, zona_fija=None):
        import mediapipe as mp
        self.zona_fija = zona_fija
        self.segmentador = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=True)
        self.yolo = None
        if pesos:
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(pesos)
            except Exception as e:  # sin ultralytics o sin pesos: solo la zona fija
                print("Aviso: sin detector de personas:", e)

    def __call__(self, f):
        zonas = [self.zona_fija] if self.zona_fija else []
        if self.yolo is not None:
            cajas = [tuple(int(v) for v in b) for b in self.yolo(f, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()]
            if len(cajas) > 1:
                cajas.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                zonas += cajas[1:]
        if not zonas:
            return f.copy()
        r = self.segmentador.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        jugador = np.zeros(f.shape[:2], np.uint8)
        if r.segmentation_mask is not None:
            jugador = cv2.dilate((r.segmentation_mask > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8))
        borrar = np.zeros(f.shape[:2], np.uint8)
        for x0, y0, x1, y1 in zonas:
            borrar[y0:y1, x0:x1] = 1
        borrar &= 1 - jugador
        g = f.copy()
        difuminada = cv2.GaussianBlur(f, (0, 0), 25)
        g[borrar > 0] = difuminada[borrar > 0]
        return g


def dibujar_pose(f, p, color=(0, 255, 255)):
    if p is None:
        return f
    for a, b in ARISTAS:
        pa, pb = p[a], p[b]
        if pa[2] > 0.3 and pb[2] > 0.3:
            cv2.line(f, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 4, cv2.LINE_AA)
    for k, (x, y, v) in p.items():
        if v > 0.3 and k != "nariz":
            cv2.circle(f, (int(x), int(y)), 7, (0, 0, 255), -1, cv2.LINE_AA)
    return f


def rotulo(f, texto):
    for grosor, color in ((8, (255, 255, 255)), (3, (20, 20, 20))):
        cv2.putText(f, texto, (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.2, color, grosor, cv2.LINE_AA)


def figura_momentos(fotogramas, pose, fiable, momentos, bola, anonimizar, fps, ruta):
    """Cuatro momentos con el esqueleto encima (solo donde la pose es fiable)."""
    i0, imp = momentos["inicio_subida"], momentos["impacto"]
    ultimo_bueno = momentos["pose_perdida"][0] - 1 if momentos["pose_perdida"] else momentos["arriba"]
    claves = [("Inicio subida", i0), ("Ultima pose fiable" if momentos["pose_perdida"] else "Arriba", ultimo_bueno),
              ("Impacto", imp - 1), ("Bola en vuelo", min(len(fotogramas) - 1, imp + 5))]
    paneles = []
    for nombre, i in claves:
        f = anonimizar(fotogramas[i])
        if fiable[i]:
            dibujar_pose(f, pose[i])
        if nombre == "Impacto":
            cv2.circle(f, (int(bola[0]), int(bola[1])), int(bola[2]), (255, 0, 0), 4, cv2.LINE_AA)
        rotulo(f, f"{nombre}: t = {(i - i0) / fps:.3f} s")
        paneles.append(cv2.resize(f, (960, 540)))
    cv2.imwrite(str(ruta), np.vstack([np.hstack(paneles[:2]), np.hstack(paneles[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def figura_bola(fotogramas, bola, puntos, anonimizar, ruta):
    """Trayectoria de la bola: fotograma anterior al impacto + la bola de cada fotograma siguiente pegada encima."""
    i0 = puntos[0][0]
    img = anonimizar(fotogramas[i0 - 1])
    r = int(bola[2])
    for i, x, y in puntos:
        y0, y1, x0, x1 = int(y) - r, int(y) + r, int(x) - r, int(x) + r
        if y0 < 0 or x0 < 0 or y1 > img.shape[0] or x1 > img.shape[1]:
            continue
        img[y0:y1, x0:x1] = fotogramas[i][y0:y1, x0:x1]
    for (_, x1, y1), (_, x2, y2) in zip(puntos[:-1], puntos[1:]):
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (int(bola[0]), int(bola[1])), int(bola[2] / 2) + 6, (255, 0, 0), 3, cv2.LINE_AA)
    cv2.imwrite(str(ruta), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("salida")
    ap.add_argument("--fps", type=float, default=240.0, help="fps REALES de captura (cámara lenta del iPhone: 240)")
    ap.add_argument("--pesos-personas", default="modelos/yolo11n.pt", help="YOLO para difuminar a otras personas")
    ap.add_argument("--difuminar", default=None, help="x0,y0,x1,y1 de una zona fija a difuminar en las figuras")
    args = ap.parse_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    zona_fija = tuple(int(v) for v in args.difuminar.split(",")) if args.difuminar else None

    fotogramas = leer_video(args.video)
    alto, ancho = fotogramas[0].shape[:2]
    print(f"{len(fotogramas)} fotogramas de {ancho}x{alto}")

    bola = bola_en_reposo(fotogramas)
    escala = DIAMETRO_BOLA_M / bola[2]
    print(f"Bola en reposo en ({bola[0]:.0f}, {bola[1]:.0f}), diámetro {bola[2]:.1f} px → {escala * 1000:.2f} mm/px")

    impacto = fotograma_impacto(fotogramas, bola)
    puntos = seguir_bola(fotogramas, bola, impacto)
    vuelo = velocidad_y_angulo(puntos, escala, args.fps)
    print(f"Impacto en el fotograma {impacto}; bola seguida en {len(puntos)} fotogramas")

    pose = pose_mediapipe(fotogramas)
    momentos, manos, fiable = momentos_swing(pose, impacto, alto)
    i0 = momentos["inicio_subida"]
    swing = {"inicio_a_impacto_s": round((impacto - i0) / args.fps, 3)}
    if momentos["arriba"] is not None:
        t_sub = (momentos["arriba"] - i0) / args.fps
        t_baj = (impacto - momentos["arriba"]) / args.fps
        swing.update({"subida_s": round(t_sub, 3), "bajada_s": round(t_baj, 3), "tempo": round(t_sub / t_baj, 2)})
    else:
        a, b = momentos["pose_perdida"]
        swing["aviso"] = (f"Pose no fiable entre los fotogramas {a} y {b} ({(a - i0) / args.fps:.2f}-{(b - i0) / args.fps:.2f} s "
                          "desde el inicio): las manos salen del encuadre por arriba. Sin 'arriba' no hay tempo.")

    resumen = {
        "video": Path(args.video).name,
        "fps_captura": args.fps,
        "fotogramas": len(fotogramas),
        "duracion_real_s": round(len(fotogramas) / args.fps, 3),
        "bola_reposo_px": [round(bola[0], 1), round(bola[1], 1)],
        "diametro_bola_px": round(bola[2], 1),
        "escala_mm_por_px": round(escala * 1000, 3),
        "fotograma_impacto": impacto,
        "bola": vuelo,
        "trayectoria_bola_px": [[i, round(x, 1), round(y, 1)] for i, x, y in puntos],
        "pose_detectada_pct": round(100 * sum(p is not None for p in pose) / len(pose), 1),
        "pose_fiable_pct": round(100 * float(np.mean(fiable)), 1),
        "momentos": momentos,
        "swing": swing,
        "notas": [
            "Velocidad y ángulo medidos en el plano de la imagen (vista de cara): no incluyen la dirección izquierda/derecha.",
            "Si la bola se abre o se cierra respecto a la línea paralela a la cámara, la velocidad sale algo menor y el ángulo algo mayor.",
        ],
    }
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    (salida / "experimento_fps_real.json").write_text(
        json.dumps(experimento_fps(puntos, escala, args.fps), indent=2, ensure_ascii=False), encoding="utf-8")

    with open(salida / "pose.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fotograma", "t_s", "fiable"] + [f"{k}_{c}" for k in PUNTOS for c in ("x", "y", "vis")])
        for i, p in enumerate(pose):
            fila = [i, round(i / args.fps, 4), int(fiable[i])]
            fila += [round(v, 3) for k in PUNTOS for v in p[k]] if p else [""] * (3 * len(PUNTOS))
            w.writerow(fila)

    anonimizar = Anonimizador(args.pesos_personas, zona_fija)
    figura_momentos(fotogramas, pose, fiable, momentos, bola, anonimizar, args.fps, salida / "momentos_swing.jpg")
    if len(puntos) >= 2:
        figura_bola(fotogramas, bola, puntos, anonimizar, salida / "trayectoria_bola.jpg")
    print(json.dumps({k: resumen[k] for k in ("bola", "momentos", "swing", "pose_detectada_pct", "pose_fiable_pct")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
