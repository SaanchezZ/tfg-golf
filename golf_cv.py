"""
golf_cv.py — Funciones para analizar golpes de golf grabados a cámara lenta con un móvil.

Prueba de viabilidad del TFG (octubre de 2026). Cada función hace una sola cosa y está
explicada para poder defenderla: qué entra, qué sale y por qué se hace así.

Convenciones:
- Las coordenadas de imagen van en píxeles, con el origen arriba a la izquierda:
  x crece hacia la derecha e y crece HACIA ABAJO.
- Los fotogramas se cuentan desde 0, según el orden real del archivo de vídeo.
- "fps" es la frecuencia REAL de captura (240 en cámara lenta del iPhone), no la de
  reproducción.
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DIAMETRO_BOLA_M = 0.04267  # diámetro reglamentario de una bola de golf (42,67 mm)
G = 9.81  # gravedad (m/s²)

# Puntos del cuerpo del modelo de pose de MediaPipe (BlazePose, 33 puntos)
PUNTOS = {
    "nariz": 0,
    "hombro_izq": 11, "hombro_der": 12,
    "codo_izq": 13, "codo_der": 14,
    "muneca_izq": 15, "muneca_der": 16,
    "cadera_izq": 23, "cadera_der": 24,
    "rodilla_izq": 25, "rodilla_der": 26,
    "tobillo_izq": 27, "tobillo_der": 28,
}
CONEXIONES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
]
URL_MODELO_POSE = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


# ---------------------------------------------------------------------------
# 1. Lectura del vídeo
# ---------------------------------------------------------------------------

def info_video(ruta) -> dict:
    """Devuelve los datos básicos del vídeo: fps de los metadatos, nº de fotogramas y tamaño."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el vídeo: {ruta}")
    info = {
        "fps_metadatos": round(cap.get(cv2.CAP_PROP_FPS), 2),
        "n_fotogramas": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "ancho": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "alto": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def iterar_fotogramas(ruta, inicio: int = 0, fin: int | None = None, paso: int = 1):
    """
    Recorre el vídeo y devuelve (índice, fotograma BGR) desde `inicio` hasta `fin` (sin incluirlo),
    quedándose con uno de cada `paso`.

    Se lee SIEMPRE desde el principio, en orden: saltar directamente a un fotograma
    (cap.set) no es exacto en vídeos HEVC del iPhone, y aquí los índices tienen que ser exactos
    porque de ellos salen los tiempos.
    """
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el vídeo: {ruta}")
    i = 0
    while True:
        if i < inicio:
            if not cap.grab():
                break
            i += 1
            continue
        if fin is not None and i >= fin:
            break
        ok, fotograma = cap.read()
        if not ok:
            break
        if (i - inicio) % paso == 0:
            yield i, fotograma
        i += 1
    cap.release()


def leer_fotograma(ruta, indice: int):
    """Devuelve un único fotograma (BGR)."""
    for _, f in iterar_fotogramas(ruta, inicio=indice, fin=indice + 1):
        return f
    raise IndexError(f"El vídeo no tiene el fotograma {indice}")


# ---------------------------------------------------------------------------
# 2. Calibración: de píxeles a metros
# ---------------------------------------------------------------------------

def calibrar(p1, p2, longitud_m: float) -> float:
    """
    Píxeles por metro a partir de un objeto de longitud conocida (la varilla en el suelo).

    Solo es exacto en el plano de la varilla, que es el de la línea de tiro. Si la bola se sale
    de ese plano (sale con dirección), la escala cambia un poco: es un error a cuantificar en la
    memoria, no a esconder.
    """
    distancia_px = math.dist(p1, p2)
    if distancia_px <= 0 or longitud_m <= 0:
        raise ValueError("Puntos o longitud de referencia no válidos")
    return distancia_px / longitud_m


# ---------------------------------------------------------------------------
# 3. Momento del impacto
# ---------------------------------------------------------------------------

def senal_zona_bola(ruta, pos_bola, diametro_px: float, inicio: int = 0, fin: int | None = None):
    """
    Mide, fotograma a fotograma, cuánto cambia la zona donde está la bola parada respecto a cómo
    se veía en el fotograma `inicio`. Se usa un cuadrado pequeño DENTRO de la bola: así el palo
    apoyado al lado no lo altera, y solo cambia de verdad cuando la bola desaparece.

    Devuelve (índices, diferencias medias en niveles de gris 0-255).
    """
    x, y = int(round(pos_bola[0])), int(round(pos_bola[1]))
    m = max(2, int(diametro_px * 0.3))
    referencia = None
    indices, difs = [], []
    for i, f in iterar_fotogramas(ruta, inicio=inicio, fin=fin):
        gris = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        parche = gris[y - m:y + m + 1, x - m:x + m + 1].astype(np.float32)
        if referencia is None:
            referencia = parche
        indices.append(i)
        difs.append(float(np.mean(np.abs(parche - referencia))))
    return np.array(indices), np.array(difs)


def detectar_impacto(indices, difs, umbral: float = 25.0, sostenido: int = 10) -> int | None:
    """
    Impacto = primer fotograma a partir del cual la zona de la bola cambia por encima de `umbral`
    y SIGUE cambiada durante `sostenido` fotogramas (la bola ya no está). Pedir que se mantenga
    evita confundir el impacto con una sombra o un reflejo de un instante.
    """
    encima = difs > umbral
    for k in range(len(encima) - sostenido + 1):
        if encima[k:k + sostenido].all():
            return int(indices[k])
    return None


# ---------------------------------------------------------------------------
# 4. Detección de la bola en vuelo
# ---------------------------------------------------------------------------

def zona_busqueda(pos_bola, diametro_px, ancho, alto, sentido: str = "derecha"):
    """
    Rectángulo (x0, y0, x1, y1) donde buscar la bola tras el impacto: por delante de la bola en el
    sentido del golpe y por encima del suelo. Limitar la búsqueda quita muchos falsos positivos
    (cuerpo, palo, sombras).
    """
    bx, by = pos_bola
    margen = int(2 * diametro_px)
    y0, y1 = 0, min(alto, int(by + margen))
    if sentido == "derecha":
        x0, x1 = max(0, int(bx - margen)), ancho
    else:
        x0, x1 = 0, min(ancho, int(bx + margen))
    return x0, y0, x1, y1


def candidatos_bola(gris_prev, gris, diametro_px: float, roi, umbral_dif: int = 30,
                    brillo_min: int = 150, alargamiento_max: float = 10.0):
    """
    Busca manchas que puedan ser la bola en un fotograma.

    Idea: la bola es BLANCA y se mueve sobre césped o una red, que son más oscuros. Si restamos el
    fotograma anterior al actual y nos quedamos solo con lo que se ha vuelto MÁS CLARO
    (cv2.subtract satura los negativos a 0), aparece la bola en su posición nueva y no el hueco
    que deja. Después filtramos por tamaño, forma (permite estela por desenfoque de movimiento)
    y brillo.

    Devuelve una lista de (x, y, área, alargamiento) en coordenadas de la imagen completa.
    """
    x0, y0, x1, y1 = roi
    dif = cv2.subtract(gris[y0:y1, x0:x1], gris_prev[y0:y1, x0:x1])
    _, mascara = cv2.threshold(dif, umbral_dif, 255, cv2.THRESH_BINARY)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    area_bola = math.pi * (diametro_px / 2) ** 2
    zona = gris[y0:y1, x0:x1]
    resultado = []
    for c in contornos:
        area = cv2.contourArea(c)
        if area < 0.25 * area_bola or area > 12 * area_bola:
            continue
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        lado_menor, lado_mayor = max(1.0, min(w, h)), max(w, h)
        alargamiento = lado_mayor / lado_menor
        if alargamiento > alargamiento_max:
            continue
        if not (0.4 * diametro_px <= lado_menor <= 2.0 * diametro_px):
            continue
        relleno = np.zeros_like(mascara)
        cv2.drawContours(relleno, [c], -1, 255, -1)
        if cv2.mean(zona, mask=relleno)[0] < brillo_min:
            continue
        mo = cv2.moments(c)
        if mo["m00"] == 0:
            continue
        cx, cy = mo["m10"] / mo["m00"] + x0, mo["m01"] / mo["m00"] + y0
        resultado.append((cx, cy, area, alargamiento))
    return resultado


def buscar_candidatos(ruta, impacto: int, pos_bola, diametro_px: float, ancho: int, alto: int,
                      sentido: str = "derecha", n_fotogramas: int = 60, paso: int = 1, **kw):
    """
    Recorre los fotogramas tras el impacto (uno de cada `paso`) y devuelve una lista de
    (fotograma, x, y) con todos los candidatos a bola. Con paso > 1 se simula haber grabado a
    menos fps: se compara cada fotograma con el anterior QUE SE HABRÍA GRABADO.
    """
    roi = zona_busqueda(pos_bola, diametro_px, ancho, alto, sentido)
    puntos, prev = [], None
    inicio = max(0, impacto - paso)
    for i, f in iterar_fotogramas(ruta, inicio=inicio, fin=impacto + n_fotogramas, paso=paso):
        gris = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            for cx, cy, _, _ in candidatos_bola(prev, gris, diametro_px, roi, **kw):
                puntos.append((i, cx, cy))
        prev = gris
    return puntos


def ajustar_trayectoria(puntos, pos_bola, diametro_px: float, fps: float, px_por_m: float,
                        sentido: str = "derecha", v_min: float = 10, v_max: float = 100,
                        max_salto: int = 12):
    """
    Elige, entre todos los candidatos, los que forman la trayectoria de la bola y calcula su
    velocidad y su ángulo de salida.

    Método (RANSAC sencillo): se prueban parejas de candidatos de fotogramas distintos como si
    fueran la bola; cada pareja define una velocidad constante. Se descartan las que no tienen
    sentido físico (velocidad fuera de [v_min, v_max] m/s, sentido contrario al golpe o una
    recta que no pasa cerca de donde estaba la bola) y se queda la que explica más candidatos.
    Al final se ajusta por mínimos cuadrados con esos puntos, descontando la gravedad.

    En los pocos centímetros que se ven, la velocidad es prácticamente constante, así que la
    recta es un buen modelo. Devuelve un diccionario con los resultados, o None.
    """
    if len(puntos) < 2:
        return None
    P = np.array(puntos, dtype=float)  # columnas: fotograma, x, y
    tol = max(0.75 * diametro_px, 3.0)
    signo = 1 if sentido == "derecha" else -1
    bx, by = pos_bola
    mejor, mejor_n, mejor_v = None, 0, 0.0

    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            ta, xa, ya = P[a]
            tb, xb, yb = P[b]
            dt = tb - ta
            if dt == 0 or abs(dt) > max_salto:
                continue
            vx, vy = (xb - xa) / dt, (yb - ya) / dt  # píxeles por fotograma
            if vx * signo <= 0:
                continue
            v = math.hypot(vx, vy) / px_por_m * fps
            if not (v_min <= v <= v_max):
                continue
            # La recta tiene que pasar cerca del punto de salida de la bola
            t_sal = ta + (bx - xa) / vx
            y_sal = ya + vy * (t_sal - ta)
            if abs(y_sal - by) > 3 * diametro_px:
                continue
            pred_x = xa + vx * (P[:, 0] - ta)
            pred_y = ya + vy * (P[:, 0] - ta)
            dentro = (np.abs(P[:, 1] - pred_x) < tol) & (np.abs(P[:, 2] - pred_y) < tol)
            n = len(set(P[dentro, 0]))  # nº de fotogramas distintos explicados
            if n > mejor_n or (n == mejor_n and v > mejor_v):
                mejor, mejor_n, mejor_v = dentro, n, v
                hipotesis = (ta, xa, ya, vx, vy)

    if mejor is None or mejor_n < 2:
        return None

    # Si hay varios candidatos en un mismo fotograma, se queda el más cercano a la recta
    ta, xa, ya, vx_h, vy_h = hipotesis
    Q = P[mejor]
    dist = np.hypot(Q[:, 1] - (xa + vx_h * (Q[:, 0] - ta)), Q[:, 2] - (ya + vy_h * (Q[:, 0] - ta)))
    elegidos = [np.where(Q[:, 0] == t)[0][np.argmin(dist[Q[:, 0] == t])] for t in np.unique(Q[:, 0])]
    Q = Q[elegidos]
    t = Q[:, 0]
    g_px = G * px_por_m / fps ** 2  # gravedad en píxeles por fotograma²
    t0 = t[0]
    vx, x0 = np.polyfit(t - t0, Q[:, 1], 1)
    # y crece hacia abajo, así que la gravedad SUMA en y: y = y0 + vy·t + ½·g·t²
    y_sin_g = Q[:, 2] - 0.5 * g_px * (t - t0) ** 2
    vy, y0 = np.polyfit(t - t0, y_sin_g, 1)

    pred_x = x0 + vx * (t - t0)
    pred_y = y0 + vy * (t - t0) + 0.5 * g_px * (t - t0) ** 2
    residuo = float(np.sqrt(np.mean((Q[:, 1] - pred_x) ** 2 + (Q[:, 2] - pred_y) ** 2)))

    v_ms = math.hypot(vx, vy) / px_por_m * fps
    angulo = math.degrees(math.atan2(-vy, abs(vx)))  # positivo = hacia arriba
    return {
        "velocidad_ms": round(v_ms, 2),
        "velocidad_kmh": round(v_ms * 3.6, 1),
        "angulo_salida_deg": round(angulo, 1),
        "n_fotogramas_con_bola": int(len(Q)),
        "residuo_px": round(residuo, 2),
        "puntos": Q.tolist(),
        "recta": {"t0": float(t0), "x0": float(x0), "y0": float(y0),
                  "vx": float(vx), "vy": float(vy), "g_px": float(g_px)},
    }


def analizar_bola(ruta, impacto, pos_bola, diametro_px, px_por_m, fps, ancho, alto,
                  sentido="derecha", paso=1, n_fotogramas=60, **kw):
    """Junta los dos pasos anteriores. Con `paso` se simula grabar a fps/paso."""
    puntos = buscar_candidatos(ruta, impacto, pos_bola, diametro_px, ancho, alto, sentido,
                               n_fotogramas=n_fotogramas, paso=paso, **kw)
    res = ajustar_trayectoria(puntos, pos_bola, diametro_px, fps, px_por_m, sentido)
    return res, puntos


# ---------------------------------------------------------------------------
# 5. Vídeos con superposición
# ---------------------------------------------------------------------------

def _escritor(ruta_salida, fps_salida, ancho, alto):
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"),
                           fps_salida, (ancho, alto))


def video_bola(ruta, ruta_salida, impacto, res, puntos, antes=20, despues=40, fps_salida=30):
    """
    Guarda el tramo del impacto con los candidatos (gris), los puntos de la bola (rojo), la recta
    ajustada (amarillo) y el resultado en texto. A 30 fps de salida se ve 8 veces más lento.
    """
    info = info_video(ruta)
    out = _escritor(ruta_salida, fps_salida, info["ancho"], info["alto"])
    texto = "Bola no detectada"
    if res:
        texto = f"v = {res['velocidad_ms']} m/s ({res['velocidad_kmh']} km/h)   angulo = {res['angulo_salida_deg']} grados"
    for i, f in iterar_fotogramas(ruta, inicio=max(0, impacto - antes), fin=impacto + despues):
        for (t, x, y) in puntos:
            if t <= i:
                cv2.circle(f, (int(x), int(y)), 4, (160, 160, 160), -1)
        if res:
            r = res["recta"]
            ts = np.linspace(r["t0"] - 3, r["t0"] + 40, 60)
            xs = r["x0"] + r["vx"] * (ts - r["t0"])
            ys = r["y0"] + r["vy"] * (ts - r["t0"]) + 0.5 * r["g_px"] * (ts - r["t0"]) ** 2
            pts = np.stack([xs, ys], axis=1).astype(np.int32)
            cv2.polylines(f, [pts], False, (0, 220, 255), 2)
            for (t, x, y) in res["puntos"]:
                if t <= i:
                    cv2.circle(f, (int(x), int(y)), 9, (0, 0, 255), 2)
        cv2.putText(f, texto, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
        cv2.putText(f, texto, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(f, f"fotograma {i}  (impacto = {impacto})", (30, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        out.write(f)
    out.release()


# ---------------------------------------------------------------------------
# 6. Pose del swing (MediaPipe)
# ---------------------------------------------------------------------------

def descargar_modelo_pose(destino="modelos/pose_landmarker_full.task") -> str:
    """Descarga el modelo de pose de MediaPipe la primera vez (unos 9 MB)."""
    destino = Path(destino)
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        print("Descargando el modelo de pose…")
        urllib.request.urlretrieve(URL_MODELO_POSE, destino)
    return str(destino)


def analizar_pose(ruta, fps, inicio, fin, modelo, paso=4):
    """
    Pasa el detector de pose por los fotogramas [inicio, fin), uno de cada `paso`
    (a 240 fps, paso=4 equivale a 60 fps, de sobra para el cuerpo).

    Devuelve una lista de diccionarios, uno por fotograma analizado, con la posición en píxeles y
    la visibilidad (0-1) de cada punto de PUNTOS. Si no detecta a nadie, ese fotograma va sin puntos.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opciones = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(modelo)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    filas = []
    with vision.PoseLandmarker.create_from_options(opciones) as detector:
        for i, f in iterar_fotogramas(ruta, inicio=inicio, fin=fin, paso=paso):
            alto, ancho = f.shape[:2]
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            r = detector.detect_for_video(imagen, int(round(i * 1000 / fps)))
            fila = {"fotograma": i, "t_s": i / fps}
            if r.pose_landmarks:
                lm = r.pose_landmarks[0]
                for nombre, k in PUNTOS.items():
                    fila[f"{nombre}_x"] = lm[k].x * ancho
                    fila[f"{nombre}_y"] = lm[k].y * alto
                    fila[f"{nombre}_vis"] = lm[k].visibility
            filas.append(fila)
    return filas


def metricas_swing(df, impacto, fps, px_por_m, umbral_quieto_ms=0.3):
    """
    Métricas sencillas del swing a partir de la pose (vista de frente).

    - Tempo: tiempo de subida / tiempo de bajada. El punto más alto de las manos antes del impacto
      es el final de la subida; el inicio de la subida es el último momento, antes de eso, en que
      las manos estaban quietas.
    - Movimiento de la cabeza (nariz) y desplazamiento lateral de las caderas entre el inicio y el
      impacto, en cm.
    - Inclinación de la línea de hombros en el inicio, arriba y en el impacto, en grados.

    OJO: la escala (px_por_m) es la del plano de la varilla y el jugador está un poco más lejos
    de la cámara, así que los cm son aproximados.
    """
    import pandas as pd

    d = df.dropna(subset=["muneca_izq_y", "muneca_der_y"]).copy()
    d = d[d["fotograma"] <= impacto]
    if len(d) < 5:
        return None
    d["manos_x"] = (d["muneca_izq_x"] + d["muneca_der_x"]) / 2
    d["manos_y"] = (d["muneca_izq_y"] + d["muneca_der_y"]) / 2
    d["manos_y_s"] = d["manos_y"].rolling(3, center=True, min_periods=1).median()
    d["manos_x_s"] = d["manos_x"].rolling(3, center=True, min_periods=1).median()

    i_arriba = d["manos_y_s"].idxmin()  # y más pequeña = más arriba
    f_arriba = int(d.loc[i_arriba, "fotograma"])

    dt = d["t_s"].diff()
    vel = np.hypot(d["manos_x_s"].diff(), d["manos_y_s"].diff()) / px_por_m / dt  # m/s
    antes = d[d["fotograma"] < f_arriba]
    vel_antes = vel.loc[antes.index]
    quietos = vel_antes[vel_antes < umbral_quieto_ms]
    f_inicio = int(d.loc[quietos.index[-1], "fotograma"]) if len(quietos) else int(d["fotograma"].iloc[0])

    t_subida = (f_arriba - f_inicio) / fps
    t_bajada = (impacto - f_arriba) / fps

    def fila_mas_cercana(f):
        return d.iloc[(d["fotograma"] - f).abs().argmin()]

    ini, arr, imp = fila_mas_cercana(f_inicio), fila_mas_cercana(f_arriba), fila_mas_cercana(impacto)

    def inclinacion_hombros(fila):
        dx = fila["hombro_der_x"] - fila["hombro_izq_x"]
        dy = fila["hombro_der_y"] - fila["hombro_izq_y"]
        return round(math.degrees(math.atan2(dy, dx)), 1)

    def cm(px):
        return round(px / px_por_m * 100, 1)

    cad_ini = (ini["cadera_izq_x"] + ini["cadera_der_x"]) / 2
    cad_imp = (imp["cadera_izq_x"] + imp["cadera_der_x"]) / 2
    return {
        "fotograma_inicio_subida": f_inicio,
        "fotograma_arriba": f_arriba,
        "fotograma_impacto": int(impacto),
        "t_subida_s": round(t_subida, 3),
        "t_bajada_s": round(t_bajada, 3),
        "tempo_subida_bajada": round(t_subida / t_bajada, 2) if t_bajada > 0 else None,
        "cabeza_dx_cm": cm(imp["nariz_x"] - ini["nariz_x"]),
        "cabeza_dy_cm": cm(imp["nariz_y"] - ini["nariz_y"]),
        "caderas_dx_cm": cm(cad_imp - cad_ini),
        "hombros_inclinacion_inicio_deg": inclinacion_hombros(ini),
        "hombros_inclinacion_arriba_deg": inclinacion_hombros(arr),
        "hombros_inclinacion_impacto_deg": inclinacion_hombros(imp),
        "visibilidad_media": round(float(np.nanmean(
            [d[c].mean() for c in d.columns if c.endswith("_vis")])), 2),
    }


def video_pose(ruta, ruta_salida, filas, fps_salida=30):
    """Guarda los fotogramas analizados con el esqueleto dibujado encima."""
    por_fotograma = {f["fotograma"]: f for f in filas}
    if not por_fotograma:
        return
    info = info_video(ruta)
    out = _escritor(ruta_salida, fps_salida, info["ancho"], info["alto"])
    indices = sorted(por_fotograma)
    paso = indices[1] - indices[0] if len(indices) > 1 else 1
    inverso = {v: k for k, v in PUNTOS.items()}
    for i, f in iterar_fotogramas(ruta, inicio=indices[0], fin=indices[-1] + 1, paso=paso):
        fila = por_fotograma.get(i, {})
        pts = {}
        for k, nombre in inverso.items():
            if f"{nombre}_x" in fila and fila.get(f"{nombre}_vis", 0) > 0.3:
                pts[k] = (int(fila[f"{nombre}_x"]), int(fila[f"{nombre}_y"]))
        for a, b in CONEXIONES:
            if a in pts and b in pts:
                cv2.line(f, pts[a], pts[b], (0, 255, 0), 3)
        for p in pts.values():
            cv2.circle(f, p, 5, (0, 0, 255), -1)
        out.write(f)
    out.release()


# ---------------------------------------------------------------------------
# 7. Guardar resultados
# ---------------------------------------------------------------------------

def guardar_json(datos: dict, ruta_salida):
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as fh:
        json.dump(datos, fh, ensure_ascii=False, indent=2, default=float)
