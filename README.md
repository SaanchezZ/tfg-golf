# TFG — Análisis de golpes de golf con la cámara del móvil

Trabajo Fin de Grado de Ingeniería Informática (Universidad Nebrija, curso 2026-2027).
Autor: Álvaro Sánchez López de Garayo · Tutor: Adrián Pradilla Portolés.

Sistema que analiza un golpe de golf a partir de un vídeo a cámara lenta (240 fps) grabado con un iPhone:

- **Bola:** detecta la bola tras el impacto y calcula su velocidad y su ángulo de salida.
- **Swing:** estima la pose del jugador y saca métricas (tempo, cabeza, caderas, hombros).
- **Validación:** compara los resultados con una referencia y estudia cuántos fps hacen falta.

## Estado

| Fecha | Qué hay |
| --- | --- |
| 31 oct 2026 | Prueba de viabilidad: `golf_cv.py` + cuaderno `01_viabilidad.ipynb` (bola y pose con OpenCV y MediaPipe, validado con vídeo sintético). |
| 27 nov 2026 | Pruebas de alternativas (`pruebas/`): MediaPipe frente a YOLO11-pose, YOLO genérico para la bola y experimento de fps. Resultados en `resultados/pruebas_27nov/`. |
| 7 dic 2026 | Primer golpe real analizado de forma automática (`analizar_golpe.py`): impacto, velocidad y ángulo de salida de la bola, pose y experimento de fps con datos reales. Resultados en `resultados/golpe_01/`. |

## Estructura

```
analizar_golpe.py             análisis automático de un golpe real (bola + pose), vista de cara
golf_cv.py                    funciones de la prueba de viabilidad (bola, pose, métricas), comentadas
01_viabilidad.ipynb           cuaderno de la prueba de viabilidad, paso a paso
herramientas/
  video_sintetico.py          genera un vídeo de prueba con velocidad y ángulo conocidos
pruebas/
  prueba_pose.py              MediaPipe frente a YOLO11-pose (n y s)
  prueba_bola.py              método clásico a 240/120/60/30 fps + YOLO genérico para la bola
resultados/pruebas_27nov/     resultados numéricos (JSON) de las pruebas del 27 nov
resultados/golpe_01/          primer golpe real: resumen, pose, experimento de fps y figuras
videos/                       vídeos de entrada (NO se suben al repositorio)
modelos/                      pesos de los modelos (se descargan solos; NO se suben)
```

## Instalación

Python 3.12 (MediaPipe 0.10.14 no existe para versiones posteriores).

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

**Prueba de viabilidad:** abre `01_viabilidad.ipynb` y ejecútalo entero. Viene en modo prueba (vídeo sintético a 50 m/s y 18°); si el resultado coincide, la instalación está bien. Para un vídeo propio: cópialo a `videos/`, pon `MODO_PRUEBA = False` y sigue las instrucciones del cuaderno.

**Análisis de un golpe real** (vídeo a cámara lenta, vista de cara, bola amarilla):

```bash
python analizar_golpe.py videos/IMG_5192.mov resultados/golpe_01 --fps 240 \
    --pesos-personas modelos/yolo11n.pt --difuminar 670,280,880,690   # zona fija: persona al fondo
```

Los fps hay que indicarlos: el iPhone exporta la cámara lenta a 24 fps de reproducción, pero la captura es a 240.
En las figuras se difumina a cualquier otra persona que aparezca.

**Pruebas de alternativas** (vídeo real de prueba: `test_video.mp4` de [GolfDB](https://github.com/wmcnally/golfdb), clonado fuera de este repositorio):

```bash
python pruebas/prueba_pose.py ../golfdb/test_video.mp4 resultados/pose modelos
python pruebas/prueba_bola.py . ../golfdb/test_video.mp4 resultados/bola modelos solo_clasico
python pruebas/prueba_bola.py . ../golfdb/test_video.mp4 resultados/bola_yolo modelos solo_yolo
```

## Vídeos

- Solo se graba al autor; si aparece alguien al fondo, se difumina en las figuras.
- Los vídeos no se suben al repositorio (tamaño y privacidad: el iPhone guarda la ubicación GPS dentro del archivo).
- Tienen que ser los **originales a 240 fps**: si se mandan por WhatsApp o se exportan editados, se convierten a 30 fps y los tiempos dejan de valer.

## Software de terceros

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0).
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- [GolfDB](https://github.com/wmcnally/golfdb): su vídeo de prueba tiene licencia CC BY-NC 4.0, se usa solo para pruebas y no se incluye en este repositorio.

## Uso de IA generativa

En el desarrollo se ha usado IA generativa (Claude, de Anthropic) como asistente para programar y documentar. El autor revisa, prueba y entiende todo el código antes de incorporarlo. El detalle irá en la memoria del TFG.

© 2026 Álvaro Sánchez López de Garayo.
