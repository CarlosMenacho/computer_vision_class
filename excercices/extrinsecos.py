"""
Parametros extrinsecos de una camara
====================================
Una camara virtual mira un tablero con un cubo encima.
Mueva las barras para cambiar la rotacion R y la traslacion t de la camara
y observe:

  * en la ventana de OpenCV: la imagen que ve la camara
  * en Rerun: la escena 3D y la camara en su posicion

Modelo:
    X_camara = R @ X_mundo + t        (extrinsecos: R y t)
    pixel    = K @ X_camara / Z       (intrinsecos: K, fijos aqui)

Salir: tecla q
"""

import cv2
import numpy as np

from utils import cvlog

# --- Intrinsecos (fijos) -----------------------------------------------------
ANCHO, ALTO = 640, 480
K = np.array([[600.0,   0.0, 320.0],
              [  0.0, 600.0, 240.0],
              [  0.0,   0.0,   1.0]])

# --- Escena en el mundo (metros) ---------------------------------------------
# Tablero de 9 x 6 esquinas en el plano Z = 0, cuadros de 2.5 cm.
LADO = 0.025
tablero = np.array([[col * LADO, fila * LADO, 0.0]
                    for fila in range(6) for col in range(9)])

# Cubo de 5 cm apoyado en el origen. Z negativo = hacia la camara.
L = 0.05
cubo = np.array([[0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0],
                 [0, 0, -L], [L, 0, -L], [L, L, -L], [0, L, -L]], dtype=float)
aristas = [(0, 1), (1, 2), (2, 3), (3, 0),      # base
           (4, 5), (5, 6), (6, 7), (7, 4),      # tapa
           (0, 4), (1, 5), (2, 6), (3, 7)]      # lados


def matriz_rotacion(rx, ry, rz):
    """Rotacion a partir de tres angulos en grados: R = Rz @ Ry @ Rx."""
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(a), -np.sin(a)],
                   [0, np.sin(a),  np.cos(a)]])
    Ry = np.array([[ np.cos(b), 0, np.sin(b)],
                   [0, 1, 0],
                   [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0],
                   [np.sin(c),  np.cos(c), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx


def proyectar(puntos, R, t):
    """Lleva puntos 3D del mundo a pixeles, paso a paso."""
    X_cam = (R @ puntos.T).T + t           # 1. mundo -> camara (extrinsecos)
    Z = X_cam[:, 2:3]                      #    profundidad de cada punto
    normalizados = X_cam / Z               # 2. dividir por la profundidad
    pixeles = (K @ normalizados.T).T       # 3. camara -> pixeles (intrinsecos)
    return pixeles[:, :2], Z.ravel()


def dibujar_imagen(R, t):
    """La imagen que veria la camara."""
    img = np.full((ALTO, ANCHO, 3), 240, np.uint8)

    px_tablero, Z_tablero = proyectar(tablero, R, t)
    px_cubo, Z_cubo = proyectar(cubo, R, t)

    if (Z_tablero <= 0).any() or (Z_cubo <= 0).any():
        cv2.putText(img, "Parte de la escena esta detras de la camara", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        return img

    for u, v in px_tablero:
        cv2.circle(img, (int(u), int(v)), 4, (60, 60, 60), -1)
    for i, j in aristas:
        p1 = px_cubo[i].astype(int)
        p2 = px_cubo[j].astype(int)
        cv2.line(img, tuple(p1), tuple(p2), (200, 90, 30), 2)
    return img


# --- Barras deslizantes --------------------------------------------------------
# Las barras de OpenCV solo van de 0 a un maximo, asi que guardamos un
# desplazamiento: para los angulos, la barra en 180 significa 0 grados.
VENTANA = "camara"
cv2.namedWindow(VENTANA)
#                    nombre       inicial  maximo  desplazamiento
barras = [("rx (grados)",   180,    360,   180),
          ("ry (grados)",   180,    360,   180),
          ("rz (grados)",   180,    360,   180),
          ("tx (cm)",        40,    100,    50),
          ("ty (cm)",        44,    100,    50),
          ("tz (cm)",        50,    150,     0)]
for nombre, inicial, maximo, _ in barras:
    cv2.createTrackbar(nombre, VENTANA, inicial, maximo, lambda x: None)


def leer_barras():
    return [cv2.getTrackbarPos(nombre, VENTANA) - desp
            for nombre, _, _, desp in barras]


# --- Rerun: la escena no cambia, se registra una sola vez ----------------------
cvlog.start("extrinsecos")
cvlog.rr.log("mundo", cvlog.rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
cvlog.points3d("mundo/tablero", tablero, colors=(60, 60, 60), radius=0.003)
cvlog.lines3d("mundo/cubo", [cubo[[i, j]] for i, j in aristas],
              colors=(30, 90, 200), width=0.003)

# --- Bucle principal -----------------------------------------------------------
anterior = None
paso = 0
while True:
    rx, ry, rz, tx, ty, tz = leer_barras()

    if (rx, ry, rz, tx, ty, tz) != anterior:       # solo si se movio una barra
        R = matriz_rotacion(rx, ry, rz)
        t = np.array([tx, ty, tz]) / 100.0          # centimetros -> metros
        img = dibujar_imagen(R, t)

        # Posicion de la camara en el mundo: C = -R^T t  (t NO es la posicion)
        C = -R.T @ t
        print(f"t = {np.round(t, 3)}   posicion de la camara C = {np.round(C, 3)}")

        cvlog.step(paso)
        cvlog.camera("mundo/camara", K, ANCHO, ALTO, R=R.T, t=C, img=img)
        cv2.imshow(VENTANA, img)

        anterior = (rx, ry, rz, tx, ty, tz)
        paso += 1

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
