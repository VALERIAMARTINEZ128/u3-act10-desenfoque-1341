
# ============================================================
# UIII - ACT 10
# DESENFOQUE DE IMAGENES CON OPENCV Y PYTHON
# Nombre: Valeria Yaretzi Lopez Martinez
# Matricula: 1341
# Numero de lista: 36
# ============================================================

import cv2
import numpy as np
from pathlib import Path
import sys

# 1. CONFIGURACION DE CARPETAS

CARPETA_BASE = Path(__file__).parent

RUTA_IMAGEN = CARPETA_BASE / "madonna-1341.webp"

CARPETA_RESULTADOS = CARPETA_BASE / "resultados-img-1341"

CARPETA_RESULTADOS.mkdir(exist_ok=True)


# 2. FUNCION PARA GUARDAR Y MOSTRAR IMAGENES

def guardar_mostrar(nombre, imagen, titulo):

    ruta = CARPETA_RESULTADOS / nombre

    cv2.imwrite(str(ruta), imagen)

    print(f"Imagen guardada: {nombre}")

    alto, ancho = imagen.shape[:2]

    escala = min(800 / ancho, 600 / alto, 1)

    nuevo_ancho = max(1, int(ancho * escala))
    nuevo_alto = max(1, int(alto * escala))

    imagen_mostrar = cv2.resize(
        imagen,
        (nuevo_ancho, nuevo_alto),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(titulo, imagen_mostrar)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 3. CARGAR IMAGEN ORIGINAL

print("====================================")
print("INICIANDO PROCESAMIENTO DE IMAGENES")
print("====================================")

img = cv2.imread(str(RUTA_IMAGEN))

if img is None:
    print("ERROR: No se encontro madonna-1341.webp")
    print("Verifica que la imagen este junto al codigo.")
    sys.exit()

alto, ancho = img.shape[:2]

print("Imagen cargada correctamente")
print("Ancho:", ancho)
print("Alto:", alto)


# 4. IMAGEN ORIGINAL

guardar_mostrar(
    "00-imagen-original-1341.jpg",
    img,
    "Imagen Original"
)


# 5. DESENFOQUE GAUSSIANO

print("\nAplicando desenfoque gaussiano...")

gauss_img = cv2.GaussianBlur(
    img,
    (15, 15),
    0
)

guardar_mostrar(
    "01-desenfoque-gaussiano-1341.jpg",
    gauss_img,
    "Desenfoque Gaussiano"
)


# 6. CONVOLUCION

print("\nAplicando convolucion...")

kernel = np.ones((9, 9), np.float32) / 81

conv_img = cv2.filter2D(
    img,
    -1,
    kernel
)

guardar_mostrar(
    "02-convolucion-1341.jpg",
    conv_img,
    "Convolucion"
)


# 7. DESENFOQUE DE CAJA

print("\nAplicando desenfoque de caja...")

box_img = cv2.blur(
    img,
    (15, 15)
)

guardar_mostrar(
    "03-desenfoque-caja-1341.jpg",
    box_img,
    "Desenfoque de Caja"
)


# 8. DESENFOQUE DE MEDIANA

print("\nAplicando desenfoque de mediana...")

median_img = cv2.medianBlur(
    img,
    15
)

guardar_mostrar(
    "04-desenfoque-mediana-1341.jpg",
    median_img,
    "Desenfoque de Mediana"
)


# 9. FINALIZAR

cv2.destroyAllWindows()

print("\n====================================")
print("PROCESAMIENTO TERMINADO")
print("====================================")

print("Resultados guardados en:")
print(CARPETA_RESULTADOS)

print("Nombre: Valeria Yaretzi Lopez Martinez")
print("Matricula: 1341")
print("Numero de lista: 36")

print("Practica completada correctamente.")
