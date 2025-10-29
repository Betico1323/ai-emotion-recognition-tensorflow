import cv2
import numpy as np

# Definición de constantes
IMG_SIZE = 48  # Tamaño de las imágenes que el modelo espera

def capturar_imagen():
    camara = cv2.VideoCapture(0)
    ret, frame = camara.read()
    camara.release()

    if not ret:
        print("Error: No se pudo capturar la imagen.")
        return None
    return frame

def preprocesar_imagen(imagen):
  
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)  # Convertir a escala de grises
    imagen = cv2.resize(imagen, (IMG_SIZE, IMG_SIZE))  # Redimensionar
    imagen = imagen / 255.0  # Normalizar
    imagen = np.expand_dims(imagen, axis=-1)  # Añadir dimensión para canales
    imagen = np.expand_dims(imagen, axis=0)  # Añadir dimensión batch
    return imagen

if __name__ == "__main__":
    # Captura y preprocesamiento de una imagen
    imagen = capturar_imagen()
    if imagen is not None:
        imagen_procesada = preprocesar_imagen(imagen)
        print("Imagen capturada y preprocesada lista para el modelo.")
