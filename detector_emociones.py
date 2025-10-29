# detector_emociones.py 
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from paths import MODELS_DIR 

# Constantes
IMG_SIZE = 48
CLASSES  = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Ruta del modelo
MODEL_PATH = MODELS_DIR / "modelo_emociones.h5"

# Cargar modelo
def cargar_modelo(ruta_modelo=MODEL_PATH):
    modelo = load_model(str(ruta_modelo))
    print(f"✅ Modelo cargado: {ruta_modelo}")
    return modelo

# Preprocesamiento de un ROI (rostro)
def procesar_roi(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    img  = cv2.resize(gray, (IMG_SIZE, IMG_SIZE)).astype("float32") / 255.0
    img  = np.expand_dims(img, axis=-1)  # (48,48,1)
    img  = np.expand_dims(img, axis=0)   # (1,48,48,1)
    return img

# Predicción
def predecir_emocion(modelo, imagen_batch):
    pred = modelo.predict(imagen_batch, verbose=0)
    idx  = int(np.argmax(pred))
    return CLASSES[idx], float(pred[0][idx])

# Detección en tiempo real con recorte facial
def detectar_emocion_en_camara(modelo):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")

    while True:
        ret, frame = cam.read()
        if not ret: break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]
            batch = procesar_roi(roi)
            emocion, conf = predecir_emocion(modelo, batch)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"{emocion} {conf:.2f}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Detección de Emoción", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    modelo = cargar_modelo()
    detectar_emocion_en_camara(modelo)
