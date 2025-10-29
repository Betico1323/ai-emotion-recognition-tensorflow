# interfaz_grafica.py — Menú inicial
import tkinter as tk
from tkinter import filedialog, Label, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np

from detector_emociones import cargar_modelo, predecir_emocion, procesar_roi
from captura_imagen import preprocesar_imagen
from paths import MODELS_DIR

# ---------- Helpers ----------
def imread_robusto(ruta):
    """Lectura robusta en Windows (rutas con acentos/espacios)."""
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
        img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detectar_rostro_principal(img_bgr, min_size=(60, 60)):
    """Devuelve (roi, bbox) del rostro más grande; None si no hay."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=min_size)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return img_bgr[y:y+h, x:x+w], (x, y, w, h)

def bgr_to_tk(bgr_img, max_w, max_h):
    """
    Convierte BGR (cv2) a PhotoImage redimensionando para que quepa en la GUI.
    Mantiene relación de aspecto. No escala por encima del tamaño original.
    """
    h, w = bgr_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        bgr_img = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))

# ---------- Ventana principal ----------
ventana = tk.Tk()
ventana.title("Detección de Emociones")
ventana.geometry("700x560")

# Tamaños máximos para mostrar imágenes (ajustados a la pantalla)
SCREEN_W = ventana.winfo_screenwidth()
SCREEN_H = ventana.winfo_screenheight()
MAX_W = min(900, SCREEN_W - 240)   # ancho máximo a mostrar
MAX_H = min(600, SCREEN_H - 240)   # alto máximo a mostrar
ventana.minsize(700, 560)

# Carga del modelo
try:
    modelo = cargar_modelo(str(MODELS_DIR / "modelo_emociones.h5"))
except Exception as e:
    messagebox.showerror(
        "Modelo no encontrado",
        f"No se pudo cargar el modelo.\n\n{e}\n\nVerifica: models/modelo_emociones.h5"
    )
    raise

# Widgets base
label_imagen = Label(ventana)
label_imagen.pack(pady=16)

label_emocion = Label(ventana, text="Emoción detectada:", font=("Arial", 14))
label_emocion.pack(pady=8)

def volver_al_menu():
    mostrar_menu_inicial()

btn_volver_menu = tk.Button(ventana, text="🔄 Volver al menú", command=volver_al_menu)
btn_volver_menu.pack(pady=6)

# ---------- Núcleo: predecir 1 cara ----------
def mostrar_y_predecir_emocion(imagen_bgr):
    det = detectar_rostro_principal(imagen_bgr)
    if det is not None:
        roi, (x, y, w, h) = det
        batch = procesar_roi(roi)
        emocion, conf = predecir_emocion(modelo, batch)

        annotated = imagen_bgr.copy()
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(annotated, f"{emocion} {conf:.2f}", (x, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        img_tk = bgr_to_tk(annotated, MAX_W, MAX_H)
        resumen = f"Rostro detectado • {emocion} ({conf:.2f})"
    else:
        # fallback sin rostro
        batch = preprocesar_imagen(imagen_bgr)
        emocion, conf = predecir_emocion(modelo, batch)
        img_tk = bgr_to_tk(imagen_bgr, MAX_W, MAX_H)
        resumen = f"Sin rostro detectado • Emoción global: {emocion} ({conf:.2f})"

    label_imagen.config(image=img_tk)
    label_imagen.image = img_tk
    label_emocion.config(text=resumen)

# ---------- Acciones ----------
def cargar_imagen_desde_archivo():
    ruta = filedialog.askopenfilename(
        title="Selecciona una imagen",
        filetypes=[("Imágenes", "*.jpg;*.jpeg;*.png;*.bmp;*.webp")]
    )
    if not ruta:
        return
    img = imread_robusto(ruta)
    if img is None:
        messagebox.showerror("Error", "No se pudo abrir la imagen. Prueba con otro archivo.")
        return
    try:
        mostrar_y_predecir_emocion(img)
    except Exception as e:
        messagebox.showerror("Error al predecir", str(e))

def capturar_imagen_desde_camara():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        messagebox.showerror("Cámara no disponible", "No se pudo acceder a la cámara.\nCierra otras apps que la usen.")
        return
    for _ in range(5):  # calentamiento
        cam.read()
    ret, frame = cam.read()
    cam.release()
    if not ret or frame is None:
        messagebox.showerror("Error", "No se pudo capturar la imagen de la cámara.")
        return
    try:
        mostrar_y_predecir_emocion(frame)
    except Exception as e:
        messagebox.showerror("Error al predecir", str(e))

def deteccion_en_tiempo_real():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        messagebox.showerror("Cámara no disponible", "No se pudo acceder a la cámara.\nCierra otras apps y vuelve a intentar.")
        return
    while True:
        ret, frame = cam.read()
        if not ret: break
        det = detectar_rostro_principal(frame)
        annotated = frame.copy()
        if det is not None:
            roi, (x, y, w, h) = det
            batch = procesar_roi(roi)
            emocion, conf = predecir_emocion(modelo, batch)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(annotated, f"{emocion} {conf:.2f}", (x, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        else:
            batch = preprocesar_imagen(frame)
            emocion, conf = predecir_emocion(modelo, batch)
            cv2.putText(annotated, f"Sin rostro • {emocion} {conf:.2f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Detección en Tiempo Real — 'q' para salir", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()

# ---------- Menú emergente inicial ----------
def mostrar_menu_inicial():
    modal = tk.Toplevel(ventana)
    modal.title("¿Qué deseas hacer?")
    modal.transient(ventana)
    modal.grab_set()
    modal.resizable(False, False)

    modal.update_idletasks()
    w, h = 360, 220
    x = ventana.winfo_x() + (ventana.winfo_width() - w) // 2
    y = ventana.winfo_y() + (ventana.winfo_height() - h) // 2
    modal.geometry(f"{w}x{h}+{max(x, 100)}+{max(y, 100)}")

    titulo = tk.Label(modal, text="¿Qué deseas hacer?", font=("Arial", 14, "bold"))
    titulo.pack(pady=16)

    frame_btns = tk.Frame(modal)
    frame_btns.pack(pady=8)

    tk.Button(frame_btns, text="📁  Cargar imagen", width=22,
              command=lambda:(modal.destroy(), cargar_imagen_desde_archivo())).grid(row=0, column=0, padx=6, pady=6)
    tk.Button(frame_btns, text="📷  Capturar imagen", width=22,
              command=lambda:(modal.destroy(), capturar_imagen_desde_camara())).grid(row=1, column=0, padx=6, pady=6)
    tk.Button(frame_btns, text="🎥  Cámara en tiempo real", width=22,
              command=lambda:(modal.destroy(), deteccion_en_tiempo_real())).grid(row=2, column=0, padx=6, pady=6)

    modal.bind("<Escape>", lambda _e: modal.destroy())

# ---------- Botones permanentes ----------
barra = tk.Frame(ventana)
barra.pack(pady=6)
tk.Button(barra, text="📁 Cargar Imagen", command=cargar_imagen_desde_archivo).grid(row=0, column=0, padx=6)
tk.Button(barra, text="📷 Capturar Imagen", command=capturar_imagen_desde_camara).grid(row=0, column=1, padx=6)
tk.Button(barra, text="🎥 Tiempo Real", command=deteccion_en_tiempo_real).grid(row=0, column=2, padx=6)

# Lanzar modal al inicio
ventana.after(150, mostrar_menu_inicial)
ventana.mainloop()

