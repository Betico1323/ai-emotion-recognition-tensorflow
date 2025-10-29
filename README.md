Emotion Recognition System using Deep Learning (FER2013 Dataset)

⚙️ Overview
Intelligent facial emotion recognition system using TensorFlow, OpenCV, and a custom Tkinter GUI.
Supports emotion detection from:

📁 Local image upload
📷 Webcam capture (single snapshot)
🎥 Real-time video analysis

Model trained on the FER2013 dataset, classifying: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.

The model is trained using the FER2013 dataset, a widely used facial expression dataset containing grayscale facial images classified into 7 emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.

🧠 Technologies Used
Python 3
TensorFlow / Keras — Deep Learning (CNN)
OpenCV — Face detection & camera handling
Tkinter (GUI) — Graphical User Interface
Pillow — Image processing
NumPy — Data manipulation

🚀 Features

✔ Graphical interface with interactive menu
✔ Automatic face detection & cropping (best face in the image)
✔ Emotion predictions shown clearly below the image
✔ Works with local images, camera capture, and real-time video
✔ Auto-scaling of large images (no UI breaking)
✔ Easy to extend, well-structured, modular code

📦 Installation
pip install tensorflow opencv-python pillow numpy

▶️ How to Run
python interfaz_grafica.py

📁 Project Structure

/EmotionRecognition
│── entrenamiento_modelo.py   # Train the CNN model (FER2013)
│── detector_emociones.py     # Load model & predict
│── interfaz_grafica.py       # Tkinter GUI with 3 options
│── captura_imagen.py         # Preprocessing helper
│── paths.py                  # Safe path handling
│── /models                   # Saved trained model (.h5)

------------------------------------------------------------------------------------------------------------------------------------------------
Sistema de Reconocimiento de Emociones con Deep Learning (Dataset FER2013)
⚙️ Descripción General

Sistema inteligente de reconocimiento de emociones faciales desarrollado con TensorFlow, OpenCV y una interfaz gráfica en Tkinter.
Permite detectar emociones mediante:

📁 Carga de imagen local
📷 Captura instantánea con cámara web
🎥 Análisis en tiempo real

Modelo entrenado con el dataset FER2013, que clasifica: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.

🧠 Tecnologías Utilizadas

Python 3
TensorFlow / Keras (modelo CNN)
OpenCV (detección facial y cámara)
Tkinter (interfaz gráfica)
Pillow (procesamiento de imagen)
NumPy (manejo de datos)

🚀 Características

✔ Interfaz gráfica con menú interactivo
✔ Detección automática del rostro principal
✔ Predicción mostrada claramente debajo de la imagen
✔ Compatible con imágenes, captura de cámara y tiempo real
✔ Autoescalado inteligente para evitar imágenes muy grandes
✔ Código limpio, modular y fácil de extender

📦 Instalación
pip install tensorflow opencv-python pillow numpy

▶️ Cómo Ejecutarlo
python interfaz_grafica.py

📁 Estructura del Proyecto

/EmotionRecognition
│── entrenamiento_modelo.py
│── detector_emociones.py
│── interfaz_grafica.py
│── captura_imagen.py
│── paths.py
│── /models

