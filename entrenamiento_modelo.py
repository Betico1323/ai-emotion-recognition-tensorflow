# entrenamiento_modelo.py (versión final y robusta)

# --- FIX de import robusto para paths.py ---
try:
    from paths import TRAIN_DIR, TEST_DIR, MODELS_DIR
except ModuleNotFoundError:
    import os, sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from paths import TRAIN_DIR, TEST_DIR, MODELS_DIR
# --- FIN FIX ---

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# ====== Hiperparámetros / Constantes ======
IMG_SIZE    = 48
NUM_CLASSES = 7
BATCH       = 64
EPOCHS      = 20  

# ====== Data ======
def cargar_datos():
    """
    Carga FER-2013 desde /FER-2013/train y /FER-2013/test usando rutas de paths.py.
    """
    datagen = ImageDataGenerator(rescale=1.0/255.0)

    train_generator = datagen.flow_from_directory(
        str(TRAIN_DIR),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        color_mode='grayscale',
        class_mode='categorical',
        shuffle=True
    )

    val_generator = datagen.flow_from_directory(
        str(TEST_DIR),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        color_mode='grayscale',
        class_mode='categorical',
        shuffle=False
    )

    print("Clases detectadas (train):", train_generator.class_indices)
    return train_generator, val_generator

# ====== Modelo ======
def construir_modelo():
    """
    CNN simple para FER-2013 (48x48x1).
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(optimizer=Adam(1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()
    return model

# ====== Entrenamiento ======
def entrenar_modelo(modelo, train_gen, val_gen, epochs=EPOCHS):
    history = modelo.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        verbose=1
    )
    return history

# ====== Guardado ======
def guardar_modelo(modelo, nombre_archivo="modelo_emociones.h5"):
    ruta = MODELS_DIR / nombre_archivo
    modelo.save(str(ruta))
    print(f"✅ Modelo guardado en: {ruta}")

# ====== Main ======
if __name__ == "__main__":
    train_gen, val_gen = cargar_datos()
    modelo = construir_modelo()
    _ = entrenar_modelo(modelo, train_gen, val_gen, epochs=EPOCHS)
    guardar_modelo(modelo)
