from pathlib import Path

# Raíz del proyecto 
BASE_DIR = Path(__file__).resolve().parent

# Dataset FER-2013 
DATA_DIR  = BASE_DIR / "FER-2013"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR  = DATA_DIR / "test"

# Carpeta para guardar/cargar el modelo
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
