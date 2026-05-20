# ============================================================================
# CONFIGURACIÓN DEL SISTEMA DE DETECCIÓN DE PLACAS VEHICULARES
# ============================================================================

import os
from pathlib import Path

# Directorios principales
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
RESULTS_DIR = BASE_DIR / 'results'

# Crear directorios si no existen
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# CONFIGURACIÓN DE LA RED NEURONAL - DETECCIÓN DE PLACAS
# ============================================================================

# Arquitectura CNN para detección de placas
DETECTION_CONFIG = {
    'model_name': 'plate_detector',
    'input_size': (416, 416),  # Tamaño de entrada de la red
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'optimizer': 'adam',
    'loss_function': 'binary_crossentropy',
    'activation': 'relu',
    'dropout_rate': 0.5,
    'early_stopping_patience': 10,
    'validation_split': 0.2
}

# Arquitectura CNN para OCR (reconocimiento de caracteres)
OCR_CONFIG = {
    'model_name': 'plate_ocr',
    'input_size': (200, 50),  # Altura x Ancho de la región de placa
    'batch_size': 64,
    'epochs': 80,
    'learning_rate': 0.001,
    'optimizer': 'adam',
    'loss_function': 'categorical_crossentropy',
    'num_characters': 36,  # 0-9, A-Z (incluyen caracteres especiales colombianos)
    'max_plate_length': 6,  # Máximo caracteres en placa
    'dropout_rate': 0.4,
    'early_stopping_patience': 8,
    'validation_split': 0.2
}

# ============================================================================
# CONFIGURACIÓN DE CLASIFICACIÓN ADICIONAL
# ============================================================================

# Clasificación de tipo de placa en Colombia
PLATE_TYPES = {
    'particular': 0,      # Placa común
    'oficial': 1,         # Placas estatales/gubernamentales
    'particular_verde': 2, # Vehículos híbridos/eléctricos
    'taxi': 3,            # Taxis amarillos
    'comercial': 4,       # Vehículos comerciales
    'moto': 5             # Motocicletas
}

# Clasificación de colores de carros
CAR_COLORS = {
    'blanco': 0,
    'negro': 1,
    'gris': 2,
    'rojo': 3,
    'azul': 4,
    'plata': 5,
    'verde': 6,
    'amarillo': 7,
    'cafe': 8,
    'rosa': 9
}

# Marcas de carros comunes
CAR_BRANDS = {
    'toyota': 0,
    'chevrolet': 1,
    'hyundai': 2,
    'mazda': 3,
    'honda': 4,
    'nissan': 5,
    'renault': 6,
    'volkswagen': 7,
    'ford': 8,
    'kia': 9,
    'bmw': 10,
    'mercedes': 11,
    'audi': 12,
    'volvo': 13,
    'mitsubishi': 14,
    'isuzu': 15,
    'suzuki': 16,
    'peugeot': 17,
    'otro': 18
}

# Origen del vehículo (para placas colombianas)
VEHICLE_ORIGIN = {
    'nacional': 0,
    'importado': 1,
    'taxi': 2,
    'transporte_publico': 3
}

# ============================================================================
# CONFIGURACIÓN DE PROCESAMIENTO DE IMÁGENES
# ============================================================================

IMAGE_CONFIG = {
    'input_format': 'JPEG',
    'accepted_formats': ['jpg', 'jpeg', 'png', 'bmp'],
    'max_image_size': (1920, 1440),
    'min_image_size': (320, 240),
    'preprocessing': {
        'normalize': True,
        'normalize_mean': [0.485, 0.456, 0.406],
        'normalize_std': [0.229, 0.224, 0.225],
        'augmentation': {
            'rotation': 15,
            'horizontal_flip': True,
            'brightness': 0.2,
            'contrast': 0.2,
            'shear': 0.1
        }
    }
}

# ============================================================================
# CONFIGURACIÓN DE DETECCIÓN
# ============================================================================

DETECTION_CONFIG_PARAMS = {
    'confidence_threshold': 0.5,     # Umbral de confianza para detección
    'nms_threshold': 0.4,             # Non-Maximum Suppression
    'min_plate_area': 100,            # Área mínima en píxeles
    'max_plate_area': 50000,          # Área máxima en píxeles
    'aspect_ratio_range': (2.0, 5.0)  # Relación ancho/alto esperada
}

# ============================================================================
# CARACTERES VÁLIDOS EN PLACAS COLOMBIANAS
# ============================================================================

VALID_PLATE_CHARACTERS = {
    'digits': '0123456789',
    'letters': 'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
    'special': '-'
}

# Formato típico de placa colombiana: ABC-1234 o ABC-1234DE
PLATE_FORMAT = {
    'old_format': 'LLL-DDDD',      # Letras-Números
    'new_format': 'LLL-DDDDLL',    # Letras-Números-Letras
    'motorcycle_format': 'LL-DDDD'  # Motos
}

# ============================================================================
# CONFIGURACIÓN DE LOGGING
# ============================================================================

LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': LOGS_DIR / 'plate_detection.log'
}

# ============================================================================
# CONFIGURACIÓN DE GPU/CPU
# ============================================================================

GPU_CONFIG = {
    'use_gpu': True,
    'gpu_memory_fraction': 0.8,
    'num_threads': 4,
    'seed': 42  # Para reproducibilidad
}
