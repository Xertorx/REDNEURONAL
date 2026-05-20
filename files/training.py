# ============================================================================
# MÓDULO DE ENTRENAMIENTO DE LAS REDES NEURONALES
# ============================================================================

import tensorflow as tf
from tensorflow import keras
import numpy as np
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Clase para entrenar todos los modelos de la red neuronal.
    Maneja el flujo completo de entrenamiento, validación y guardado.
    """
    
    def __init__(self, models_dict, config):
        """
        Inicializa el entrenador.
        
        Args:
            models_dict: Diccionario con todos los modelos
            config: Configuración del proyecto
        """
        self.models = models_dict
        self.config = config
        self.history = {}
        
    def train_detection_model(self, train_data, val_data, epochs=None, batch_size=None):
        """
        Entrena el modelo de detección de placas.
        
        Args:
            train_data: Datos de entrenamiento (X_train, y_train)
            val_data: Datos de validación (X_val, y_val)
            epochs: Número de épocas
            batch_size: Tamaño del lote
        """
        epochs = epochs or self.config['DETECTION_CONFIG']['epochs']
        batch_size = batch_size or self.config['DETECTION_CONFIG']['batch_size']
        
        logger.info(f"Iniciando entrenamiento del modelo de detección...")
        logger.info(f"Épocas: {epochs}, Batch size: {batch_size}")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        # Callbacks
        callbacks = self._create_callbacks('detection')
        
        # Entrenar
        history = self.models['detection'].model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['detection'] = history
        logger.info("Entrenamiento del modelo de detección completado")
        
        return history
    
    def train_ocr_model(self, train_data, val_data, epochs=None, batch_size=None):
        """
        Entrena el modelo OCR.
        
        Args:
            train_data: Datos de entrenamiento (X_train, y_train)
            val_data: Datos de validación (X_val, y_val)
            epochs: Número de épocas
            batch_size: Tamaño del lote
        """
        epochs = epochs or self.config['OCR_CONFIG']['epochs']
        batch_size = batch_size or self.config['OCR_CONFIG']['batch_size']
        
        logger.info(f"Iniciando entrenamiento del modelo OCR...")
        logger.info(f"Épocas: {epochs}, Batch size: {batch_size}")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        callbacks = self._create_callbacks('ocr')
        
        history = self.models['ocr'].model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['ocr'] = history
        logger.info("Entrenamiento del modelo OCR completado")
        
        return history
    
    def train_color_classifier(self, train_data, val_data, epochs=50, batch_size=32):
        """
        Entrena el clasificador de colores.
        """
        logger.info("Iniciando entrenamiento del clasificador de colores...")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        callbacks = self._create_callbacks('color_classifier')
        
        history = self.models['color_classifier'].model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['color_classifier'] = history
        logger.info("Entrenamiento del clasificador de colores completado")
        
        return history
    
    def train_brand_classifier(self, train_data, val_data, epochs=50, batch_size=32):
        """
        Entrena el clasificador de marcas.
        """
        logger.info("Iniciando entrenamiento del clasificador de marcas...")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        callbacks = self._create_callbacks('brand_classifier')
        
        history = self.models['brand_classifier'].model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['brand_classifier'] = history
        logger.info("Entrenamiento del clasificador de marcas completado")
        
        return history
    
    def train_plate_type_classifier(self, train_data, val_data, epochs=50, batch_size=32):
        """
        Entrena el clasificador de tipos de placa.
        """
        logger.info("Iniciando entrenamiento del clasificador de tipos de placa...")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        callbacks = self._create_callbacks('plate_type_classifier')
        
        history = self.models['plate_type_classifier'].model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.history['plate_type_classifier'] = history
        logger.info("Entrenamiento del clasificador de tipos de placa completado")
        
        return history
    
    def _create_callbacks(self, model_name):
        """
        Crea callbacks para el entrenamiento.
        
        Args:
            model_name: Nombre del modelo
            
        Returns:
            Lista de callbacks
        """
        callbacks = []
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=self.config[f"{model_name.upper()}_CONFIG" if "_" in model_name else 'DETECTION_CONFIG'].get(
                'early_stopping_patience', 10),
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Model checkpoint
        checkpoint_path = self.config['MODELS_DIR'] / f"{model_name}_best.h5"
        checkpoint = keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        callbacks.append(checkpoint)
        
        # Learning rate reduction
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Tensorboard
        log_dir = self.config['LOGS_DIR'] / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        tensorboard = keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
            update_freq='epoch'
        )
        callbacks.append(tensorboard)
        
        return callbacks
    
    def save_all_models(self, save_dir=None):
        """
        Guarda todos los modelos entrenados.
        
        Args:
            save_dir: Directorio donde guardar
        """
        if save_dir is None:
            save_dir = self.config['MODELS_DIR']
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for model_name, model_obj in self.models.items():
            try:
                model_path = save_dir / f"{model_name}_model.h5"
                model_obj.model.save(str(model_path))
                logger.info(f"Modelo {model_name} guardado en {model_path}")
            except Exception as e:
                logger.error(f"Error guardando modelo {model_name}: {e}")
    
    def load_models(self, load_dir=None):
        """
        Carga modelos entrenados.
        
        Args:
            load_dir: Directorio de donde cargar
        """
        if load_dir is None:
            load_dir = self.config['MODELS_DIR']
        
        load_dir = Path(load_dir)
        
        for model_name in self.models.keys():
            try:
                model_path = load_dir / f"{model_name}_model.h5"
                if model_path.exists():
                    self.models[model_name].model = keras.models.load_model(str(model_path))
                    logger.info(f"Modelo {model_name} cargado desde {model_path}")
            except Exception as e:
                logger.error(f"Error cargando modelo {model_name}: {e}")
    
    def get_training_history(self, model_name=None):
        """
        Retorna el histórico de entrenamiento.
        
        Args:
            model_name: Nombre del modelo (si None, retorna todos)
            
        Returns:
            Histórico del modelo o de todos
        """
        if model_name:
            return self.history.get(model_name)
        return self.history


class DataGenerator:
    """
    Generador de datos para entrenamiento con augmentación en tiempo real.
    """
    
    def __init__(self, config):
        """
        Inicializa el generador.
        
        Args:
            config: Configuración del proyecto
        """
        self.config = config
        
    def get_detection_data_generator(self):
        """
        Crea generador de datos para detección con augmentación.
        """
        augmentation = self.config['IMAGE_CONFIG']['preprocessing']['augmentation']
        
        return keras.preprocessing.image.ImageDataGenerator(
            rotation_range=augmentation['rotation'],
            horizontal_flip=augmentation['horizontal_flip'],
            brightness_range=[1 - augmentation['brightness'], 1 + augmentation['brightness']],
            zoom_range=0.2,
            fill_mode='nearest'
        )
    
    def get_ocr_data_generator(self):
        """
        Crea generador de datos para OCR con augmentación.
        """
        return keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            fill_mode='nearest'
        )
    
    def get_classification_data_generator(self):
        """
        Crea generador de datos para clasificación con augmentación.
        """
        return keras.preprocessing.image.ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
    
    @staticmethod
    def normalize_image(image, mean=None, std=None):
        """
        Normaliza una imagen.
        """
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]
        
        image = image.astype(np.float32) / 255.0
        image = (image - np.array(mean)) / np.array(std)
        
        return image


# ============================================================================
# FUNCIONES AUXILIARES DE ENTRENAMIENTO
# ============================================================================

def create_dummy_training_data(config):
    """
    Crea datos de entrenamiento ficticios para demostración.
    En producción, estos vendrían de un dataset real.
    
    Returns:
        Tuplas de (train_data, val_data) para cada modelo
    """
    logger.info("Creando datos de entrenamiento ficticios para demostración...")
    
    # Datos para detección
    X_train_detection = np.random.rand(100, 416, 416, 3)
    y_train_detection = np.random.rand(100, 26, 26, 18)  # 3 anchors * 6 outputs
    
    X_val_detection = np.random.rand(20, 416, 416, 3)
    y_val_detection = np.random.rand(20, 26, 26, 18)
    
    # Datos para OCR
    X_train_ocr = np.random.rand(500, 50, 200, 3)
    y_train_ocr = np.eye(36)[np.random.randint(0, 36, (500, 6))]  # One-hot encoded
    
    X_val_ocr = np.random.rand(100, 50, 200, 3)
    y_val_ocr = np.eye(36)[np.random.randint(0, 36, (100, 6))]
    
    # Datos para clasificadores
    X_train_class = np.random.rand(300, 224, 224, 3)
    y_train_class = np.eye(10)[np.random.randint(0, 10, 300)]
    
    X_val_class = np.random.rand(60, 224, 224, 3)
    y_val_class = np.eye(10)[np.random.randint(0, 10, 60)]
    
    logger.info("Datos de entrenamiento ficticios creados exitosamente")
    
    return {
        'detection': ((X_train_detection, y_train_detection), (X_val_detection, y_val_detection)),
        'ocr': ((X_train_ocr, y_train_ocr), (X_val_ocr, y_val_ocr)),
        'classification': ((X_train_class, y_train_class), (X_val_class, y_val_class))
    }
