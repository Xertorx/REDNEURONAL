# ============================================================================
# ARQUITECTURA DE LA RED NEURONAL PARA DETECCIÓN DE PLACAS
# ============================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, ResNet50
import logging

logger = logging.getLogger(__name__)

# ============================================================================
# RED NEURONAL PARA DETECCIÓN DE PLACAS (YOLO-LIKE CUSTOM)
# ============================================================================

class PlateDetectionModel:
    """
    Red neuronal convolucional personalizada para detectar placas vehiculares.
    Arquitectura inspirada en YOLO pero completamente personalizada.
    """
    
    def __init__(self, input_shape=(416, 416, 3), num_anchors=3):
        """
        Inicializa el modelo de detección.
        
        Args:
            input_shape: Forma de entrada (altura, ancho, canales)
            num_anchors: Número de anchors/cuadros de predicción
        """
        self.input_shape = input_shape
        self.num_anchors = num_anchors
        self.model = None
        
    def build_model(self):
        """
        Construye la arquitectura completa de la red neuronal.
        """
        logger.info("Construyendo modelo de detección de placas...")
        
        inputs = keras.Input(shape=self.input_shape, name='input_image')
        
        # ====== BACKBONE (Extractor de características) ======
        
        # Bloque 1: Primeras convoluciones
        x = layers.Conv2D(32, (3, 3), padding='same', activation='relu', 
                         name='conv_1a')(inputs)
        x = layers.BatchNormalization(name='bn_1a')(x)
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu', 
                         name='conv_1b')(x)
        x = layers.BatchNormalization(name='bn_1b')(x)
        x = layers.MaxPooling2D((2, 2), name='pool_1')(x)
        x = layers.Dropout(0.2)(x)
        
        # Bloque 2: Extracción de características de nivel medio
        x = layers.Conv2D(128, (3, 3), padding='same', activation='relu', 
                         name='conv_2a')(x)
        x = layers.BatchNormalization(name='bn_2a')(x)
        x = layers.Conv2D(128, (3, 3), padding='same', activation='relu', 
                         name='conv_2b')(x)
        x = layers.BatchNormalization(name='bn_2b')(x)
        x = layers.MaxPooling2D((2, 2), name='pool_2')(x)
        x = layers.Dropout(0.2)(x)
        
        # Bloque 3: Características de nivel más profundo
        x = layers.Conv2D(256, (3, 3), padding='same', activation='relu', 
                         name='conv_3a')(x)
        x = layers.BatchNormalization(name='bn_3a')(x)
        x = layers.Conv2D(256, (3, 3), padding='same', activation='relu', 
                         name='conv_3b')(x)
        x = layers.BatchNormalization(name='bn_3b')(x)
        x = layers.MaxPooling2D((2, 2), name='pool_3')(x)
        x = layers.Dropout(0.3)(x)
        
        # Bloque 4: Características de alto nivel
        x = layers.Conv2D(512, (3, 3), padding='same', activation='relu', 
                         name='conv_4a')(x)
        x = layers.BatchNormalization(name='bn_4a')(x)
        x = layers.Conv2D(512, (3, 3), padding='same', activation='relu', 
                         name='conv_4b')(x)
        x = layers.BatchNormalization(name='bn_4b')(x)
        x = layers.MaxPooling2D((2, 2), name='pool_4')(x)
        x = layers.Dropout(0.3)(x)
        
        # ====== CUELLO DE BOTELLA (Bottleneck) ======
        x = layers.Conv2D(1024, (3, 3), padding='same', activation='relu', 
                         name='bottleneck_1')(x)
        x = layers.BatchNormalization(name='bn_bottleneck_1')(x)
        x = layers.Conv2D(512, (3, 3), padding='same', activation='relu', 
                         name='bottleneck_2')(x)
        x = layers.BatchNormalization(name='bn_bottleneck_2')(x)
        x = layers.Dropout(0.4)(x)
        
        # ====== HEAD (Predicción de detección) ======
        # El mapa de características es 26x26 tras 4 MaxPooling(2,2) sobre 416x416,
        # que coincide con el grid de las etiquetas [batch, 26, 26, 18].
        
        # Predicción de bounding boxes
        # Para cada punto en el mapa: x, y, ancho, alto, confianza (5) + clase (1)
        predictions = layers.Conv2D(
            self.num_anchors * 6,  # 4 coords + 1 confianza + 1 clase
            (1, 1),
            padding='same',
            activation='sigmoid',  # Para valores entre 0-1
            name='predictions'
        )(x)
        
        # Crear modelo
        self.model = models.Model(inputs=inputs, outputs=predictions, 
                                 name='PlateDetectionModel')
        
        logger.info("Modelo de detección construido exitosamente")
        logger.info(f"Parámetros totales: {self.model.count_params():,}")
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compila el modelo con función de pérdida personalizada.
        """
        if self.model is None:
            self.build_model()
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        # Usar pérdida personalizada para detección
        self.model.compile(
            optimizer=optimizer,
            loss=self._detection_loss,
            metrics=['mae', self._iou_metric]
        )
        logger.info("Modelo compilado exitosamente")
        
    @staticmethod
    def _detection_loss(y_true, y_pred):
        """
        Función de pérdida personalizada para detección de objetos.
        Combina pérdida de localización y confianza.
        """
        # Separar coordenadas y confianza
        pred_coords = y_pred[..., :4]      # x, y, w, h
        pred_conf = y_pred[..., 4:5]       # confianza
        pred_class = y_pred[..., 5:6]      # clase
        
        true_coords = y_true[..., :4]
        true_conf = y_true[..., 4:5]
        true_class = y_true[..., 5:6]
        
        # Pérdida de coordenadas (MSE)
        coord_loss = keras.losses.mse(true_coords, pred_coords)
        
        # Pérdida de confianza (Binary CrossEntropy)
        conf_loss = keras.losses.binary_crossentropy(true_conf, pred_conf)
        
        # Pérdida de clase
        class_loss = keras.losses.binary_crossentropy(true_class, pred_class)
        
        # Pérdida total ponderada
        total_loss = coord_loss * 5 + conf_loss * 1 + class_loss * 1
        
        return total_loss
    
    @staticmethod
    def _iou_metric(y_true, y_pred):
        """
        Métrica IoU (Intersection over Union) para evaluar precisión de detección.
        """
        def compute_iou(box1, box2):
            """Calcula IoU entre dos cajas"""
            x1 = tf.maximum(box1[0], box2[0])
            y1 = tf.maximum(box1[1], box2[1])
            x2 = tf.minimum(box1[2], box2[2])
            y2 = tf.minimum(box1[3], box2[3])
            
            intersection = tf.maximum(0.0, x2 - x1) * tf.maximum(0.0, y2 - y1)
            box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
            box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
            union = box1_area + box2_area - intersection
            
            return intersection / (union + 1e-7)
        
        return compute_iou(y_true[..., :4], y_pred[..., :4])
    
    def summary(self):
        """Muestra el resumen del modelo"""
        if self.model is None:
            self.build_model()
        return self.model.summary()


# ============================================================================
# RED NEURONAL PARA OCR (RECONOCIMIENTO DE CARACTERES EN PLACAS)
# ============================================================================

class PlateOCRModel:
    """
    Red neuronal para reconocimiento óptico de caracteres en placas vehiculares.
    Utiliza CNN + RNN para secuencias de caracteres.
    """
    
    def __init__(self, input_shape=(50, 200, 3), num_chars=36, max_length=6):
        """
        Inicializa el modelo OCR.
        
        Args:
            input_shape: Forma de entrada de la placa (altura, ancho, canales)
            num_chars: Número de caracteres posibles
            max_length: Longitud máxima de la placa
        """
        self.input_shape = input_shape
        self.num_chars = num_chars
        self.max_length = max_length
        self.model = None
        
    def build_model(self):
        """
        Construye arquitectura CNN + RNN para OCR.
        """
        logger.info("Construyendo modelo OCR...")
        
        inputs = keras.Input(shape=self.input_shape, name='plate_image')
        
        # ====== PARTE CNN: Extracción de características ======
        x = layers.Conv2D(32, (3, 3), padding='same', activation='relu', 
                         name='cnn_conv_1')(inputs)
        x = layers.BatchNormalization(name='cnn_bn_1')(x)
        x = layers.MaxPooling2D((2, 2), name='cnn_pool_1')(x)
        
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu', 
                         name='cnn_conv_2')(x)
        x = layers.BatchNormalization(name='cnn_bn_2')(x)
        x = layers.MaxPooling2D((2, 2), name='cnn_pool_2')(x)
        
        x = layers.Conv2D(128, (3, 3), padding='same', activation='relu', 
                         name='cnn_conv_3')(x)
        x = layers.BatchNormalization(name='cnn_bn_3')(x)
        x = layers.Dropout(0.3)(x)
        
        # Reshape para RNN
        # De (batch, height, width, channels) a (batch, time_steps, features)
        x = layers.Reshape((x.shape[1] * x.shape[2], x.shape[3]))(x)
        
        # ====== PARTE RNN: Secuencia de caracteres ======
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True), 
                                name='bi_lstm_1')(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True), 
                                name='bi_lstm_2')(x)
        
        # Capa densa para clasificación de caracteres en cada posición temporal
        x = layers.Dense(self.num_chars, activation='softmax', 
                        name='dense_output')(x)
        
        # Adaptar salida a formato de máxima longitud
        outputs = layers.Lambda(
            lambda x: x[:, :self.max_length, :],
            output_shape=(self.max_length, self.num_chars),
            name='trimmed_output'
        )(x)
        
        self.model = models.Model(inputs=inputs, outputs=outputs, 
                                 name='PlateOCRModel')
        
        logger.info("Modelo OCR construido exitosamente")
        logger.info(f"Parámetros totales: {self.model.count_params():,}")
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compila el modelo OCR"""
        if self.model is None:
            self.build_model()
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        logger.info("Modelo OCR compilado exitosamente")

    def summary(self):
        """Muestra el resumen del modelo"""
        if self.model is None:
            self.build_model()
        return self.model.summary()


# ============================================================================
# RED NEURONAL PARA CLASIFICACIÓN (Color, Marca, Tipo de Placa)
# ============================================================================

class ClassificationModel:
    """
    Red neuronal para clasificar características del vehículo.
    Predice: color, marca, tipo de placa, origen.
    """
    
    def __init__(self, input_shape=(224, 224, 3), num_classes=10):
        """
        Inicializa el modelo de clasificación.
        
        Args:
            input_shape: Forma de entrada
            num_classes: Número de clases a predecir
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self):
        """
        Construye modelo de clasificación basado en MobileNetV2.
        """
        logger.info("Construyendo modelo de clasificación...")
        
        # Usar transfer learning con MobileNetV2 (modelo preentrenado)
        base_model = MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet'
        )
        
        # Congelar capas base
        base_model.trainable = False
        
        # Agregar capas personalizadas
        inputs = keras.Input(shape=self.input_shape)
        x = layers.Lambda(lambda image: tf.keras.applications.mobilenet_v2.preprocess_input(image))(inputs)
        
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = models.Model(inputs, outputs, name='ClassificationModel')
        
        logger.info("Modelo de clasificación construido")
        logger.info(f"Parámetros totales: {self.model.count_params():,}")
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compila el modelo de clasificación"""
        if self.model is None:
            self.build_model()
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        )
        logger.info("Modelo de clasificación compilado")

    def summary(self):
        """Muestra el resumen del modelo"""
        if self.model is None:
            self.build_model()
        return self.model.summary()


# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

def create_all_models(config):
    """
    Crea todos los modelos necesarios para el sistema completo.
    """
    logger.info("Creando todos los modelos de la red neuronal...")
    
    # Modelo de detección
    detection_model = PlateDetectionModel(
        input_shape=(*config['DETECTION_CONFIG']['input_size'], 3),
        num_anchors=3
    )
    detection_model.build_model()
    detection_model.compile_model(learning_rate=config['DETECTION_CONFIG']['learning_rate'])
    
    # Modelo OCR
    ocr_model = PlateOCRModel(
        input_shape=(*config['OCR_CONFIG']['input_size'], 3),
        num_chars=config['OCR_CONFIG']['num_characters'],
        max_length=config['OCR_CONFIG']['max_plate_length']
    )
    ocr_model.build_model()
    ocr_model.compile_model(learning_rate=config['OCR_CONFIG']['learning_rate'])
    
    # Modelo de clasificación para color
    color_classifier = ClassificationModel(
        input_shape=(224, 224, 3),
        num_classes=len(config['CAR_COLORS'])
    )
    color_classifier.build_model()
    color_classifier.compile_model()
    
    # Modelo de clasificación para marca
    brand_classifier = ClassificationModel(
        input_shape=(224, 224, 3),
        num_classes=len(config['CAR_BRANDS'])
    )
    brand_classifier.build_model()
    brand_classifier.compile_model()
    
    # Modelo de clasificación para tipo de placa
    plate_type_classifier = ClassificationModel(
        input_shape=(200, 50, 3),
        num_classes=len(config['PLATE_TYPES'])
    )
    plate_type_classifier.build_model()
    plate_type_classifier.compile_model()
    
    logger.info("Todos los modelos creados y compilados exitosamente")
    
    return {
        'detection': detection_model,
        'ocr': ocr_model,
        'color_classifier': color_classifier,
        'brand_classifier': brand_classifier,
        'plate_type_classifier': plate_type_classifier
    }
