# ============================================================================
# MÓDULO DE PREDICCIÓN E INFERENCIA
# ============================================================================

import cv2
import numpy as np
import logging
from pathlib import Path
import tensorflow as tf
from PIL import Image

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Preprocesa imágenes para entrada en los modelos.
    """
    
    @staticmethod
    def load_image(image_path):
        """
        Carga una imagen desde archivo.
        
        Args:
            image_path: Ruta a la imagen
            
        Returns:
            Imagen en formato RGB
        """
        if isinstance(image_path, str):
            image_path = Path(image_path)
        
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"No se pudo cargar la imagen: {image_path}")
            
            # Convertir BGR a RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            logger.info(f"Imagen cargada exitosamente: {image_path}, Shape: {image.shape}")
            
            return image
        except Exception as e:
            logger.error(f"Error cargando imagen {image_path}: {e}")
            raise
    
    @staticmethod
    def resize_image(image, size):
        """
        Redimensiona una imagen.
        
        Args:
            image: Imagen a redimensionar
            size: Tupla (ancho, alto)
            
        Returns:
            Imagen redimensionada
        """
        return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    
    @staticmethod
    def normalize_image(image, mean=None, std=None):
        """
        Normaliza una imagen.
        
        Args:
            image: Imagen a normalizar
            mean: Media de normalización
            std: Desviación estándar
            
        Returns:
            Imagen normalizada
        """
        if mean is None:
            mean = np.array([0.485, 0.456, 0.406])
        if std is None:
            std = np.array([0.229, 0.224, 0.225])
        
        # Convertir a float32
        image = image.astype(np.float32) / 255.0
        
        # Normalizar
        image = (image - mean) / std
        
        return image
    
    @staticmethod
    def prepare_for_detection(image_path, input_size=(416, 416)):
        """
        Prepara imagen para el modelo de detección.
        
        Args:
            image_path: Ruta a la imagen
            input_size: Tamaño de entrada del modelo
            
        Returns:
            Imagen preprocesada y datos originales
        """
        # Cargar imagen
        original_image = ImagePreprocessor.load_image(image_path)
        original_shape = original_image.shape
        
        # Redimensionar
        resized = ImagePreprocessor.resize_image(original_image, (input_size[1], input_size[0]))
        
        # Normalizar
        normalized = ImagePreprocessor.normalize_image(resized)
        
        # Agregar dimensión de batch
        batch = np.expand_dims(normalized, axis=0)
        
        return batch, original_image, original_shape
    
    @staticmethod
    def prepare_for_ocr(image_roi, input_size=(200, 50)):
        """
        Prepara una región de interés (placa) para OCR.
        
        Args:
            image_roi: Región de la placa
            input_size: Tamaño esperado
            
        Returns:
            Imagen preprocesada
        """
        # Redimensionar (input_size es (alto, ancho); cv2.resize espera (ancho, alto))
        resized = ImagePreprocessor.resize_image(image_roi, (input_size[1], input_size[0]))
        
        # Normalizar
        normalized = ImagePreprocessor.normalize_image(resized)
        
        # Agregar dimensión de batch y canal
        batch = np.expand_dims(normalized, axis=0)
        
        return batch
    
    @staticmethod
    def prepare_for_classification(image, input_size=(224, 224)):
        """
        Prepara imagen para clasificadores.
        
        Args:
            image: Imagen original
            input_size: Tamaño esperado
            
        Returns:
            Imagen preprocesada
        """
        # Redimensionar
        resized = ImagePreprocessor.resize_image(image, (input_size[1], input_size[0]))
        
        # Normalizar
        normalized = ImagePreprocessor.normalize_image(resized)
        
        # Agregar dimensión de batch
        batch = np.expand_dims(normalized, axis=0)
        
        return batch


class PlateDetector:
    """
    Realiza detección de placas en imágenes.
    """
    
    def __init__(self, model, confidence_threshold=0.5, nms_threshold=0.4):
        """
        Inicializa el detector.
        
        Args:
            model: Modelo de detección
            confidence_threshold: Umbral de confianza
            nms_threshold: Umbral de NMS
        """
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
    
    def detect(self, image_path):
        """
        Detecta placas en una imagen.
        
        Args:
            image_path: Ruta a la imagen
            
        Returns:
            Lista de detecciones (x, y, w, h, confianza)
        """
        logger.info(f"Detectando placas en {image_path}...")
        
        # Preparar imagen
        batch, original, orig_shape = ImagePreprocessor.prepare_for_detection(image_path)
        
        # Realizar predicción
        predictions = self.model.predict(batch, verbose=0)
        
        # Procesar predicciones
        detections = self._process_predictions(
            predictions[0], 
            original, 
            orig_shape
        )
        
        logger.info(f"Se encontraron {len(detections)} placas potenciales")
        
        return detections, original
    
    def _process_predictions(self, predictions, original_image, orig_shape):
        """
        Procesa las predicciones del modelo.
        
        Args:
            predictions: Salida del modelo
            original_image: Imagen original
            orig_shape: Forma original de la imagen
            
        Returns:
            Lista de detecciones procesadas
        """
        detections = []
        
        # Umbralizar por confianza
        height, width = predictions.shape[:2]
        
        for y in range(height):
            for x in range(width):
                # Extraer confianza para cada anchor
                confidence = predictions[y, x, 4]  # Asumiendo índice 4 para confianza
                
                if confidence > self.confidence_threshold:
                    # Convertir coordenadas
                    # Esto es una simplificación; en producción se haría más complejo
                    center_x = (x + predictions[y, x, 0]) * (orig_shape[1] / width)
                    center_y = (y + predictions[y, x, 1]) * (orig_shape[0] / height)
                    box_w = predictions[y, x, 2] * orig_shape[1]
                    box_h = predictions[y, x, 3] * orig_shape[0]
                    
                    detection = {
                        'x': int(center_x - box_w / 2),
                        'y': int(center_y - box_h / 2),
                        'w': int(box_w),
                        'h': int(box_h),
                        'confidence': float(confidence)
                    }
                    
                    detections.append(detection)
        
        # Aplicar NMS (Non-Maximum Suppression)
        detections = self._apply_nms(detections)
        
        return detections
    
    def _apply_nms(self, detections):
        """
        Aplica Non-Maximum Suppression para eliminar detecciones duplicadas.
        """
        if not detections:
            return []
        
        # Ordenar por confianza
        detections = sorted(detections, key=lambda d: d['confidence'], reverse=True)
        
        keep = []
        while detections:
            current = detections.pop(0)
            keep.append(current)
            
            # Eliminar detecciones que se solapan demasiado
            remaining = []
            for det in detections:
                iou = self._compute_iou(current, det)
                if iou < self.nms_threshold:
                    remaining.append(det)
            
            detections = remaining
        
        return keep
    
    @staticmethod
    def _compute_iou(box1, box2):
        """
        Calcula IoU entre dos cajas.
        """
        x1_min, y1_min = box1['x'], box1['y']
        x1_max, y1_max = box1['x'] + box1['w'], box1['y'] + box1['h']
        
        x2_min, y2_min = box2['x'], box2['y']
        x2_max, y2_max = box2['x'] + box2['w'], box2['y'] + box2['h']
        
        # Intersección
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Unión
        box1_area = box1['w'] * box1['h']
        box2_area = box2['w'] * box2['h']
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area


class PlateOCR:
    """
    Realiza reconocimiento óptico de caracteres en placas.
    """
    
    def __init__(self, model, character_set='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'):
        """
        Inicializa el OCR.
        
        Args:
            model: Modelo OCR
            character_set: Caracteres válidos
        """
        self.model = model
        self.character_set = character_set
        self.char_to_idx = {c: i for i, c in enumerate(character_set)}
        self.idx_to_char = {i: c for i, c in enumerate(character_set)}
    
    def recognize(self, plate_image):
        """
        Reconoce los caracteres en una placa.
        
        Args:
            plate_image: Imagen de la placa (numpy array)
            
        Returns:
            Texto reconocido
        """
        logger.info("Realizando OCR en placa detectada...")
        
        # Preparar imagen
        batch = ImagePreprocessor.prepare_for_ocr(plate_image, input_size=(200, 50))
        
        # Predicción
        predictions = self.model.predict(batch, verbose=0)
        
        # Procesar predicciones
        text = self._decode_predictions(predictions[0])
        
        logger.info(f"Texto reconocido: {text}")
        
        return text
    
    def _decode_predictions(self, predictions):
        """
        Decodifica las predicciones en texto.
        
        Args:
            predictions: Salida del modelo (time_steps, num_classes)
            
        Returns:
            Texto decodificado
        """
        text = ""
        
        for time_step in predictions:
            # Obtener clase con máxima probabilidad
            char_idx = np.argmax(time_step)
            
            # Convertir a carácter
            if char_idx in self.idx_to_char:
                char = self.idx_to_char[char_idx]
                
                # Evitar caracteres duplicados consecutivos
                if not text or text[-1] != char:
                    text += char
        
        return text


class VehicleClassifier:
    """
    Realiza clasificación de características del vehículo.
    """
    
    def __init__(self, color_model, brand_model, plate_type_model, 
                 color_classes, brand_classes, plate_type_classes):
        """
        Inicializa el clasificador.
        """
        self.color_model = color_model
        self.brand_model = brand_model
        self.plate_type_model = plate_type_model
        
        self.color_classes = color_classes
        self.brand_classes = brand_classes
        self.plate_type_classes = plate_type_classes
        
        # Crear mapeos índice -> clase
        self.idx_to_color = {v: k for k, v in color_classes.items()}
        self.idx_to_brand = {v: k for k, v in brand_classes.items()}
        self.idx_to_plate_type = {v: k for k, v in plate_type_classes.items()}
    
    def classify_color(self, image):
        """
        Clasifica el color del vehículo.
        """
        batch = ImagePreprocessor.prepare_for_classification(image, input_size=(224, 224))
        predictions = self.color_model.predict(batch, verbose=0)
        
        class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        color = self.idx_to_color.get(class_idx, 'desconocido')
        
        logger.info(f"Color detectado: {color} (confianza: {confidence:.2f})")
        
        return color, confidence
    
    def classify_brand(self, image):
        """
        Clasifica la marca del vehículo.
        """
        batch = ImagePreprocessor.prepare_for_classification(image, input_size=(224, 224))
        predictions = self.brand_model.predict(batch, verbose=0)
        
        class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        brand = self.idx_to_brand.get(class_idx, 'desconocido')
        
        logger.info(f"Marca detectada: {brand} (confianza: {confidence:.2f})")
        
        return brand, confidence
    
    def classify_plate_type(self, plate_image):
        """
        Clasifica el tipo de placa.
        """
        batch = ImagePreprocessor.prepare_for_ocr(plate_image, input_size=(200, 50))
        predictions = self.plate_type_model.predict(batch, verbose=0)
        
        class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        plate_type = self.idx_to_plate_type.get(class_idx, 'desconocido')
        
        logger.info(f"Tipo de placa: {plate_type} (confianza: {confidence:.2f})")
        
        return plate_type, confidence


class CompleteVehicleAnalyzer:
    """
    Orquesta todo el sistema: detección, OCR y clasificación.
    """
    
    def __init__(self, models_dict, config):
        """
        Inicializa el analizador completo.
        """
        self.detector = PlateDetector(models_dict['detection'].model)
        self.ocr = PlateOCR(models_dict['ocr'].model)
        self.classifier = VehicleClassifier(
            models_dict['color_classifier'].model,
            models_dict['brand_classifier'].model,
            models_dict['plate_type_classifier'].model,
            config['CAR_COLORS'],
            config['CAR_BRANDS'],
            config['PLATE_TYPES']
        )
        self.config = config
    
    def analyze_image(self, image_path):
        """
        Analiza una imagen completa de vehículo.
        
        Args:
            image_path: Ruta a la imagen
            
        Returns:
            Diccionario con resultados completos
        """
        logger.info(f"Iniciando análisis completo de: {image_path}")
        
        results = {
            'image_path': str(image_path),
            'detections': [],
            'vehicle_info': {},
            'total_detections': 0
        }
        
        try:
            # Paso 1: Detectar placas
            detections, original_image = self.detector.detect(image_path)
            
            if not detections:
                logger.warning("No se detectaron placas en la imagen")
                results['message'] = "No se detectaron placas vehiculares"
                return results
            
            # Procesar cada detección
            for i, detection in enumerate(detections):
                logger.info(f"Procesando detección {i+1}/{len(detections)}")
                
                # Extraer región de la placa
                plate_roi = original_image[
                    detection['y']:detection['y']+detection['h'],
                    detection['x']:detection['x']+detection['w']
                ]
                
                if plate_roi.size == 0:
                    logger.warning(f"ROI inválido para detección {i+1}")
                    continue
                
                detection_result = {
                    'detection_number': i + 1,
                    'bounding_box': {
                        'x': detection['x'],
                        'y': detection['y'],
                        'width': detection['w'],
                        'height': detection['h'],
                        'confidence': detection['confidence']
                    }
                }
                
                # Paso 2: OCR
                plate_text = self.ocr.recognize(plate_roi)
                detection_result['plate_number'] = plate_text
                detection_result['plate_origin'] = self._determine_origin(plate_text)
                detection_result['plate_type'] = self.classifier.classify_plate_type(plate_roi)[0]
                
                # Paso 3: Clasificación del vehículo completo
                color, color_conf = self.classifier.classify_color(original_image)
                brand, brand_conf = self.classifier.classify_brand(original_image)
                
                detection_result['vehicle'] = {
                    'color': color,
                    'color_confidence': color_conf,
                    'brand': brand,
                    'brand_confidence': brand_conf
                }
                
                results['detections'].append(detection_result)
            
            results['total_detections'] = len(results['detections'])
            logger.info("Análisis completado exitosamente")
            
        except Exception as e:
            logger.error(f"Error durante el análisis: {e}")
            results['error'] = str(e)
        
        return results
    
    @staticmethod
    def _determine_origin(plate_text):
        """
        Determina el origen del vehículo basado en el formato de placa.
        """
        # Lógica simplificada para detectar origen basado en formato de placa
        if len(plate_text) > 6:
            return "importado"
        elif plate_text.startswith('TAXI'):
            return "taxi"
        else:
            return "nacional"
