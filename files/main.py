#!/usr/bin/env python3
# ============================================================================
# PROGRAMA PRINCIPAL - SISTEMA DE DETECCIÓN DE PLACAS VEHICULARES
# ============================================================================

import logging
import argparse
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import cv2

# Importar módulos personalizados
import config
from neural_networks import create_all_models
from training import ModelTrainer, DataGenerator, create_dummy_training_data
from inference import CompleteVehicleAnalyzer, ImagePreprocessor


# ============================================================================
# CONFIGURACIÓN DE LOGGING
# ============================================================================

def setup_logging():
    log_file = config.LOGS_DIR / f"vehicle_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info("Sistema de logging inicializado")
    return logger


logger = setup_logging()


# ============================================================================
# CARGA DE DATOS REALES DESDE CARPETA
# ============================================================================
#
# Estructura de carpetas esperada bajo <data_dir>/:
#
#   detection/
#     train/
#       images/   <- imágenes .jpg/.png del vehículo completo
#       labels/   <- archivos .txt en formato YOLO (clase cx cy w h, normalizados 0-1)
#     val/
#       images/
#       labels/
#
#   ocr/
#     train/
#       images/   <- recorte de la placa (.jpg/.png)
#       labels/   <- .txt con el texto exacto de la placa, ej: "ABC123"
#     val/
#       images/
#       labels/
#
#   classification/
#     train/
#       colors/   <- subcarpeta por clase: blanco/, negro/, gris/, ...
#       brands/   <- subcarpeta por marca: Toyota/, Chevrolet/, ...
#       plate_types/ <- subcarpeta por tipo: particular/, taxi/, ...
#     val/
#       colors/
#       brands/
#       plate_types/
#
# ============================================================================

CHARS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
CHAR_TO_IDX = {c: i for i, c in enumerate(CHARS)}

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def _load_images_from_dir(images_dir, target_size):
    """Carga todas las imágenes de un directorio y las redimensiona."""
    images_dir = Path(images_dir)
    images, names = [], []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() in IMG_EXTENSIONS:
            img = cv2.imread(str(p))
            if img is None:
                logger.warning(f"No se pudo leer: {p}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (target_size[1], target_size[0]))
            images.append(img.astype(np.float32) / 255.0)
            names.append(p.stem)
    return np.array(images), names


def load_detection_data(base_dir, img_size=416, grid=26, num_anchors=3):
    """
    Carga datos de detección en formato YOLO.
    Etiqueta: grid x grid x (num_anchors * 6)  — [cx, cy, w, h, conf, class]
    """
    base_dir = Path(base_dir)

    def _load_split(split):
        img_dir = base_dir / split / 'images'
        lbl_dir = base_dir / split / 'labels'
        if not img_dir.exists():
            return None, None

        X, y = [], []
        images, names = _load_images_from_dir(img_dir, (img_size, img_size))
        for i, name in enumerate(names):
            label_grid = np.zeros((grid, grid, num_anchors * 6), dtype=np.float32)
            txt = lbl_dir / f"{name}.txt"
            if txt.exists():
                with open(txt) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls, cx, cy, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                        gx = min(int(cx * grid), grid - 1)
                        gy = min(int(cy * grid), grid - 1)
                        # Asignar al primer anchor libre en esa celda
                        for a in range(num_anchors):
                            offset = a * 6
                            if label_grid[gy, gx, offset + 4] == 0:  # conf == 0 → libre
                                label_grid[gy, gx, offset:offset + 6] = [cx, cy, w, h, 1.0, cls]
                                break
            X.append(images[i])
            y.append(label_grid)
        return np.array(X), np.array(y)

    X_train, y_train = _load_split('train')
    X_val, y_val = _load_split('val')
    return (X_train, y_train), (X_val, y_val)


def load_ocr_data(base_dir, num_chars=36, max_length=6):
    """
    Carga datos OCR. Etiqueta: one-hot (max_length, num_chars).
    Cada .txt contiene el texto de la placa, ej: "ABC123"
    """
    base_dir = Path(base_dir)

    def _load_split(split):
        img_dir = base_dir / split / 'images'
        lbl_dir = base_dir / split / 'labels'
        if not img_dir.exists():
            return None, None

        ocr_input = config.OCR_CONFIG['input_size']  # (alto, ancho)
        images, names = _load_images_from_dir(img_dir, ocr_input)
        X, y = [], []
        for i, name in enumerate(names):
            txt = lbl_dir / f"{name}.txt"
            label = np.zeros((max_length, num_chars), dtype=np.float32)
            if txt.exists():
                plate_text = txt.read_text().strip().upper()[:max_length]
                for pos, ch in enumerate(plate_text):
                    if ch in CHAR_TO_IDX:
                        label[pos, CHAR_TO_IDX[ch]] = 1.0
            X.append(images[i])
            y.append(label)
        return np.array(X), np.array(y)

    X_train, y_train = _load_split('train')
    X_val, y_val = _load_split('val')
    return (X_train, y_train), (X_val, y_val)


def load_classification_data(base_dir, class_map):
    """
    Carga datos de clasificación desde subcarpetas (una por clase).
    class_map: dict {nombre_clase: índice}
    """
    base_dir = Path(base_dir)
    num_classes = len(class_map)

    def _load_split(split):
        split_dir = base_dir / split
        if not split_dir.exists():
            return None, None
        X, y = [], []
        for class_name, class_idx in class_map.items():
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            images, _ = _load_images_from_dir(class_dir, (224, 224))
            for img in images:
                X.append(img)
                label = np.zeros(num_classes, dtype=np.float32)
                label[class_idx] = 1.0
                y.append(label)
        if not X:
            return None, None
        return np.array(X), np.array(y)

    X_train, y_train = _load_split('train')
    X_val, y_val = _load_split('val')
    return (X_train, y_train), (X_val, y_val)


def load_training_data(data_dir):
    """
    Carga todos los datos de entrenamiento desde data_dir.
    Devuelve el mismo formato que create_dummy_training_data().
    """
    data_dir = Path(data_dir)
    logger.info(f"Cargando datos desde: {data_dir}")

    # Detección
    det_train, det_val = load_detection_data(data_dir / 'detection')

    # OCR
    ocr_train, ocr_val = load_ocr_data(data_dir / 'ocr')

    # Clasificadores (colors / brands / plate_types comparten misma estructura)
    color_train, color_val = load_classification_data(
        data_dir / 'classification' / 'colors', config.CAR_COLORS)
    brand_train, brand_val = load_classification_data(
        data_dir / 'classification' / 'brands', config.CAR_BRANDS)
    plate_train, plate_val = load_classification_data(
        data_dir / 'classification' / 'plate_types', config.PLATE_TYPES)

    # Si alguna carpeta no existía, caer a datos ficticios para ese modelo
    dummy = create_dummy_training_data(config.__dict__)

    def _fallback(real_train, real_val, dummy_key):
        if real_train is None or len(real_train[0]) == 0:
            logger.warning(f"Sin datos reales para '{dummy_key}', usando datos ficticios.")
            return dummy[dummy_key]
        logger.info(f"'{dummy_key}': {len(real_train[0])} imágenes de entrenamiento, "
                    f"{len(real_val[0]) if real_val[0] is not None else 0} de validación")
        return (real_train, real_val)

    return {
        'detection':      _fallback(det_train, det_val, 'detection'),
        'ocr':            _fallback(ocr_train, ocr_val, 'ocr'),
        'classification': _fallback(color_train, color_val, 'classification'),
        '_color':         _fallback(color_train, color_val, 'classification'),
        '_brand':         _fallback(brand_train, brand_val, 'classification'),
        '_plate_type':    _fallback(plate_train, plate_val, 'classification'),
    }


# ============================================================================
# FUNCIONES PRINCIPALES
# ============================================================================

def train_models(data_dir=None):
    """
    Entrena todos los modelos de la red neuronal.

    Args:
        data_dir: Ruta a la carpeta con imágenes reales (ver estructura en el bloque
                  de carga de datos al inicio del archivo). Si es None usa datos ficticios.
    """
    logger.info("=" * 80)
    logger.info("INICIANDO ENTRENAMIENTO DE LOS MODELOS DE RED NEURONAL")
    if data_dir:
        logger.info(f"Datos de entrenamiento: {data_dir}")
    else:
        logger.info("Datos de entrenamiento: FICTICIOS (modo demostración)")
    logger.info("=" * 80)

    try:
        # Crear todos los modelos
        logger.info("Creando arquitecturas de red neuronal...")
        models_dict = create_all_models({
            'DETECTION_CONFIG': config.DETECTION_CONFIG,
            'OCR_CONFIG': config.OCR_CONFIG,
            'CAR_COLORS': config.CAR_COLORS,
            'CAR_BRANDS': config.CAR_BRANDS,
            'PLATE_TYPES': config.PLATE_TYPES
        })

        # Cargar datos reales o ficticios
        logger.info("\nCargando datos de entrenamiento...")
        if data_dir:
            training_data = load_training_data(data_dir)
        else:
            training_data = create_dummy_training_data(config.__dict__)
            # Para datos ficticios los clasificadores comparten el mismo bloque
            training_data['_color'] = training_data['classification']
            training_data['_brand'] = training_data['classification']
            training_data['_plate_type'] = training_data['classification']

        # Crear entrenador
        trainer = ModelTrainer(models_dict, config.__dict__)

        # --- Modelo de detección ---
        logger.info("\n" + "=" * 80)
        logger.info("ENTRENANDO MODELO DE DETECCIÓN DE PLACAS")
        logger.info("=" * 80)
        trainer.train_detection_model(
            training_data['detection'][0],
            training_data['detection'][1],
            epochs=config.DETECTION_CONFIG['epochs'],
            batch_size=config.DETECTION_CONFIG['batch_size']
        )

        # --- Modelo OCR ---
        logger.info("\n" + "=" * 80)
        logger.info("ENTRENANDO MODELO OCR (RECONOCIMIENTO DE CARACTERES)")
        logger.info("=" * 80)
        trainer.train_ocr_model(
            training_data['ocr'][0],
            training_data['ocr'][1],
            epochs=config.OCR_CONFIG['epochs'],
            batch_size=config.OCR_CONFIG['batch_size']
        )

        # --- Clasificadores ---
        logger.info("\n" + "=" * 80)
        logger.info("ENTRENANDO CLASIFICADORES")
        logger.info("=" * 80)
        trainer.train_color_classifier(
            training_data['_color'][0],
            training_data['_color'][1],
            epochs=50
        )
        trainer.train_brand_classifier(
            training_data['_brand'][0],
            training_data['_brand'][1],
            epochs=50
        )
        trainer.train_plate_type_classifier(
            training_data['_plate_type'][0],
            training_data['_plate_type'][1],
            epochs=50
        )

        # Guardar modelos
        logger.info("\nGuardando modelos entrenados...")
        trainer.save_all_models(config.MODELS_DIR)

        logger.info("\n" + "=" * 80)
        logger.info("ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
        logger.info("=" * 80)

        return models_dict

    except Exception as e:
        logger.error(f"Error durante el entrenamiento: {e}", exc_info=True)
        raise


def detect_and_analyze(image_path, models_dict=None):
    """
    Detecta y analiza una imagen de vehículo.
    
    Args:
        image_path: Ruta a la imagen
        models_dict: Diccionario de modelos (si None, carga los guardados)
    """
    logger.info("=" * 80)
    logger.info(f"ANALIZANDO IMAGEN: {image_path}")
    logger.info("=" * 80)
    
    try:
        # Validar que la imagen existe
        if not Path(image_path).exists():
            logger.error(f"La imagen no existe: {image_path}")
            return None
        
        # Crear modelos si no se proporcionan
        if models_dict is None:
            logger.info("Cargando modelos entrenados...")
            models_dict = create_all_models({
                'DETECTION_CONFIG': config.DETECTION_CONFIG,
                'OCR_CONFIG': config.OCR_CONFIG,
                'CAR_COLORS': config.CAR_COLORS,
                'CAR_BRANDS': config.CAR_BRANDS,
                'PLATE_TYPES': config.PLATE_TYPES
            })
            # Aquí se cargarían los pesos guardados
            # trainer = ModelTrainer(models_dict, config.__dict__)
            # trainer.load_models(config.MODELS_DIR)
        
        # Crear analizador
        analyzer = CompleteVehicleAnalyzer(models_dict, config.__dict__)
        
        # Analizar imagen
        results = analyzer.analyze_image(image_path)
        
        # Mostrar resultados
        logger.info("\n" + "=" * 80)
        logger.info("RESULTADOS DEL ANÁLISIS")
        logger.info("=" * 80)
        
        if 'error' in results:
            logger.error(f"Error en el análisis: {results['error']}")
            return results
        
        if results['total_detections'] == 0:
            logger.info("No se detectaron placas vehiculares en la imagen")
            return results
        
        # Mostrar cada detección
        for detection in results['detections']:
            logger.info(f"\n--- DETECCIÓN {detection['detection_number']} ---")
            logger.info(f"Número de placa: {detection['plate_number']}")
            logger.info(f"Origen: {detection['plate_origin']}")
            logger.info(f"Tipo de placa: {detection['plate_type']}")
            logger.info(f"Color del vehículo: {detection['vehicle']['color']}")
            logger.info(f"Marca: {detection['vehicle']['brand']}")
            logger.info(f"Coordenadas (x,y): ({detection['bounding_box']['x']}, {detection['bounding_box']['y']})")
            logger.info(f"Tamaño (w,h): ({detection['bounding_box']['width']}, {detection['bounding_box']['height']})")
            logger.info(f"Confianza de detección: {detection['bounding_box']['confidence']:.2f}")
        
        # Guardar resultados en JSON
        results_file = config.RESULTS_DIR / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            # Convertir numpy types a types serializables
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"\nResultados guardados en: {results_file}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error durante el análisis: {e}", exc_info=True)
        return None


def interactive_mode():
    """
    Modo interactivo para procesamiento de imágenes.
    """
    logger.info("Iniciando modo interactivo...")
    
    # Crear y entrenar modelos una sola vez
    logger.info("Preparando modelos para inferencia...")
    models_dict = create_all_models({
        'DETECTION_CONFIG': config.DETECTION_CONFIG,
        'OCR_CONFIG': config.OCR_CONFIG,
        'CAR_COLORS': config.CAR_COLORS,
        'CAR_BRANDS': config.CAR_BRANDS,
        'PLATE_TYPES': config.PLATE_TYPES
    })
    
    print("\n" + "=" * 80)
    print("SISTEMA DE DETECCIÓN DE PLACAS VEHICULARES")
    print("=" * 80)
    print("\nOpciones:")
    print("1. Analizar imagen")
    print("2. Entrenar modelos")
    print("3. Ver configuración")
    print("4. Salir")
    print()
    
    while True:
        try:
            option = input("Seleccione una opción (1-4): ").strip()
            
            if option == '1':
                image_path = input("Ingrese la ruta a la imagen JPEG: ").strip()
                detect_and_analyze(image_path, models_dict)
                
            elif option == '2':
                confirm = input("¿Desea entrenar los modelos? Esto puede tomar mucho tiempo. (s/n): ").strip().lower()
                if confirm == 's':
                    data_path = input(
                        "Ruta a carpeta de datos (Enter para usar datos ficticios): "
                    ).strip()
                    models_dict = train_models(data_path if data_path else None)
                    
            elif option == '3':
                print("\nCONFIGURACIÓN DEL SISTEMA:")
                print(f"Tamaño de entrada (Detección): {config.DETECTION_CONFIG['input_size']}")
                print(f"Tamaño de entrada (OCR): {config.OCR_CONFIG['input_size']}")
                print(f"Directorio de datos: {config.DATA_DIR}")
                print(f"Directorio de modelos: {config.MODELS_DIR}")
                print(f"Directorio de resultados: {config.RESULTS_DIR}")
                
            elif option == '4':
                print("¡Hasta luego!")
                break
                
            else:
                print("Opción no válida. Intente de nuevo.")
                
        except KeyboardInterrupt:
            print("\n\nPrograma interrumpido por el usuario.")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"Error: {e}")


# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================

def main():
    """
    Función principal.
    """
    parser = argparse.ArgumentParser(
        description='Sistema de Detección y Análisis de Placas Vehiculares',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python main.py --interactive                           # Modo interactivo
  python main.py --train                                 # Entrenar con datos ficticios
  python main.py --train --data-dir C:/mis_datos         # Entrenar con imágenes reales
  python main.py --analyze imagen.jpg                    # Analizar imagen
  python main.py --train --data-dir datos/ --analyze x.jpg

Estructura esperada en --data-dir:
  <data_dir>/
    detection/train/images/  detection/train/labels/  (YOLO .txt)
    detection/val/images/    detection/val/labels/
    ocr/train/images/        ocr/train/labels/  (texto de la placa)
    ocr/val/images/          ocr/val/labels/
    classification/train/colors/<clase>/
    classification/train/brands/<marca>/
    classification/train/plate_types/<tipo>/
        """
    )

    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Ejecutar en modo interactivo')
    parser.add_argument('--train', '-t', action='store_true',
                       help='Entrenar los modelos de red neuronal')
    parser.add_argument('--data-dir', type=str, default=None,
                       help='Carpeta raíz con imágenes de entrenamiento reales (ver estructura en --help)')
    parser.add_argument('--analyze', '-a', type=str,
                       help='Analizar una imagen específica')
    parser.add_argument('--image-dir', type=str,
                       help='Directorio con imágenes para procesamiento por lotes')
    
    args = parser.parse_args()
    
    logger.info("Sistema de Detección de Placas Vehiculares iniciado")
    logger.info(f"Versión: 1.0")
    logger.info(f"Directorio base: {config.BASE_DIR}")
    
    try:
        models_dict = None
        
        # Entrenar modelos si se solicita
        if args.train:
            models_dict = train_models(data_dir=args.data_dir)
        
        # Analizar imagen si se proporciona
        if args.analyze:
            detect_and_analyze(args.analyze, models_dict)
        
        # Analizar directorio si se proporciona
        elif args.image_dir:
            logger.info(f"Procesando imágenes en directorio: {args.image_dir}")
            image_dir = Path(args.image_dir)
            
            for image_file in image_dir.glob('*.jpg'):
                detect_and_analyze(str(image_file), models_dict)
        
        # Modo interactivo por defecto
        elif args.interactive or not (args.analyze or args.image_dir or args.train):
            interactive_mode()
        
    except KeyboardInterrupt:
        logger.info("Programa interrumpido por el usuario")
        print("\n\n¡Hasta luego!")
    except Exception as e:
        logger.error(f"Error fatal: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
