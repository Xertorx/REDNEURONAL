#!/usr/bin/env python3
# ============================================================================
# SCRIPT DE EJEMPLO - USO DEL SISTEMA
# ============================================================================

"""
Este script muestra cómo usar el sistema de detección de placas
de manera programática en lugar del modo interactivo.
"""

import logging
from pathlib import Path
import json

# Importar módulos
import config
from neural_networks import create_all_models
from training import ModelTrainer, DataGenerator, create_dummy_training_data
from inference import CompleteVehicleAnalyzer, ImagePreprocessor


def setup_logging():
    """Configura logging"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def ejemplo_1_entrenar_modelos():
    """
    Ejemplo 1: Entrenar los modelos de red neuronal
    """
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("EJEMPLO 1: ENTRENAMIENTO DE MODELOS")
    logger.info("=" * 80)
    
    try:
        # Crear modelos
        logger.info("Creando arquitecturas de red neuronal...")
        models_dict = create_all_models({
            'DETECTION_CONFIG': config.DETECTION_CONFIG,
            'OCR_CONFIG': config.OCR_CONFIG,
            'CAR_COLORS': config.CAR_COLORS,
            'CAR_BRANDS': config.CAR_BRANDS,
            'PLATE_TYPES': config.PLATE_TYPES
        })
        
        # Generar datos de demostración
        logger.info("Generando datos de entrenamiento...")
        training_data = create_dummy_training_data(config.__dict__)
        
        # Crear generador de datos
        data_gen = DataGenerator(config.__dict__)
        
        # Entrenar
        logger.info("Iniciando entrenamiento...")
        trainer = ModelTrainer(models_dict, config.__dict__)
        
        # Entrenar modelo de detección
        trainer.train_detection_model(
            training_data['detection'][0],
            training_data['detection'][1],
            epochs=2,  # Bajo para ejemplo
            batch_size=16
        )
        
        # Guardar modelos
        logger.info("Guardando modelos...")
        trainer.save_all_models(config.MODELS_DIR)
        
        logger.info("✓ Entrenamiento completado")
        return models_dict
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return None


def ejemplo_2_analizar_imagen(imagen_path, models_dict=None):
    """
    Ejemplo 2: Analizar una imagen individual
    
    Args:
        imagen_path: Ruta a la imagen
        models_dict: Modelos (si None, crea nuevos)
    """
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info(f"EJEMPLO 2: ANÁLISIS DE IMAGEN")
    logger.info("=" * 80)
    
    try:
        # Crear modelos si no existen
        if models_dict is None:
            logger.info("Creando modelos...")
            models_dict = create_all_models({
                'DETECTION_CONFIG': config.DETECTION_CONFIG,
                'OCR_CONFIG': config.OCR_CONFIG,
                'CAR_COLORS': config.CAR_COLORS,
                'CAR_BRANDS': config.CAR_BRANDS,
                'PLATE_TYPES': config.PLATE_TYPES
            })
        
        # Analizar imagen
        logger.info(f"Analizando imagen: {imagen_path}")
        analyzer = CompleteVehicleAnalyzer(models_dict, config.__dict__)
        results = analyzer.analyze_image(imagen_path)
        
        # Mostrar resultados
        logger.info(f"\nResultados:")
        if results['total_detections'] > 0:
            for det in results['detections']:
                logger.info(f"  Placa: {det['plate_number']}")
                logger.info(f"  Origen: {det['plate_origin']}")
                logger.info(f"  Tipo: {det['plate_type']}")
                logger.info(f"  Color: {det['vehicle']['color']}")
                logger.info(f"  Marca: {det['vehicle']['brand']}")
        else:
            logger.info("  No se encontraron placas")
        
        return results
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return None


def ejemplo_3_preprocesamiento_imagen():
    """
    Ejemplo 3: Preprocesar una imagen manualmente
    """
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("EJEMPLO 3: PREPROCESAMIENTO DE IMAGEN")
    logger.info("=" * 80)
    
    try:
        # Crear imagen de prueba (en producción, cargaría una imagen real)
        logger.info("Demostrando preprocesamiento...")
        
        # Simular carga y preprocesamiento
        logger.info("1. Cargar imagen")
        logger.info("   - Validar formato JPEG")
        logger.info("   - Verificar dimensiones")
        
        logger.info("2. Redimensionar")
        logger.info(f"   - Tamaño entrada detección: {config.DETECTION_CONFIG['input_size']}")
        logger.info(f"   - Tamaño entrada OCR: {config.OCR_CONFIG['input_size']}")
        
        logger.info("3. Normalizar")
        logger.info("   - Convertir a valores 0-1")
        logger.info("   - Aplicar media/std de ImageNet")
        
        logger.info("4. Augmentación (entrenamiento)")
        aug = config.IMAGE_CONFIG['preprocessing']['augmentation']
        logger.info(f"   - Rotación: ±{aug['rotation']}°")
        logger.info(f"   - Flip horizontal: {aug['horizontal_flip']}")
        logger.info(f"   - Brillo: ±{aug['brightness']*100}%")
        logger.info(f"   - Contraste: ±{aug['contrast']*100}%")
        
        logger.info("✓ Preprocesamiento demostrado")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


def ejemplo_4_predicciones_batch():
    """
    Ejemplo 4: Procesar múltiples imágenes
    """
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("EJEMPLO 4: PROCESAMIENTO BATCH")
    logger.info("=" * 80)
    
    try:
        # Crear modelos
        logger.info("Creando modelos...")
        models_dict = create_all_models({
            'DETECTION_CONFIG': config.DETECTION_CONFIG,
            'OCR_CONFIG': config.OCR_CONFIG,
            'CAR_COLORS': config.CAR_COLORS,
            'CAR_BRANDS': config.CAR_BRANDS,
            'PLATE_TYPES': config.PLATE_TYPES
        })
        
        # Simulación de procesamiento batch
        imagenes = [
            "vehiculo1.jpg",
            "vehiculo2.jpg",
            "vehiculo3.jpg"
        ]
        
        results_batch = []
        analyzer = CompleteVehicleAnalyzer(models_dict, config.__dict__)
        
        logger.info(f"Procesando {len(imagenes)} imágenes...")
        
        for i, imagen in enumerate(imagenes, 1):
            logger.info(f"\n{i}. Procesando {imagen}...")
            
            # En producción, aquí se analizaría la imagen real
            # results = analyzer.analyze_image(imagen)
            
            # Para este ejemplo, simulamos resultados
            results = {
                'image': imagen,
                'status': 'procesada',
                'plates_found': 1
            }
            
            results_batch.append(results)
            logger.info(f"   ✓ {imagen} procesada")
        
        # Guardar resultados
        results_file = config.RESULTS_DIR / 'batch_results.json'
        with open(results_file, 'w') as f:
            json.dump(results_batch, f, indent=2)
        
        logger.info(f"\n✓ Resultados guardados en {results_file}")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


def ejemplo_5_configuracion_personalizada():
    """
    Ejemplo 5: Usar configuración personalizada
    """
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("EJEMPLO 5: CONFIGURACIÓN PERSONALIZADA")
    logger.info("=" * 80)
    
    try:
        # Ver configuración actual
        logger.info("\nConfiguración de Detección:")
        for key, value in config.DETECTION_CONFIG.items():
            logger.info(f"  {key}: {value}")
        
        logger.info("\nConfiguración de OCR:")
        for key, value in config.OCR_CONFIG.items():
            logger.info(f"  {key}: {value}")
        
        logger.info("\nTipos de placa soportados:")
        for plate_type, idx in config.PLATE_TYPES.items():
            logger.info(f"  {idx}: {plate_type}")
        
        logger.info("\nColores de vehículos:")
        for color, idx in list(config.CAR_COLORS.items())[:5]:
            logger.info(f"  {idx}: {color}")
        logger.info(f"  ... y {len(config.CAR_COLORS) - 5} más")
        
        logger.info("\nMarcas de vehículos:")
        for brand, idx in list(config.CAR_BRANDS.items())[:5]:
            logger.info(f"  {idx}: {brand}")
        logger.info(f"  ... y {len(config.CAR_BRANDS) - 5} más")
        
        # Para cambiar configuración:
        # config.DETECTION_CONFIG['learning_rate'] = 0.0005
        # config.DETECTION_CONFIG['epochs'] = 150
        
        logger.info("\n✓ Configuración mostrada")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


def ejemplo_6_estructura_proyecto():
    """
    Ejemplo 6: Mostrar estructura del proyecto
    """
    logger = setup_logging()
    logger.info("=" * 80)
    logger.info("EJEMPLO 6: ESTRUCTURA DEL PROYECTO")
    logger.info("=" * 80)
    
    try:
        logger.info("\nDirectorios principales:")
        logger.info(f"  Base: {config.BASE_DIR}")
        logger.info(f"  Datos: {config.DATA_DIR}")
        logger.info(f"  Modelos: {config.MODELS_DIR}")
        logger.info(f"  Logs: {config.LOGS_DIR}")
        logger.info(f"  Resultados: {config.RESULTS_DIR}")
        
        logger.info("\nArchivos de módulos:")
        logger.info("  - main.py: Programa principal")
        logger.info("  - config.py: Configuración")
        logger.info("  - neural_networks.py: Arquitecturas")
        logger.info("  - training.py: Entrenamiento")
        logger.info("  - inference.py: Predicción")
        
        logger.info("\nCaracterísticas de redes neuronales:")
        logger.info(f"  Detección: Entrada {config.DETECTION_CONFIG['input_size']}")
        logger.info(f"  OCR: Entrada {config.OCR_CONFIG['input_size']}")
        logger.info(f"  Max caracteres placa: {config.OCR_CONFIG['max_plate_length']}")
        logger.info(f"  Caracteres posibles: {config.OCR_CONFIG['num_characters']}")
        
        logger.info("\n✓ Estructura mostrada")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


# ============================================================================
# MENÚ PRINCIPAL DE EJEMPLOS
# ============================================================================

def menu_principal():
    """
    Menú interactivo de ejemplos
    """
    print("\n" + "=" * 80)
    print("EJEMPLOS DE USO - SISTEMA DE DETECCIÓN DE PLACAS")
    print("=" * 80)
    print("\nEjemplos disponibles:")
    print("  1. Entrenar modelos de red neuronal")
    print("  2. Analizar una imagen")
    print("  3. Preprocesamiento de imagen")
    print("  4. Procesamiento batch (múltiples imágenes)")
    print("  5. Ver configuración personalizada")
    print("  6. Estructura del proyecto")
    print("  7. Ejecutar todos los ejemplos")
    print("  8. Salir")
    print()
    
    while True:
        opcion = input("Seleccione un ejemplo (1-8): ").strip()
        
        if opcion == '1':
            ejemplo_1_entrenar_modelos()
        elif opcion == '2':
            imagen = input("Ingrese ruta a la imagen: ").strip()
            if Path(imagen).exists():
                ejemplo_2_analizar_imagen(imagen)
            else:
                print("Imagen no encontrada")
        elif opcion == '3':
            ejemplo_3_preprocesamiento_imagen()
        elif opcion == '4':
            ejemplo_4_predicciones_batch()
        elif opcion == '5':
            ejemplo_5_configuracion_personalizada()
        elif opcion == '6':
            ejemplo_6_estructura_proyecto()
        elif opcion == '7':
            print("\nEjecutando todos los ejemplos...\n")
            ejemplo_3_preprocesamiento_imagen()
            print()
            ejemplo_5_configuracion_personalizada()
            print()
            ejemplo_6_estructura_proyecto()
        elif opcion == '8':
            print("¡Hasta luego!")
            break
        else:
            print("Opción no válida")


if __name__ == '__main__':
    menu_principal()
