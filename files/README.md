# 🚗 SISTEMA DE DETECCIÓN Y ANÁLISIS DE PLACAS VEHICULARES

## 📋 Descripción General

Sistema completo de **redes neuronales profundas** para detectar, analizar y extraer información de placas vehiculares colombianas a partir de imágenes JPEG.

### Características Principales:

✅ **Detección de placas** usando CNN personalizada (arquitectura YOLO-like)
✅ **Reconocimiento OCR** de caracteres en placas (CNN + RNN/LSTM)
✅ **Clasificación de vehículos**: Color, Marca, Tipo de placa
✅ **Determinación del origen** del vehículo (Nacional, Importado, Taxi)
✅ **Entrenamiento completo desde cero** - Sin usar modelos preentrenados genéricos
✅ **Arquitectura profesional** con logging, validación y gestión de errores

---

## 🏗️ Estructura del Proyecto

```
sistema_deteccion_placas/
│
├── main.py                      # Programa principal (punto de entrada)
├── config.py                    # Configuración centralizada
├── neural_networks.py           # Arquitecturas de redes neuronales
├── training.py                  # Módulo de entrenamiento
├── inference.py                 # Módulo de inferencia/predicción
├── requirements.txt             # Dependencias de Python
│
├── data/                        # Datos de entrenamiento/validación
│   ├── train/                   # Imágenes de entrenamiento
│   ├── validation/              # Imágenes de validación
│   └── test/                    # Imágenes de prueba
│
├── models/                      # Modelos entrenados
│   ├── detection_model.h5       # Modelo de detección de placas
│   ├── ocr_model.h5            # Modelo OCR
│   ├── color_classifier.h5     # Clasificador de colores
│   ├── brand_classifier.h5     # Clasificador de marcas
│   └── plate_type_classifier.h5# Clasificador de tipos de placa
│
├── logs/                        # Archivos de registro
│   └── vehicle_detection_*.log  # Logs de ejecución
│
└── results/                     # Resultados de análisis
    └── analysis_*.json          # Resultados en formato JSON
```

---

## 🔧 Instalación

### Requisitos del Sistema

- **Python**: 3.8 o superior
- **GPU**: (Opcional pero recomendado) NVIDIA GPU con CUDA
- **RAM**: Mínimo 8 GB, recomendado 16+ GB
- **Espacio en disco**: 10 GB mínimo

### Pasos de Instalación

1. **Clonar o descargar el proyecto**
```bash
cd sistema_deteccion_placas
```

2. **Crear entorno virtual** (recomendado)
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instalar dependencias**
```bash
pip install -r requirements.txt
```

4. **Instalar Tesseract OCR** (requerido para OCR)
   - **En Ubuntu/Debian**:
     ```bash
     sudo apt-get install tesseract-ocr
     ```
   - **En Windows**: Descargar desde https://github.com/UB-Mannheim/tesseract/wiki
   - **En macOS**:
     ```bash
     brew install tesseract
     ```

---

## 📊 Arquitectura de Redes Neuronales

### 1. **Modelo de Detección de Placas (PlateDetectionModel)**

**Tipo**: Red Neuronal Convolucional (CNN)
**Entrada**: Imagen 416×416×3 píxeles
**Salida**: Mapa de detecciones con bounding boxes

**Arquitectura**:
```
Input (416×416×3)
    ↓
[Conv(32) + BN + ReLU + Pool] × 2
    ↓
[Conv(64) + BN + ReLU + Pool] × 2
    ↓
[Conv(128) + BN + ReLU + Pool] × 2
    ↓
[Conv(256) + BN + ReLU + Pool] × 2
    ↓
[Conv(512) + BN + ReLU + Pool]
    ↓
Bottleneck [Conv(1024) + Conv(512)]
    ↓
Upsampling + Conv(256)
    ↓
Predicción: (Anchors × 6) = x, y, w, h, confianza, clase
```

**Pérdida (Loss)**: 
- Coordenadas: MSE
- Confianza: Binary CrossEntropy
- Clase: Binary CrossEntropy

---

### 2. **Modelo OCR (PlateOCRModel)**

**Tipo**: CNN + RNN (LSTM bidireccional)
**Entrada**: Imagen de placa 50×200×3
**Salida**: Secuencia de caracteres

**Arquitectura**:
```
Input Placa (50×200×3)
    ↓
CNN: [Conv(32) + Pool] → [Conv(64) + Pool] → [Conv(128)]
    ↓
Reshape: (time_steps, features)
    ↓
Bidirectional LSTM (256 unidades)
    ↓
Bidirectional LSTM (128 unidades)
    ↓
Dense (36 clases) + Softmax
    ↓
Output: Caracteres (6 posiciones máximo)
```

**Caracteres soportados**: 
- Dígitos: 0-9
- Letras: A-Z
- Especiales: -, espacio

---

### 3. **Modelos de Clasificación (ClassificationModel)**

**Tipos**: 3 clasificadores paralelos
- **Clasificador de colores**: 10 clases
- **Clasificador de marcas**: 19 clases
- **Clasificador de tipo de placa**: 6 clases

**Arquitectura**: MobileNetV2 con capas personalizadas
```
Input (224×224×3)
    ↓
MobileNetV2 (preentrenado + frozen)
    ↓
GlobalAveragePooling
    ↓
Dense(256) + Dropout(0.4) + ReLU
    ↓
Dense(128) + Dropout(0.3) + ReLU
    ↓
Output: Softmax (N clases)
```

---

## 🚀 Uso del Programa

### Modo Interactivo (Recomendado)

```bash
python main.py --interactive
```

Este modo proporciona un menú interactivo con opciones para:
1. Analizar una imagen
2. Entrenar modelos
3. Ver configuración
4. Salir

### Línea de Comandos

**Entrenar modelos**:
```bash
python main.py --train
```

**Analizar una imagen**:
```bash
python main.py --analyze /ruta/a/imagen.jpg
```

**Entrenar y luego analizar**:
```bash
python main.py --train --analyze /ruta/a/imagen.jpg
```

**Procesar directorio completo**:
```bash
python main.py --image-dir /ruta/a/directorio_imagenes
```

---

## 📝 Proceso de Entrenamiento

### Datos Necesarios

Para entrenar el sistema, necesita organizar sus datos así:

```
data/
├── detection/
│   ├── images/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── annotations/
│       ├── img1.xml  (PASCAL VOC format)
│       ├── img2.xml
│       └── ...
│
├── ocr/
│   ├── plates/
│   │   ├── placa1.jpg
│   │   └── ...
│   └── labels.txt
│
└── classification/
    ├── color/
    │   ├── blanco/
    │   ├── negro/
    │   └── ...
    ├── brand/
    │   ├── toyota/
    │   ├── chevrolet/
    │   └── ...
    └── plate_type/
        ├── particular/
        ├── oficial/
        └── ...
```

### Parámetros de Entrenamiento

Todos se configuran en `config.py`:

```python
DETECTION_CONFIG = {
    'epochs': 100,
    'batch_size': 32,
    'learning_rate': 0.001,
    'optimizer': 'adam',
    'dropout_rate': 0.5,
    'early_stopping_patience': 10
}

OCR_CONFIG = {
    'epochs': 80,
    'batch_size': 64,
    'learning_rate': 0.001,
    'dropout_rate': 0.4,
    'early_stopping_patience': 8
}
```

---

## 📊 Salida del Análisis

El programa genera resultados en formato JSON:

```json
{
  "image_path": "/ruta/imagen.jpg",
  "total_detections": 1,
  "detections": [
    {
      "detection_number": 1,
      "plate_number": "ABC-1234DE",
      "plate_origin": "nacional",
      "plate_type": "particular",
      "bounding_box": {
        "x": 150,
        "y": 200,
        "width": 200,
        "height": 100,
        "confidence": 0.95
      },
      "vehicle": {
        "color": "plata",
        "color_confidence": 0.87,
        "brand": "toyota",
        "brand_confidence": 0.92
      }
    }
  ]
}
```

---

## 🎯 Clasificaciones Soportadas

### Tipos de Placa (Colombia)
- **Particular**: Vehículos privados
- **Oficial**: Vehículos gubernamentales
- **Particular Verde**: Híbridos/Eléctricos
- **Taxi**: Taxis amarillos
- **Comercial**: Vehículos comerciales
- **Moto**: Motocicletas

### Colores de Vehículos
Blanco, Negro, Gris, Rojo, Azul, Plata, Verde, Amarillo, Café, Rosa

### Marcas de Vehículos
Toyota, Chevrolet, Hyundai, Mazda, Honda, Nissan, Renault, Volkswagen, Ford, Kia, BMW, Mercedes, Audi, Volvo, Mitsubishi, Isuzu, Suzuki, Peugeot y otros

---

## 📈 Métricas de Evaluación

### Detección
- **mAP (mean Average Precision)**: Precisión general
- **IoU (Intersection over Union)**: Precisión de bounding boxes
- **Confianza**: Certeza de detección

### OCR
- **Precisión de caracteres**: % caracteres correctos
- **Precisión de palabra completa**: % placas reconocidas completamente

### Clasificación
- **Exactitud (Accuracy)**: % clasificaciones correctas
- **Top-3 Accuracy**: % cuando la clase correcta está en top-3

---

## 🔍 Ejemplo de Uso Completo

```python
from config import *
from neural_networks import create_all_models
from inference import CompleteVehicleAnalyzer

# 1. Crear modelos
models_dict = create_all_models({
    'DETECTION_CONFIG': DETECTION_CONFIG,
    'OCR_CONFIG': OCR_CONFIG,
    'CAR_COLORS': CAR_COLORS,
    'CAR_BRANDS': CAR_BRANDS,
    'PLATE_TYPES': PLATE_TYPES
})

# 2. Crear analizador
analyzer = CompleteVehicleAnalyzer(models_dict, {
    'DETECTION_CONFIG': DETECTION_CONFIG,
    'OCR_CONFIG': OCR_CONFIG,
    'CAR_COLORS': CAR_COLORS,
    'CAR_BRANDS': CAR_BRANDS,
    'PLATE_TYPES': PLATE_TYPES
})

# 3. Analizar imagen
results = analyzer.analyze_image('imagen_vehiculo.jpg')

# 4. Procesar resultados
for detection in results['detections']:
    print(f"Placa: {detection['plate_number']}")
    print(f"Origen: {detection['plate_origin']}")
    print(f"Color: {detection['vehicle']['color']}")
    print(f"Marca: {detection['vehicle']['brand']}")
```

---

## 🐛 Solución de Problemas

### Error: "No se encontró Tesseract"
```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# Configurar en Python
import pytesseract
pytesseract.pytesseract.pytesseract_cmd = '/usr/bin/tesseract'
```

### Error: "Out of Memory"
- Reducir `batch_size` en config.py
- Usar GPU si está disponible
- Reducir `input_size` de los modelos

### Modelos sin mejorar después de varias épocas
- Aumentar `learning_rate`
- Implementar data augmentation más agresiva
- Verificar que los datos de entrenamiento sean variados

---

## 📚 Referencias y Recursos

- **YOLO (You Only Look Once)**: https://arxiv.org/abs/1506.02640
- **LSTM para OCR**: https://arxiv.org/abs/1507.06228
- **MobileNetV2**: https://arxiv.org/abs/1801.04381
- **TensorFlow/Keras**: https://www.tensorflow.org/
- **OpenCV**: https://opencv.org/

---

## 📄 Licencia

Este proyecto es código abierto. Úsalo libremente para fines educativos y comerciales.

---

## 👤 Autor

Sistema desarrollado como ejemplo educativo de redes neuronales profundas para detección y análisis de placas vehiculares en Colombia.

---

## 📞 Soporte

Para problemas o preguntas:
1. Revisa los logs en la carpeta `logs/`
2. Verifica la configuración en `config.py`
3. Consulta la documentación en el código fuente

---

**Versión**: 1.0
**Última actualización**: 2024
**Python**: 3.8+
**TensorFlow**: 2.14+

```
                🚗 ¡Detector de Placas Activo! 🚗
```
