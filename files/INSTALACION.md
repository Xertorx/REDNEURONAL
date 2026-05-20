# 📖 GUÍA DE INSTALACIÓN Y PRIMEROS PASOS

## 1. INSTALACIÓN INICIAL

### Paso 1.1: Clonar o descargar el proyecto
```bash
# Si está en un repositorio
git clone https://github.com/usuario/detector-placas.git
cd detector-placas

# Si está en un ZIP
unzip detector-placas.zip
cd detector-placas
```

### Paso 1.2: Crear entorno virtual
```bash
# En Windows
python -m venv venv
venv\Scripts\activate

# En Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### Paso 1.3: Actualizar pip
```bash
pip install --upgrade pip
```

### Paso 1.4: Instalar dependencias
```bash
pip install -r requirements.txt
```

### Paso 1.5: Instalar Tesseract OCR

**Windows:**
1. Descargar desde: https://github.com/UB-Mannheim/tesseract/wiki
2. Ejecutar el instalador
3. Por defecto se instala en `C:\Program Files\Tesseract-OCR`

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

---

## 2. ESTRUCTURA DE DIRECTORIOS

Crear la siguiente estructura de carpetas:

```
detector-placas/
├── config.py                  # ✓ Ya existe
├── main.py                    # ✓ Ya existe
├── ejemplo.py                 # ✓ Ya existe
├── neural_networks.py         # ✓ Ya existe
├── training.py                # ✓ Ya existe
├── inference.py               # ✓ Ya existe
├── requirements.txt           # ✓ Ya existe
├── README.md                  # ✓ Ya existe
│
├── data/                      # Crear si no existe
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/                    # Se crea automáticamente
│
├── logs/                      # Se crea automáticamente
│
└── results/                   # Se crea automáticamente
```

---

## 3. VERIFICACIÓN DE INSTALACIÓN

### Verificar Python
```bash
python --version
# Esperado: Python 3.8 o superior
```

### Verificar TensorFlow
```bash
python -c "import tensorflow; print(tensorflow.__version__)"
# Esperado: 2.14.0 o compatible
```

### Verificar OpenCV
```bash
python -c "import cv2; print(cv2.__version__)"
```

### Verificar Tesseract
```bash
# Windows (Command Prompt)
where tesseract

# Linux/macOS
which tesseract
```

### Script completo de verificación
```bash
python -c "
import sys
import tensorflow as tf
import cv2
import numpy as np

print('Python:', sys.version)
print('TensorFlow:', tf.__version__)
print('OpenCV:', cv2.__version__)
print('NumPy:', np.__version__)
print('✓ Todas las dependencias instaladas correctamente')
"
```

---

## 4. PRIMEROS PASOS

### Opción A: Modo Interactivo (Recomendado para principiantes)

```bash
python main.py --interactive
```

Esto abre un menú donde puedes:
1. Entrenar modelos
2. Analizar imágenes
3. Ver configuración
4. Salir

### Opción B: Ejecutar Ejemplos

```bash
python ejemplo.py
```

Este script contiene 6 ejemplos prácticos:
1. Entrenar modelos
2. Analizar una imagen
3. Preprocesamiento
4. Procesamiento batch
5. Configuración
6. Estructura del proyecto

### Opción C: Modo Script

```bash
# Solo analizar una imagen
python main.py --analyze /ruta/a/imagen.jpg

# Entrenar modelos
python main.py --train

# Entrenar y luego analizar
python main.py --train --analyze /ruta/a/imagen.jpg
```

---

## 5. PREPARACIÓN DE DATOS PARA ENTRENAMIENTO

### Estructura de datos recomendada

```
data/
├── detection/
│   ├── images/                 # Imágenes completas
│   │   ├── vehiculo1.jpg
│   │   ├── vehiculo2.jpg
│   │   └── ...
│   └── annotations/            # Anotaciones (PASCAL VOC)
│       ├── vehiculo1.xml
│       ├── vehiculo2.xml
│       └── ...
│
├── ocr/
│   ├── plates/                 # Recortes de placas
│   │   ├── ABC1234.jpg
│   │   ├── XYZ9876.jpg
│   │   └── ...
│   └── labels.txt             # Etiquetas: nombre_imagen,texto_placa
│
└── classification/
    ├── color/
    │   ├── blanco/
    │   │   ├── img1.jpg
    │   │   └── ...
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

### Herramientas para anotación

Para anotación de placas (detección):
- **LabelImg**: https://github.com/heartexlabs/labelImg
- **RoboFlow**: https://roboflow.com/
- **CVAT**: https://github.com/openvinotoolkit/cvat

### Cantidad mínima de datos

| Modelo | Mínimo | Recomendado | Óptimo |
|--------|--------|------------|--------|
| Detección | 500 | 2000+ | 5000+ |
| OCR | 1000 | 3000+ | 10000+ |
| Clasificación Color | 300 | 1000+ | 5000+ |
| Clasificación Marca | 500 | 2000+ | 10000+ |
| Clasificación Tipo Placa | 200 | 1000+ | 5000+ |

---

## 6. CONFIGURACIÓN DE ENTRENAMIENT

Editar `config.py`:

```python
# Cambiar parámetros de entrenamiento
DETECTION_CONFIG = {
    'epochs': 50,              # Reducir para pruebas rápidas
    'batch_size': 16,          # Reducir si hay problemas de memoria
    'learning_rate': 0.0005,   # Ajustar según resultados
    # ... otros parámetros
}
```

---

## 7. ENTRENAR MODELOS

### Entrenamiento básico

```bash
python main.py --train
```

### Con datos personalizados

Modificar `training.py` para cargar tus datos:

```python
# En lugar de create_dummy_training_data
def load_custom_training_data():
    # Cargar tus datos
    X_train = np.load('data/detection/train_images.npy')
    y_train = np.load('data/detection/train_labels.npy')
    # ...
    return X_train, y_train
```

---

## 8. ANALIZAR IMÁGENES

### Una imagen

```bash
python main.py --analyze ruta/imagen.jpg
```

### Múltiples imágenes (lotes)

```bash
python main.py --image-dir /ruta/carpeta/imagenes
```

### Programáticamente

```python
from inference import CompleteVehicleAnalyzer
from neural_networks import create_all_models
import config

# Crear modelos
models = create_all_models(config.__dict__)

# Crear analizador
analyzer = CompleteVehicleAnalyzer(models, config.__dict__)

# Analizar
results = analyzer.analyze_image('imagen.jpg')

# Usar resultados
for det in results['detections']:
    print(f"Placa: {det['plate_number']}")
    print(f"Color: {det['vehicle']['color']}")
    print(f"Marca: {det['vehicle']['brand']}")
```

---

## 9. RESOLVER PROBLEMAS COMUNES

### Error: "ModuleNotFoundError: No module named 'tensorflow'"

```bash
# Reinstalar TensorFlow
pip install --upgrade tensorflow
```

### Error: "tesseract is not installed"

```python
# En tu código, antes de importar:
import pytesseract
pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

### Error: "CUDA out of memory"

```python
# En config.py, reducir:
DETECTION_CONFIG['batch_size'] = 16  # De 32 a 16
DETECTION_CONFIG['input_size'] = (224, 224)  # De 416 a 224
```

### Error: "Image is too small"

Asegurar que:
- Imágenes mínimo 320×240 píxeles
- Placas ocupen al menos 50×20 píxeles

### Advertencias de TensorFlow

Es normal ver advertencias de TensorFlow. Para suprimirlas:

```python
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
```

---

## 10. MONITOREAR ENTRENAMIENTO

### Con TensorBoard

```bash
tensorboard --logdir=./logs
```

Luego visitar: http://localhost:6006

### Ver logs de ejecución

```bash
tail -f logs/vehicle_detection_*.log
```

---

## 11. GUARDAR Y CARGAR MODELOS

### Guardar automáticamente

Se guardan automáticamente en `models/` durante entrenamiento

### Cargar modelos guardados

```python
from training import ModelTrainer

trainer = ModelTrainer(models_dict, config.__dict__)
trainer.load_models('models/')
```

### Guardar resultados

Automáticamente en `results/analysis_*.json`

---

## 12. OPTIMIZACIONES Y MEJORAS

### Usar GPU

TensorFlow detecta automáticamente. Para verificar:

```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

### Aumentar velocidad

```python
# En config.py
DETECTION_CONFIG['input_size'] = (224, 224)  # De 416×416
OCR_CONFIG['input_size'] = (150, 40)         # De 200×50
```

### Aumentar precisión

```python
# En config.py
DETECTION_CONFIG['epochs'] = 200
DETECTION_CONFIG['batch_size'] = 8
DETECTION_CONFIG['learning_rate'] = 0.0001
```

---

## 13. PRÓXIMOS PASOS

1. ✓ Instalación completada
2. → Ejecutar ejemplos (`python ejemplo.py`)
3. → Recopilar datos de entrenamiento
4. → Entrenar modelos con tus datos
5. → Analizar tus imágenes de vehículos
6. → Optimizar según resultados

---

## 14. CONTACTO Y SOPORTE

Para problemas:
1. Revisar `logs/` para detalles de errores
2. Consultar `README.md` para documentación
3. Ver código fuente con comentarios detallados

---

## Checklist de Instalación

- [ ] Python 3.8+ instalado
- [ ] Entorno virtual creado y activado
- [ ] `requirements.txt` instalado
- [ ] Tesseract OCR instalado
- [ ] Instalación verificada sin errores
- [ ] Primer ejemplo ejecutado exitosamente
- [ ] Estructura de directorios lista

¡Listo para comenzar! 🚀
