# TFG CSI Generator

Repositorio para generación, validación y entrenamiento con datos CSI/RSSI (reales y sintéticos) para clasificación de escenarios con movimiento y sin movimiento.

## Qué incluye este proyecto

- Captura y preparación de datos CSI/RSSI.
- Generación de imágenes CSI para entrenamiento.
- Entrenamiento de modelos (ViT y GAN).
- Validación en fase de test con modelos entrenados.

## Estructura útil (resumen)

- `training_phase/CSI/`: generación de imágenes CSI y entrenamiento ViT.
- `training_phase/generation_phase/`: generación y validación de dataset sintético + entrenamiento GAN.
- `training_phase/RSSI/`: extracción de RSSI y generación de ventanas.
- `training_phase/datasets/`: datasets de entrenamiento (incluye datos procesados).
- `test_phase/validator/`: validación/inferencia en fase de prueba.
- `test_phase/synthetic_csi_images/`: imágenes CSI sintéticas para test.
- `test_phase/models/`: pesos de modelos para evaluación.

## Flujo recomendado de trabajo

1. Capturar datos brutos (CSI/RSSI).
2. Limpiar y generar ventanas/datasets.
3. Generar imágenes CSI.
4. Entrenar modelos (ViT/GAN).
5. Validar resultados con scripts de test.

## Guía rápida ESP32 (CSI)

### 1) Preparar ESP-IDF (v5.1)

```bash
git clone -b v5.1 --recursive https://github.com/espressif/esp-idf.git
cd esp-idf
./install.sh
. ./export.sh
```

### 2) Entrar al proyecto del firmware

```bash
cd ~/csi_recv_router
```

### 3) Configurar y ejecutar

```bash
idf.py menuconfig
idf.py flash monitor
```

### 4) Monitorizar durante tiempo fijo y guardar salida

```bash
gtimeout 10s idf.py -p /dev/cu.usbserial-0001 monitor | tee csi_data.txt
```

## Escenarios de adquisición (IDs)

| ID | Escenario |
|:--:|:--|
| 1 | Emisor y receptor juntos, sujeto dentro de la sala. |
| 2 | Emisor y receptor separados, sujeto dentro de la sala. |
| 3 | Emisor y receptor separados, sujeto fuera de la sala. |
| 4 | Emisor y receptor separados, distancia máxima, sujeto en movimiento. |
| 5 | Emisor y receptor separados, distancia mínima, sujeto en movimiento. |
| 6 | Emisor y receptor cercanos, sujeto se sienta y se levanta. |
| 7 | Emisor y receptor alejados, sujeto se sienta y se levanta. |
| 8 | Emisor y receptor alejados, sujetos fuera de habitación sin movimiento. |
| 9 | Emisor y receptor alejados, sujetos fuera de habitación con movimiento. |
| 10 | Emisor fuera de habitación, sin movimiento. |
| 11 | Emisor fuera de habitación, movimiento fuera. |
| 12 | Emisor fuera de habitación, movimiento dentro. |

## Subida a GitHub sin problemas de espacio

Este proyecto contiene datos y modelos. Para evitar errores al hacer push:

- Los datasets e imágenes sintéticas pueden ir en Git normal si su tamaño es moderado.
- Los modelos `.pth` deben ir con Git LFS (especialmente si superan 100 MB).

### Configuración mínima recomendada

```bash
git init
git lfs install
git lfs track "*.pth"
git add .gitattributes .gitignore
git add .
git commit -m "Initial commit"
```

## Requisitos

Instalación de dependencias Python:

```bash
pip install -r requirements.txt
```