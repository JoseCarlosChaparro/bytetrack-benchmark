# ByteTracker Guide - Sistema de Detección y Tracking para Smart Coolers

Repositorio educativo con guías completas e implementaciones de ejemplo para construir un sistema de detección y seguimiento de objetos para aplicaciones de refrigeradores inteligentes. Integra modelos de detección YOLO con el algoritmo de tracking ByteTrack para monitoreo de inventario en tiempo real.

## =€ Inicio Rápido

### Instalación

Este proyecto usa `uv` para manejo de dependencias. Si no lo tienes instalado:

```bash
# Instalar uv (si no lo tienes)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Luego instala las dependencias del proyecto:

```bash
# Clonar el repositorio
git clone <tu-repo>
cd bytetracker-guide

# Instalar dependencias
uv sync
```

### Probar el Sistema

El proyecto incluye un script `main.py` con tres modos de operación:

#### 1. Modo Demo (Sin Modelo)  Recomendado para Empezar

Prueba el algoritmo ByteTrack con detecciones simuladas (no requiere modelo YOLO ni video):

```bash
uv run python main.py --demo
```

**Salida esperada:**
```
============================================================
MODO DEMO: Tracking con detecciones simuladas
============================================================

[Demo] Creando secuencia de detecciones simuladas...
Simulando 3 objetos moviéndose en diferentes direcciones

Frame   0: 0 tracks activos
Frame  10: 2 tracks activos (IDs: [0, 1])
Frame  20: 2 tracks activos (IDs: [0, 1])
Frame  30: 2 tracks activos (IDs: [0, 1])
Frame  40: 3 tracks activos (IDs: [0, 1, 2])
...
 Demo completado exitosamente
El tracker mantuvo la identidad de los objetos a través de los frames.
```

#### 2. Modo Webcam (Tiempo Real)

Usa tu webcam con el modelo preentrenado YOLO (se descarga automáticamente):

```bash
uv run python main.py --webcam
```

Opciones:
- `--model path/to/model.pt`: Usar modelo personalizado
- `--conf 0.3`: Ajustar umbral de confianza (default: 0.5)
- Presiona `q` para salir

#### 3. Modo Video

Procesa un archivo de video:

```bash
# Solo visualizar
uv run python main.py --video tu_video.mp4

# Guardar resultado
uv run python main.py --video tu_video.mp4 --output resultado.mp4

# Procesar sin visualizar (más rápido)
uv run python main.py --video tu_video.mp4 --output resultado.mp4 --no-display
```

### Ver Todas las Opciones

```bash
uv run python main.py --help
```

## =Ú Archivos Educativos

El repositorio incluye tres guías principales:

### 1. `quickstart_guide.py`
- Tutorial paso a paso para principiantes
- Instrucciones de instalación
- Ejemplos simples de tracking
- Checklist de integración

### 2. `smart_cooler_tracking_guide.py`
- Implementación completa con clases principales:
  - `SmartCoolerDetector`: Wrapper para YOLO
  - `ByteTracker`: Implementación completa de ByteTrack con matching basado en IoU
  - `Track`: Manejo de estado de tracks
  - `SmartCoolerPipeline`: Pipeline end-to-end de detección + tracking
  - `TrackingEvaluator`: Cálculo de métricas de calidad

### 3. `practical_tracking_examples.py`
- Ejemplos listos para producción
- Procesamiento en tiempo real de cámara
- Procesamiento por lotes de videos
- Utilidades de benchmarking y medición de performance
- Framework de comparación de modelos

## =' Tecnologías Utilizadas

- **Python 3.12+**: Runtime requerido
- **YOLO (Ultralytics)**: Detección de objetos (YOLOv8)
- **ByteTrack**: Algoritmo de multi-object tracking
- **OpenCV**: Procesamiento de video y manejo de cámara
- **NumPy**: Operaciones numéricas
- **SciPy/LAP**: Algoritmo Húngaro para asignación de tracking

## <¯ Cómo Funciona

### Pipeline de Detección + Tracking

1. **Fase de Detección**: Modelo YOLO procesa frame ’ bounding boxes + scores de confianza
2. **Fase de Tracking**: Algoritmo ByteTrack asocia detecciones entre frames
3. **Manejo de Estado**: Tracks mantenidos en tres estados: tracked, lost, removed
4. **Evaluación**: Métricas basadas en IoU para calidad de tracking

### Detalles de Implementación ByteTrack

La clase `ByteTracker` implementa la estrategia de asociación en dos etapas:

- **Matching de alta confianza**: Asocia detecciones con alto score a tracks rastreados
- **Recuperación de baja confianza**: Asocia detecciones con bajo score a tracks perdidos (reduce cambios de ID)
- Usa IoU (Intersection over Union) para medición de similitud
- Algoritmo Húngaro (vía librería LAP) para asignación óptima

**Parámetros clave:**
- `track_thresh`: Confianza mínima para matching de alta confianza (default: 0.5)
- `match_thresh`: Umbral de IoU para matching tracks con detecciones (default: 0.8)
- `track_buffer`: Número de frames para mantener tracks perdidos antes de removerlos (default: 30)

### Flujo de Transacción en Smart Cooler

Las guías demuestran una transacción típica de smart cooler:

1. **Estado Inicial**: Puerta cerrada, capturar inventario baseline
2. **Puerta se Abre**: Comenzar tracking continuo de todos los objetos
3. **Interacción del Cliente**: Rastrear movimientos de productos (remociones/devoluciones)
4. **Puerta se Cierra**: Comparar estado final con estado inicial
5. **Transacción Completa**: Determinar qué productos fueron tomados

## >ê Testing y Validación

El codebase incluye:

- Generación de ground truth simulada (`create_dummy_ground_truth`)
- Simulación de transacciones (`simulate_cooler_transaction`)
- Funciones de evaluación de métricas (MOTA, precision, recall, cambios de ID)
- Utilidades de visualización para resultados de benchmarks

## =Ý Notas de Implementación

### Manejo de Estado de Tracks

Los tracks progresan a través de estados:
- `Tracked`: Recientemente asociado con detecciones de alta confianza
- `Lost`: Sin match reciente pero mantenido en buffer (recuperable)
- `Removed`: Excedió timeout de buffer o definitivamente perdido

### Cálculo de IoU

La implementación usa operaciones vectorizadas de NumPy para cálculo eficiente de matriz IoU entre todos los tracks y detecciones. Esto es crítico para performance en tiempo real.

### Procesamiento Frame a Frame

El pipeline es stateful - cada llamada a `update()` en ByteTracker mantiene historial interno de tracks. No crear nuevas instancias del tracker para cada frame.

## > Contribuciones

Este es un repositorio educativo. Mantén la estructura educativa y comentarios comprehensivos, especialmente para desarrolladores hispanohablantes.

## =Ä Licencia

[Tu Licencia]

## = Referencias

- [YOLO Ultralytics](https://github.com/ultralytics/ultralytics)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- [ByteTrack Official](https://github.com/ifzhang/ByteTrack)
