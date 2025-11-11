"""
GUÍA DE INICIO RÁPIDO: Smart Cooler Tracking
============================================

Esta guía te lleva paso a paso desde cero hasta tener un sistema
de detección + tracking funcionando para tu smart cooler.
"""

# ============================================================================
# PASO 1: INSTALACIÓN DE DEPENDENCIAS
# ============================================================================

"""
Ejecuta estos comandos en tu terminal:

# Librerías básicas
pip install ultralytics opencv-python numpy scipy matplotlib

# Para algoritmo de asignación Hungarian (necesario para tracking)
pip install lap

# Opcional: ByteTrack oficial (más optimizado)
pip install git+https://github.com/ifzhang/ByteTrack.git

# Para evaluación avanzada de tracking
pip install motmetrics

# Si quieres usar embeddings visuales (DeepSORT style)
pip install torch torchvision
pip install torchreid  # Para re-identificación
"""

# ============================================================================
# PASO 2: PREPARAR TU MODELO YOLO
# ============================================================================

"""
Tienes dos opciones:

OPCIÓN A: Usar un modelo pre-entrenado para empezar rápidamente
-----------------------------------------------------------------
from ultralytics import YOLO

# Descarga automáticamente el modelo
model = YOLO('yolov8n.pt')  # nano - más rápido
# model = YOLO('yolov8s.pt')  # small - balance
# model = YOLO('yolov8m.pt')  # medium - más preciso

# Este modelo ya detecta objetos comunes, pero NO tus productos específicos
# Lo usas solo para probar el sistema de tracking


OPCIÓN B: Entrenar en tus datos (RECOMENDADO para producción)
--------------------------------------------------------------
1. Anota tus videos con labels
   - Usa Label Studio, CVAT, o Roboflow
   - Formato recomendado: YOLO format o COCO format
   
2. Organiza tus datos:
   dataset/
     ├── train/
     │   ├── images/
     │   └── labels/
     ├── val/
     │   ├── images/
     │   └── labels/
     └── data.yaml

3. Crea data.yaml:
   ```yaml
   path: /path/to/dataset
   train: train/images
   val: val/images
   
   nc: 20  # número de clases
   names: ['Cheetos Crunchy', 'Doritos Cool Ranch', ...]
   ```

4. Entrena:
   ```python
   from ultralytics import YOLO
   
   model = YOLO('yolov8n.pt')  # Empieza con pesos pre-entrenados
   
   results = model.train(
       data='data.yaml',
       epochs=100,
       imgsz=640,
       batch=16,
       device=0,  # GPU 0, usa 'cpu' si no tienes GPU
       project='smart_cooler',
       name='yolov8n_v1'
   )
   
   # El modelo entrenado estará en:
   # smart_cooler/yolov8n_v1/weights/best.pt
   ```
"""

# ============================================================================
# PASO 3: PRUEBA BÁSICA DE DETECCIÓN (SIN TRACKING AÚN)
# ============================================================================

import cv2
from ultralytics import YOLO
import numpy as np

def test_detection_basic():
    """
    Prueba básica: solo detección en un video, sin tracking.
    Esto verifica que tu modelo YOLO funciona correctamente.
    """
    print("="*60)
    print("PRUEBA BÁSICA DE DETECCIÓN")
    print("="*60)
    
    # Cargar tu modelo
    model = YOLO('path/to/your/best.pt')  # Cambia a tu modelo entrenado
    
    # Abrir video
    video_path = 'path/to/test_video.mp4'
    cap = cv2.VideoCapture(video_path)
    
    frame_count = 0
    total_detections = 0
    
    print("\\nProcesando video (presiona 'q' para salir)...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Hacer detección
        results = model(frame, conf=0.5, verbose=False)[0]
        
        # Extraer detecciones
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        
        total_detections += len(boxes)
        
        # Dibujar detecciones
        for box, score, class_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = map(int, box)
            label = f"{model.names[class_id]} {score:.2f}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Mostrar
        cv2.imshow('Detecciones YOLO', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\\n✓ Video procesado:")
    print(f"  Frames: {frame_count}")
    print(f"  Detecciones totales: {total_detections}")
    print(f"  Promedio por frame: {total_detections/frame_count:.1f}")
    
    if total_detections == 0:
        print("\\n⚠ ADVERTENCIA: No se detectó nada!")
        print("  Verifica:")
        print("  1. ¿Tu modelo está entrenado en tus productos?")
        print("  2. ¿El confidence threshold (0.5) es muy alto?")
        print("  3. ¿El video contiene tus productos?")

# Ejecutar prueba
# test_detection_basic()


# ============================================================================
# PASO 4: AGREGAR TRACKING - VERSIÓN MÍNIMA
# ============================================================================

"""
Ahora agregamos tracking. Primero una versión súper simple para entender
el concepto, luego usaremos ByteTrack completo.
"""

class SimpleTracker:
    """
    Tracker minimalista para entender el concepto.
    NO usar en producción - solo educativo.
    """
    def __init__(self, iou_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.tracks = []  # Lista de tracks activos
        self.next_id = 0  # Próximo ID a asignar
    
    def update(self, detections):
        """
        detections: lista de dicts con 'box' y 'score'
        """
        if len(self.tracks) == 0:
            # Primera vez: crear tracks para todas las detecciones
            for det in detections:
                self.tracks.append({
                    'id': self.next_id,
                    'box': det['box'],
                    'score': det['score'],
                    'class_id': det['class_id'],
                    'age': 1
                })
                self.next_id += 1
        else:
            # Calcular IoU entre tracks existentes y nuevas detecciones
            matched_tracks = set()
            matched_dets = set()
            
            for i, track in enumerate(self.tracks):
                best_iou = 0
                best_det_idx = -1
                
                for j, det in enumerate(detections):
                    if j in matched_dets:
                        continue
                    
                    iou = self._calculate_iou(track['box'], det['box'])
                    if iou > best_iou and iou > self.iou_threshold:
                        best_iou = iou
                        best_det_idx = j
                
                if best_det_idx >= 0:
                    # Match encontrado - actualizar track
                    track['box'] = detections[best_det_idx]['box']
                    track['score'] = detections[best_det_idx]['score']
                    track['class_id'] = detections[best_det_idx]['class_id']
                    track['age'] += 1
                    matched_tracks.add(i)
                    matched_dets.add(best_det_idx)
            
            # Remover tracks que no hicieron match (perdidos)
            self.tracks = [t for i, t in enumerate(self.tracks) if i in matched_tracks]
            
            # Crear nuevos tracks para detecciones sin match
            for j, det in enumerate(detections):
                if j not in matched_dets:
                    self.tracks.append({
                        'id': self.next_id,
                        'box': det['box'],
                        'score': det['score'],
                        'class_id': det['class_id'],
                        'age': 1
                    })
                    self.next_id += 1
        
        return self.tracks
    
    def _calculate_iou(self, box1, box2):
        """Calcula IoU entre dos boxes [x1,y1,x2,y2]"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0


def test_simple_tracking():
    """
    Prueba con tracker simple para ver tracking en acción.
    """
    print("="*60)
    print("PRUEBA DE TRACKING SIMPLE")
    print("="*60)
    
    model = YOLO('path/to/your/best.pt')
    tracker = SimpleTracker(iou_threshold=0.5)
    
    video_path = 'path/to/test_video.mp4'
    cap = cv2.VideoCapture(video_path)
    
    print("\\nProcesando con tracking (presiona 'q' para salir)...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detección
        results = model(frame, conf=0.5, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        
        # Preparar detecciones para tracker
        detections = [
            {'box': box, 'score': score, 'class_id': cid}
            for box, score, cid in zip(boxes, scores, class_ids)
        ]
        
        # Actualizar tracker
        tracks = tracker.update(detections)
        
        # Visualizar tracks (no detecciones individuales)
        for track in tracks:
            x1, y1, x2, y2 = map(int, track['box'])
            
            # Color consistente por ID
            color = ((track['id'] * 50) % 255, (track['id'] * 100) % 255, (track['id'] * 150) % 255)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"ID:{track['id']} {model.names[track['class_id']]}"
            cv2.putText(frame, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        cv2.imshow('Tracking Simple', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\\n✓ Tracking simple completado")
    print("\\nObservaste que:")
    print("  - Cada objeto tiene un ID consistente a través de frames")
    print("  - Los IDs se mantienen incluso cuando el objeto se mueve")
    print("  - Esto es tracking básico, ByteTrack lo hace mucho mejor")

# Ejecutar prueba
# test_simple_tracking()


# ============================================================================
# PASO 5: USAR BYTETRACK COMPLETO
# ============================================================================

"""
Ahora usamos el ByteTracker completo del archivo anterior.
Este es mucho más robusto que nuestro tracker simple.
"""

# Importar del archivo que creamos anteriormente
# from smart_cooler_tracking_guide import ByteTracker, SmartCoolerPipeline

def test_bytetrack_full():
    """
    Prueba completa con ByteTrack.
    Este es el código que usarías en producción.
    """
    print("="*60)
    print("PRUEBA CON BYTETRACK COMPLETO")
    print("="*60)
    
    # Inicializar pipeline completo
    pipeline = SmartCoolerPipeline(
        yolo_model_path='path/to/your/best.pt',
        conf_threshold=0.5
    )
    
    video_path = 'path/to/test_video.mp4'
    output_path = 'path/to/output_tracked.mp4'
    
    print("\\nProcesando video con ByteTrack...")
    results = pipeline.process_video(video_path, output_path)
    
    # Analizar resultados
    print(f"\\n✓ Video procesado:")
    print(f"  Total frames: {len(results)}")
    
    tracks_per_frame = [r['active_tracks'] for r in results]
    print(f"  Tracks promedio: {np.mean(tracks_per_frame):.1f}")
    print(f"  Máximo de tracks: {max(tracks_per_frame)}")
    
    # Analizar IDs usados
    all_track_ids = set()
    for result in results:
        for track in result['tracks']:
            all_track_ids.add(track['track_id'])
    
    print(f"  Total de objetos diferentes trackeados: {len(all_track_ids)}")
    print(f"  Video guardado en: {output_path}")
    
    print("\\n✓ ByteTrack es MUCHO mejor porque:")
    print("  - Usa detecciones de baja confianza inteligentemente")
    print("  - Tiene filtro de Kalman para predecir movimiento")
    print("  - Maneja oclusiones temporales")
    print("  - Puede recuperar tracks perdidos")

# Ejecutar
# test_bytetrack_full()


# ============================================================================
# PASO 6: SIMULAR TRANSACCIÓN COMPLETA
# ============================================================================

def simulate_cooler_transaction():
    """
    Simula una transacción completa del smart cooler:
    1. Inventario inicial
    2. Cliente abre puerta
    3. Cliente saca productos
    4. Cliente cierra puerta
    5. Sistema determina qué cobrar
    """
    print("="*60)
    print("SIMULACIÓN DE TRANSACCIÓN COMPLETA")
    print("="*60)
    
    pipeline = SmartCoolerPipeline(
        yolo_model_path='path/to/your/best.pt',
        conf_threshold=0.5
    )
    
    video_path = 'path/to/transaction_video.mp4'
    cap = cv2.VideoCapture(video_path)
    
    state = "INITIAL"
    transaction_start_frame = 0
    
    frame_num = 0
    
    print("\\n🎬 Iniciando simulación...")
    print("\\n[Estado: ESPERANDO CLIENTE]")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        result = pipeline.process_frame(frame)
        
        # Máquina de estados simple para la transacción
        if state == "INITIAL" and frame_num == 10:
            # Frame 10: capturamos inventario inicial (cooler lleno, puerta cerrada)
            print("\\n[Estado: CAPTURANDO INVENTARIO INICIAL]")
            inventory = pipeline.capture_initial_inventory(frame)
            print(f"  Productos detectados: {len(inventory)}")
            for track_id, item in inventory.items():
                print(f"    - {item['class_name']}")
            state = "WAITING"
            transaction_start_frame = frame_num
        
        elif state == "WAITING" and frame_num == 50:
            # Frame 50: puerta se abre, empieza la interacción
            print("\\n[Estado: PUERTA ABIERTA - TRACKING ACTIVO]")
            print("  Cliente puede sacar productos...")
            state = "TRACKING"
        
        elif state == "TRACKING" and frame_num == 200:
            # Frame 200: puerta se cierra, finalizamos
            print("\\n[Estado: PUERTA CERRADA - FINALIZANDO TRANSACCIÓN]")
            transaction = pipeline.finalize_transaction(result)
            
            # Calcular lo que se cobraría
            print("\\n💰 COBRO:")
            total = 0
            prices = {
                # Precios de ejemplo (ajusta a tus precios reales)
                'Doritos': 2.50,
                'Lays': 2.00,
                'Gatorade': 3.00,
                'Cheetos': 2.50,
                # ... resto de productos
            }
            
            for product in transaction['extracted_products']:
                # Buscar precio (simplificado)
                product_name = product['class_name'].split()[0]  # Primer palabra
                price = prices.get(product_name, 2.00)  # Default $2.00
                total += price
                print(f"  - {product['class_name']}: ${price:.2f}")
            
            print(f"\\n  TOTAL A COBRAR: ${total:.2f}")
            
            state = "DONE"
        
        # Visualizar
        vis_frame = pipeline._visualize_frame(frame, result)
        cv2.putText(vis_frame, f"Estado: {state}", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow('Transacción Smart Cooler', vis_frame)
        
        if cv2.waitKey(30) & 0xFF == ord('q'):  # Ralentizado para ver mejor
            break
        
        frame_num += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\\n✓ Simulación completada")

# Ejecutar
# simulate_cooler_transaction()


# ============================================================================
# PASO 7: EVALUACIÓN CON GROUND TRUTH
# ============================================================================

"""
Para evaluar correctamente necesitas crear ground truth annotations.

Formato de anotaciones (JSON):
{
  "frames": [
    {
      "frame_id": 0,
      "annotations": [
        {
          "box": [x1, y1, x2, y2],
          "track_id": 1,
          "class_id": 0,
          "class_name": "Doritos Nacho Cheese"
        },
        ...
      ]
    },
    ...
  ]
}

Puedes anotar con herramientas como:
- CVAT (cvat.ai) - gratis, muy bueno para tracking
- Label Studio - también soporta tracking
- VGG Image Annotator - más simple

El proceso:
1. Anota 5-10 videos representativos
2. Incluye casos difíciles (oclusiones, movimientos rápidos, etc.)
3. Asegúrate de mantener IDs consistentes a través de frames
"""

def create_dummy_ground_truth():
    """
    Crea ground truth dummy para probar la evaluación.
    En producción, esto vendría de tus anotaciones reales.
    """
    # Ejemplo de estructura
    gt_data = {
        "frames": [
            {
                "frame_id": 0,
                "annotations": [
                    {
                        "box": [100, 150, 200, 300],
                        "track_id": 1,
                        "class_id": 2,  # Doritos Nacho Cheese
                        "class_name": "Doritos Nacho Cheese"
                    },
                    {
                        "box": [250, 100, 350, 350],
                        "track_id": 2,
                        "class_id": 7,  # Gatorade
                        "class_name": "Gatorade Fruit Punch Cherry"
                    }
                ]
            },
            # ... más frames
        ]
    }
    
    # Guardar
    import json
    with open('/tmp/ground_truth_example.json', 'w') as f:
        json.dump(gt_data, f, indent=2)
    
    print("✓ Ground truth de ejemplo creado")
    print("  Archivo: /tmp/ground_truth_example.json")
    print("\\nEn producción:")
    print("  1. Anota videos reales con CVAT o Label Studio")
    print("  2. Exporta en este formato JSON")
    print("  3. Usa para evaluar tus modelos")


# ============================================================================
# PASO 8: CHECKLIST DE IMPLEMENTACIÓN
# ============================================================================

def print_implementation_checklist():
    """
    Checklist para implementar el sistema completo.
    """
    print("""
╔════════════════════════════════════════════════════════════╗
║          CHECKLIST DE IMPLEMENTACIÓN                      ║
╚════════════════════════════════════════════════════════════╝

FASE 1: PREPARACIÓN (Semana 1)
□ Instalar todas las dependencias
□ Recolectar videos de tu cooler en diferentes condiciones
□ Anotar dataset de entrenamiento (mínimo 500 imágenes)
□ Organizar datos en formato YOLO

FASE 2: ENTRENAMIENTO (Semana 2)
□ Entrenar YOLOv8n (modelo rápido)
□ Entrenar YOLOv8s (modelo balanceado)
□ Entrenar YOLOv8m (modelo preciso)
□ Evaluar mAP de cada modelo
□ Seleccionar mejor modelo para tu caso

FASE 3: TRACKING (Semana 3)
□ Integrar ByteTrack con tu modelo
□ Probar en videos de validación
□ Ajustar hiperparámetros (track_thresh, match_thresh)
□ Verificar que IDs se mantienen consistentes

FASE 4: EVALUACIÓN (Semana 4)
□ Anotar videos con ground truth de tracking
□ Calcular MOTA, MOTP, IDF1
□ Hacer análisis de errores detallado
□ Iterar en data augmentation si necesario

FASE 5: INTEGRACIÓN (Semana 5)
□ Implementar lógica de transacción
□ Integrar con card reader
□ Integrar con sistema de cobro
□ Implementar logging y monitoreo

FASE 6: TESTING (Semana 6)
□ Pruebas de integración completa
□ Pruebas con usuarios reales
□ Medir accuracy de transacciones end-to-end
□ Ajustar thresholds basado en feedback

FASE 7: DEPLOYMENT
□ Decidir cloud vs edge basado en benchmarks
□ Configurar infraestructura (edge hardware o cloud API)
□ Implementar sistema de alertas para errores
□ Documentar proceso de mantenimiento

MÉTRICAS DE ÉXITO:
✓ Transaction Accuracy > 95% (cobro correcto)
✓ MOTA > 75% (tracking robusto)
✓ Latencia < 2 segundos (experiencia usuario)
✓ Uptime > 99% (confiabilidad)
    """)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════════╗
║     GUÍA DE INICIO RÁPIDO - SMART COOLER TRACKING        ║
╚════════════════════════════════════════════════════════════╝

Esta guía te lleva paso a paso. Ejecuta las funciones en orden:

PASO 1: Instala dependencias (ver código al inicio)

PASO 2: Prueba detección básica
>>> test_detection_basic()

PASO 3: Prueba tracking simple (educativo)
>>> test_simple_tracking()

PASO 4: Usa ByteTrack completo (producción)
>>> test_bytetrack_full()

PASO 5: Simula transacción completa
>>> simulate_cooler_transaction()

PASO 6: Crea ground truth
>>> create_dummy_ground_truth()

PASO 7: Ver checklist completo
>>> print_implementation_checklist()

¡Empieza por el PASO 2 una vez tengas tu modelo entrenado!
    """)
    
    # Descomentar para ver el checklist
    # print_implementation_checklist()
