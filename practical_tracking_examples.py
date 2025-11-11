"""
Ejemplos Prácticos y Benchmarking para Smart Cooler Tracking
============================================================

Este archivo contiene ejemplos concretos de cómo usar el sistema de tracking
y cómo hacer benchmarking sistemático para comparar diferentes configuraciones.
"""

import numpy as np
import cv2
import time
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
from dataclasses import dataclass

# Asumimos que el archivo anterior está disponible
# from smart_cooler_tracking_guide import SmartCoolerPipeline, TrackingEvaluator


# ============================================================================
# EJEMPLO 1: PROCESAMIENTO EN TIEMPO REAL CON CÁMARA
# ============================================================================

def demo_real_time_camera():
    """
    Ejemplo de cómo usar el sistema con una cámara en tiempo real.
    Esto simula tu aplicación de producción en el cooler.
    """
    print("="*60)
    print("DEMO: Procesamiento en Tiempo Real")
    print("="*60)
    
    # Inicializar pipeline
    pipeline = SmartCoolerPipeline(
        yolo_model_path='yolov8n.pt',  # Cambia a tu modelo entrenado
        conf_threshold=0.5
    )
    
    # Conectar a cámara (0 = cámara default, o usa URL RTSP de tu cámara IP)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara")
        return
    
    # Variables para FPS tracking
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    # Estados de la transacción
    state = "WAITING_FOR_DOOR_OPEN"  # Estados: WAITING, CAPTURING_INITIAL, TRACKING, FINALIZING
    initial_inventory_captured = False
    
    print("\\n📹 Cámara iniciada. Presiona 'q' para salir")
    print("Presiona 's' para simular apertura de puerta")
    print("Presiona 'f' para finalizar transacción\\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error leyendo frame de cámara")
            break
        
        # Procesar frame
        start_time = time.time()
        result = pipeline.process_frame(frame)
        processing_time = (time.time() - start_time) * 1000  # en ms
        
        # Visualizar
        vis_frame = pipeline._visualize_frame(frame, result)
        
        # Calcular FPS
        fps_counter += 1
        if time.time() - fps_start_time > 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_start_time = time.time()
        
        # Mostrar información en pantalla
        cv2.putText(vis_frame, f"FPS: {current_fps}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Latencia: {processing_time:.1f}ms", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Estado: {state}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Mostrar
        cv2.imshow('Smart Cooler Tracking', vis_frame)
        
        # Manejar input de teclado
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s') and state == "WAITING_FOR_DOOR_OPEN":
            # Simular apertura de puerta - capturar inventario inicial
            print("\\n🚪 Puerta abierta - Capturando inventario inicial...")
            pipeline.capture_initial_inventory(frame)
            state = "TRACKING"
            initial_inventory_captured = True
        elif key == ord('f') and state == "TRACKING":
            # Finalizar transacción
            print("\\n✓ Finalizando transacción...")
            transaction = pipeline.finalize_transaction(result)
            state = "WAITING_FOR_DOOR_OPEN"
            initial_inventory_captured = False
    
    cap.release()
    cv2.destroyAllWindows()
    print("\\n✓ Demo finalizado")


# ============================================================================
# EJEMPLO 2: PROCESAMIENTO BATCH DE MÚLTIPLES VIDEOS
# ============================================================================

def batch_process_videos(video_dir: str, output_dir: str, model_path: str):
    """
    Procesa múltiples videos en batch para análisis o testing.
    Útil para evaluar tu modelo en tu conjunto de datos de validación.
    """
    print("="*60)
    print("PROCESAMIENTO BATCH DE VIDEOS")
    print("="*60)
    
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Inicializar pipeline
    pipeline = SmartCoolerPipeline(model_path, conf_threshold=0.5)
    
    # Buscar todos los videos
    video_files = list(video_dir.glob('*.mp4')) + list(video_dir.glob('*.avi'))
    print(f"\\nEncontrados {len(video_files)} videos para procesar")
    
    results_summary = []
    
    for i, video_path in enumerate(video_files, 1):
        print(f"\\n[{i}/{len(video_files)}] Procesando: {video_path.name}")
        
        output_video = output_dir / f"tracked_{video_path.name}"
        output_json = output_dir / f"results_{video_path.stem}.json"
        
        # Procesar video
        start_time = time.time()
        results = pipeline.process_video(str(video_path), str(output_video))
        processing_time = time.time() - start_time
        
        # Calcular estadísticas
        total_frames = len(results)
        avg_tracks = np.mean([r['active_tracks'] for r in results])
        max_tracks = max([r['active_tracks'] for r in results])
        
        summary = {
            'video_name': video_path.name,
            'total_frames': total_frames,
            'processing_time_seconds': processing_time,
            'fps': total_frames / processing_time,
            'average_tracks_per_frame': avg_tracks,
            'max_tracks': max_tracks
        }
        
        results_summary.append(summary)
        
        # Guardar resultados detallados
        with open(output_json, 'w') as f:
            json.dump({'summary': summary, 'frame_results': results}, f, indent=2)
        
        print(f"  ✓ Procesado en {processing_time:.1f}s ({summary['fps']:.1f} FPS)")
        print(f"  ✓ Tracks promedio: {avg_tracks:.1f}, máximo: {max_tracks}")
    
    # Guardar resumen general
    summary_file = output_dir / 'batch_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\\n{'='*60}")
    print(f"✓ Procesamiento batch completado")
    print(f"✓ Resultados guardados en: {output_dir}")
    print(f"{'='*60}")
    
    return results_summary


# ============================================================================
# EJEMPLO 3: COMPARACIÓN DE MODELOS (BENCHMARKING)
# ============================================================================

@dataclass
class BenchmarkResult:
    """Estructura para almacenar resultados de benchmark."""
    model_name: str
    avg_fps: float
    avg_latency_ms: float
    mota: float
    motp: float
    idf1: float
    precision: float
    recall: float
    map_50: float
    model_size_mb: float

def benchmark_models(models_config: List[Dict], test_video: str, gt_annotations: str):
    """
    Compara diferentes modelos YOLO para decidir cuál usar (cloud vs edge).
    
    Args:
        models_config: Lista de diccionarios con configuraciones:
            [
                {'name': 'YOLOv8n', 'path': 'path/to/yolov8n.pt', 'conf': 0.5},
                {'name': 'YOLOv8s', 'path': 'path/to/yolov8s.pt', 'conf': 0.5},
                ...
            ]
        test_video: Ruta a video de prueba
        gt_annotations: Ruta a anotaciones ground truth
    """
    print("="*60)
    print("BENCHMARK DE MODELOS YOLO")
    print("="*60)
    
    results = []
    
    for config in models_config:
        print(f"\\n{'='*60}")
        print(f"Evaluando: {config['name']}")
        print(f"{'='*60}")
        
        # Inicializar pipeline con este modelo
        pipeline = SmartCoolerPipeline(
            yolo_model_path=config['path'],
            conf_threshold=config['conf']
        )
        
        # Medir velocidad de inferencia
        print("\\n[1/3] Midiendo velocidad de inferencia...")
        fps, latency = measure_inference_speed(pipeline, test_video)
        print(f"  ✓ FPS promedio: {fps:.2f}")
        print(f"  ✓ Latencia promedio: {latency:.2f}ms")
        
        # Evaluar métricas de tracking
        print("\\n[2/3] Evaluando métricas de tracking...")
        tracking_metrics = evaluate_tracking_on_video(pipeline, test_video, gt_annotations)
        print(f"  ✓ MOTA: {tracking_metrics['MOTA']:.2f}%")
        print(f"  ✓ MOTP: {tracking_metrics['MOTP']:.3f}")
        print(f"  ✓ IDF1: {tracking_metrics['IDF1']:.2f}%")
        
        # Evaluar métricas de detección (mAP)
        print("\\n[3/3] Evaluando métricas de detección...")
        detection_metrics = evaluate_detection_metrics(pipeline, test_video, gt_annotations)
        print(f"  ✓ mAP@0.5: {detection_metrics['map_50']:.2f}%")
        print(f"  ✓ Precision: {detection_metrics['precision']:.2f}%")
        print(f"  ✓ Recall: {detection_metrics['recall']:.2f}%")
        
        # Obtener tamaño del modelo
        model_size = Path(config['path']).stat().st_size / (1024 * 1024)  # MB
        
        # Almacenar resultados
        result = BenchmarkResult(
            model_name=config['name'],
            avg_fps=fps,
            avg_latency_ms=latency,
            mota=tracking_metrics['MOTA'],
            motp=tracking_metrics['MOTP'],
            idf1=tracking_metrics['IDF1'],
            precision=detection_metrics['precision'],
            recall=detection_metrics['recall'],
            map_50=detection_metrics['map_50'],
            model_size_mb=model_size
        )
        results.append(result)
    
    # Visualizar comparación
    print(f"\\n{'='*60}")
    print("RESUMEN COMPARATIVO")
    print(f"{'='*60}\\n")
    
    visualize_benchmark_results(results)
    
    # Generar recomendación
    print("\\n📊 RECOMENDACIONES:\\n")
    generate_recommendations(results)
    
    return results

def measure_inference_speed(pipeline, video_path: str, num_frames: int = 100):
    """
    Mide FPS y latencia promedio del pipeline.
    """
    cap = cv2.VideoCapture(video_path)
    
    latencies = []
    frame_count = 0
    
    while frame_count < num_frames and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        start = time.time()
        _ = pipeline.process_frame(frame)
        latency = (time.time() - start) * 1000  # ms
        
        latencies.append(latency)
        frame_count += 1
    
    cap.release()
    
    avg_latency = np.mean(latencies)
    avg_fps = 1000 / avg_latency
    
    return avg_fps, avg_latency

def evaluate_detection_metrics(pipeline, video_path: str, gt_annotations_path: str):
    """
    Evalúa métricas de detección pura (sin tracking).
    Calcula mAP, precision, recall por frame.
    """
    # Cargar ground truth
    with open(gt_annotations_path, 'r') as f:
        gt_data = json.load(f)
    
    # Acumuladores para métricas
    all_precisions = []
    all_recalls = []
    all_aps_per_class = {i: [] for i in range(20)}  # 20 clases
    
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    
    gt_frames = {frame['frame_id']: frame for frame in gt_data['frames']}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_id in gt_frames:
            # Obtener detecciones
            boxes, scores, class_ids = pipeline.detector.detect(frame)
            
            # Ground truth de este frame
            gt_frame = gt_frames[frame_id]
            gt_boxes = np.array([ann['box'] for ann in gt_frame['annotations']])
            gt_classes = np.array([ann['class_id'] for ann in gt_frame['annotations']])
            
            # Calcular precision/recall para este frame
            if len(boxes) > 0 and len(gt_boxes) > 0:
                # Calcular IoU matrix
                iou_matrix = compute_iou_matrix(boxes, gt_boxes)
                
                # Matching con threshold 0.5
                matches = []
                for i in range(len(boxes)):
                    for j in range(len(gt_boxes)):
                        if iou_matrix[i, j] >= 0.5 and class_ids[i] == gt_classes[j]:
                            matches.append((i, j))
                            break
                
                tp = len(matches)
                fp = len(boxes) - tp
                fn = len(gt_boxes) - tp
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                
                all_precisions.append(precision)
                all_recalls.append(recall)
        
        frame_id += 1
    
    cap.release()
    
    # Calcular promedios
    avg_precision = np.mean(all_precisions) * 100 if all_precisions else 0
    avg_recall = np.mean(all_recalls) * 100 if all_recalls else 0
    
    # Para mAP simplificado, usamos precision promedio
    # En producción querrías calcular mAP propiamente con precision-recall curves
    map_50 = avg_precision  # Simplificación
    
    return {
        'map_50': map_50,
        'precision': avg_precision,
        'recall': avg_recall
    }

def compute_iou_matrix(boxes1, boxes2):
    """Helper para calcular IoU matrix."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    lt = np.maximum(boxes1[:, None, :2], boxes2[:, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    
    wh = np.clip(rb - lt, 0, None)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    
    union = area1[:, None] + area2 - intersection
    iou = intersection / np.clip(union, 1e-6, None)
    
    return iou

def visualize_benchmark_results(results: List[BenchmarkResult]):
    """
    Crea visualizaciones comparativas de los resultados.
    """
    model_names = [r.model_name for r in results]
    
    # Tabla comparativa en texto
    print(f"{'Modelo':<15} {'FPS':>8} {'Latencia':>10} {'MOTA':>8} {'IDF1':>8} {'mAP@0.5':>10} {'Tamaño':>10}")
    print("-" * 80)
    
    for r in results:
        print(f"{r.model_name:<15} {r.avg_fps:>8.1f} {r.avg_latency_ms:>9.1f}ms "
              f"{r.mota:>7.1f}% {r.idf1:>7.1f}% {r.map_50:>9.1f}% {r.model_size_mb:>8.1f}MB")
    
    # Crear gráficos si matplotlib está disponible
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Comparación de Modelos YOLO para Smart Cooler', fontsize=16)
        
        # Gráfico 1: FPS vs Accuracy (MOTA)
        ax1 = axes[0, 0]
        fps_values = [r.avg_fps for r in results]
        mota_values = [r.mota for r in results]
        colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
        
        for i, (fps, mota, name, color) in enumerate(zip(fps_values, mota_values, model_names, colors)):
            ax1.scatter(fps, mota, s=200, c=[color], alpha=0.6, edgecolors='black', linewidth=2)
            ax1.annotate(name, (fps, mota), xytext=(5, 5), textcoords='offset points')
        
        ax1.set_xlabel('FPS (mayor es mejor)', fontsize=12)
        ax1.set_ylabel('MOTA % (mayor es mejor)', fontsize=12)
        ax1.set_title('Tradeoff: Velocidad vs Precisión de Tracking')
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Tamaño del modelo vs mAP
        ax2 = axes[0, 1]
        sizes = [r.model_size_mb for r in results]
        map_values = [r.map_50 for r in results]
        
        for i, (size, map_val, name, color) in enumerate(zip(sizes, map_values, model_names, colors)):
            ax2.scatter(size, map_val, s=200, c=[color], alpha=0.6, edgecolors='black', linewidth=2)
            ax2.annotate(name, (size, map_val), xytext=(5, 5), textcoords='offset points')
        
        ax2.set_xlabel('Tamaño del Modelo (MB)', fontsize=12)
        ax2.set_ylabel('mAP@0.5 % (mayor es mejor)', fontsize=12)
        ax2.set_title('Tamaño vs Precisión de Detección')
        ax2.grid(True, alpha=0.3)
        
        # Gráfico 3: Barras comparativas de métricas
        ax3 = axes[1, 0]
        x = np.arange(len(model_names))
        width = 0.25
        
        ax3.bar(x - width, mota_values, width, label='MOTA', alpha=0.8)
        ax3.bar(x, [r.idf1 for r in results], width, label='IDF1', alpha=0.8)
        ax3.bar(x + width, map_values, width, label='mAP@0.5', alpha=0.8)
        
        ax3.set_xlabel('Modelo', fontsize=12)
        ax3.set_ylabel('Porcentaje (%)', fontsize=12)
        ax3.set_title('Comparación de Métricas de Accuracy')
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_names, rotation=45, ha='right')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Gráfico 4: Latencia
        ax4 = axes[1, 1]
        latencies = [r.avg_latency_ms for r in results]
        bars = ax4.barh(model_names, latencies, color=colors, alpha=0.8, edgecolor='black')
        
        ax4.set_xlabel('Latencia Promedio (ms)', fontsize=12)
        ax4.set_title('Latencia de Inferencia')
        ax4.grid(True, alpha=0.3, axis='x')
        
        # Agregar valores en las barras
        for bar, latency in zip(bars, latencies):
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{latency:.1f}ms', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/benchmark_comparison.png', dpi=300, bbox_inches='tight')
        print("\\n✓ Gráficos guardados en: /mnt/user-data/outputs/benchmark_comparison.png")
        
    except Exception as e:
        print(f"\\n⚠ No se pudieron generar gráficos: {e}")

def generate_recommendations(results: List[BenchmarkResult]):
    """
    Genera recomendaciones basadas en los resultados del benchmark.
    """
    # Ordenar por diferentes criterios
    by_fps = sorted(results, key=lambda x: x.avg_fps, reverse=True)
    by_accuracy = sorted(results, key=lambda x: x.mota, reverse=True)
    by_size = sorted(results, key=lambda x: x.model_size_mb)
    
    print("1. Para EDGE DEPLOYMENT (hardware limitado):")
    best_edge = by_fps[0]
    print(f"   → Recomendado: {best_edge.model_name}")
    print(f"     - Más rápido: {best_edge.avg_fps:.1f} FPS")
    print(f"     - Tamaño: {best_edge.model_size_mb:.1f} MB")
    print(f"     - MOTA: {best_edge.mota:.1f}%")
    
    if best_edge.mota < 70:
        print(f"     ⚠ ADVERTENCIA: Accuracy relativamente bajo")
        print(f"       Considera si {best_edge.mota:.1f}% MOTA es aceptable para tu negocio")
    
    print("\\n2. Para CLOUD DEPLOYMENT (máxima accuracy):")
    best_cloud = by_accuracy[0]
    print(f"   → Recomendado: {best_cloud.model_name}")
    print(f"     - Mayor accuracy: MOTA {best_cloud.mota:.1f}%")
    print(f"     - FPS: {best_cloud.avg_fps:.1f}")
    print(f"     - Latencia: {best_cloud.avg_latency_ms:.1f}ms")
    
    if best_cloud.avg_latency_ms > 100:
        print(f"     ⚠ NOTA: Latencia alta, asegúrate de tener conexión estable")
    
    print("\\n3. BALANCE ÓPTIMO (recomendación general):")
    # Calcular score balanceado: normalizar y promediar FPS y accuracy
    for r in results:
        fps_score = r.avg_fps / max(res.avg_fps for res in results)
        acc_score = r.mota / max(res.mota for res in results)
        r.balanced_score = (fps_score + acc_score) / 2
    
    best_balanced = max(results, key=lambda x: x.balanced_score)
    print(f"   → Recomendado: {best_balanced.model_name}")
    print(f"     - Balance FPS/Accuracy: {best_balanced.balanced_score:.2f}")
    print(f"     - FPS: {best_balanced.avg_fps:.1f}")
    print(f"     - MOTA: {best_balanced.mota:.1f}%")
    print(f"     - Este modelo ofrece el mejor compromiso entre velocidad y precisión")
    
    # Análisis de costos
    print("\\n4. CONSIDERACIONES DE COSTO:")
    print(f"   - Edge: Hardware ~$200-500 (Jetson Nano/Xavier)")
    print(f"   - Cloud: ~$0.10-0.30 por hora de GPU (AWS/GCP)")
    print(f"   - Para 100 transacciones/día:")
    
    # Estimación rough
    avg_transaction_time = 10  # segundos
    transactions_per_day = 100
    hours_per_day = (transactions_per_day * avg_transaction_time) / 3600
    
    cloud_cost_per_day = hours_per_day * 0.20  # asumiendo $0.20/hour
    cloud_cost_per_month = cloud_cost_per_day * 30
    
    print(f"     Cloud cost estimado: ${cloud_cost_per_month:.2f}/mes")
    print(f"     Edge payback period: ~{500/cloud_cost_per_month:.1f} meses")


# ============================================================================
# EJEMPLO 4: ANÁLISIS DE ERRORES DETALLADO
# ============================================================================

def analyze_errors_in_detail(pipeline, video_path: str, gt_annotations_path: str, 
                             output_dir: str = '/mnt/user-data/outputs/error_analysis'):
    """
    Hace análisis detallado de qué tipos de errores está cometiendo tu modelo.
    Esto es CRÍTICO para saber cómo mejorar.
    """
    print("="*60)
    print("ANÁLISIS DETALLADO DE ERRORES")
    print("="*60)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Cargar GT
    with open(gt_annotations_path, 'r') as f:
        gt_data = json.load(f)
    
    gt_frames = {frame['frame_id']: frame for frame in gt_data['frames']}
    
    # Categorías de errores
    error_categories = {
        'occlusion_errors': [],  # Errores cuando objeto está ocluido
        'confusion_errors': [],  # Confusión entre clases similares
        'localization_errors': [],  # Box correcto pero mal localizado
        'false_positives': [],  # Detecciones fantasma
        'false_negatives': [],  # Objetos no detectados
        'id_switches': []  # Cambios de identidad
    }
    
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    last_matches = {}  # Para detectar ID switches
    
    print("\\nAnalizando frames...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_id in gt_frames:
            result = pipeline.process_frame(frame)
            gt_frame = gt_frames[frame_id]
            
            # Extraer datos
            pred_boxes = np.array([t['box'] for t in result['tracks']])
            pred_ids = np.array([t['track_id'] for t in result['tracks']])
            pred_classes = np.array([t['class_id'] for t in result['tracks']])
            
            gt_boxes = np.array([ann['box'] for ann in gt_frame['annotations']])
            gt_ids = np.array([ann['track_id'] for ann in gt_frame['annotations']])
            gt_classes = np.array([ann['class_id'] for ann in gt_frame['annotations']])
            
            if len(gt_boxes) > 0:
                # Calcular IoU
                if len(pred_boxes) > 0:
                    iou_matrix = compute_iou_matrix(pred_boxes, gt_boxes)
                    
                    # Hacer matching
                    matches = []
                    matched_pred = set()
                    matched_gt = set()
                    
                    for i in range(len(pred_boxes)):
                        best_iou = 0
                        best_j = -1
                        for j in range(len(gt_boxes)):
                            if j not in matched_gt and iou_matrix[i, j] > best_iou:
                                best_iou = iou_matrix[i, j]
                                best_j = j
                        
                        if best_iou >= 0.5:
                            matches.append((i, best_j, best_iou))
                            matched_pred.add(i)
                            matched_gt.add(best_j)
                    
                    # Analizar matches para detectar tipos de errores
                    for pred_idx, gt_idx, iou in matches:
                        pred_class = pred_classes[pred_idx]
                        gt_class = gt_classes[gt_idx]
                        pred_id = pred_ids[pred_idx]
                        gt_id = gt_ids[gt_idx]
                        
                        # Error de confusión entre clases
                        if pred_class != gt_class:
                            error_categories['confusion_errors'].append({
                                'frame_id': frame_id,
                                'predicted_class': int(pred_class),
                                'true_class': int(gt_class),
                                'iou': float(iou),
                                'box': pred_boxes[pred_idx].tolist()
                            })
                        
                        # Error de localización (clase correcta pero IoU bajo)
                        elif iou < 0.7:
                            error_categories['localization_errors'].append({
                                'frame_id': frame_id,
                                'class': int(gt_class),
                                'iou': float(iou),
                                'pred_box': pred_boxes[pred_idx].tolist(),
                                'gt_box': gt_boxes[gt_idx].tolist()
                            })
                        
                        # ID switch
                        if gt_id in last_matches and last_matches[gt_id] != pred_id:
                            error_categories['id_switches'].append({
                                'frame_id': frame_id,
                                'gt_id': int(gt_id),
                                'old_pred_id': int(last_matches[gt_id]),
                                'new_pred_id': int(pred_id),
                                'class': int(gt_class)
                            })
                        
                        last_matches[gt_id] = pred_id
                    
                    # False positives
                    for pred_idx in range(len(pred_boxes)):
                        if pred_idx not in matched_pred:
                            error_categories['false_positives'].append({
                                'frame_id': frame_id,
                                'predicted_class': int(pred_classes[pred_idx]),
                                'box': pred_boxes[pred_idx].tolist(),
                                'confidence': float(result['tracks'][pred_idx]['score'])
                            })
                    
                    # False negatives
                    for gt_idx in range(len(gt_boxes)):
                        if gt_idx not in matched_gt:
                            # Intentar detectar si es por oclusión
                            # (simplificado - en realidad necesitarías anotaciones de oclusión)
                            error_categories['false_negatives'].append({
                                'frame_id': frame_id,
                                'true_class': int(gt_classes[gt_idx]),
                                'box': gt_boxes[gt_idx].tolist()
                            })
                else:
                    # No hay predicciones pero sí ground truth
                    for gt_idx in range(len(gt_boxes)):
                        error_categories['false_negatives'].append({
                            'frame_id': frame_id,
                            'true_class': int(gt_classes[gt_idx]),
                            'box': gt_boxes[gt_idx].tolist()
                        })
        
        frame_id += 1
        if frame_id % 100 == 0:
            print(f"  Procesados {frame_id} frames...")
    
    cap.release()
    
    # Generar reporte
    print(f"\\n{'='*60}")
    print("RESUMEN DE ERRORES")
    print(f"{'='*60}\\n")
    
    for category, errors in error_categories.items():
        print(f"{category.replace('_', ' ').title()}: {len(errors)}")
    
    # Análisis más profundo de confusiones entre clases
    print(f"\\n{'='*60}")
    print("CONFUSIONES MÁS COMUNES ENTRE CLASES")
    print(f"{'='*60}\\n")
    
    confusion_pairs = {}
    for error in error_categories['confusion_errors']:
        pair = (error['predicted_class'], error['true_class'])
        confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
    
    sorted_confusions = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)
    
    class_names = pipeline.detector.class_names
    for (pred_class, true_class), count in sorted_confusions[:10]:
        print(f"  {count:3d}x: {class_names[pred_class][:30]:<30} ← {class_names[true_class][:30]}")
    
    # Guardar resultados detallados
    output_file = output_dir / 'error_analysis.json'
    with open(output_file, 'w') as f:
        json.dump(error_categories, f, indent=2)
    
    print(f"\\n✓ Análisis completo guardado en: {output_file}")
    
    return error_categories


# ============================================================================
# MAIN: EJEMPLO DE EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════════╗
║  SMART COOLER TRACKING - EJEMPLOS PRÁCTICOS              ║
╚════════════════════════════════════════════════════════════╝

Este archivo contiene ejemplos listos para usar:

1. demo_real_time_camera()
   → Procesa video en tiempo real con visualización

2. batch_process_videos()
   → Procesa múltiples videos en batch

3. benchmark_models()
   → Compara diferentes modelos YOLO sistemáticamente

4. analyze_errors_in_detail()
   → Análisis profundo de qué errores comete tu modelo

Para ejecutar un ejemplo, descomenta la línea correspondiente:
    """)
    
    # Ejemplo 1: Demo en tiempo real
    # demo_real_time_camera()
    
    # Ejemplo 2: Procesamiento batch
    # batch_process_videos(
    #     video_dir='/path/to/videos',
    #     output_dir='/path/to/outputs',
    #     model_path='yolov8n.pt'
    # )
    
    # Ejemplo 3: Benchmark completo
    # models_to_compare = [
    #     {'name': 'YOLOv8n', 'path': 'yolov8n.pt', 'conf': 0.5},
    #     {'name': 'YOLOv8s', 'path': 'yolov8s.pt', 'conf': 0.5},
    #     {'name': 'YOLOv8m', 'path': 'yolov8m.pt', 'conf': 0.5},
    # ]
    # benchmark_models(
    #     models_config=models_to_compare,
    #     test_video='/path/to/test.mp4',
    #     gt_annotations='/path/to/annotations.json'
    # )
    
    # Ejemplo 4: Análisis de errores
    # pipeline = SmartCoolerPipeline('yolov8n.pt', conf_threshold=0.5)
    # analyze_errors_in_detail(
    #     pipeline=pipeline,
    #     video_path='/path/to/test.mp4',
    #     gt_annotations_path='/path/to/annotations.json'
    # )
    
    print("\\n✓ Revisa el código y adapta los ejemplos a tu caso específico")
