#!/usr/bin/env python3
"""
Script para evaluar el rendimiento del tracking usando ground truth anotado.
Calcula métricas MOTA, MOTP, IDF1, Precision, Recall, etc.
"""

import argparse
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict

from smart_cooler_tracking_guide import SmartCoolerPipeline, TrackingEvaluator


def evaluate_tracking(video_path: str,
                     model_path: str,
                     gt_path: str,
                     conf_threshold: float = 0.5) -> Dict[str, float]:
    """
    Evalúa el tracking comparando con ground truth.

    Args:
        video_path: Ruta al video
        model_path: Ruta al modelo YOLO
        gt_path: Ruta al archivo JSON con ground truth
        conf_threshold: Umbral de confianza para detecciones

    Returns:
        Diccionario con todas las métricas calculadas
    """
    print("="*60)
    print("EVALUACIÓN DE TRACKING")
    print("="*60)
    print(f"\nVideo: {video_path}")
    print(f"Modelo: {model_path}")
    print(f"Ground Truth: {gt_path}")
    print(f"Confianza mínima: {conf_threshold}\n")

    # Cargar ground truth
    print("[1/4] Cargando ground truth...")
    with open(gt_path, 'r') as f:
        gt_data = json.load(f)

    gt_frames = {frame['frame_id']: frame for frame in gt_data['frames']}
    print(f"  ✓ {len(gt_frames)} frames anotados")

    # Inicializar pipeline
    print("\n[2/4] Inicializando pipeline...")
    pipeline = SmartCoolerPipeline(
        yolo_model_path=model_path,
        conf_threshold=conf_threshold
    )
    print("  ✓ Pipeline inicializado")

    # Inicializar evaluador
    evaluator = TrackingEvaluator()

    # Procesar video
    print("\n[3/4] Procesando video y evaluando...")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {video_path}")

    frame_id = 0
    evaluated_frames = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Obtener predicciones
        result = pipeline.process_frame(frame)

        # Si tenemos ground truth para este frame, evaluar
        if frame_id in gt_frames:
            gt_frame = gt_frames[frame_id]
            gt_annotations = gt_frame['annotations']

            # Convertir a arrays numpy
            if gt_annotations:
                gt_boxes = np.array([ann['box'] for ann in gt_annotations], dtype=np.float32)
                gt_ids = np.array([ann['track_id'] for ann in gt_annotations], dtype=np.int32)
            else:
                gt_boxes = np.array([]).reshape(0, 4)
                gt_ids = np.array([])

            if result['tracks']:
                pred_boxes = np.array([track['box'] for track in result['tracks']], dtype=np.float32)
                pred_ids = np.array([track['track_id'] for track in result['tracks']], dtype=np.int32)
            else:
                pred_boxes = np.array([]).reshape(0, 4)
                pred_ids = np.array([])

            # Actualizar evaluador
            evaluator.update(gt_boxes, gt_ids, pred_boxes, pred_ids)
            evaluated_frames += 1

            if evaluated_frames % 10 == 0:
                print(f"  Evaluados {evaluated_frames} frames...")

        frame_id += 1

    cap.release()
    print(f"  ✓ Procesados {frame_id} frames totales")
    print(f"  ✓ Evaluados {evaluated_frames} frames con ground truth")

    # Calcular métricas finales
    print("\n[4/4] Calculando métricas...")
    metrics = evaluator.compute_metrics()

    return metrics


def print_metrics(metrics: Dict[str, float]):
    """Imprime las métricas de forma bonita."""
    print("\n" + "="*60)
    print("RESULTADOS DE EVALUACIÓN")
    print("="*60)

    print("\n📊 MÉTRICAS PRINCIPALES:")
    print(f"  MOTA (Multiple Object Tracking Accuracy): {metrics['MOTA']:.2f}%")
    print(f"  MOTP (Multiple Object Tracking Precision): {metrics['MOTP']:.4f}")
    print(f"  IDF1 (ID F1 Score):                       {metrics['IDF1']:.2f}%")

    print("\n🎯 MÉTRICAS DE DETECCIÓN:")
    print(f"  Precision: {metrics['Precision']:.2f}%")
    print(f"  Recall:    {metrics['Recall']:.2f}%")

    print("\n🔢 CONTADORES:")
    print(f"  Total Objetos GT:     {metrics['Total_GT_Objects']}")
    print(f"  Total Matches:        {metrics['Total_Matches']}")
    print(f"  Falsos Positivos:     {metrics['False_Positives']}")
    print(f"  Falsos Negativos:     {metrics['False_Negatives']}")
    print(f"  Cambios de ID (IDSW): {metrics['ID_Switches']}")

    print("\n📈 INTERPRETACIÓN:")

    # MOTA
    mota = metrics['MOTA']
    if mota > 75:
        mota_quality = "EXCELENTE 🌟"
    elif mota > 50:
        mota_quality = "BUENO ✓"
    elif mota > 25:
        mota_quality = "ACEPTABLE ~"
    else:
        mota_quality = "NECESITA MEJORA ⚠"
    print(f"  MOTA: {mota_quality}")

    # MOTP
    motp = metrics['MOTP']
    if motp > 0.7:
        motp_quality = "EXCELENTE 🌟"
    elif motp > 0.5:
        motp_quality = "BUENO ✓"
    elif motp > 0.3:
        motp_quality = "ACEPTABLE ~"
    else:
        motp_quality = "NECESITA MEJORA ⚠"
    print(f"  MOTP: {motp_quality}")

    # ID Switches
    id_switches = metrics['ID_Switches']
    if id_switches == 0:
        id_quality = "PERFECTO 🌟 (sin cambios de ID)"
    elif id_switches < 5:
        id_quality = "MUY BUENO ✓"
    elif id_switches < 10:
        id_quality = "ACEPTABLE ~"
    else:
        id_quality = f"⚠ {id_switches} cambios de ID detectados"
    print(f"  ID Switches: {id_quality}")

    print("\n" + "="*60)


def save_metrics_to_file(metrics: Dict[str, float], output_path: str):
    """Guarda las métricas en un archivo JSON."""
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n💾 Métricas guardadas en: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa el rendimiento del tracking usando ground truth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplo de uso:

  # Evaluar con ground truth
  python evaluate_tracking.py video.webm best.pt video_gt.json

  # Ajustar umbral de confianza
  python evaluate_tracking.py video.webm best.pt video_gt.json --conf 0.3

  # Guardar métricas en archivo
  python evaluate_tracking.py video.webm best.pt video_gt.json --output metrics.json
        """
    )

    parser.add_argument('video', type=str, help='Ruta al video')
    parser.add_argument('model', type=str, help='Ruta al modelo YOLO')
    parser.add_argument('ground_truth', type=str, help='Ruta al archivo JSON con ground truth')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Umbral de confianza (default: 0.5)')
    parser.add_argument('--output', '-o', type=str,
                       help='Guardar métricas en archivo JSON')

    args = parser.parse_args()

    # Verificar que los archivos existen
    if not Path(args.video).exists():
        print(f"Error: Video no encontrado: {args.video}")
        return

    if not Path(args.model).exists():
        print(f"Error: Modelo no encontrado: {args.model}")
        return

    if not Path(args.ground_truth).exists():
        print(f"Error: Ground truth no encontrado: {args.ground_truth}")
        return

    try:
        # Evaluar
        metrics = evaluate_tracking(
            args.video,
            args.model,
            args.ground_truth,
            args.conf
        )

        # Mostrar resultados
        print_metrics(metrics)

        # Guardar si se especificó output
        if args.output:
            save_metrics_to_file(metrics, args.output)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
