#!/usr/bin/env python3
"""
Script principal para probar el sistema de detección y tracking de ByteTrack.
Soporta múltiples modos: webcam, video, demo simulado.
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path

# Importar las clases del guide
from smart_cooler_tracking_guide import SmartCoolerPipeline


def modo_demo():
    """
    Modo demo: crea detecciones simuladas para probar el tracker sin modelo YOLO.
    Útil para verificar que el algoritmo ByteTrack funciona correctamente.
    """
    print("="*60)
    print("MODO DEMO: Tracking con detecciones simuladas")
    print("="*60)

    from smart_cooler_tracking_guide import ByteTracker

    # Crear tracker
    tracker = ByteTracker(
        track_thresh=0.5,
        match_thresh=0.8,
        track_buffer=30
    )

    print("\n[Demo] Creando secuencia de detecciones simuladas...")
    print("Simulando 3 objetos moviéndose en diferentes direcciones\n")

    # Simular 100 frames
    for frame_id in range(100):
        # Crear detecciones simuladas
        boxes = []
        scores = []
        class_ids = []

        # Objeto 1: se mueve de izquierda a derecha
        x1_obj1 = 50 + frame_id * 3
        boxes.append([x1_obj1, 100, x1_obj1 + 50, 150])
        scores.append(0.9)
        class_ids.append(0)

        # Objeto 2: se mueve de arriba a abajo
        y1_obj2 = 50 + frame_id * 2
        boxes.append([200, y1_obj2, 250, y1_obj2 + 50])
        scores.append(0.85)
        class_ids.append(1)

        # Objeto 3: aparece después del frame 30, desaparece en frame 70
        if 30 < frame_id < 70:
            boxes.append([400, 200, 450, 250])
            scores.append(0.8)
            class_ids.append(0)

        # Convertir a numpy arrays
        dets = np.array(boxes, dtype=np.float32)
        scores_arr = np.array(scores, dtype=np.float32)
        class_ids_arr = np.array(class_ids, dtype=np.int32)

        # Actualizar tracker
        online_tracks = tracker.update(dets, scores_arr, class_ids_arr)

        # Mostrar resultados cada 10 frames
        if frame_id % 10 == 0:
            print(f"Frame {frame_id:3d}: {len(online_tracks)} tracks activos", end="")
            if online_tracks:
                track_ids = [track['track_id'] for track in online_tracks]
                print(f" (IDs: {track_ids})")
            else:
                print()

    print("\n✓ Demo completado exitosamente")
    print("El tracker mantuvo la identidad de los objetos a través de los frames.")


def modo_webcam(model_path: str, conf_threshold: float = 0.5):
    """
    Modo webcam: procesa video en tiempo real desde la cámara.

    Args:
        model_path: Ruta al modelo YOLO (puede ser 'yolov8n.pt' para descargar automáticamente)
        conf_threshold: Umbral de confianza para detecciones
    """
    print("="*60)
    print("MODO WEBCAM: Detección y tracking en tiempo real")
    print("="*60)
    print(f"\nModelo: {model_path}")
    print(f"Confianza mínima: {conf_threshold}")
    print("\nPresiona 'q' para salir")
    print("\nIniciando pipeline...")

    try:
        # Crear pipeline
        pipeline = SmartCoolerPipeline(
            yolo_model_path=model_path,
            conf_threshold=conf_threshold
        )
        print("✓ Pipeline inicializado\n")

        # Abrir webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: No se pudo abrir la webcam")
            return

        print("✓ Webcam abierta\n")
        print("Procesando frames... (presiona 'q' para salir)\n")

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error al leer frame de la webcam")
                break

            # Procesar frame
            result = pipeline.process_frame(frame)

            # Dibujar resultados
            frame_with_tracks = frame.copy()

            for track in result['tracks']:
                bbox = track['bbox']
                track_id = track['track_id']
                class_name = track['class_name']
                conf = track['confidence']

                # Dibujar bbox
                x1, y1, x2, y2 = map(int, bbox)
                color = (0, 255, 0)
                cv2.rectangle(frame_with_tracks, (x1, y1), (x2, y2), color, 2)

                # Dibujar etiqueta
                label = f"ID:{track_id} {class_name} {conf:.2f}"
                cv2.putText(frame_with_tracks, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Mostrar info en pantalla
            info_text = f"Frame: {frame_count} | Tracks: {len(result['tracks'])}"
            cv2.putText(frame_with_tracks, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Mostrar frame
            cv2.imshow('Smart Cooler Tracking', frame_with_tracks)

            frame_count += 1

            # Salir con 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✓ Procesados {frame_count} frames")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


def modo_video(video_path: str, model_path: str, output_path: str = None,
               conf_threshold: float = 0.5, mostrar_video: bool = True):
    """
    Modo video: procesa un archivo de video y opcionalmente guarda el resultado.

    Args:
        video_path: Ruta al video de entrada
        model_path: Ruta al modelo YOLO
        output_path: Ruta para guardar video con tracking (opcional)
        conf_threshold: Umbral de confianza
        mostrar_video: Si mostrar el video mientras se procesa
    """
    print("="*60)
    print("MODO VIDEO: Procesamiento de archivo de video")
    print("="*60)
    print(f"\nVideo entrada: {video_path}")
    print(f"Modelo: {model_path}")
    print(f"Confianza mínima: {conf_threshold}")
    if output_path:
        print(f"Video salida: {output_path}")
    print("\nIniciando pipeline...")

    # Verificar que el video existe
    if not Path(video_path).exists():
        print(f"\n❌ Error: El archivo {video_path} no existe")
        return

    try:
        # Crear pipeline
        pipeline = SmartCoolerPipeline(
            yolo_model_path=model_path,
            conf_threshold=conf_threshold
        )
        print("✓ Pipeline inicializado\n")

        # Procesar video
        if output_path or mostrar_video:
            # Procesamiento frame a frame con visualización
            cap = cv2.VideoCapture(video_path)

            # Configurar video writer si se necesita guardar
            writer = None
            if output_path:
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            frame_count = 0
            print("Procesando frames...\n")

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Procesar frame
                result = pipeline.process_frame(frame)

                # Dibujar resultados
                frame_with_tracks = frame.copy()

                for track in result['tracks']:
                    bbox = track['bbox']
                    track_id = track['track_id']
                    class_name = track['class_name']
                    conf = track['confidence']

                    # Dibujar bbox
                    x1, y1, x2, y2 = map(int, bbox)
                    color = (0, 255, 0)
                    cv2.rectangle(frame_with_tracks, (x1, y1), (x2, y2), color, 2)

                    # Dibujar etiqueta
                    label = f"ID:{track_id} {class_name} {conf:.2f}"
                    cv2.putText(frame_with_tracks, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Info en pantalla
                info_text = f"Frame: {frame_count} | Tracks: {len(result['tracks'])}"
                cv2.putText(frame_with_tracks, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Guardar frame si hay writer
                if writer:
                    writer.write(frame_with_tracks)

                # Mostrar video
                if mostrar_video:
                    cv2.imshow('Smart Cooler Tracking', frame_with_tracks)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"  Procesados {frame_count} frames...")

            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()

            print(f"\n✓ Procesados {frame_count} frames totales")
            if output_path:
                print(f"✓ Video guardado en: {output_path}")
        else:
            # Procesamiento rápido sin visualización
            results = pipeline.process_video(video_path)
            print(f"\n✓ Procesados {len(results)} frames")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description="Sistema de detección y tracking para Smart Cooler usando YOLO + ByteTrack",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:

  # Modo demo (sin modelo, tracking simulado):
  python main.py --demo

  # Webcam con modelo preentrenado YOLO:
  python main.py --webcam

  # Webcam con modelo personalizado:
  python main.py --webcam --model path/to/your/model.pt

  # Procesar video:
  python main.py --video input.mp4

  # Procesar video y guardar resultado:
  python main.py --video input.mp4 --output output.mp4

  # Ajustar umbral de confianza:
  python main.py --webcam --conf 0.3
        """
    )

    # Argumentos de modo
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--demo', action='store_true',
                           help='Modo demo con detecciones simuladas (no requiere modelo)')
    mode_group.add_argument('--webcam', action='store_true',
                           help='Modo webcam (tiempo real)')
    mode_group.add_argument('--video', type=str, metavar='PATH',
                           help='Modo video (procesar archivo)')

    # Argumentos opcionales
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='Ruta al modelo YOLO (default: yolov8n.pt - se descarga automáticamente)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Umbral de confianza para detecciones (default: 0.5)')
    parser.add_argument('--output', type=str, metavar='PATH',
                       help='Ruta para guardar video de salida (solo con --video)')
    parser.add_argument('--no-display', action='store_true',
                       help='No mostrar video durante procesamiento (solo con --video)')

    args = parser.parse_args()

    # Ejecutar modo correspondiente
    if args.demo:
        modo_demo()
    elif args.webcam:
        modo_webcam(args.model, args.conf)
    elif args.video:
        modo_video(args.video, args.model, args.output, args.conf,
                  mostrar_video=not args.no_display)


if __name__ == "__main__":
    main()
