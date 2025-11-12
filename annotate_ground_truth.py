#!/usr/bin/env python3
"""
Herramienta interactiva para crear anotaciones ground truth para evaluación de tracking.
Permite marcar objetos frame por frame y asignarles IDs de tracking manualmente.
"""

import cv2
import json
import numpy as np
from pathlib import Path
import argparse
from typing import List, Dict, Tuple, Optional


class GroundTruthAnnotator:
    """
    Herramienta para anotar videos con ground truth para tracking.
    """

    def __init__(self, video_path: str, output_path: str = None):
        self.video_path = video_path
        self.output_path = output_path or video_path.replace('.webm', '_gt.json').replace('.mp4', '_gt.json')

        # Cargar video
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        # Estado de anotación
        self.current_frame_id = 0
        self.current_frame = None
        self.annotations = {
            'video_info': {
                'path': video_path,
                'total_frames': self.total_frames,
                'fps': self.fps
            },
            'frames': []
        }

        # Estado de dibujo
        self.drawing = False
        self.start_point = None
        self.current_box = None
        self.current_track_id = 1
        self.current_class_id = 0

        # Anotaciones del frame actual
        self.current_frame_annotations = []

        # Cargar anotaciones existentes si existen
        if Path(self.output_path).exists():
            print(f"Cargando anotaciones existentes de {self.output_path}")
            with open(self.output_path, 'r') as f:
                self.annotations = json.load(f)

    def mouse_callback(self, event, x, y, flags, param):
        """Callback para eventos del mouse - dibuja bounding boxes."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.current_box = None

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.current_box = (self.start_point[0], self.start_point[1], x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            if self.start_point:
                x1, y1 = self.start_point
                x2, y2 = x, y

                # Asegurar que x1 < x2 y y1 < y2
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)

                # Validar que el box tenga tamaño mínimo
                if (x2 - x1) > 10 and (y2 - y1) > 10:
                    self.add_annotation(x1, y1, x2, y2)

                self.start_point = None
                self.current_box = None

    def add_annotation(self, x1, y1, x2, y2):
        """Agrega una anotación al frame actual."""
        annotation = {
            'box': [int(x1), int(y1), int(x2), int(y2)],
            'track_id': self.current_track_id,
            'class_id': self.current_class_id
        }
        self.current_frame_annotations.append(annotation)
        print(f"  ✓ Agregada bbox para Track ID {self.current_track_id}")

    def draw_frame(self):
        """Dibuja el frame actual con las anotaciones."""
        display_frame = self.current_frame.copy()

        # Dibujar anotaciones existentes
        for ann in self.current_frame_annotations:
            box = ann['box']
            track_id = ann['track_id']
            color = self.get_color_for_id(track_id)

            cv2.rectangle(display_frame,
                         (box[0], box[1]),
                         (box[2], box[3]),
                         color, 2)

            label = f"ID:{track_id}"
            cv2.putText(display_frame, label,
                       (box[0], box[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Dibujar box en proceso
        if self.current_box:
            x1, y1, x2, y2 = self.current_box
            color = self.get_color_for_id(self.current_track_id)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

        # Información en pantalla
        info_y = 30
        cv2.putText(display_frame, f"Frame: {self.current_frame_id}/{self.total_frames}",
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(display_frame, f"Track ID actual: {self.current_track_id}",
                   (10, info_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(display_frame, f"Anotaciones: {len(self.current_frame_annotations)}",
                   (10, info_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Instrucciones
        instructions = [
            "ESPACIO: Siguiente frame | BACKSPACE: Frame anterior",
            "ENTER: Guardar y siguiente | S: Guardar todo",
            "U: Deshacer ultimo | +/-: Cambiar Track ID | Q: Salir"
        ]

        inst_y = display_frame.shape[0] - 80
        for i, inst in enumerate(instructions):
            cv2.putText(display_frame, inst, (10, inst_y + i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return display_frame

    def get_color_for_id(self, track_id):
        """Genera un color único para cada track ID."""
        np.random.seed(track_id)
        return tuple(np.random.randint(0, 255, 3).tolist())

    def load_frame(self, frame_id):
        """Carga un frame específico."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = self.cap.read()
        if ret:
            self.current_frame_id = frame_id
            self.current_frame = frame

            # Cargar anotaciones existentes para este frame
            self.current_frame_annotations = []
            for frame_data in self.annotations['frames']:
                if frame_data['frame_id'] == frame_id:
                    self.current_frame_annotations = frame_data['annotations'][:]
                    break

            return True
        return False

    def save_current_frame(self):
        """Guarda las anotaciones del frame actual."""
        # Eliminar anotaciones previas de este frame
        self.annotations['frames'] = [
            f for f in self.annotations['frames']
            if f['frame_id'] != self.current_frame_id
        ]

        # Agregar nuevas anotaciones si hay
        if self.current_frame_annotations:
            self.annotations['frames'].append({
                'frame_id': self.current_frame_id,
                'annotations': self.current_frame_annotations[:]
            })

    def save_to_file(self):
        """Guarda todas las anotaciones a archivo JSON."""
        # Ordenar frames por ID
        self.annotations['frames'].sort(key=lambda x: x['frame_id'])

        with open(self.output_path, 'w') as f:
            json.dump(self.annotations, f, indent=2)

        total_annotations = sum(len(f['annotations']) for f in self.annotations['frames'])
        print(f"\n✓ Guardado: {len(self.annotations['frames'])} frames con {total_annotations} anotaciones")
        print(f"  Archivo: {self.output_path}")

    def run(self):
        """Ejecuta la herramienta de anotación interactiva."""
        print("="*60)
        print("HERRAMIENTA DE ANOTACIÓN GROUND TRUTH")
        print("="*60)
        print(f"\nVideo: {self.video_path}")
        print(f"Total frames: {self.total_frames}")
        print(f"Output: {self.output_path}\n")

        print("Instrucciones:")
        print("  - Click y arrastra para dibujar bounding box")
        print("  - ESPACIO: Siguiente frame")
        print("  - BACKSPACE: Frame anterior")
        print("  - ENTER: Guardar frame actual y avanzar")
        print("  - +/-: Incrementar/Decrementar Track ID")
        print("  - U: Deshacer última anotación")
        print("  - S: Guardar todo a archivo")
        print("  - Q: Salir\n")

        # Cargar primer frame
        if not self.load_frame(0):
            print("Error al cargar el primer frame")
            return

        cv2.namedWindow('Ground Truth Annotator')
        cv2.setMouseCallback('Ground Truth Annotator', self.mouse_callback)

        while True:
            # Dibujar y mostrar frame
            display = self.draw_frame()
            cv2.imshow('Ground Truth Annotator', display)

            # Manejar teclas
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):  # Salir
                print("\nSaliendo...")
                break

            elif key == ord(' '):  # Siguiente frame
                self.save_current_frame()
                if self.current_frame_id < self.total_frames - 1:
                    self.load_frame(self.current_frame_id + 1)
                else:
                    print("Ya estás en el último frame")

            elif key == 8:  # BACKSPACE - Frame anterior
                self.save_current_frame()
                if self.current_frame_id > 0:
                    self.load_frame(self.current_frame_id - 1)
                else:
                    print("Ya estás en el primer frame")

            elif key == 13:  # ENTER - Guardar y siguiente
                self.save_current_frame()
                self.save_to_file()
                if self.current_frame_id < self.total_frames - 1:
                    self.load_frame(self.current_frame_id + 1)

            elif key == ord('+') or key == ord('='):  # Incrementar Track ID
                self.current_track_id += 1
                print(f"Track ID cambiado a: {self.current_track_id}")

            elif key == ord('-'):  # Decrementar Track ID
                self.current_track_id = max(1, self.current_track_id - 1)
                print(f"Track ID cambiado a: {self.current_track_id}")

            elif key == ord('u'):  # Deshacer
                if self.current_frame_annotations:
                    removed = self.current_frame_annotations.pop()
                    print(f"Deshecha anotación de Track ID {removed['track_id']}")

            elif key == ord('s'):  # Guardar
                self.save_current_frame()
                self.save_to_file()

        # Guardar al salir
        self.save_current_frame()
        self.save_to_file()

        cv2.destroyAllWindows()
        self.cap.release()


def main():
    parser = argparse.ArgumentParser(
        description="Herramienta para crear anotaciones ground truth para evaluación de tracking"
    )
    parser.add_argument('video', type=str, help='Ruta al video a anotar')
    parser.add_argument('--output', '-o', type=str, help='Ruta del archivo JSON de salida (default: video_gt.json)')

    args = parser.parse_args()

    try:
        annotator = GroundTruthAnnotator(args.video, args.output)
        annotator.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
