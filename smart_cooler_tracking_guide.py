"""
Smart Cooler Object Detection and Tracking Implementation Guide
================================================================

Este script demuestra cómo implementar un pipeline completo de detección + tracking
para tu aplicación de smart cooler, incluyendo ByteTrack y métricas de evaluación.

Autor: Guía educativa para proyecto de smart cooler
"""

import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
import json

# ============================================================================
# PARTE 1: CONFIGURACIÓN Y DEPENDENCIAS
# ============================================================================

"""
Primero necesitas instalar las librerías necesarias. En tu terminal ejecuta:

pip install ultralytics opencv-python numpy scipy lap
pip install git+https://github.com/ifzhang/ByteTrack.git

ByteTrack no requiere entrenamiento adicional - es un algoritmo de tracking puro
que funciona con las detecciones de tu YOLO ya entrenado.
"""

# ============================================================================
# PARTE 2: WRAPPER PARA TU MODELO YOLO
# ============================================================================

from ultralytics import YOLO

class SmartCoolerDetector:
    """
    Wrapper alrededor de YOLO que facilita la detección para tu cooler.
    Este es tu detector base que alimentará al tracker.
    """
    
    def __init__(self, model_path: str, conf_threshold: float = 0.5):
        """
        Inicializa el detector.
        
        Args:
            model_path: Ruta a tu modelo YOLO entrenado (ej: 'yolov8n.pt' o tu custom model)
            conf_threshold: Threshold de confianza para filtrar detecciones
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Estas son tus 20 clases de productos
        self.class_names = [
            "Cheetos Crunchy", "Doritos Cool Ranch", "Doritos Nacho Cheese",
            "Fritos Original Corn Chips", "Funyuns Onion Rings",
            "Gatorade Fierce Blue Cherry", "Gatorade Frost Glacier Freeze",
            "Gatorade Fruit Punch Cherry", "GoodSport Lemon Lime",
            "GoodSport Strawberry Lemonade", "LaCroix LimonCello",
            "LaCroix Watermelon", "Lays Barbecue", "Lays Classic",
            "Lays Sour Cream Onion", "Ruffles Cheddar Sour Cream",
            "Ruffles Original", "Waterloo Blackberry Lemonade",
            "Waterloo Lemon Lime", "Waterloo Raspberry Nectarine"
        ]
    
    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Ejecuta detección en un frame.
        
        Args:
            frame: Imagen BGR de OpenCV
            
        Returns:
            boxes: Array de shape (N, 4) con formato [x1, y1, x2, y2]
            scores: Array de shape (N,) con confianzas
            class_ids: Array de shape (N,) con IDs de clase
        """
        # YOLO retorna resultados en un formato específico
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        
        # Extraemos las detecciones en formato estándar
        boxes = results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
        scores = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        
        return boxes, scores, class_ids
    
    def detect_with_class_names(self, frame: np.ndarray) -> List[Dict]:
        """
        Versión conveniente que retorna detecciones con nombres de clase.
        Útil para debugging y logging.
        """
        boxes, scores, class_ids = self.detect(frame)
        
        detections = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            detections.append({
                'box': box.tolist(),
                'score': float(score),
                'class_id': int(class_id),
                'class_name': self.class_names[class_id]
            })
        
        return detections


# ============================================================================
# PARTE 3: IMPLEMENTACIÓN DE BYTETRACK
# ============================================================================

"""
ByteTrack es especial porque usa detecciones de baja confianza que normalmente
descartarías. La filosofía es: una detección con confianza 0.4 podría ser ruido,
PERO si ya tengo un track establecido en esa posición, probablemente es el mismo
objeto con confianza reducida (quizás por oclusión parcial).
"""

class ByteTracker:
    """
    Implementación simplificada de ByteTrack adaptada para tu caso de uso.
    Esta versión está educativamente comentada para que entiendas cada paso.
    """
    
    def __init__(self, 
                 track_thresh: float = 0.6,      # Threshold alto para iniciar tracks
                 match_thresh: float = 0.8,      # Threshold de IoU para matching
                 track_buffer: int = 30,         # Frames para mantener tracks perdidos
                 frame_rate: int = 30):
        """
        Inicializa el tracker.
        
        Args:
            track_thresh: Confianza mínima para crear tracks nuevos con detecciones
            match_thresh: IoU mínimo para considerar que dos boxes son el mismo objeto
            track_buffer: Número de frames que mantenemos un track sin detecciones
            frame_rate: FPS del video (afecta cuánto tiempo esperamos antes de eliminar tracks)
        """
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        
        # Tracks activos: objetos que estamos siguiendo activamente
        self.tracked_tracks = []
        # Tracks perdidos: objetos que perdimos recientemente pero aún buscamos
        self.lost_tracks = []
        # Tracks removidos: objetos que decidimos ya no buscar
        self.removed_tracks = []
        
        # Contador para asignar IDs únicos
        self.track_id_count = 0
        # Frame actual
        self.frame_id = 0
    
    def update(self, detections: np.ndarray, scores: np.ndarray, class_ids: np.ndarray):
        """
        Actualiza los tracks con nuevas detecciones.
        Este es el corazón del tracking - aquí resolvemos el problema de asociación.
        
        Args:
            detections: Array (N, 4) con boxes [x1, y1, x2, y2]
            scores: Array (N,) con confianzas
            class_ids: Array (N,) con IDs de clase
            
        Returns:
            Lista de tracks activos con sus IDs y información
        """
        self.frame_id += 1
        
        # Separamos detecciones en alta y baja confianza
        # Esta es la innovación clave de ByteTrack
        high_det_mask = scores >= self.track_thresh
        low_det_mask = (scores >= 0.1) & (scores < self.track_thresh)
        
        detections_high = detections[high_det_mask]
        scores_high = scores[high_det_mask]
        classes_high = class_ids[high_det_mask]
        
        detections_low = detections[low_det_mask]
        scores_low = scores[low_det_mask]
        classes_low = class_ids[low_det_mask]
        
        # ===== PRIMERA ASOCIACIÓN: Tracks activos con detecciones de alta confianza =====
        # Predecimos dónde deberían estar nuestros tracks basados en su movimiento
        for track in self.tracked_tracks:
            track.predict()
        
        # Calculamos IoU entre tracks predichos y detecciones de alta confianza
        if len(detections_high) > 0 and len(self.tracked_tracks) > 0:
            iou_matrix = self._calculate_iou_matrix(
                [t.get_box() for t in self.tracked_tracks],
                detections_high
            )
            
            # Resolvemos el problema de asignación usando Hungarian algorithm
            # lap.lapjv retorna (row_to_col, col_to_row, _)
            # row_to_col[i] = j significa que el track i se asocia con detección j
            matches, unmatched_tracks, unmatched_dets = self._linear_assignment(iou_matrix)
            
            # Actualizamos los tracks que hicieron match
            for track_idx, det_idx in matches:
                self.tracked_tracks[track_idx].update(
                    detections_high[det_idx],
                    scores_high[det_idx],
                    classes_high[det_idx]
                )
        else:
            # Si no hay detecciones o tracks, todos quedan sin match
            unmatched_tracks = list(range(len(self.tracked_tracks)))
            unmatched_dets = list(range(len(detections_high)))
        
        # ===== SEGUNDA ASOCIACIÓN: Tracks no matched con detecciones de baja confianza =====
        # Aquí es donde ByteTrack brilla: usamos detecciones de baja confianza
        # para mantener tracks que temporalmente perdieron alta confianza (ej: oclusión)
        if len(detections_low) > 0 and len(unmatched_tracks) > 0:
            unmatched_track_objects = [self.tracked_tracks[i] for i in unmatched_tracks]
            iou_matrix_low = self._calculate_iou_matrix(
                [t.get_box() for t in unmatched_track_objects],
                detections_low
            )
            
            matches_low, unmatched_tracks_low, _ = self._linear_assignment(iou_matrix_low)
            
            # Actualizamos con detecciones de baja confianza
            for track_idx, det_idx in matches_low:
                original_track_idx = unmatched_tracks[track_idx]
                self.tracked_tracks[original_track_idx].update(
                    detections_low[det_idx],
                    scores_low[det_idx],
                    classes_low[det_idx]
                )
            
            # Los que aún no hicieron match los marcamos como perdidos
            unmatched_tracks = [unmatched_tracks[i] for i in unmatched_tracks_low]
        
        # ===== MANEJO DE TRACKS PERDIDOS =====
        for track_idx in unmatched_tracks:
            track = self.tracked_tracks[track_idx]
            track.mark_lost()
            # Si un track ha estado perdido por muy poco tiempo, lo guardamos en lost_tracks
            # para intentar recuperarlo
            if track.time_since_update <= self.track_buffer:
                self.lost_tracks.append(track)
            else:
                self.removed_tracks.append(track)
        
        # Removemos los tracks perdidos de la lista activa
        self.tracked_tracks = [t for i, t in enumerate(self.tracked_tracks) 
                              if i not in unmatched_tracks]
        
        # ===== TERCERA ASOCIACIÓN: Intentamos recuperar tracks perdidos =====
        if len(self.lost_tracks) > 0 and len(unmatched_dets) > 0:
            remaining_high_dets = detections_high[unmatched_dets]
            remaining_high_scores = scores_high[unmatched_dets]
            remaining_high_classes = classes_high[unmatched_dets]
            
            iou_matrix_lost = self._calculate_iou_matrix(
                [t.get_box() for t in self.lost_tracks],
                remaining_high_dets
            )
            
            matches_lost, unmatched_lost, unmatched_dets_final = self._linear_assignment(
                iou_matrix_lost, thresh=self.match_thresh - 0.1  # Más permisivo para recuperar
            )
            
            # Reactivamos tracks recuperados
            for track_idx, det_idx in matches_lost:
                track = self.lost_tracks[track_idx]
                actual_det_idx = unmatched_dets[det_idx]
                track.reactivate(
                    detections_high[actual_det_idx],
                    scores_high[actual_det_idx],
                    classes_high[actual_det_idx]
                )
                self.tracked_tracks.append(track)
            
            # Los que no recuperamos los mantenemos en lost o los eliminamos
            for track_idx in unmatched_lost:
                track = self.lost_tracks[track_idx]
                if track.time_since_update > self.track_buffer:
                    self.removed_tracks.append(track)
            
            self.lost_tracks = [t for i, t in enumerate(self.lost_tracks)
                               if i not in matches_lost and t.time_since_update <= self.track_buffer]
            
            unmatched_dets = [unmatched_dets[i] for i in unmatched_dets_final]
        
        # ===== CREACIÓN DE NUEVOS TRACKS =====
        # Las detecciones de alta confianza que no hicieron match se convierten en tracks nuevos
        for det_idx in unmatched_dets:
            new_track = Track(
                box=detections_high[det_idx],
                score=scores_high[det_idx],
                class_id=classes_high[det_idx],
                track_id=self.track_id_count
            )
            self.track_id_count += 1
            self.tracked_tracks.append(new_track)
        
        # Retornamos solo tracks que están actualmente activos y confirmados
        output_tracks = []
        for track in self.tracked_tracks:
            # Un track se considera "confirmado" después de haber sido detectado varios frames
            # Esto evita tracks efímeros de falsos positivos momentáneos
            if track.is_activated:
                output_tracks.append({
                    'track_id': track.track_id,
                    'box': track.get_box(),
                    'score': track.score,
                    'class_id': track.class_id,
                    'class_name': track.class_name
                })
        
        return output_tracks
    
    def _calculate_iou_matrix(self, boxes1: List[np.ndarray], boxes2: np.ndarray) -> np.ndarray:
        """
        Calcula matriz de IoU entre dos conjuntos de boxes.
        Esta es la métrica fundamental para decidir si dos detecciones son el mismo objeto.
        
        Returns:
            Matriz de shape (len(boxes1), len(boxes2)) donde entry [i,j] es IoU entre box i y j
        """
        if len(boxes1) == 0 or len(boxes2) == 0:
            return np.zeros((len(boxes1), len(boxes2)))
        
        boxes1 = np.array([b if isinstance(b, np.ndarray) else b for b in boxes1])
        
        # Calculamos áreas de todos los boxes
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        # Calculamos intersecciones
        # Necesitamos broadcast para comparar cada box1 con cada box2
        lt = np.maximum(boxes1[:, None, :2], boxes2[:, :2])  # left-top corner
        rb = np.minimum(boxes1[:, None, 2:], boxes2[:, 2:])  # right-bottom corner
        
        wh = np.clip(rb - lt, 0, None)  # width-height, clipped to 0
        intersection = wh[:, :, 0] * wh[:, :, 1]
        
        # IoU = intersección / unión
        union = area1[:, None] + area2 - intersection
        iou = intersection / np.clip(union, 1e-6, None)
        
        return iou
    
    def _linear_assignment(self, cost_matrix: np.ndarray, thresh: float = None) -> Tuple:
        """
        Resuelve el problema de asignación usando Hungarian algorithm.
        Esto es lo que garantiza que encontremos la mejor asociación global.
        
        Args:
            cost_matrix: Matriz donde entry [i,j] es el costo de asociar i con j
            thresh: Threshold mínimo de IoU para aceptar un match
            
        Returns:
            matches: Lista de tuplas (track_idx, detection_idx)
            unmatched_a: Índices de tracks sin match
            unmatched_b: Índices de detecciones sin match
        """
        if thresh is None:
            thresh = self.match_thresh
        
        if cost_matrix.size == 0:
            return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
        
        # Convertimos IoU a costo (queremos maximizar IoU = minimizar costo)
        cost_matrix = 1 - cost_matrix
        
        # Usamos lap library que implementa el algoritmo Hungarian eficientemente
        try:
            import lap
            _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=1 - thresh)
        except ImportError:
            # Fallback a scipy si lap no está disponible
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            x = np.full(cost_matrix.shape[0], -1)
            x[row_ind] = col_ind
        
        # Extraemos matches y no-matches
        matches = []
        unmatched_a = []
        unmatched_b = list(range(cost_matrix.shape[1]))
        
        for i, j in enumerate(x):
            if j >= 0 and cost_matrix[i, j] < 1 - thresh:
                matches.append((i, j))
                unmatched_b.remove(j)
            else:
                unmatched_a.append(i)
        
        return matches, unmatched_a, unmatched_b


class Track:
    """
    Representa un objeto individual que estamos tracking a través del tiempo.
    Cada Track mantiene su propia historia, estado de Kalman, y metadatos.
    """
    
    def __init__(self, box: np.ndarray, score: float, class_id: int, track_id: int):
        """
        Inicializa un nuevo track.
        
        Args:
            box: Bounding box inicial [x1, y1, x2, y2]
            score: Confianza inicial
            class_id: ID de la clase del objeto
            track_id: ID único para este track
        """
        self.track_id = track_id
        self.class_id = class_id
        self.class_name = None  # Se puede setear después
        
        # Estado actual
        self.box = box
        self.score = score
        
        # Filtro de Kalman para predecir movimiento
        # Estado: [x_center, y_center, width, height, vx, vy, vw, vh]
        # Incluye posición, tamaño, y sus velocidades
        self.kalman_filter = self._init_kalman_filter(box)
        
        # Metadatos de tracking
        self.time_since_update = 0  # Frames desde última actualización
        self.hits = 1  # Número de veces que fue detectado
        self.age = 0  # Edad total del track en frames
        self.is_activated = False  # Se activa después de algunos hits
        
        # Historia de boxes para análisis posterior
        self.history = [box]
    
    def _init_kalman_filter(self, box: np.ndarray):
        """
        Inicializa un filtro de Kalman para este track.
        El Kalman filter es lo que nos permite predecir dónde estará el objeto.
        
        Usamos un modelo de velocidad constante: asumimos que el objeto
        continúa moviéndose con la misma velocidad que tenía.
        """
        from scipy.ndimage import gaussian_filter
        
        # Convertimos box [x1,y1,x2,y2] a formato [cx, cy, w, h]
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        w = box[2] - box[0]
        h = box[3] - box[1]
        
        # Este es un filtro de Kalman simplificado
        # En producción querrías usar filterpy o similar para un Kalman completo
        state = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float32)
        
        return {'state': state, 'initialized': True}
    
    def predict(self):
        """
        Predice la posición del objeto en el siguiente frame.
        Esto es lo que nos permite manejar oclusiones temporales.
        """
        self.age += 1
        
        if self.time_since_update > 0:
            # Si no hemos tenido actualizaciones recientes, reducimos hits
            # Esto hace que el track sea menos "confiado"
            self.hits = max(0, self.hits - 1)
        
        # Aplicamos el modelo de movimiento de velocidad constante
        # Posición nueva = posición vieja + velocidad
        state = self.kalman_filter['state']
        state[0] += state[4]  # cx += vx
        state[1] += state[5]  # cy += vy
        state[2] += state[6]  # w += vw (el objeto puede cambiar de tamaño)
        state[3] += state[7]  # h += vh
        
        # Actualizamos el box basándonos en el estado predicho
        self.box = self._state_to_box(state)
    
    def update(self, box: np.ndarray, score: float, class_id: int):
        """
        Actualiza este track con una nueva detección.
        Aquí es donde el Kalman filter combina la predicción con la medición.
        """
        self.time_since_update = 0
        self.hits += 1
        self.score = score
        self.class_id = class_id
        
        # Después de 3 detecciones, consideramos el track como "activado"
        # Esto filtra falsos positivos momentáneos
        if not self.is_activated and self.hits >= 3:
            self.is_activated = True
        
        # Actualizamos el filtro de Kalman
        # Convertimos la nueva detección a formato de estado
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        w = box[2] - box[0]
        h = box[3] - box[1]
        
        # Calculamos velocidades basadas en cambio de posición
        state = self.kalman_filter['state']
        state[4] = cx - state[0]  # vx = cambio en x
        state[5] = cy - state[1]  # vy = cambio en y
        state[6] = w - state[2]   # vw = cambio en width
        state[7] = h - state[3]   # vh = cambio en height
        
        # Actualizamos posición con la nueva medición
        # En un Kalman real esto sería una combinación ponderada
        # aquí simplificamos usando la medición directamente
        state[0] = cx
        state[1] = cy
        state[2] = w
        state[3] = h
        
        self.box = box
        self.history.append(box)
    
    def mark_lost(self):
        """Marca este track como temporalmente perdido."""
        self.time_since_update += 1
    
    def reactivate(self, box: np.ndarray, score: float, class_id: int):
        """
        Reactiva un track perdido con una nueva detección.
        Esto es recovery después de oclusión larga.
        """
        self.update(box, score, class_id)
        self.is_activated = True
    
    def get_box(self) -> np.ndarray:
        """Retorna el bounding box actual."""
        return self.box
    
    def _state_to_box(self, state: np.ndarray) -> np.ndarray:
        """Convierte estado Kalman [cx, cy, w, h, ...] a box [x1, y1, x2, y2]."""
        cx, cy, w, h = state[:4]
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2
        return np.array([x1, y1, x2, y2])


# ============================================================================
# PARTE 4: PIPELINE COMPLETO - DETECCIÓN + TRACKING
# ============================================================================

class SmartCoolerPipeline:
    """
    Pipeline completo que combina detección YOLO con tracking ByteTrack.
    Esta es la clase principal que usarías en producción.
    """
    
    def __init__(self, yolo_model_path: str, conf_threshold: float = 0.5):
        """
        Inicializa el pipeline completo.
        
        Args:
            yolo_model_path: Ruta a tu modelo YOLO entrenado
            conf_threshold: Threshold de confianza mínimo
        """
        self.detector = SmartCoolerDetector(yolo_model_path, conf_threshold)
        self.tracker = ByteTracker(
            track_thresh=0.6,      # Ajusta según tu aplicación
            match_thresh=0.8,
            track_buffer=30,
            frame_rate=30
        )
        
        # Registro de transacciones para análisis de negocio
        self.initial_inventory = {}
        self.transaction_log = []
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Procesa un frame: detecta objetos y actualiza tracks.
        
        Args:
            frame: Imagen BGR de OpenCV
            
        Returns:
            Diccionario con detecciones y tracks activos
        """
        # Paso 1: Detección con YOLO
        boxes, scores, class_ids = self.detector.detect(frame)
        
        # Paso 2: Actualizar tracker con las detecciones
        tracks = self.tracker.update(boxes, scores, class_ids)
        
        # Paso 3: Agregar nombres de clase a los tracks
        for track in tracks:
            track['class_name'] = self.detector.class_names[track['class_id']]
        
        return {
            'frame_id': self.tracker.frame_id,
            'detections': len(boxes),
            'active_tracks': len(tracks),
            'tracks': tracks
        }
    
    def process_video(self, video_path: str, output_path: Optional[str] = None):
        """
        Procesa un video completo y opcionalmente guarda resultado con visualización.
        
        Args:
            video_path: Ruta al video de entrada
            output_path: Ruta opcional para guardar video con visualización
        """
        cap = cv2.VideoCapture(video_path)
        
        # Si queremos guardar el output
        writer = None
        if output_path:
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        all_results = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Procesar frame
            result = self.process_frame(frame)
            all_results.append(result)
            
            # Visualizar si estamos guardando
            if writer:
                vis_frame = self._visualize_frame(frame, result)
                writer.write(vis_frame)
        
        cap.release()
        if writer:
            writer.release()
        
        return all_results
    
    def _visualize_frame(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """
        Dibuja bounding boxes y track IDs en el frame para visualización.
        """
        vis_frame = frame.copy()
        
        for track in result['tracks']:
            box = track['box']
            track_id = track['track_id']
            class_name = track['class_name']
            score = track['score']
            
            # Dibujamos el bounding box
            x1, y1, x2, y2 = map(int, box)
            color = self._get_color_for_id(track_id)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Dibujamos el label con ID y clase
            label = f"ID:{track_id} {class_name[:15]} {score:.2f}"
            cv2.putText(vis_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Información del frame
        info_text = f"Frame: {result['frame_id']} | Tracks: {result['active_tracks']}"
        cv2.putText(vis_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return vis_frame
    
    def _get_color_for_id(self, track_id: int) -> Tuple[int, int, int]:
        """Genera un color consistente para cada track ID."""
        np.random.seed(track_id)
        color = tuple(map(int, np.random.randint(0, 255, 3)))
        np.random.seed(None)
        return color
    
    def capture_initial_inventory(self, frame: np.ndarray):
        """
        Captura el inventario inicial del cooler antes de la transacción.
        Esto es tu baseline para saber qué se extrajo.
        """
        result = self.process_frame(frame)
        
        # Guardamos qué productos hay y sus posiciones
        self.initial_inventory = {
            track['track_id']: {
                'class_id': track['class_id'],
                'class_name': track['class_name'],
                'box': track['box']
            }
            for track in result['tracks']
        }
        
        print(f"✓ Inventario inicial capturado: {len(self.initial_inventory)} productos")
        return self.initial_inventory
    
    def finalize_transaction(self, final_frame_result: Dict) -> Dict:
        """
        Determina qué productos fueron extraídos comparando con inventario inicial.
        
        Returns:
            Diccionario con productos extraídos y su información
        """
        final_tracks = {track['track_id']: track for track in final_frame_result['tracks']}
        
        # Productos que desaparecieron son los extraídos
        extracted_products = []
        for track_id, item in self.initial_inventory.items():
            if track_id not in final_tracks:
                extracted_products.append({
                    'track_id': track_id,
                    'class_id': item['class_id'],
                    'class_name': item['class_name']
                })
        
        transaction = {
            'initial_products': len(self.initial_inventory),
            'final_products': len(final_tracks),
            'extracted_products': extracted_products,
            'num_extracted': len(extracted_products)
        }
        
        self.transaction_log.append(transaction)
        
        print(f"\\n{'='*60}")
        print(f"TRANSACCIÓN FINALIZADA")
        print(f"{'='*60}")
        print(f"Productos iniciales: {transaction['initial_products']}")
        print(f"Productos finales: {transaction['final_products']}")
        print(f"Productos extraídos: {transaction['num_extracted']}")
        if extracted_products:
            print(f"\\nDetalles de productos extraídos:")
            for prod in extracted_products:
                print(f"  - {prod['class_name']} (Track ID: {prod['track_id']})")
        print(f"{'='*60}\\n")
        
        return transaction


# ============================================================================
# PARTE 5: EVALUACIÓN DE MÉTRICAS
# ============================================================================

"""
Para evaluar tu sistema, necesitas ground truth annotations que incluyan:
1. Detecciones: qué objetos hay en cada frame y dónde
2. Tracks: cuál es la identidad de cada objeto a través del tiempo

El formato COCO para detección es estándar, pero para tracking necesitas
algo como MOT Challenge format que incluye track IDs en las anotaciones.
"""

class TrackingEvaluator:
    """
    Evalúa performance de tracking calculando métricas como MOTA, MOTP, IDF1.
    Esto te dice qué tan bien está funcionando tu sistema completo.
    """
    
    def __init__(self):
        """Inicializa el evaluador."""
        self.reset()
    
    def reset(self):
        """Limpia todas las acumulaciones para una nueva evaluación."""
        # Contadores para MOTA
        self.num_misses = 0        # False Negatives
        self.num_false_positives = 0
        self.num_mismatches = 0    # Identity switches
        self.num_objects = 0       # Total ground truth objects en todos los frames
        
        # Para MOTP (precisión de localización)
        self.sum_ious = 0.0
        self.num_matches = 0
        
        # Para IDF1 (identidad)
        self.idtp = 0  # Correctly identified detections
        self.idfp = 0  # False positive IDs
        self.idfn = 0  # False negative IDs
        
        # Historia para detectar mismatches
        self.last_match = {}  # gt_id -> predicted_track_id en frame anterior
    
    def update(self, 
               gt_boxes: np.ndarray, 
               gt_ids: np.ndarray,
               pred_boxes: np.ndarray, 
               pred_ids: np.ndarray,
               iou_threshold: float = 0.5):
        """
        Actualiza métricas con un frame.
        
        Args:
            gt_boxes: Ground truth boxes (N, 4) formato [x1, y1, x2, y2]
            gt_ids: Ground truth track IDs (N,)
            pred_boxes: Predicted boxes (M, 4)
            pred_ids: Predicted track IDs (M,)
            iou_threshold: IoU mínimo para considerar un match
        """
        self.num_objects += len(gt_boxes)
        
        if len(gt_boxes) == 0:
            # Si no hay ground truth, todas las predicciones son false positives
            self.num_false_positives += len(pred_boxes)
            return
        
        if len(pred_boxes) == 0:
            # Si no hay predicciones, todos los GT son misses (false negatives)
            self.num_misses += len(gt_boxes)
            return
        
        # Calculamos IoU entre todos los pares
        iou_matrix = self._compute_iou_matrix(gt_boxes, pred_boxes)
        
        # Hacemos matching usando Hungarian algorithm
        matched_indices = self._match_boxes(iou_matrix, iou_threshold)
        
        # Tracks que no hicieron match
        matched_gt = set(m[0] for m in matched_indices)
        matched_pred = set(m[1] for m in matched_indices)
        
        unmatched_gt = set(range(len(gt_boxes))) - matched_gt
        unmatched_pred = set(range(len(pred_boxes))) - matched_pred
        
        # Contamos misses (false negatives)
        self.num_misses += len(unmatched_gt)
        
        # Contamos false positives
        self.num_false_positives += len(unmatched_pred)
        
        # Para los matches, verificamos si hay identity switches
        for gt_idx, pred_idx in matched_indices:
            gt_id = gt_ids[gt_idx]
            pred_id = pred_ids[pred_idx]
            iou = iou_matrix[gt_idx, pred_idx]
            
            # MOTP: acumulamos IoU de los matches
            self.sum_ious += iou
            self.num_matches += 1
            
            # Identity switch: si este GT object tenía un ID diferente en frame anterior
            if gt_id in self.last_match:
                if self.last_match[gt_id] != pred_id:
                    self.num_mismatches += 1
            
            # Actualizamos la historia de matches
            self.last_match[gt_id] = pred_id
            
            # IDF1: contamos correct identifications
            self.idtp += 1
        
        # IDF1: contamos false positives y negatives en términos de identidad
        self.idfp += len(unmatched_pred)
        self.idfn += len(unmatched_gt)
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Calcula y retorna todas las métricas acumuladas.
        
        Returns:
            Diccionario con MOTA, MOTP, IDF1 y métricas derivadas
        """
        # MOTA = 1 - (FN + FP + IDSW) / Total_GT_Objects
        if self.num_objects > 0:
            mota = 1 - (self.num_misses + self.num_false_positives + self.num_mismatches) / self.num_objects
        else:
            mota = 0.0
        
        # MOTP = promedio de IoU de los matches
        motp = self.sum_ious / self.num_matches if self.num_matches > 0 else 0.0
        
        # IDF1 = 2 * IDTP / (2 * IDTP + IDFP + IDFN)
        if (2 * self.idtp + self.idfp + self.idfn) > 0:
            idf1 = 2 * self.idtp / (2 * self.idtp + self.idfp + self.idfn)
        else:
            idf1 = 0.0
        
        # Métricas adicionales útiles
        precision = self.num_matches / (self.num_matches + self.num_false_positives) if (self.num_matches + self.num_false_positives) > 0 else 0.0
        recall = self.num_matches / self.num_objects if self.num_objects > 0 else 0.0
        
        return {
            'MOTA': mota * 100,  # Multiplicamos por 100 para porcentaje
            'MOTP': motp,
            'IDF1': idf1 * 100,
            'Precision': precision * 100,
            'Recall': recall * 100,
            'False_Positives': self.num_false_positives,
            'False_Negatives': self.num_misses,
            'ID_Switches': self.num_mismatches,
            'Total_GT_Objects': self.num_objects,
            'Total_Matches': self.num_matches
        }
    
    def _compute_iou_matrix(self, boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
        """Calcula matriz de IoU entre dos conjuntos de boxes."""
        # Reutilizamos la misma lógica del ByteTracker
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        lt = np.maximum(boxes1[:, None, :2], boxes2[:, :2])
        rb = np.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
        
        wh = np.clip(rb - lt, 0, None)
        intersection = wh[:, :, 0] * wh[:, :, 1]
        
        union = area1[:, None] + area2 - intersection
        iou = intersection / np.clip(union, 1e-6, None)
        
        return iou
    
    def _match_boxes(self, iou_matrix: np.ndarray, threshold: float) -> List[Tuple[int, int]]:
        """
        Hace matching óptimo entre GT y predicciones basado en IoU.
        Retorna lista de tuplas (gt_idx, pred_idx) que son matches válidos.
        """
        if iou_matrix.size == 0:
            return []
        
        # Convertimos a costo para minimización
        cost_matrix = 1 - iou_matrix
        
        try:
            import lap
            _, x, _ = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=1 - threshold)
        except ImportError:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            x = np.full(cost_matrix.shape[0], -1)
            x[row_ind] = col_ind
        
        matches = []
        for i, j in enumerate(x):
            if j >= 0 and iou_matrix[i, j] >= threshold:
                matches.append((i, j))
        
        return matches


def evaluate_tracking_on_video(pipeline: SmartCoolerPipeline, 
                               video_path: str,
                               annotations_path: str) -> Dict[str, float]:
    """
    Evalúa tracking en un video completo comparando con ground truth.
    
    Args:
        pipeline: Tu pipeline de detección + tracking
        video_path: Ruta al video
        annotations_path: Ruta a archivo JSON con ground truth en formato:
            {
                "frames": [
                    {
                        "frame_id": 0,
                        "annotations": [
                            {"box": [x1, y1, x2, y2], "track_id": 1, "class_id": 0},
                            ...
                        ]
                    },
                    ...
                ]
            }
    
    Returns:
        Diccionario con todas las métricas calculadas
    """
    # Cargamos ground truth
    with open(annotations_path, 'r') as f:
        gt_data = json.load(f)
    
    gt_frames = {frame['frame_id']: frame for frame in gt_data['frames']}
    
    evaluator = TrackingEvaluator()
    cap = cv2.VideoCapture(video_path)
    
    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Obtenemos predicciones
        result = pipeline.process_frame(frame)
        
        # Si tenemos ground truth para este frame
        if frame_id in gt_frames:
            gt_frame = gt_frames[frame_id]
            gt_annotations = gt_frame['annotations']
            
            # Convertimos a arrays numpy
            gt_boxes = np.array([ann['box'] for ann in gt_annotations])
            gt_ids = np.array([ann['track_id'] for ann in gt_annotations])
            
            pred_boxes = np.array([track['box'] for track in result['tracks']])
            pred_ids = np.array([track['track_id'] for track in result['tracks']])
            
            # Actualizamos evaluador
            evaluator.update(gt_boxes, gt_ids, pred_boxes, pred_ids)
        
        frame_id += 1
    
    cap.release()
    
    # Calculamos métricas finales
    metrics = evaluator.compute_metrics()
    
    return metrics


# ============================================================================
# PARTE 6: EJEMPLO DE USO COMPLETO
# ============================================================================

def ejemplo_uso_basico():
    """
    Ejemplo de cómo usar el pipeline completo en tu aplicación.
    """
    print("="*60)
    print("EJEMPLO DE USO: Smart Cooler Detection + Tracking")
    print("="*60)
    
    # 1. Inicializar pipeline
    print("\\n[1] Inicializando pipeline...")
    pipeline = SmartCoolerPipeline(
        yolo_model_path='path/to/your/trained/yolov8n.pt',
        conf_threshold=0.5
    )
    print("✓ Pipeline inicializado")
    
    # 2. Procesar un video
    print("\\n[2] Procesando video...")
    video_path = 'path/to/cooler_transaction.mp4'
    output_path = 'path/to/output_with_tracking.mp4'
    
    results = pipeline.process_video(video_path, output_path)
    print(f"✓ Video procesado: {len(results)} frames")
    
    # 3. Usar para transacción en tiempo real
    print("\\n[3] Simulando transacción...")
    
    # Abrir video como si fuera cámara en vivo
    cap = cv2.VideoCapture(video_path)
    
    # Capturar inventario inicial (primeros frames)
    ret, initial_frame = cap.read()
    if ret:
        pipeline.capture_initial_inventory(initial_frame)
    
    # Procesar frames durante la transacción
    frame_count = 0
    last_result = None
    while cap.isOpened() and frame_count < 300:  # Simulamos 10 segundos
        ret, frame = cap.read()
        if not ret:
            break
        
        last_result = pipeline.process_frame(frame)
        frame_count += 1
        
        # En producción aquí verificarías si la puerta se cerró
    
    cap.release()
    
    # Finalizar transacción
    if last_result:
        transaction = pipeline.finalize_transaction(last_result)
    
    print("\\n✓ Ejemplo completado")


def ejemplo_evaluacion():
    """
    Ejemplo de cómo evaluar tu sistema con ground truth.
    """
    print("="*60)
    print("EJEMPLO DE EVALUACIÓN: Métricas de Tracking")
    print("="*60)
    
    pipeline = SmartCoolerPipeline(
        yolo_model_path='path/to/your/model.pt',
        conf_threshold=0.5
    )
    
    # Evaluar en video con anotaciones
    metrics = evaluate_tracking_on_video(
        pipeline=pipeline,
        video_path='path/to/test_video.mp4',
        annotations_path='path/to/ground_truth.json'
    )
    
    # Imprimir resultados
    print("\\n" + "="*60)
    print("RESULTADOS DE EVALUACIÓN")
    print("="*60)
    print(f"MOTA (Multiple Object Tracking Accuracy): {metrics['MOTA']:.2f}%")
    print(f"MOTP (Multiple Object Tracking Precision): {metrics['MOTP']:.3f}")
    print(f"IDF1 (ID F1 Score): {metrics['IDF1']:.2f}%")
    print(f"\\nPrecision: {metrics['Precision']:.2f}%")
    print(f"Recall: {metrics['Recall']:.2f}%")
    print(f"\\nFalse Positives: {metrics['False_Positives']}")
    print(f"False Negatives: {metrics['False_Negatives']}")
    print(f"ID Switches: {metrics['ID_Switches']}")
    print("="*60)
    
    # Interpretar resultados
    print("\\n📊 INTERPRETACIÓN:")
    if metrics['MOTA'] > 75:
        print("✓ Excelente tracking overall")
    elif metrics['MOTA'] > 50:
        print("⚠ Tracking aceptable pero mejorable")
    else:
        print("✗ Tracking necesita mejoras significativas")
    
    if metrics['ID_Switches'] > metrics['Total_Matches'] * 0.1:
        print("⚠ Demasiados cambios de identidad - considera ajustar match_thresh")
    
    if metrics['Recall'] < 80:
        print("⚠ Bajo recall - muchos objetos no detectados, considera bajar conf_threshold")
    
    if metrics['Precision'] < 80:
        print("⚠ Baja precision - muchos falsos positivos, considera subir conf_threshold")


# ============================================================================
# PARTE 7: NOTAS IMPORTANTES Y PRÓXIMOS PASOS
# ============================================================================

"""
NOTAS IMPORTANTES SOBRE IMPLEMENTACIÓN:

1. ByteTrack NO requiere entrenamiento adicional:
   - Es un algoritmo de post-procesamiento puro
   - Funciona directamente con las salidas de tu YOLO ya entrenado
   - Solo necesitas ajustar hiperparámetros (thresholds, buffer, etc.)

2. Para producción, querrás optimizar:
   - Usar la librería oficial ByteTrack: pip install git+https://github.com/ifzhang/ByteTrack.git
   - Considerar tracking multi-cámara si tu cooler tiene múltiples vistas
   - Implementar lógica de negocio específica (ej: timeout para transacción)

3. Para agregar embeddings visuales (como en DeepSORT):
   - Necesitarías entrenar o usar un modelo pre-entrenado de re-identificación
   - Modelos comunes: OSNet, FastReID
   - Esto agrega overhead computacional significativo
   - Para tu caso, ByteTrack vanilla probablemente es suficiente dado que:
     * Tu ambiente es controlado
     * Oclusiones son temporales y predecibles
     * Productos tienen apariencias distintas

4. Benchmarking recomendado:
   - Compara YOLOv8n vs YOLOv8s vs YOLOv8m
   - Mide TANTO métricas de detección (mAP) como tracking (MOTA, IDF1)
   - Mide latencia/throughput en tu hardware target
   - Crea casos de prueba específicos:
     * Oclusión por mano
     * Múltiples productos similares
     * Movimientos rápidos
     * Diferentes condiciones de iluminación

5. Ground Truth para evaluación:
   - Necesitas anotar videos con track IDs, no solo boxes
   - Herramientas: CVAT, Label Studio (soportan video tracking)
   - Empieza con 5-10 videos representativos
   - Anota al menos: frame_id, track_id, box, class_id por objeto

PRÓXIMOS PASOS SUGERIDOS:

1. Entrenar tu YOLO si aún no lo has hecho
2. Implementar este pipeline básico
3. Probar en videos reales de tu cooler
4. Crear ground truth para evaluación
5. Hacer benchmarking sistemático
6. Iterar basado en análisis de errores

¿PREGUNTAS COMUNES?

Q: ¿Cómo elijo los hiperparámetros de ByteTrack?
A: Usa validación cruzada:
   - track_thresh: empieza en 0.6, sube si muchos FP, baja si muchos FN
   - match_thresh: empieza en 0.8, baja si pierdes tracks frecuentemente
   - track_buffer: depende de FPS, 30 frames = 1 segundo a 30fps

Q: ¿Necesito GPU para inference?
A: Depende de latencia requerida. En CPU:
   - YOLOv8n: ~50-100ms por frame
   - Tracking: ~5-10ms adicional
   - Total: ~10-20 FPS en CPU moderna
   Para edge, considera hardware con aceleración (Jetson, Coral)

Q: ¿Cómo manejo productos que se ven iguales?
A: Tres enfoques:
   1. Mejor data augmentation en entrenamiento
   2. Agregar embeddings visuales (DeepSORT style)
   3. Usar información contextual (productos suelen estar en misma posición)
"""


if __name__ == "__main__":
    print(__doc__)
    print("\\n" + "="*60)
    print("Este archivo es una guía educativa completa.")
    print("Adapta el código a tu caso específico y ¡experimenta!")
    print("="*60)
