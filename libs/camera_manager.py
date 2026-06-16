"""
camera_manager.py
Управление камерами: опрос БД, потоки обработки, очередь событий.
"""

import os
import time
import queue
import threading
from datetime import datetime
import base64
import cv2

from dotenv import load_dotenv

from libs.camstream import VideoCapture
from libs.loglib import capture_message

load_dotenv()

CAMERA_POLL_INTERVAL = int(os.getenv("CAMERA_POLL_INTERVAL", "10"))
DEBUG_MODE = os.getenv("DEBUG", "false").lower() == "true"


def fetch_cameras_from_db(db):
    """Читает камеры из БД с новыми полями"""
    try:
        cameras_list = []
        rows = db.get_all_cameras()
        if DEBUG_MODE:
            capture_message("debug", f"fetch_cameras_from_db: получено {len(rows)} записей из БД")

        for cam in rows:
            cameras_list.append(
                {
                    "cam_id": cam["cam_id"],
                    "name": cam["name"],
                    "stream_to_parse": cam["stream_to_parse"],
                    "user_id": cam.get("user_id", "1"),
                    "status": cam.get("status", "active"),
                    "recognition_grz": {
                        "is_recognition": cam.get("is_recognition", True),
                        "threshold": cam.get("threshold", 75),
                        "zone": cam.get("zone"),
                    },
                    "timedelay": cam.get("timedelay", 333),
                    "resize": cam.get("resize", 1.0),
                }
            )
        if DEBUG_MODE:
            capture_message("debug", f"fetch_cameras_from_db: возвращено {len(cameras_list)} камер")
        return cameras_list
    except Exception as e:
        capture_message("error", f"Ошибка при запросе камер из БД: {e}")
        return []


def queue_worker(q, stop_event, db):
    """Обрабатывает события из очереди (5 элементов)"""
    while not stop_event.is_set():
        try:
            data = q.get(timeout=0.5)
            if data is None:
                continue

            plate_text, img_b64, plate_b64, camera_id, user_id = data

            if DEBUG_MODE:
                capture_message("debug", f"queue_worker: получено событие plate={plate_text}, camera={camera_id}, user={user_id}")

            is_authorized = db.is_car_authorized(plate_text, user_id) if db else False

            db.save_plate_event(
                plate_text=plate_text,
                camera_id=camera_id,
                img_b64=img_b64,
                plate_b64=plate_b64,
                user_id=user_id,
                is_authorized=is_authorized,
            )
            if DEBUG_MODE:
                capture_message("debug", f"queue_worker: событие сохранено в БД, is_authorized={is_authorized}")

            q.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            capture_message("error", f"Ошибка в queue_worker: {e}")


def camera_polling_thread(db, cameras_dict, cameras_lock, stop_event, shared_queue):
    """Опрос БД на изменения камер"""
    while not stop_event.is_set():
        try:
            current_cameras = fetch_cameras_from_db(db)
            current_cam_ids = {cam["cam_id"] for cam in current_cameras}

            with cameras_lock:
                existing_cam_ids = set(cameras_dict.keys())

            if DEBUG_MODE:
                capture_message("debug", f"camera_polling_thread: current_cam_ids={current_cam_ids}, existing_cam_ids={existing_cam_ids}")

            new_cameras = current_cam_ids - existing_cam_ids
            for cam_id in new_cameras:
                cam_config = next(
                    (c for c in current_cameras if c["cam_id"] == cam_id), None
                )
                if cam_config and cam_config.get("status") == "active" and cam_config.get("is_recognition", True):
                    processor = CameraProcessor(
                        cam_config, db, shared_queue, stop_event
                    )
                    with cameras_lock:
                        cameras_dict[cam_id] = processor
                    processor.start()
                    capture_message("info", f"Добавлена камера: {cam_id}")

            removed_cameras = existing_cam_ids - current_cam_ids
            for cam_id in removed_cameras:
                with cameras_lock:
                    processor = cameras_dict.pop(cam_id, None)
                if processor:
                    processor.stop()
                    capture_message("info", f"Удалена камера: {cam_id}")

            for cam_id in existing_cam_ids & current_cam_ids:
                cam_config = next(
                    (c for c in current_cameras if c["cam_id"] == cam_id), None
                )
                if cam_config and cam_config.get("status") == "inactive":
                    with cameras_lock:
                        processor = cameras_dict.pop(cam_id, None)
                    if processor:
                        processor.stop()
                        capture_message("info", f"Камера приостановлена: {cam_id}")
                elif cam_config and not cam_config.get("is_recognition", True):
                    with cameras_lock:
                        processor = cameras_dict.pop(cam_id, None)
                    if processor:
                        processor.stop()
                        capture_message("info", f"Камера {cam_id} остановлена: is_recognition отключен")

        except Exception as e:
            capture_message("error", f"Ошибка в camera_polling_thread: {e}")

        time.sleep(CAMERA_POLL_INTERVAL)


class CameraProcessor(threading.Thread):
    """Поток обработки одной камеры"""

    def __init__(self, camera_config, db, shared_queue, stop_event):
        super().__init__(daemon=True)
        self.cam_id = camera_config["cam_id"]
        self.name = camera_config["name"]
        self.stream_url = camera_config["stream_to_parse"]
        self.user_id = camera_config.get("user_id", "1")
        self.db = db
        self.shared_queue = shared_queue
        self.stop_event = stop_event
        self._running = False
        self.cap = None

        self.resize = camera_config.get("resize", 1.0)
        self.timedelay = camera_config.get("timedelay", 333)

        recog = camera_config.get("recognition_grz", {})
        self.recognition_threshold = recog.get("threshold", 75)
        self.recognition_zone = recog.get("zone")

        from libs.plate import RussianPlateRecognizer

        MODEL_PATH = os.getenv("MODEL_PATH", "model/best.pt")
        self.recognizer = RussianPlateRecognizer(MODEL_PATH)

    def run(self):
        """Запуск потока обработки камеры"""
        capture_message("info", f"Камера {self.cam_id}: ЗАПУСК метода run()")
        self._running = True

        try:
            capture_message(
                "info", f"Камера {self.cam_id}: попытка открыть поток {self.stream_url}"
            )
            self.cap = VideoCapture(self.stream_url, namestream=self.name)
            capture_message("info", f"Камера {self.name}: поток открыт")

            while self._running and not self.stop_event.is_set():
                frame = self.cap.read()
                if frame is None:
                    time.sleep(1)
                    continue

                if DEBUG_MODE:
                    if not hasattr(self, '_frame_count'):
                        self._frame_count = 0
                    self._frame_count += 1
                    if self._frame_count % 30 == 0:
                        capture_message("debug", f"Камера {self.cam_id}: кадр {self._frame_count}, размер {frame.shape}")

                try:
                    import cv2

                    img, result, plate = self.recognizer.recognize(frame)

                    if isinstance(result, dict) and result.get("value"):
                        if DEBUG_MODE:
                            capture_message("debug", f"Камера {self.cam_id}: распознан номер {result.get('value')}")

                        _, img_buffer = cv2.imencode('.jpg', img)
                        img_b64 = base64.b64encode(img_buffer.tobytes()).decode("utf-8")

                        if plate is not None:
                            _, plate_buffer = cv2.imencode('.jpg', plate)
                            plate_b64 = base64.b64encode(plate_buffer.tobytes()).decode("utf-8")
                        else:
                            plate_b64 = None

                        plate_text = result.get("value")

                        self.shared_queue.put((
                            plate_text,
                            img_b64,
                            plate_b64,
                            self.cam_id,
                            self.user_id
                        ))
                        capture_message("debug", f"Камера {self.cam_id}: номер {plate_text} отправлен в очередь")
                except Exception as e:
                    capture_message(
                        "error", f"Ошибка распознавания на камере {self.cam_id}: {e}"
                    )

                time.sleep(self.timedelay / 1000.0)

        except Exception as e:
            capture_message("error", f"Ошибка в CameraProcessor {self.cam_id}: {e}")
        finally:
            self.stop()

    def stop(self):
        """Остановка потока"""
        self._running = False
        if self.cap is not None:
            try:
                self.cap.stop()
            except Exception:
                pass
        capture_message("info", f"Камера {self.cam_id}: поток остановлен")


class CameraManager:
    """Менеджер управления камерами"""

    def __init__(self, db):
        self.db = db
        self.cameras = {}
        self.cameras_lock = threading.Lock()
        self.shared_queue = queue.Queue(maxsize=1000)
        self.stop_event = threading.Event()

        self.queue_thread = None
        self.poll_thread = None

    def start(self):
        """Запуск менеджера камер"""
        capture_message("info", "Запуск CameraManager...")

        self.queue_thread = threading.Thread(
            target=queue_worker,
            args=(self.shared_queue, self.stop_event, self.db),
            daemon=True,
        )
        self.queue_thread.start()
        capture_message("info", "Поток queue_worker запущен")

        self.poll_thread = threading.Thread(
            target=camera_polling_thread,
            args=(
                self.db,
                self.cameras,
                self.cameras_lock,
                self.stop_event,
                self.shared_queue,
            ),
            daemon=True,
        )
        self.poll_thread.start()
        capture_message("info", "Поток camera_polling_thread запущен")

    def stop(self):
        """Остановка менеджера камер"""
        capture_message("info", "Остановка CameraManager...")
        self.stop_event.set()

        with self.cameras_lock:
            for cam_id, processor in self.cameras.items():
                processor.stop()

        if self.queue_thread:
            self.queue_thread.join(timeout=5)
        if self.poll_thread:
            self.poll_thread.join(timeout=5)

        capture_message("info", "CameraManager остановлен")