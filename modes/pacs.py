"""
new.py - режим на основе local.py, данные из БД, события в БД.
Взаимодействие с PACS через API (PACS пишет в БД, контроллер читает из БД).
"""

import cv2
import time
import datetime
import threading
import atexit
import os
import signal
import sys

from libs.loglib import capture_message, shutdown
from libs.plate import RussianPlateRecognizer
from libs import camstream
from libs.db import CarplatesDB

atexit.register(shutdown)

MODEL_PATH = os.getenv("MODEL_PATH", "model/best.pt")
CAMERA_POLL_INTERVAL = int(os.getenv("CAMERA_POLL_INTERVAL", "10"))
DEDUP_INTERVAL = int(os.getenv("DEDUP_INTERVAL", "10"))
SAVE_FRAME = os.getenv("SAVE_FRAME", "false").lower() == "true"
SAVE_CROP = os.getenv("SAVE_CROP", "false").lower() == "true"

EVENTS_DIR = "events"
FRAMES_DIR = os.path.join(EVENTS_DIR, "frames")
CROPS_DIR = os.path.join(EVENTS_DIR, "crops")

RECONNECT_DELAY = 600

os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(CROPS_DIR, exist_ok=True)

_last_events = {}
_last_events_lock = threading.Lock()
DEDUP_CLEANUP_INTERVAL = 1800  # 30 минут в секундах
_last_cleanup_time = 0

os.environ['YOLO_CONFIG_DIR'] = '/app/config/ultralytics'
os.makedirs(os.environ['YOLO_CONFIG_DIR'], exist_ok=True)

# ==============================================================================
# ПОТОК КАМЕРЫ
# ==============================================================================

def camera_worker(
    cam_info: dict,
    recognizer: RussianPlateRecognizer,
    db: CarplatesDB,
    stop_event: threading.Event,
):
    cam_id = cam_info["cam_id"]
    cam_url = cam_info["stream_to_parse"]
    user_id = cam_info.get("user_id", "1")
    confidence_threshold = cam_info.get("threshold", 75) / 100.0

    if not cam_url:
        capture_message("error", f"Камера {cam_id}: нет url")
        return

    capture_message("info", f"Запуск камеры {cam_id}: {cam_url}", console=True)
    cap = None
    while not stop_event.is_set():
        try:
            cap = camstream.VideoCapture(cam_url)
            break 
        except Exception as e:
            capture_message("error", f"Камера {cam_id}: не удалось подключиться: {e}")
            for _ in range(RECONNECT_DELAY):
                if stop_event.is_set():
                    return
                time.sleep(1)

    if cap is None:
        return

    if not cam_info.get("is_recognition", True):
        capture_message("info", f"Камера {cam_id}: is_recognition отключен, поток останавливается", console=True)
        cap.stop()
        return
    
    frame_count = 0
    recognize_count = 0

    while not stop_event.is_set():
        frame = cap.read()
        if frame is None:
            time.sleep(1)
            continue
        
        frame_count += 1        
        if frame_count % 30 == 0:  # Каждые 30 кадров
            print(f"Камера {cam_id}: получено кадров: {frame_count}, распознано: {recognize_count}")
        
        try:
            img, plate_dict, plate_img = recognizer.recognize(frame, confidence_threshold=confidence_threshold)
            recognize_count += 1
        except Exception as e:
            capture_message("error", f"Камера {cam_id} ошибка распознавания: {e}", console=True)
            continue

        plate_number = plate_dict.get("value")
        if not plate_number:
            continue

        capture_message("info", f"Камера {cam_id}: {plate_number}")


        try:
            is_authorized = db.is_car_authorized(plate_number, user_id)
        except Exception as e:
            capture_message("error", f"Камера {cam_id} ошибка проверки авторизации: {e}")
            is_authorized = False


        now = time.time()
        skip = False
        with _last_events_lock:
            last_time = _last_events.get(plate_number, 0)
            if now - last_time < DEDUP_INTERVAL:
                skip = True
            else:
                _last_events[plate_number] = now
        if skip:
            capture_message("debug", f"Камера {cam_id}: дубль {plate_number}, пропуск (прошло {int(now - last_time)}с)")
            time.sleep(0.5)
            continue

        try:
            
            try:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                safe_plate = plate_number.replace("/", "_")
                img_path = ""
                plate_path = ""

                if SAVE_FRAME:
                    img_path = os.path.join(FRAMES_DIR, f"{safe_plate}_frame_{ts}.png")
                    cv2.imwrite(img_path, img)

                if SAVE_CROP and plate_img is not None:
                    plate_path = os.path.join(CROPS_DIR, f"{safe_plate}_crop_{ts}.png")
                    cv2.imwrite(plate_path, plate_img)
                

            except Exception as e:
                capture_message("error", f"Камера {cam_id} ошибка сохранения файлов: {e}", console=True)
                continue
            
            db.save_plate_event(
                plate_text=plate_number,
                camera_id=cam_id,
                img_b64=img_path,
                plate_b64=plate_path,
                confidience=int(plate_dict.get("percentage", 0)),
                user_id=user_id,
                is_authorized=is_authorized,
            )
            capture_message("info", f"Камера {cam_id}: событие сохранено в БД ({plate_number}, authorized={is_authorized})", console=True)
        except Exception as e:
            capture_message("error", f"Камера {cam_id} ошибка сохранения в БД: {e}")


        time.sleep(0.5)

    cap.stop()
    capture_message("info", f"Камера {cam_id} остановлена")


# ==============================================================================
# ОЧИСТКА СТАРЫХ ЗАПИСЕЙ ДЕДУПЛИКАЦИИ
# ==============================================================================

def _cleanup_old_events():
    """Удаляет из _last_events записи старше DEDUP_CLEANUP_INTERVAL.
    Потокобезопасна: проверка и обновление _last_cleanup_time выполняются внутри _last_events_lock."""
    global _last_cleanup_time
    now = time.time()
    with _last_events_lock:
        if now - _last_cleanup_time < DEDUP_CLEANUP_INTERVAL:
            return
        _last_cleanup_time = now
        cutoff = now - DEDUP_CLEANUP_INTERVAL
        old_keys = [k for k, v in _last_events.items() if v < cutoff]
        for k in old_keys:
            del _last_events[k]
        if old_keys:
            capture_message("debug", f"Очищено {len(old_keys)} старых записей дедупликации")


# ==============================================================================
# ОПРОС БД НА ИЗМЕНЕНИЕ КАМЕР
# ==============================================================================

def camera_polling_thread(
    db: CarplatesDB,
    recognizer: RussianPlateRecognizer,
    stop_event: threading.Event,
    cameras_dict: dict,
    cameras_lock: threading.Lock,
):
    while not stop_event.is_set():
        try:
            rows = db.get_all_cameras()
            current_cam_ids = {cam["cam_id"] for cam in rows}

            with cameras_lock:
                existing_cam_ids = set(cameras_dict.keys())

            new_cam_ids = current_cam_ids - existing_cam_ids
            for cam_id in new_cam_ids:
                cam_config = next((c for c in rows if c["cam_id"] == cam_id), None)
                if cam_config and cam_config.get("status", "active") == "active":
                    if not cam_config.get("is_recognition", True):
                        capture_message("info", f"Камера {cam_id} не добавлена. is_recognition отключен", console=True)
                        continue
                    stop = threading.Event()
                    t = threading.Thread(
                        target=camera_worker,
                        args=(cam_config, recognizer, db, stop),
                        daemon=True,
                    )
                    t.start()
                    with cameras_lock:
                        cameras_dict[cam_id] = {"thread": t, "stop": stop, "config": cam_config}
                    capture_message("info", f"Добавлена камера: {cam_id}", console=True)

            removed_cam_ids = existing_cam_ids - current_cam_ids
            for cam_id in removed_cam_ids:
                with cameras_lock:
                    cam_state = cameras_dict.pop(cam_id, None)
                if cam_state:
                    cam_state["stop"].set()
                    capture_message("info", f"Удалена камера: {cam_id}", console=True)

            for cam_id in existing_cam_ids & current_cam_ids:
                cam_config = next((c for c in rows if c["cam_id"] == cam_id), None)
                if cam_config and cam_config.get("status", "active") != "active":
                    with cameras_lock:
                        cam_state = cameras_dict.pop(cam_id, None)
                    if cam_state:
                        cam_state["stop"].set()
                        capture_message("info", f"Камера приостановлена: {cam_id}", console=True)
                elif cam_config and not cam_config.get("is_recognition", True):
                    with cameras_lock:
                        cam_state = cameras_dict.pop(cam_id, None)
                    if cam_state:
                        cam_state["stop"].set()
                        capture_message("info", f"Камера {cam_id} остановлена: is_recognition отключен", console=True)

        except Exception as e:
            capture_message("error", f"Ошибка в camera_polling_thread: {e}", console=True)

        _cleanup_old_events()
        time.sleep(CAMERA_POLL_INTERVAL)


# ==============================================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ==============================================================================

def run():
    capture_message("info", "Запуск в режиме NEW (данные из БД)")

    try:
        db = CarplatesDB()
        capture_message("info", "База данных PostgreSQL инициализирована")
    except Exception as e:
        capture_message("error", f"Ошибка инициализации БД: {e}", force_sentry=True, console=True)
        return

    recognizer = RussianPlateRecognizer(MODEL_PATH)

    stop_event = threading.Event()
    cameras_dict = {}
    cameras_lock = threading.Lock()

    poll_thread = threading.Thread(
        target=camera_polling_thread,
        args=(db, recognizer, stop_event, cameras_dict, cameras_lock),
        daemon=True,
    )
    poll_thread.start()
    capture_message("info", "Поток camera_polling_thread запущен", console=True)
    capture_message("info", "Приложение запущено в режиме PACS", console=True)

    def shutdown_handler(signum=None, frame=None):
        capture_message("info", "Завершение...")
        stop_event.set()
        with cameras_lock:
            for cam_id, cam_state in cameras_dict.items():
                cam_state["stop"].set()
        try:
            db.close_all_connections()
        except Exception:
            pass
        from libs.loglib import shutdown as loglib_shutdown
        loglib_shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    atexit.register(lambda: shutdown_handler())

    while True:
        time.sleep(1)
