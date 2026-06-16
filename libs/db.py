"""
db.py
Модуль для работы с базой данных PostgreSQL (события распознавания номеров).
"""

import os
import uuid
import threading
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager
import json
from dotenv import load_dotenv

import psycopg2
from psycopg2 import pool, OperationalError, InterfaceError
from psycopg2.extras import RealDictCursor
from libs.loglib import capture_message

load_dotenv()

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_USER = os.getenv("PG_USER", "postgres")
PG_PASSWORD = os.getenv("PG_PASSWORD", "postgres")
PG_DATABASE = os.getenv("PG_DATABASE", "carplates")

DEBUG_MODE = os.getenv("DEBUG", "false").lower() == "true"


class CarplatesDB:
    """Класс для работы с базой данных Carplates"""

    _connection_pool = None
    _pool_lock = threading.Lock()
    _semaphore = threading.Semaphore(10)

    def __init__(self):
        self.db_config = {
            "user": PG_USER,
            "password": PG_PASSWORD,
            "database": PG_DATABASE,
            "host": PG_HOST,
            "port": PG_PORT,
            "application_name": "CarplatesDB",
        }
        self._initialize_pool()

    def _initialize_pool(self):
        if CarplatesDB._connection_pool is not None:
            return
        with CarplatesDB._pool_lock:
            if CarplatesDB._connection_pool is None:
                try:
                    CarplatesDB._connection_pool = pool.ThreadedConnectionPool(
                        minconn=5, maxconn=20, **self.db_config
                    )
                except Exception as e:
                    print(f"Ошибка создания пула: {e}")
                    raise RuntimeError(f"Ошибка создания пула: {e}")

    @contextmanager
    def _get_connection(self):
        """Контекстный менеджер для безопасного получения соединения из пула"""
        conn = None
        with CarplatesDB._semaphore:
            for attempt in range(3):
                try:
                    conn = CarplatesDB._connection_pool.getconn()
                    with conn.cursor() as cur:
                        cur.execute("SELECT 1")
                        if cur.fetchone()[0] != 1:
                            raise OperationalError("Проверочный запрос не прошёл")
                    yield conn
                    if conn and not conn.closed:
                        CarplatesDB._connection_pool.putconn(conn)
                    return
                except (OperationalError, InterfaceError) as e:
                    if conn:
                        CarplatesDB._connection_pool.putconn(conn, close=True)
                        conn = None
                    if attempt == 2:
                        raise OperationalError(f"Не удалось получить рабочее соединение после 3 попыток: {e}")
                except Exception as e:
                    if conn:
                        CarplatesDB._connection_pool.putconn(conn)
                        conn = None
                    raise e
            raise OperationalError("Не удалось получить рабочее соединение")

    @contextmanager
    def _get_cursor(self, cursor_factory=None):
        """Контекстный менеджер для работы с курсором"""
        with self._get_connection() as conn:
            cursor = (
                conn.cursor(cursor_factory=cursor_factory)
                if cursor_factory
                else conn.cursor()
            )
            try:
                yield cursor
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()

    def save_plate_event(
        self,
        plate_text: str,
        camera_id: str,
        img_b64,
        plate_b64,
        confidience: int = 100,
        user_id: str = "1",
        is_authorized: bool = False,
    ) -> bool:
        """Сохраняет событие распознавания номера в БД"""
        if DEBUG_MODE:
            capture_message("debug", f"save_plate_event: plate={plate_text}, camera={camera_id}, user={user_id}, authorized={is_authorized}")
        try:
            with self._get_cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO recognized_plates
                        (plate_text, camera_id, user_id, is_authorized, image, plate, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (plate_text, camera_id, user_id, is_authorized, img_b64, plate_b64, datetime.now()),
                )

            if DEBUG_MODE:
                capture_message("debug", "save_plate_event: событие успешно сохранено")
            return True
        except Exception as e:
            print(f"Ошибка сохранения события: {e}")
            if DEBUG_MODE:
                capture_message("debug", f"save_plate_event: ошибка - {e}")
            return False

    def get_plates_events(
        self,
        user_id: str = None,
        camera_id: str = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict]:
        """Получает список распознанных номеров с пагинацией"""
        conditions = []
        params = []

        if user_id:
            conditions.append("user_id = %s")
            params.append(user_id)
        if camera_id:
            conditions.append("camera_id = %s")
            params.append(camera_id)

        where = " AND ".join(conditions) if conditions else "1=1"
        params.extend([limit, offset])

        if DEBUG_MODE:
            capture_message("debug", f"get_plates_events: user_id={user_id}, camera_id={camera_id}, limit={limit}, offset={offset}")

        with self._get_cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                f"""
                SELECT * FROM recognized_plates
                WHERE {where}
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                params
            )
            rows = [dict(row) for row in cursor.fetchall()]
            if DEBUG_MODE:
                capture_message("debug", f"get_plates_events: получено {len(rows)} записей")
            return rows

    def get_plates_count(self, user_id: str = None, camera_id: str = None) -> int:
        """Получает общее количество записей"""
        conditions = []
        params = []

        if user_id:
            conditions.append("user_id = %s")
            params.append(user_id)
        if camera_id:
            conditions.append("camera_id = %s")
            params.append(camera_id)

        where = " AND ".join(conditions) if conditions else "1=1"

        with self._get_cursor() as cursor:
            cursor.execute(
                f"SELECT COUNT(*) as count FROM recognized_plates WHERE {where}",
                params
            )
            count = cursor.fetchone()[0]
            if DEBUG_MODE:
                capture_message("debug", f"get_plates_count: count={count}")
            return count

    def get_all_cameras(self, user_id: str = "1") -> List[Dict]:
        """Получает список камер из БД"""
        if DEBUG_MODE:
            capture_message("debug", f"get_all_cameras: user_id={user_id}")
        with self._get_cursor(cursor_factory=RealDictCursor) as cursor:
            if user_id:
                cursor.execute(
                    "SELECT * FROM cameras WHERE user_id = %s ORDER BY created_at",
                    (user_id,)
                )
            else:
                cursor.execute("SELECT * FROM cameras ORDER BY created_at")
            rows = [dict(row) for row in cursor.fetchall()]
            if DEBUG_MODE:
                capture_message("debug", f"get_all_cameras: получено {len(rows)} камер")
            return rows

    def add_camera(
        self,
        cam_id: str,
        name: str,
        stream_to_parse: str,
        user_id: str = "1",
        description: str = None,
        timedelay: int = 333,
        resize: float = 1.0,
        is_recognition: bool = True,
        threshold: float = 75,
        zone: dict = None,
        status: str = "active",
    ) -> bool:
        """Добавляет или обновляет камеру с полным набором параметров"""
        
        timedelay = int(timedelay)
        resize = float(resize)
        is_recognition = bool(is_recognition)
        threshold = float(threshold)
        
        if DEBUG_MODE:
            capture_message("debug", f"add_camera: cam_id={cam_id}, name={name}, user_id={user_id}, status={status}")
        try:
            with self._get_cursor() as cursor:
                cursor.execute("""
                    INSERT INTO cameras (
                        cam_id, name, stream_to_parse, user_id, description,
                        timedelay, resize, is_recognition, threshold, zone, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (cam_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        stream_to_parse = EXCLUDED.stream_to_parse,
                        user_id = EXCLUDED.user_id,
                        description = EXCLUDED.description,
                        timedelay = EXCLUDED.timedelay,
                        resize = EXCLUDED.resize,
                        is_recognition = EXCLUDED.is_recognition,
                        threshold = EXCLUDED.threshold,
                        zone = EXCLUDED.zone,
                        status = EXCLUDED.status,
                        updated_at = %s
                """, (
                    cam_id, name, stream_to_parse, user_id, description,
                    timedelay, resize, is_recognition, threshold,
                    json.dumps(zone) if zone is not None else None,
                    status, datetime.now()
                ))
            if DEBUG_MODE:
                capture_message("debug", "add_camera: камера успешно добавлена/обновлена")
            return True
        except Exception as e:
            print(f"Ошибка добавления камеры: {e}")
            if DEBUG_MODE:
                capture_message("debug", f"add_camera: ошибка - {e}")
            return False

    def get_camera(self, cam_id: str) -> Optional[Dict]:
        """Получает камеру по ID"""
        if DEBUG_MODE:
            capture_message("debug", f"get_camera: cam_id={cam_id}")
        with self._get_cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT * FROM cameras WHERE cam_id = %s", (cam_id,))
            row = cursor.fetchone()
            if row:
                if DEBUG_MODE:
                    capture_message("debug", "get_camera: камера найдена")
                return dict(row)
            else:
                if DEBUG_MODE:
                    capture_message("debug", "get_camera: камера не найдена")
                return None

    def suspend_camera(self, cam_id: str) -> bool:
        """Помечает камеру как inactive"""
        if DEBUG_MODE:
            capture_message("debug", f"suspend_camera: cam_id={cam_id}")
        with self._get_cursor() as cursor:
            cursor.execute(
                "UPDATE cameras SET status = 'inactive', updated_at = %s WHERE cam_id = %s",
                (datetime.now(), cam_id)
            )
            updated = cursor.rowcount > 0
            if DEBUG_MODE:
                capture_message("debug", f"suspend_camera: обновлено строк={updated}")
            return updated

    def resume_camera(self, cam_id: str) -> bool:
        """Помечает камеру как active (возобновляет работу)"""
        if DEBUG_MODE:
            capture_message("debug", f"resume_camera: cam_id={cam_id}")
        with self._get_cursor() as cursor:
            cursor.execute(
                "UPDATE cameras SET status = 'active', updated_at = %s WHERE cam_id = %s",
                (datetime.now(), cam_id)
            )
            updated = cursor.rowcount > 0
            if DEBUG_MODE:
                capture_message("debug", f"resume_camera: обновлено строк={updated}")
            return updated

    def delete_camera(self, cam_id: str) -> bool:
        """Удаляет камеру из БД"""
        if DEBUG_MODE:
            capture_message("debug", f"delete_camera: cam_id={cam_id}")
        with self._get_cursor() as cursor:
            cursor.execute("DELETE FROM cameras WHERE cam_id = %s", (cam_id,))
            deleted = cursor.rowcount > 0
            if DEBUG_MODE:
                capture_message("debug", f"delete_camera: удалено строк={deleted}")
            return deleted

    def close_all_connections(self):
        """Закрывает все соединения с БД"""
        if DEBUG_MODE:
            capture_message("debug", "close_all_connections: закрытие пула соединений")
        with CarplatesDB._pool_lock:
            if CarplatesDB._connection_pool:
                CarplatesDB._connection_pool.closeall()
                CarplatesDB._connection_pool = None

    # ========================= CARS =========================
    def add_car(self, plate: str, description: str, user_id: str) -> bool:
        """Добавляет или обновляет автомобиль (по уникальной паре plate + user_id)"""
        if DEBUG_MODE:
            capture_message("debug", f"add_car: plate={plate}, user_id={user_id}")
        try:
            with self._get_cursor() as cursor:
                cursor.execute("""
                    INSERT INTO cars (plate, description, user_id)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (plate, user_id)
                    DO UPDATE SET description = EXCLUDED.description, created_at = %s
                """, (plate, description, user_id, datetime.now()))
            if DEBUG_MODE:
                capture_message("debug", "add_car: успешно")
            return True
        except Exception as e:
            print(f"Ошибка добавления автомобиля: {e}")
            if DEBUG_MODE:
                capture_message("debug", f"add_car: ошибка - {e}")
            return False

    def delete_car(self, plate: str, user_id: str) -> bool:
        """Удаляет автомобиль, возвращает True если удалён"""
        if DEBUG_MODE:
            capture_message("debug", f"delete_car: plate={plate}, user_id={user_id}")
        try:
            with self._get_cursor() as cursor:
                cursor.execute(
                    "DELETE FROM cars WHERE plate = %s AND user_id = %s",
                    (plate, user_id)
                )
                deleted = cursor.rowcount > 0
                if DEBUG_MODE:
                    capture_message("debug", f"delete_car: удалено строк={deleted}")
                return deleted
        except Exception as e:
            print(f"Ошибка удаления автомобиля: {e}")
            if DEBUG_MODE:
                capture_message("debug", f"delete_car: ошибка - {e}")
            return False

    def get_car(self, plate: str, user_id: str) -> Optional[Dict]:
        """Возвращает данные автомобиля или None"""
        if DEBUG_MODE:
            capture_message("debug", f"get_car: plate={plate}, user_id={user_id}")
        with self._get_cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT * FROM cars WHERE plate = %s AND user_id = %s",
                (plate, user_id)
            )
            row = cursor.fetchone()
            if row:
                if DEBUG_MODE:
                    capture_message("debug", "get_car: автомобиль найден")
                return dict(row)
            else:
                if DEBUG_MODE:
                    capture_message("debug", "get_car: автомобиль не найден")
                return None

    def list_cars(self, user_id: str) -> List[Dict]:
        """Список всех автомобилей пользователя"""
        if DEBUG_MODE:
            capture_message("debug", f"list_cars: user_id={user_id}")
        with self._get_cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT * FROM cars WHERE user_id = %s ORDER BY plate",
                (user_id,)
            )
            rows = [dict(row) for row in cursor.fetchall()]
            if DEBUG_MODE:
                capture_message("debug", f"list_cars: получено {len(rows)} автомобилей")
            return rows

    def is_car_authorized(self, plate: str, user_id: str) -> bool:
        """Проверяет, есть ли номер у пользователя"""
        if DEBUG_MODE:
            capture_message("debug", f"is_car_authorized: plate={plate}, user_id={user_id}")
        with self._get_cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM cars WHERE plate = %s AND user_id = %s",
                (plate, user_id)
            )
            authorized = cursor.fetchone() is not None
            if DEBUG_MODE:
                capture_message("debug", f"is_car_authorized: результат={authorized}")
            return authorized