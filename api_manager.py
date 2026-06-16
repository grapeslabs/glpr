"""
api_manager.py
REST API для carplates (распознавание номеров).
Аналог pacs_api – единый стиль.
"""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

from libs.db import CarplatesDB
from libs.loglib import capture_message

load_dotenv()

app = Flask(__name__)
CORS(app)

DEBUG_MODE = os.getenv("DEBUG", "false").lower() == "true"

# Инициализация БД
try:
    db = CarplatesDB()
    capture_message("info", "API: Database connection established")
except Exception as e:
    capture_message("error", f"API: Failed to connect to database: {e}")
    db = None


# Вспомогательные функции
def make_response(ok: bool, data=None, message: str = "", status_code: int = 200):
    resp = {"ok": ok}
    if data is not None:
        resp.update(data)
    if message:
        resp["info_msg"] = message
    return jsonify(resp), status_code


def camera_to_nested(cam: dict) -> dict:
    """Преобразует плоскую запись камеры во вложенный JSON для API"""
    if DEBUG_MODE:
        capture_message("debug", f"camera_to_nested: преобразование камеры {cam.get('cam_id')}")
    return {
        "is_active": cam.get("status") == "active",
        "stream_info": {
            "id": cam.get("cam_id"),
            "url": cam.get("stream_to_parse"),
            "name": cam.get("name"),
            "description": cam.get("description"),
            "timedelay": cam.get("timedelay", 333),
            "resize": cam.get("resize", 1.0),
        },
        "recognition_grz": {
            "is_recognition": cam.get("is_recognition", True),
            "threshold": cam.get("threshold", 75),
            "zone": cam.get("zone"),
        },
        "user_id": cam.get("user_id"),
    }


# Обработчики ошибок
@app.errorhandler(404)
def abort_404(e):
    return make_response(False, message="Endpoint not found", status_code=404)


@app.errorhandler(500)
def abort_500(e):
    return make_response(False, message="Internal server error", status_code=500)


# Тестовый эндпоинт
@app.route("/api/v1/test", methods=["GET", "POST"])
def api_test():
    return make_response(True, {"status": "ok"})


# ========================== CARS ==========================
@app.route("/api/v1/car/add", methods=["POST"])
def add_car():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    data = request.get_json(silent=True)
    if not data:
        return make_response(False, message="Invalid JSON", status_code=400)
    plate = data.get("plate")
    desc = data.get("desc")
    user_id = data.get("user_id")
    if not plate or not user_id:
        return make_response(
            False, message="plate and user_id required", status_code=400
        )
    if DEBUG_MODE:
        capture_message("debug", f"add_car: plate={plate}, user_id={user_id}")
    try:
        db.add_car(plate, desc, user_id)
        capture_message("info", f"Car {plate} added/updated for user {user_id}")
        if DEBUG_MODE:
            capture_message("debug", "add_car: успешно")
        return make_response(
            True, {"plate": plate, "user_id": user_id}, status_code=201
        )
    except Exception as e:
        capture_message("error", f"Error adding car: {e}")
        return make_response(False, message=str(e), status_code=500)


@app.route("/api/v1/car/del", methods=["DELETE"])
def del_car():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    plate = request.args.get("plate")
    user_id = request.args.get("user_id")
    if not plate or not user_id:
        return make_response(
            False, message="plate and user_id required", status_code=400
        )
    if DEBUG_MODE:
        capture_message("debug", f"del_car: plate={plate}, user_id={user_id}")
    try:
        deleted = db.delete_car(plate, user_id)
        if deleted:
            capture_message("info", f"Car {plate} deleted for user {user_id}")
            if DEBUG_MODE:
                capture_message("debug", "del_car: удалён")
            return make_response(True, {"plate": plate, "user_id": user_id})
        else:
            if DEBUG_MODE:
                capture_message("debug", "del_car: не найден")
            return make_response(
                False, message=f"Car {plate} not found", status_code=404
            )
    except Exception as e:
        capture_message("error", f"Error deleting car: {e}")
        return make_response(False, message=str(e), status_code=500)


@app.route("/api/v1/car/info", methods=["GET"])
def car_info():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    plate = request.args.get("plate")
    user_id = request.args.get("user_id")
    if not plate or not user_id:
        return make_response(
            False, message="plate and user_id required", status_code=400
        )
    if DEBUG_MODE:
        capture_message("debug", f"car_info: plate={plate}, user_id={user_id}")
    try:
        car = db.get_car(plate, user_id)
        if car:
            if DEBUG_MODE:
                capture_message("debug", "car_info: найден")
            return make_response(True, {"car": car})
        else:
            if DEBUG_MODE:
                capture_message("debug", "car_info: не найден")
            return make_response(
                False, message=f"Car {plate} not found", status_code=404
            )
    except Exception as e:
        capture_message("error", f"Error getting car info: {e}")
        return make_response(False, message=str(e), status_code=500)


@app.route("/api/v1/car/list", methods=["GET"])
def car_list():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    user_id = request.args.get("user_id")
    if not user_id:
        return make_response(False, message="user_id required", status_code=400)
    if DEBUG_MODE:
        capture_message("debug", f"car_list: user_id={user_id}")
    try:
        cars = db.list_cars(user_id)
        if DEBUG_MODE:
            capture_message("debug", f"car_list: получено {len(cars)} машин")
        return make_response(True, {"cars": cars})
    except Exception as e:
        capture_message("error", f"Error listing cars: {e}")
        return make_response(False, message=str(e), status_code=500)


# ========================== CAMERAS ==========================
@app.route("/api/v1/camera/list", methods=["GET"])
def camera_list():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    user_id = request.args.get("user_id")
    if DEBUG_MODE:
        capture_message("debug", f"camera_list: user_id={user_id}")
    try:
        cameras = db.get_all_cameras(user_id)
        if DEBUG_MODE:
            capture_message("debug", f"camera_list: получено {len(cameras)} камер")
        tasks = {}
        for cam in cameras:
            tasks[cam["cam_id"]] = camera_to_nested(cam)
        return make_response(True, tasks)
    except Exception as e:
        capture_message("error", f"Error listing cameras: {e}")
        return make_response(False, message=str(e), status_code=500)


@app.route("/api/v1/camera/create", methods=["POST"])
def camera_create():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    data = request.get_json(silent=True)
    if not data:
        return make_response(False, message="Invalid JSON", status_code=400)

    stream_info = data.get("stream_info", {})
    recognition_grz = data.get("recognition_grz", data.get("recognition_plate", {}))
    user_id = data.get("user_id")

    cam_id = stream_info.get("id") or data.get("cam_id")
    url = stream_info.get("url")
    name = stream_info.get("name") or data.get("name")
    if not cam_id or not url or not user_id:
        return make_response(
            False,
            message="stream_info.id, stream_info.url, user_id required",
            status_code=400,
        )

    description = stream_info.get("description", name)
    timedelay = stream_info.get("timedelay", 333)
    resize = stream_info.get("resize", 1.0)

    is_recognition = recognition_grz.get("is_recognition", True)
    threshold = recognition_grz.get("threshold", 75)
    zone = recognition_grz.get("zone")

    if DEBUG_MODE:
        capture_message("debug", f"camera_create: cam_id={cam_id}, name={name}, user_id={user_id}")

    try:
        db.add_camera(
            cam_id,
            name,
            url,
            user_id,
            description=description,
            timedelay=timedelay,
            resize=resize,
            is_recognition=is_recognition,
            threshold=threshold,
            zone=zone,
            status="active",
        )
        capture_message("info", f"Camera {cam_id} created/updated")
        if DEBUG_MODE:
            capture_message("debug", "camera_create: камера сохранена в БД")

        cam_record = db.get_camera(cam_id)
        if cam_record:
            if DEBUG_MODE:
                capture_message("debug", "camera_create: камера найдена в БД после сохранения")
            return make_response(
                True, {"camera": camera_to_nested(cam_record)}, status_code=201
            )
        else:
            if DEBUG_MODE:
                capture_message("debug", "camera_create: камера НЕ найдена в БД после сохранения")
            return make_response(True, {"cam_id": cam_id}, status_code=201)
    except Exception as e:
        capture_message("error", f"Error creating camera: {e}")
        return make_response(False, message=str(e), status_code=500)


@app.route("/api/v1/camera/suspend", methods=["POST"])
def camera_suspend():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    data = request.get_json(silent=True)
    if not data:
        return make_response(False, message="Invalid JSON", status_code=400)
    cam_id = data.get("cam_id")
    if not cam_id:
        return make_response(False, message="cam_id required", status_code=400)
    if DEBUG_MODE:
        capture_message("debug", f"camera_suspend: cam_id={cam_id}")
    try:
        if db.suspend_camera(cam_id):
            capture_message("info", f"Camera {cam_id} suspended")
            if DEBUG_MODE:
                capture_message("debug", "camera_suspend: успешно")
            return make_response(True, {"cam_id": cam_id, "status": "inactive"})
        else:
            if DEBUG_MODE:
                capture_message("debug", "camera_suspend: камера не найдена")
            return make_response(
                False, message=f"Camera {cam_id} not found", status_code=404
            )
    except Exception as e:
        capture_message("error", f"Error suspending camera: {e}")
        return make_response(False, message=str(e), status_code=500)


# ========================== EVENTS ==========================
@app.route("/api/v1/events", methods=["GET"])
def get_events():
    if not db:
        return make_response(False, message="Database not available", status_code=500)
    user_id = request.args.get("user_id")
    cam_id = request.args.get("cam_id")
    try:
        limit = int(request.args.get("limit", 100))
    except (ValueError, TypeError):
        limit = 100
    try:
        offset = int(request.args.get("offset", 0))
    except (ValueError, TypeError):
        offset = 0

    if DEBUG_MODE:
        capture_message("debug", f"get_events: user_id={user_id}, cam_id={cam_id}, limit={limit}, offset={offset}")

    try:
        events = db.get_plates_events(
            user_id=user_id, camera_id=cam_id, limit=limit, offset=offset
        )
        if DEBUG_MODE:
            capture_message("debug", f"get_events: получено {len(events)} событий из БД")

        formatted = []
        for ev in events:
            formatted.append(
                {
                    "uuid": ev.get(
                        "uuid", str(ev.get("id"))
                    ),
                    "timestamp": (
                        ev["created_at"].isoformat()
                        if hasattr(ev["created_at"], "isoformat")
                        else ev["created_at"]
                    ),
                    "plate": ev["plate_text"],
                    "type": "authorized" if ev.get("is_authorized") else "unauthorized",
                    "frame_image": ev.get("image"),
                    "plate_image": ev.get("plate"),
                    "cam_id": ev["camera_id"],
                    "user_id": ev.get("user_id"),
                }
            )
        if DEBUG_MODE:
            capture_message("debug", f"get_events: отформатировано {len(formatted)} событий")
        return make_response(True, {"events": formatted})
    except Exception as e:
        capture_message("error", f"Error getting events: {e}")
        return make_response(False, message=str(e), status_code=500)


if __name__ == "__main__":
    port = int(os.getenv("API_PORT", "5000"))
    host = os.getenv("API_HOST", "0.0.0.0")
    app.run(host=host, port=port, debug=False)