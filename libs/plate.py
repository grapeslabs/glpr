from ultralytics import YOLO
import cv2
import glob
import re
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from libs.plates_queue import Queue
from libs.crnn_model import load_crnn, predict_plate

from libs.loglib import capture_message


class RussianPlateRecognizer:
    """
    Класс для распознавания российских автомобильных номеров.

    Использует YOLO для детекции номерных знаков и CRNN для распознавания текста.
    """

    def __init__(self, model_name):
        """
        Инициализация распознавателя номерных знаков.

        Args:
            model_name (str): Путь к файлу модели YOLO (.pt)
        """
        capture_message("info", f"Начинается инициализация RussianPlateRecognizer с моделью: {model_name}")

        try:
            capture_message("info", "Загрузка модели YOLO...")
            self.model = YOLO(model_name)
            capture_message("info", f"Модель YOLO успешно загружена: {model_name}")
        except Exception as e:
            capture_message("error", f"Ошибка при загрузке модели YOLO: {e}")
            raise

        try:
            capture_message("info", "Загрузка CRNN модели...")
            self.crnn_model, self.idx_to_char = load_crnn("model/crnn/best_crnn.pth")
            capture_message("info", "CRNN модель успешно загружена")
        except Exception as e:
            capture_message("error", f"Ошибка при загрузке CRNN модели: {e}")
            raise

        try:
            capture_message("info", "Инициализация очереди...")
            queue_size = 5
            threshold = 3
            self.queue = Queue(queue_size=queue_size, threshold=threshold)
            capture_message("info", f"Очередь успешно инициализирована: размер={queue_size}, порог={threshold}")
        except Exception as e:
            capture_message("error", f"Ошибка при инициализации очереди: {e}")
            raise

        capture_message("info", "RussianPlateRecognizer успешно инициализирован")

    def preprocess_image(self, img):
        height, width = img.shape[:2]
        new_height, new_width = height * 3, width * 3
        img_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        return gray

    CYR_TO_LAT = str.maketrans("АВЕКМНОРСТУХ", "ABEKMHOPCTYX")
    LAT_TO_CYR = str.maketrans("ABEKMHOPCTYX", "АВЕКМНОРСТУХ")

    LETTER_TO_DIGIT = {"B": "8", "В": "8", "O": "0", "О": "0", "I": "1", "S": "5", "Z": "2"}

    PLATE_RE_8 = re.compile(r"^([ABEKMHOPCTYX])(\d{3})([ABEKMHOPCTYX]{2})(\d{2})$")
    PLATE_RE_9 = re.compile(r"^([ABEKMHOPCTYX])(\d{3})([ABEKMHOPCTYX]{2})(\d{3})$")

    def postprocess_plate_text(self, text):
        if not text:
            return ""
        cleaned = re.sub(r"\s+", "", text.upper())
        cleaned = cleaned.translate(self.CYR_TO_LAT)
        cleaned = re.sub(r"[^ABEKMHOPCTYX0-9]", "", cleaned)

        if re.match(r"^[ABEKMHOPCTYX]{1}\d{3}[ABEKMHOPCTYX]{2}\d{2,3}$", cleaned):
            return cleaned

        if len(cleaned) in (8, 9):
            fixed = self._fix_region_digits(cleaned)
            if fixed:
                return fixed

        return cleaned

    def _fix_region_digits(self, text):
        pattern = self.PLATE_RE_9 if len(text) == 9 else self.PLATE_RE_8
        m = re.match(pattern, text)
        if not m:
            return None
        prefix = m.group(1) + m.group(2) + m.group(3)
        region = m.group(4)
        if region.isdigit():
            return None
        new_region = ""
        for ch in region:
            if ch.isdigit():
                new_region += ch
            else:
                new_region += self.LETTER_TO_DIGIT.get(ch, ch)
        if not new_region.isdigit():
            return None
        return prefix + new_region

    def remove_noise(self, img):
        """
        Удаление шумов с помощью морфологических операций.

        Args:
            img: Входное бинаризированное изображение

        Returns:
            Очищенное от шумов изображение
        """
        # Получаем негатив изображения (инвертируем)
        negative = cv2.bitwise_not(img)

        # Создаем шаблон (структурирующий элемент) для морфологических операций
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

        # Применяем эрозию для удаления мелких шумов
        eroded = cv2.erode(negative, kernel, iterations=1)

        # Применяем дилатацию для восстановления размеров символов
        dilated = cv2.dilate(eroded, kernel, iterations=1)

        # Возвращаем к нормальному виду (инвертируем обратно)
        result = cv2.bitwise_not(dilated)

        sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        result = cv2.filter2D(result, -1, sharpen_kernel)

        return result

    def deskew_plate(self, plate):
        """
        Коррекция перспективы номерного знака.
        Находит 4 угла контура и выпрямляет через getPerspectiveTransform.
        """
        h, w = plate.shape[:2]
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return plate

        largest = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
        else:
            rect = cv2.minAreaRect(largest)
            pts = cv2.boxPoints(rect).astype(np.float32)

        # Сортируем: верх-лево, верх-право, низ-право, низ-лево
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).flatten()

        ordered = np.zeros((4, 2), dtype=np.float32)
        ordered[0] = pts[np.argmin(s)]   # верх-лево
        ordered[2] = pts[np.argmax(s)]   # низ-право
        ordered[1] = pts[np.argmin(d)]   # верх-право
        ordered[3] = pts[np.argmax(d)]   # низ-лево

        # Целевые точки: идеальный прямоугольник
        target_w = max(
            np.linalg.norm(ordered[0] - ordered[1]),
            np.linalg.norm(ordered[2] - ordered[3]),
        )
        target_h = max(
            np.linalg.norm(ordered[0] - ordered[3]),
            np.linalg.norm(ordered[1] - ordered[2]),
        )

        dst = np.array([
            [0, 0],
            [target_w - 1, 0],
            [target_w - 1, target_h - 1],
            [0, target_h - 1],
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(ordered, dst)
        warped = cv2.warpPerspective(plate, M, (int(target_w), int(target_h)))

        return warped

    def validate_russian_plate_number(self, text):
        if not text:
            return False, ""
        cleaned_text = re.sub(r"\s+", "", text.upper())
        cleaned_text = cleaned_text.translate(self.CYR_TO_LAT)
        pattern = r"^[ABEKMHOPCTYX]{1}\d{3}[ABEKMHOPCTYX]{2}\d{2,3}$"
        is_valid = bool(re.match(pattern, cleaned_text))
        return is_valid, cleaned_text

    def recognize(self, img, confidence_threshold=0.8):
        """
        Основной метод для распознавания номерных знаков на изображении.

        Args:
            img (str или numpy.array): Путь к изображению или массив изображения
            confidence_threshold (float): Порог уверенности для детекции

        Returns:
            tuple: (img, result, plate) - обработанное изображение, результат, изображение номера
        """
        if isinstance(img, str):
            img = cv2.imread(img)

        detections = self.model(img, verbose=False)[0]
        result = {}
        plate = None

        for detection in detections.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = detection
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

            if score > confidence_threshold:
                plate = img[y1:y2, x1:x2]
                plate = self.deskew_plate(plate)

                recognized_text = predict_plate(self.crnn_model, plate, self.idx_to_char)

                if recognized_text:
                    processed_text = self.postprocess_plate_text(recognized_text)
                    is_valid, cleaned_number = self.validate_russian_plate_number(processed_text)

                    queue_result = None
                    if is_valid:
                        cyr_number = cleaned_number.translate(self.LAT_TO_CYR)
                        queue_result = self.queue.add_value(cyr_number)
                        capture_message("info", f"Добавлен номер в очередь: {cyr_number}, queue_result={queue_result}")

                    if queue_result is not None:
                        result = queue_result
                        capture_message("info", f"Порог очереди достигнут. Результат: {result}")
                        return img, result, plate

        return img, result, plate

    def draw_russian_text(self, img, text, position, font_size=20, color=(0, 255, 0)):
        """
        Рисует русский текст на изображении с использованием PIL.

        Args:
            img: Изображение OpenCV
            text (str): Текст для отображения
            position (tuple): Позиция (x, y) для текста
            font_size (int): Размер шрифта
            color (tuple): Цвет текста в формате BGR

        Returns:
            Изображение с нарисованным текстом
        """
        # Конвертируем изображение из BGR (OpenCV) в RGB (PIL)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # Создаем объект для рисования
        draw = ImageDraw.Draw(pil_img)
        
        # Пробуем загрузить шрифт, иначе используем стандартный
        try:
            font_paths = [
                "arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
            font = None
            for font_path in font_paths:
                try:
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except Exception:
                    continue
            if font is None:
                font = ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()

        # Рисуем текст
        bgr_color = color[::-1]  # Конвертируем BGR в RGB
        draw.text(position, text, font=font, fill=bgr_color)

        # Конвертируем обратно в BGR
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        return img_bgr


if __name__ == "__main__":
    import os
    from libs import camstream
    from libs.loglib import capture_message

    # Находим все изображения в папке
    images = glob.glob("avatars/*.*")

    # Инициализируем распознаватель с обработкой ошибок
    try:
        recognizer = RussianPlateRecognizer("model/best.pt")
    except Exception as e:
        capture_message("error", f"Не удалось инициализировать распознаватель: {e}")
        exit(1)

    mode = input("Режим распознания (1 - фото, 2 - видеофайл, 3 - видеопоток): ")

    match mode:
        case "1":
            if not os.path.exists("rst"):
                os.mkdir("rst")

            for file in images:
                img, number, plate = recognizer.recognize(file)
                if not number:
                    capture_message("info", f"Изображение {file} обработано. Номер не распознан")
                    continue
                capture_message("info", f"Изображение {file} обработано. Номер: {number.get('value')}")
                cv2.imwrite(f"rst/{number.get('value')}.jpeg", img)

        case "2":
            from PIL import Image, ImageDraw, ImageFont
            import numpy as np

            VIDEO_FILE = "video2.mp4"
            OUTPUT_VIDEO = f"{VIDEO_FILE}_RES.mp4"
            cap = cv2.VideoCapture(VIDEO_FILE)
            capture_message("info", f"Видеофайл {VIDEO_FILE} загружен успешно")

            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            capture_message("info", f"Параметры видео: {width}x{height}, FPS: {fps}, Всего кадров: {total_frames}")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width // 2, height // 2))
            capture_message("info", f"Выходной файл: {OUTPUT_VIDEO}")

            frame_count = 0
            processed_count = 0
            last_result = {"value": "", "count": 0, "reason": ""}

            try:
                font_paths = [
                    "C:/Windows/Fonts/arial.ttf",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                    "arial.ttf",
                ]
                font = None
                for font_path in font_paths:
                    try:
                        font = ImageFont.truetype(font_path, 30)
                        break
                    except:
                        continue
                if font is None:
                    font = ImageFont.load_default()
            except:
                font = ImageFont.load_default()

            while True:
                ret, frame = cap.read()

                if not ret:
                    capture_message("info", "Конец видео")
                    break

                processed_frame, number, plate_img = recognizer.recognize(frame)

                if type(number) is dict and number.get("value"):
                    capture_message("debug", f"Результат: count={number.get('count')} | value={number.get('value')} | last_seen={number.get('last_seen')}")
                    if number.get("value") != last_result.get("value"):
                        last_result = number

                if last_result.get("value"):
                    text = f"last_plate: {last_result.get('value', '')} | count: {last_result.get('count', 0)} | reason: {last_result.get('reason', '')}"

                    img_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img_rgb)
                    draw = ImageDraw.Draw(pil_img)

                    text_color = (0, 255, 0)
                    bg_color = (0, 0, 0)

                    text_bbox = draw.textbbox((0, 0), text, font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_height = text_bbox[3] - text_bbox[1]

                    padding = 10
                    text_x = (width - text_width) // 2
                    text_y = padding

                    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
                    overlay_draw = ImageDraw.Draw(overlay)
                    overlay_draw.rectangle(
                        [
                            text_x - padding,
                            text_y,
                            text_x + text_width + padding,
                            text_y + text_height + padding * 2,
                        ],
                        fill=(0, 0, 0, 180),
                    )

                    pil_img = Image.alpha_composite(pil_img.convert("RGBA"), overlay)

                    draw = ImageDraw.Draw(pil_img)
                    draw.text(
                        (text_x, text_y + padding), text, font=font, fill=text_color
                    )

                    processed_frame = cv2.cvtColor(
                        np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR
                    )

                processed_frame = cv2.resize(
                    processed_frame,
                    (width // 2, height // 2),
                    interpolation=cv2.INTER_LINEAR,
                )

                out.write(processed_frame)
                cv2.imwrite(f"frames/{number}.jpg", processed_frame)
                cv2.imwrite(f"avatars/{number}.png", plate_img)

                cv2.imshow("Russian Plate Recognition", processed_frame)

                frame_count += 1
                if frame_count % 100 == 0:
                    capture_message("info", f"Обработано кадров: {frame_count}")

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            cap.release()
            out.release()
            cv2.destroyAllWindows()

            capture_message("info", f"Обработка завершена. Результат сохранен в: {OUTPUT_VIDEO}")
            capture_message("info", f"Всего обработано кадров: {frame_count}")

        case "3":
            import time

            CAM_URL = "rtsp://twl.su/cars"
            cap = camstream.VideoCapture(CAM_URL)

            while True:
                frame = cap.read()

                if frame is None:
                    capture_message("warning", "Пропуск кадра")
                    time.sleep(1)
                    continue

                img, number,plate  = recognizer.recognize(frame)

                cv2.imshow("Russian Plate Recognition", img)

                print(number["value"])
                
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
