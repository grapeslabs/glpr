import queue
import threading
import time
from collections import Counter
from datetime import datetime


class Queue:
    def __init__(self, queue_size=10, threshold=None):
        """
        Инициализация анализатора паттернов

        Args:
            queue_size: максимальный размер очереди
            threshold: порог срабатывания для одного значения
        """
        self.queue = queue.Queue(maxsize=queue_size)
        self.queue_size = queue_size
        self.threshold = threshold if threshold is not None else queue_size
        self.lock = threading.Lock()
        self.max_age_seconds = 10

    def add_value(self, value, timestamp=None):
        """
        Добавление значения в очередь с временной меткой

        Args:
            value: значение для добавления
            timestamp: временная метка

        Returns:
            Словарь с результатом или None
        """
        if timestamp is None:
            timestamp = datetime.now()
        else:
            if isinstance(timestamp, str):
                try:
                    timestamp = datetime.strptime(timestamp, "%d.%m.%y-%H.%M.%S")
                except ValueError:
                    timestamp = datetime.now()

        entry = (value, timestamp)

        try:
            self.queue.put(entry)
        except queue.Full:
            # Если очередь полная, вызываем анализ
            return self._analyze_queue()

        # После добавления проверяем условия
        return self._analyze_queue()

    def _analyze_queue(self):
        """
        Анализирует содержимое очереди и возвращает наиболее частое значение
        Сначала проверяет достижение порога threshold, потом самое частое значение
        """
        # Создаем копию очереди для анализа
        temp_list = []
        temp_queue = queue.Queue()

        # Копируем все элементы
        while not self.queue.empty():
            try:
                item = self.queue.get_nowait()
                temp_list.append(item)
                temp_queue.put(item)
            except queue.Empty:
                break

        # Восстанавливаем очередь (но она будет очищена после возврата результата)
        while not temp_queue.empty():
            try:
                self.queue.put_nowait(temp_queue.get_nowait())
            except (queue.Empty, queue.Full):
                break

        if not temp_list:
            return None

        values = [item[0] for item in temp_list]
        value_counts = Counter(values)

        # Проверяем каждое значение на достижение порога
        for value, count in value_counts.items():
            if count >= self.threshold:
                # Нашли значение, достигшее порога
                timestamps = [item[1] for item in temp_list if item[0] == value]
                result = {
                    "value": value,
                    "count": count,
                    "total": len(temp_list),
                    "percentage": (count / len(temp_list)) * 100,
                    "timestamps": timestamps,
                    "first_seen": (
                        min(timestamps).strftime("%Y-%m-%d %H:%M:%S")
                        if timestamps
                        else None
                    ),
                    "last_seen": (
                        max(timestamps).strftime("%Y-%m-%d %H:%M:%S")
                        if timestamps
                        else None
                    ),
                    "reason": "threshold_reached",
                }

                # Очищаем очередь
                self._clear_queue()
                return result

        if len(temp_list) == self.queue_size:
            # Находим наиболее частое значение
            most_common = value_counts.most_common(1)
            if most_common:
                most_value, count = most_common[0]
                timestamps = [item[1] for item in temp_list if item[0] == most_value]
                result = {
                    "value": most_value,
                    "count": count,
                    "total": len(temp_list),
                    "percentage": (count / len(temp_list)) * 100,
                    "timestamps": timestamps,
                    "first_seen": min(timestamps).strftime("%Y-%m-%d %H:%M:%S") if timestamps else None,
                    "last_seen": max(timestamps).strftime("%Y-%m-%d %H:%M:%S") if timestamps else None,
                    "reason": "queue_full",
                }

                # Очищаем очередь
                self._clear_queue()
                return result

        return None

    def _remove_expired_entries(self):
        """Удаляет устаревшие элементы из очереди"""
        current_time = datetime.now()
        new_items = []

        # Извлекаем все элементы
        while not self.queue.empty():
            try:
                value, timestamp = self.queue.get_nowait()

                if isinstance(timestamp, str):
                    try:
                        timestamp = datetime.strptime(timestamp, "%d.%m.%y-%H.%M.%S")
                    except ValueError:
                        new_items.append((value, timestamp))
                        continue

                # Проверяем возраст
                age = (current_time - timestamp).total_seconds()
                if age <= self.max_age_seconds:
                    new_items.append((value, timestamp))
            except queue.Empty:
                break

        # Возвращаем актуальные элементы
        for item in new_items:
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                break

    def _clear_queue(self):
        """Очистка очереди"""
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
