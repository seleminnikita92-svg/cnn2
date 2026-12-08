# Определитель типа аудитории вуза (Лабораторная работа 3)

Веб-сервис на **FastAPI + ONNX Runtime**, который по фотографии кабинета определяет его тип:
- `classroom` — **Обычная учебная аудитория**
- `computer_room` — **Компьютерный класс**

Практическая польза: автоматическая паспортизация аудиторного фонда вуза и разметка фото для карты кампуса / распределения лабораторных занятий.

## 1. Структура проекта

```text
rooms_cnn/
├── dataset/
│   ├── train/ (70 classroom, 70 computer_room)
│   ├── val/   (15 classroom, 15 computer_room)
│   └── test/  (15 classroom, 15 computer_room)
├── user_photos/                # реальные фото аудиторий вуза (не участвуют в обучении)
├── templates/
│   └── rooms_index.html        # минималистичный тёмный веб-интерфейс
├── train_rooms.py              # обучение MobileNetV2 (Keras), экспорт ONNX и сверка
├── app_rooms.py                # веб-сервис на FastAPI + ONNX Runtime (без TensorFlow)
├── model.keras                 # модель Keras (9.21 МиБ)
├── model.onnx                  # модель ONNX для сервера (8.51 МиБ)
├── classes.json                # порядок классов: ["classroom", "computer_room"]
├── requirements.txt            # зависимости для обучения и экспорта (Python 3.11)
├── requirements-server.txt     # лёгкие зависимости для сервера/Docker
└── Dockerfile                  # Docker-образ без TensorFlow
```

## 2. Датасет и модель

* **Датасет:** 200 уникальных фотографий помещений из бенчмарка **SUN397** (`classroom` и `computer room`, по 100 на класс). Каждое фото относится к отдельному помещению, поэтому утечка данных между `train`, `val` и `test` исключена.
* **Модель:** Transfer Learning на базе лёгкой свёрточной сети **MobileNetV2** (`160×160`, замороженный свёрточный экстрактор + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(2, softmax)`). На 140 фото простая CNN с нуля даёт ~55% на тесте, а предобученный экстрактор `MobileNetV2` уверенно распознаёт мониторы и парты.
* **Метрики:** `val_accuracy = 93.3%` (`val_loss = 0.221`, лучшая 14-я эпоха по `EarlyStopping`), **`test_accuracy = 86.7%`**.
* **Сверка Keras vs ONNX Runtime:** `max_diff = 1.37e-06`.

## 3. Запуск локально

```powershell
# Обучение и экспорт в ONNX (при необходимости)
.\.venv\Scripts\python.exe train_rooms.py

# Запуск веб-сервиса (использует model.onnx, без TensorFlow)
.\.venv\Scripts\python.exe app_rooms.py
```

Открыть в браузере: http://127.0.0.1:8000

## 4. Запуск в Docker (на ПК или VPS)

```bash
docker build -t rooms-classifier .
docker run -d --name rooms-classifier -p 8000:8000 --restart unless-stopped rooms-classifier
```

После запуска сервис доступен по адресу `http://<IP-сервера>:8000`.
