# Flask API для генерации отчётов валидации

Сервис поднимает два HTTP-эндпоинта:

- `GET /reports/summary` — формирует и возвращает общий отчёт по всем парам `sensorN + forecastN`
- `GET /reports/<report_number>` — формирует и возвращает одиночный отчёт для конкретной пары, например `report1`

## Структура входных файлов

Сервис читает файлы автоматически из папки `data`:

- `sensor1_data_1day.xlsx`
- `sensor2_data_1day.xlsx`
- `sensor3_data_1day.xlsx`
- `mock_model_forecast1_1day.xlsx`
- `mock_model_forecast2_1day.xlsx`
- `mock_model_forecast3_1day.xlsx`
- `source_data_demo.xlsx`

Шрифты для PDF берутся из папки `fonts`.

Правило сопоставления:

- `sensor1_data_1day.xlsx` <-> `mock_model_forecast1_1day.xlsx` -> `report1`
- `sensor2_data_1day.xlsx` <-> `mock_model_forecast2_1day.xlsx` -> `report2`
- `sensor3_data_1day.xlsx` <-> `mock_model_forecast3_1day.xlsx` -> `report3`

и так далее для любого количества файлов.

## Что формируется

- Для каждой пары создаётся одиночный PDF-отчёт в `validation_outputs\reportN\validation_report.pdf`
- Дополнительно создаётся общий PDF-отчёт в `validation_outputs\validation_report.pdf`
- Общая итоговая оценка модели считается как среднее арифметическое `ModelScore` по всем одиночным отчётам

## Запуск

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

После запуска API будет доступно на `http://127.0.0.1:8000`.

## Запуск в Docker

Сборка образа:

```powershell
docker build -t h2s-validation-api .
```

Запуск контейнера:

```powershell
docker run --rm -p 8000:8000 `
  -v "${PWD}\data:/app/data" `
  -v "${PWD}\validation_outputs:/app/validation_outputs" `
  h2s-validation-api
```

Или через Docker Compose:

```powershell
docker compose up --build
```

После запуска контейнера API также будет доступно на `http://127.0.0.1:8000`.

## Примеры запросов

Общий отчёт:

```powershell
curl.exe "http://127.0.0.1:8000/reports/summary" `
  --output validation_outputs\validation_report.pdf
```

Одиночный отчёт `report1`:

```powershell
curl.exe "http://127.0.0.1:8000/reports/1" `
  --output validation_outputs\report1\validation_report.pdf
```

Одиночный отчёт `report2`:

```powershell
curl.exe "http://127.0.0.1:8000/reports/2" `
  --output validation_outputs\report2\validation_report.pdf
```

## Что делает сервис

- автоматически находит пары файлов `sensorN` и `forecastN`;
- для каждой пары считает показатели по методике;
- строит графики;
- формирует одиночные PDF-отчёты;
- формирует общий PDF-отчёт с краткой выжимкой по каждому одиночному отчёту;
- считает общий `ModelScore` как среднее по всем одиночным отчётам.
