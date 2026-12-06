# ДЗ1. Регрессия на Abalone

Модель предсказывает число колец на раковине морского ушка по полу, размерам и весу. Целевая колонка- `rings`. Данные берутся из открытой копии Abalone в Amazon S3. 

## Файлы

- `01_training.ipynb` — чтение из S3, подготовка признаков, обучение RF и метрики.
- `02_pipeline.ipynb` — предобработка и модель в одном Pipeline, сохранение, загрузка и проверка предсказаний.
- `data.py`, `train.py` — загрузка данных и обучение из консоли.
- `api.py` — FastAPI с ручкой `POST /predict`.
- `Dockerfile.train`, `Dockerfile.api`, `compose.yaml` — запуск обучения и API.

## Данные из S3

По умолчанию используется `s3://sagemaker-example-files-prod-us-east-1/datasets/tabular/uci_abalone/abalone.csv`. 


