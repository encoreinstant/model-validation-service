FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV FLASK_HOST=0.0.0.0
ENV FLASK_PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY validation_service.py .
COPY README_API.md .
COPY data ./data
COPY fonts ./fonts
RUN mkdir -p /app/validation_outputs

EXPOSE 8000

CMD ["python", "app.py"]
