FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py manage.py migration.sql ./
COPY src/ src/
RUN useradd -m vaidh
USER vaidh
ENV OMP_THREAD_LIMIT=1 PYTHONUNBUFFERED=1
CMD ["sh","-c","exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --no-access-log --limit-concurrency 8"]
