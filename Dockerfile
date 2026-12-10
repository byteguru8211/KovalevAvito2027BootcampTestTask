FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY ranking/ ./ranking/
COPY run.py ./

ENV PYTHONUNBUFFERED=1 \
    AVITO_DATA_DIR=/data \
    AVITO_OUT_DIR=/out \
    AVITO_SUBMISSION_PATH=/out/submission.csv

VOLUME ["/data", "/out"]

ENTRYPOINT ["python", "run.py"]
