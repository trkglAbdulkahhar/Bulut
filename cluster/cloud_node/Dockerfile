FROM python:3.11-slim

WORKDIR /app
COPY cluster/cloud_node/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY cluster/cloud_node/app.py ./app.py

EXPOSE 8004
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8004}"]
