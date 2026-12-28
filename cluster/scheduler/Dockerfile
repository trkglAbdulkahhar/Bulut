FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app

# Lightweight CPU-only PyTorch for fast, portable Docker builds across Windows/Mac/Linux
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY cluster/scheduler/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY sim ./sim
COPY cluster/__init__.py ./cluster/__init__.py
COPY cluster/scheduler ./cluster/scheduler
COPY dashboard ./dashboard
COPY results ./results

EXPOSE 8000
CMD ["uvicorn", "cluster.scheduler.app:app", "--host", "0.0.0.0", "--port", "8000"]
