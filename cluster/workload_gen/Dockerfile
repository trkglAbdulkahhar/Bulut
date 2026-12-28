FROM python:3.11-slim

WORKDIR /app
COPY cluster/workload_gen/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY cluster/workload_gen/generator.py ./generator.py

CMD ["python", "-u", "generator.py"]
