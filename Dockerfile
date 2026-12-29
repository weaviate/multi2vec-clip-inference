FROM python:3.13-slim

WORKDIR /app

RUN apt-get update
RUN pip install --no-cache-dir --upgrade pip setuptools

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

ARG TEXT_MODEL_NAME
ARG CLIP_MODEL_NAME
ARG CLIP_MODEL_TYPE
ARG OPEN_CLIP_MODEL_NAME
ARG OPEN_CLIP_PRETRAINED
ARG SIGLIP_MODEL_NAME
ARG COLPALI_ENGINE_MODEL_NAME
ARG QWEN_ENGINE_MODEL_NAME
ARG EMBEDDING_GEMMA_MODEL_NAME
COPY qwen3_vl_embedding.py .
COPY model_dir.py .
COPY download.py .
RUN ./download.py

COPY . .

ENTRYPOINT ["/bin/sh", "-c"]
CMD ["uvicorn app:app --host 0.0.0.0 --port 8080"]
