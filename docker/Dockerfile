# 태그는 Docker Hub에 실제 존재하는 이미지 사용
# https://hub.docker.com/r/pytorch/pytorch/tags?name=cuda12
FROM pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime

WORKDIR /research

RUN apt-get update && apt-get install -y --no-install-recommends \
    git vim && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
# PyTorch 이미지의 Python 3.12는 PEP 668(externally-managed) 적용 — 컨테이너 전용이므로 허용
RUN pip install --no-cache-dir --break-system-packages -r requirements-docker.txt

COPY . .

ENV PYTHONPATH=/research
ENV PYTHONUNBUFFERED=1
