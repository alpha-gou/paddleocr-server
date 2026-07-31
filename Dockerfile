# PaddleOCR-VL Service Docker 镜像
# 使用国内镜像源加速构建

FROM docker.m.daocloud.io/python:3.12-slim-bookworm

LABEL maintainer="paddleocr-vl-service"
LABEL description="PaddleOCR-VL CPU service with remote vLLM backend"

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

# 设置工作目录
WORKDIR /app

# 1. 换源和安装系统依赖
RUN rm -f /etc/apt/sources.list.d/* && \
    echo "deb http://mirrors.ustc.edu.cn/debian/ bookworm main contrib non-free non-free-firmware" > /etc/apt/sources.list && \
    echo "deb http://mirrors.ustc.edu.cn/debian-security/ bookworm-security main contrib non-free non-free-firmware" >> /etc/apt/sources.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        libgomp1 \
        fonts-liberation \
        fonts-noto-cjk \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# 2. 复制依赖文件并安装 Python 依赖
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# 3. 安装 CPU 版 PaddlePaddle
RUN pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/

# 4. 安装 paddleocr 及其文档解析依赖
RUN pip install --no-cache-dir "paddleocr[doc-parser]"

# 5. 复制应用代码
COPY main.py .

# 6. 创建临时目录
RUN mkdir -p /tmp && chmod 777 /tmp

# 7. 暴露端口
EXPOSE 8080

# 8. 使用 tini 作为 init 进程（可选，用于正确处理信号）
# RUN apt-get update && apt-get install -y tini && rm -rf /var/lib/apt/lists/*
# ENTRYPOINT ["tini", "--"]

# 9. 启动命令
CMD ["python", "main.py"]
