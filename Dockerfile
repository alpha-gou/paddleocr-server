# PaddleOCR-VL Service Docker 镜像
# 使用国内镜像源加速构建
#
# 双目标构建（BUILD_TARGET）:
#   cpu (默认) - python:3.12-slim 基础镜像 + pip 安装 CPU 版 paddlepaddle（与旧版一致）
#   gpu        - 飞桨官方 GPU 基础镜像（内置 CUDA 12.6 运行时 + paddlepaddle-gpu），
#                跳过 CPU 版 paddle 安装；要求宿主机 NVIDIA 驱动 >= 560 且已装 nvidia-container-toolkit
#
# 构建命令:
#   docker build -t paddleocr-vl-service:cpu .                                  # CPU 版（现状）
#   docker build --build-arg BUILD_TARGET=gpu -t paddleocr-vl-service:gpu .       # GPU 版
#   # 如需其他 CUDA 变体（如驱动较老的机器用 cu118），覆盖 GPU_BASE_IMAGE:
#   docker build --build-arg BUILD_TARGET=gpu \
#     --build-arg GPU_BASE_IMAGE=ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddle:3.2.0-gpu-cuda11.8-cudnn8.9 \
#     -t paddleocr-vl-service:gpu-cu118 .

# ---------- 构建目标与基础镜像选择 ----------
ARG BUILD_TARGET=cpu
ARG CPU_BASE_IMAGE=docker.m.daocloud.io/python:3.12-slim-bookworm
ARG GPU_BASE_IMAGE=ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddle:3.2.0-gpu-cuda12.6-cudnn9.5

FROM ${CPU_BASE_IMAGE} AS base-cpu
FROM ${GPU_BASE_IMAGE} AS base-gpu

# 按 BUILD_TARGET 选择实际基础镜像
FROM base-${BUILD_TARGET} AS base

# 以下 ARG 需在 FROM 之后重新声明才能在构建步骤中使用
ARG BUILD_TARGET=cpu
ARG PADDLE_CPU_VERSION=3.2.0

LABEL maintainer="paddleocr-vl-service"
LABEL description="PaddleOCR-VL service with remote vLLM backend (CPU or GPU layout analysis)"

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

# 设置工作目录
WORKDIR /app

# 1. 换源和安装系统依赖
#    cpu 目标 (Debian bookworm): 换 USTC 源，与旧版一致
#    gpu 目标 (飞桨官方镜像, Ubuntu): 沿用镜像自带 apt 源（国内可达），不重写
#    libgl1-mesa-glx 在 Ubuntu 22.04+ 已由 libgl1 取代，GPU 分支改装 libgl1
RUN if [ "$BUILD_TARGET" = "cpu" ]; then \
        rm -f /etc/apt/sources.list.d/* && \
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
        && rm -rf /var/lib/apt/lists/* ; \
    else \
        apt-get update && \
        apt-get install -y --no-install-recommends \
            bash \
            ca-certificates \
            curl \
            libgl1 \
            libglib2.0-0 \
            libsm6 \
            libxext6 \
            libxrender-dev \
            libgomp1 \
            fonts-liberation \
            fonts-noto-cjk \
            poppler-utils \
        && rm -rf /var/lib/apt/lists/* ; \
    fi

# 2. 复制依赖文件并安装 Python 依赖
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# 3. 安装 PaddlePaddle
#    cpu 目标: 安装 CPU 版（国内源）
#    gpu 目标: 基础镜像已内置 paddlepaddle-gpu，跳过安装
#              （官方明确不允许 CPU 版与 GPU 版共存，绝不能在此 pip install paddlepaddle）
#              注意：构建期不能 `import paddle` 自检——libcuda.so.1 由宿主机驱动在
#              运行时经 nvidia-container-toolkit 注入，build 环境无 GPU 必然失败；
#              这里仅用 pip 元数据确认 GPU 版飞桨已内置
RUN if [ "$BUILD_TARGET" = "cpu" ]; then \
        pip install --no-cache-dir paddlepaddle==${PADDLE_CPU_VERSION} -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ ; \
    else \
        echo "GPU build: using paddlepaddle-gpu preinstalled in base image" && \
        pip list 2>/dev/null | grep -i "^paddlepaddle-gpu" ; \
    fi

# 4. 安装 paddleocr 及其文档解析依赖
#    （paddlex 对 paddlepaddle 无硬依赖，不会覆盖 GPU 版飞桨）
RUN pip install --no-cache-dir "paddleocr[doc-parser]"

# 5. poppler-data：Adobe CID 字符集 CMap 表（Adobe-GB1/CNS1/Japan1/Korea1，装后约 13MB）。
#    未内嵌 CID 中文字体（Adobe-GB1 编码，LaTeX/ctex 书稿常见）的 PDF 缺它会
#    整页中文静默渲染空白：任务正常 completed、日志无报错，仅结果缺中文
#    （2026-11-12 事故定案；fonts-noto-cjk 覆盖不了此类，CMap 解码先于字体替换）。
#    独立层置于 pip 重层之后：改顶部系统依赖层会使下方全部构建缓存失效。
RUN apt-get update && apt-get install -y --no-install-recommends poppler-data \
    && rm -rf /var/lib/apt/lists/*

# 6. 复制应用代码与监控看板页面
COPY main.py dashboard.html ./

# 7. 创建临时目录
RUN mkdir -p /tmp && chmod 777 /tmp

# 8. 暴露端口
EXPOSE 8080

# 9. 使用 tini 作为 init 进程（可选，用于正确处理信号）
# RUN apt-get update && apt-get install -y tini && rm -rf /var/lib/apt/lists/*
# ENTRYPOINT ["tini", "--"]

# 10. 启动命令
CMD ["python", "main.py"]
