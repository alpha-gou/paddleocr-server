# vl-router — 本地优先 + 远程溢出的 vLLM 路由代理
# 构建: docker build -t vl-router:latest ./vl-router
# 运行: 见 deploy.sh 的 VL_ROUTER 分支（host 网络 + 挂载 vl-router.yml）
FROM docker.m.daocloud.io/python:3.12-slim-bookworm

ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir "aiohttp>=3.9,<4" "pyyaml>=6"

COPY vl_router.py .

# 仅声明用途；实际监听地址/端口由 config.yml 的 server 段决定
EXPOSE 8119

HEALTHCHECK --interval=15s --timeout=3s --retries=3 --start-period=5s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8119/health', timeout=2).status==200 else 1)" || exit 1

CMD ["python", "vl_router.py"]
