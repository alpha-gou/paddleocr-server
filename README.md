# PaddleOCR-VL CPU Service

> 基于 PaddleOCR-VL 的文档解析服务，专为 **CPU 机器 + 远程 PPU/NVIDIA GPU vLLM 后端** 的混合部署场景设计。

## 📖 项目简介

本项目是一个生产级文档解析服务，将 PDF / 图片中的文字、表格、公式、图表等元素识别并转换为结构化 Markdown 输出。

**核心设计理念**：版面分析在 CPU 上完成，VLM 推理卸载到远程 GPU/PPU 机器上的 vLLM 服务，通过 HTTP 协议串联两阶段流水线。

### 适用场景

- GPU 机器为 **阿里 PPU** 等非 NVIDIA 硬件，无法运行官方 HPS（基于 Triton + CUDA）方案
- 已有 vLLM 部署的 PaddleOCR-VL-0.9B 模型服务
- 需要在 CPU 机器上对外提供统一的文档解析 API
- 希望服务化部署，支持异步任务、并发控制、健康检查

### 功能特性

- ✅ PDF 多页自动解析
- ✅ 图片文档解析（JPG / PNG / BMP / TIFF）
- ✅ 异步任务队列，非阻塞处理
- ✅ 并发控制，防止 CPU 过载
- ✅ 健康检查端点，便于容器编排
- ✅ Docker 化部署，开箱即用
- ✅ 结构化输出（Markdown + JSON）

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                        客户端 / 业务系统                            │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ HTTP POST /parse
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    CPU 机器 (本项目部署位置)                         │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                    FastAPI 服务 (:8080)                       │  │
│  │  ┌──────────┐  ┌──────────────┐  ┌────────────────────────┐  │  │
│  │  │ /parse   │  │ /status/{id} │  │ /health                │  │  │
│  │  └────┬─────┘  └──────────────┘  └────────────────────────┘  │  │
│  │       │                                                         │  │
│  │       ▼                                                         │  │
│  │  ┌─────────────────────────────────────────────────────────┐    │  │
│  │  │          任务管理器 (异步 + 信号量并发控制)              │    │  │
│  │  └────────────────────────────┬────────────────────────────┘    │  │
│  │                               │                                  │  │
│  │                               ▼                                  │  │
│  │  ┌─────────────────────────────────────────────────────────┐    │  │
│  │  │      PaddlePaddle (CPU) 版面分析                        │    │  │
│  │  │      ├── PP-DocLayoutV2 布局检测                        │    │  │
│  │  │      ├── 子图裁剪 & 排序                                │    │  │
│  │  │      └── 结果合并 & 后处理                              │    │  │
│  │  └────────────────────────────┬────────────────────────────┘    │  │
│  └───────────────────────────────┼─────────────────────────────────┘  │
└───────────────────────────────────┼─────────────────────────────────┘
                                   │ HTTP POST /v1/chat/completions
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   GPU/PPU 机器 (远程 vLLM 服务)                     │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │              vLLM Server (:8118)                              │  │
│  │  ┌─────────────────────────────────────────────────────────┐   │  │
│  │  │           PaddleOCR-VL-0.9B (VLM 推理)                 │   │  │
│  │  │  文字识别 / 表格解析 / 公式识别 / 图表理解               │   │  │
│  │  └─────────────────────────────────────────────────────────┘   │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### 数据流

1. 客户端上传 PDF/图片到 CPU 机器的 `/parse` 端点
2. FastAPI 生成 `task_id`，将任务加入后台队列，立即返回 `task_id`
3. 工作协程获取任务，将 PDF 转为多张图片（每页一张）
4. PaddlePaddle (CPU) 对每张图片做版面分析（PP-DocLayout），检测文字块、表格、公式区域
5. 每个检测到的区域裁剪后，通过 HTTP 发送到远程 vLLM 服务的 PaddleOCR-VL-0.9B 进行识别
6. 所有区域的识别结果合并，生成结构化 Markdown / JSON
7. 客户端通过 `/status/{task_id}` 轮询获取结果

## 📁 项目结构

```
paddleocr-vl-service/
├── main.py              # FastAPI 主程序（API 端点 + 任务调度 + 文档处理）
├── requirements.txt     # Python 依赖清单
├── Dockerfile           # Docker 镜像构建文件
├── .env                 # 环境变量配置（需自行创建）
├── .env.example         # 环境变量模板
├── docker-compose.yml   # Docker Compose 编排文件（可选）
├── nginx.conf           # Nginx 反向代理配置（可选）
└── README.md            # 本文件
```

## 🚀 快速开始

### 前置条件

| 组件 | 要求 |
|------|------|
| CPU 机器 | x86_64, 4+ 核心, 8GB+ RAM |
| 远程 GPU/PPU 机器 | 已部署 PaddleOCR-VL-0.9B vLLM 服务，端口 8118 可达 |
| Docker | 20.10+ |
| 网络 | CPU 机器能访问 GPU 机器的 8118 端口 |

### 方式一：Docker 部署（推荐）

```bash
# 1. 克隆项目
git clone <your-repo-url> paddleocr-vl-service
cd paddleocr-vl-service

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 vLLM 服务地址
vim .env

# 3. 构建并启动
docker build -t paddleocr-vl-service .
docker run -d --name ocr-service \
  --restart unless-stopped \
  --env-file .env \
  -p 8080:8080 \
  paddleocr-vl-service

# 4. 验证
curl http://localhost:8080/health
```

### 方式二：本地 Python 部署

```bash
# 1. 创建虚拟环境
python3.10 -m venv .venv
source .venv/bin/activate

# 2. 安装 CPU 版 PaddlePaddle
pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/

# 3. 安装项目依赖
pip install -r requirements.txt

# 4. 安装 paddleocr
pip install "paddleocr[doc-parser]"

# 5. 配置环境变量
cp .env.example .env
# 编辑 .env 填入实际配置

# 6. 启动服务
export $(cat .env | xargs)
python main.py
```

## ⚙️ 配置说明

### 环境变量

**所有配置统一在 `.env` 文件中修改**，`docker-compose.yml` 会自动读取。

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `VL_REC_SERVER_URL` | `http://127.0.0.1:8118/v1` | 远程 vLLM 服务地址，需指向 PaddleOCR-VL-0.9B 的 OpenAI 兼容接口 |
| `VL_REC_API_KEY` | _(未设置)_ | vLLM 服务的 API Key（如果启用了 token 鉴权） |
| `MAX_CONCURRENT_TASKS` | `2` | 最大并发处理任务数，建议设为 CPU 物理核数的一半 |
| `PORT` | `8080` | 服务监听端口 |
| `REDIS_URL` | _(未设置)_ | Redis 连接地址，设置后任务状态持久化到 Redis；不设置则使用内存存储 |
| `CPU_LIMIT` | `4.0` | Docker CPU 资源限制（核心数） |
| `MEMORY_LIMIT` | `8G` | Docker 内存资源限制 |
| `OMP_NUM_THREADS` | `4` | PaddlePaddle OpenMP 线程数，建议设为 CPU 物理核数 |
| `PDF_RENDER_DPI` | `150` | PDF 渲染 DPI（150=平衡，200=高质量，100=快速） |
| `IMAGE_STORAGE_DIR` | `/app/storage/images` | 图片存储目录（容器内路径） |
| `IMAGE_TTL_SECONDS` | `3600` | 图片保留时间（秒），超时后自动清理 |

### 配置步骤

```bash
# 1. 复制配置模板
cp .env.example .env

# 2. 编辑配置文件，修改为你自己的配置
vim .env

# 3. 必须修改的核心配置：
#    - VL_REC_SERVER_URL: 你的 vLLM 服务地址
#    - VL_REC_API_KEY: vLLM 的 API Key（如果启用了鉴权）
#    - PORT: 服务端口
```

## 📡 API 文档

### 1. 上传文档解析

`POST /parse`

**请求**：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` | File | ✅ | 待解析文档，支持 `.pdf` / `.jpg` / `.jpeg` / `.png` / `.bmp` / `.tiff` |

**响应**：

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "message": "Document queued for processing."
}
```

**示例**：

```bash
curl -X POST http://localhost:8080/parse \
  -F "file=@./test.pdf"
```

---

### 2. 查询任务状态

`GET /status/{task_id}`

**路径参数**：

| 参数 | 说明 |
|------|------|
| `task_id` | 由 `/parse` 返回的 UUID |

**响应（处理中）**：

```json
{
  "status": "processing",
  "result": null,
  "error": null,
  "updated_at": "2025-01-15T10:30:00.000Z"
}
```

**响应（完成）**：

```json
{
  "status": "completed",
  "result": {
    "pages": [
      {
        "page": 1,
        "elements": [
          {
            "markdown": "## 标题\n\n正文内容...",
            "json": { "type": "text", "bbox": [...], ... }
          }
        ]
      }
    ]
  },
  "error": null,
  "updated_at": "2025-01-15T10:30:05.000Z"
}
```

**响应（失败）**：

```json
{
  "status": "failed",
  "result": null,
  "error": "详细错误信息...",
  "updated_at": "2025-01-15T10:30:02.000Z"
}
```

**示例**：

```bash
curl http://localhost:8080/status/550e8400-e29b-41d4-a716-446655440000
```

---

### 3. 健康检查

`GET /health`

**响应**：

```json
{
  "status": "healthy",
  "vllm_server_reachable": true,
  "concurrent_tasks": 4,
  "active_tasks": 1
}
```

**状态码说明**：

| `status` | 含义 |
|----------|------|
| `healthy` | 服务正常，vLLM 可达 |
| `degraded` | 服务运行中，但 vLLM 不可达 |

---

### 4. 下载文件

`GET /download/{task_id}/{filename}`

下载 OCR 处理过程中生成的文件。

**支持的文件类型**：

| 文件名 | 说明 |
|--------|------|
| `result.zip` | **完整打包下载**（包含 markdown、json、所有图片） |
| `img_in_image_box_xxx.jpg` | 单个检测到的图像区域 |

**路径参数**：

| 参数 | 说明 |
|------|------|
| `task_id` | 任务 ID（由 `/parse` 返回） |
| `filename` | 文件名（图片名或 `result.zip`） |

#### 4.1 下载 ZIP 包（推荐）

ZIP 包包含所有内容，解压后 markdown 可直接引用图片：

```bash
# 下载完整结果包
curl -o result.zip http://localhost:8080/download/{task_id}/result.zip

# 解压
unzip result.zip -d ocr_result

# 目录结构：
# ocr_result/
# ├── result.md      # 合并的 markdown 文档
# ├── result.json    # 结构化 JSON 数据
# └── imgs/          # 所有检测到的图片
#     ├── img_in_image_box_001.jpg
#     ├── img_in_image_box_002.jpg
#     └── ...
```

**Markdown 中使用相对路径引用图片**：
```markdown
<div style="text-align: center;">
<img src="imgs/img_in_image_box_001.jpg" alt="Image" width="50%" />
</div>
```

#### 4.2 下载单个图片

```bash
# 假设 markdown 中包含：<img src="/download/abc123/img_in_image_box_001.jpg" />
# 下载该图片：
curl -O http://localhost:8080/download/abc123/img_in_image_box_001.jpg
```

**注意**：文件默认保留 1 小时（`IMAGE_TTL_SECONDS=3600`），超时后自动清理。

### 文件存储说明

| 特性 | 说明 |
|------|------|
| **存储位置** | Docker 卷 `image-storage`（容器重启后保留） |
| **保留时间** | 默认 1 小时，可通过 `IMAGE_TTL_SECONDS` 调整 |
| **自动清理** | 后台任务每 30 分钟检查一次，删除过期文件 |
| **ZIP 包内容** | `result.md` + `result.json` + `imgs/` 目录 |
| **图片引用** | ZIP 内使用相对路径，解压后 markdown 可直接显示图片 |

---

### 任务状态机

```
queued → processing → completed
                    → failed
```

| 状态 | 说明 |
|------|------|
| `queued` | 任务已接收，等待空闲工作协程 |
| `processing` | 正在处理中（版面分析 + VLM 推理） |
| `completed` | 处理完成，结果可从 `result` 字段获取 |
| `failed` | 处理失败，错误详情在 `error` 字段 |

## 🔧 运维指南

### Docker Compose 部署（推荐生产使用）

创建 `docker-compose.yml`：

```yaml
version: "3.9"

services:
  ocr-service:
    build: .
    container_name: paddleocr-vl-cpu
    restart: unless-stopped
    ports:
      - "8080:8080"
    env_file:
      - .env
    deploy:
      resources:
        limits:
          cpus: "4.0"
          memory: 8G
        reservations:
          cpus: "2.0"
          memory: 4G
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 60s

  # 可选：Redis 用于任务持久化
  redis:
    image: redis:7-alpine
    container_name: ocr-redis
    restart: unless-stopped
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data

volumes:
  redis-data:
```

启动：

```bash
docker compose up -d
docker compose logs -f ocr-service
```

### Nginx 反向代理配置

创建 `nginx.conf`：

```nginx
upstream ocr_backend {
    server 127.0.0.1:8080;
    # 如需多实例负载均衡：
    # server 127.0.0.1:8081;
    # server 127.0.0.1:8082;
}

# 限制请求体大小（文档可能较大）
client_max_body_size 50m;

server {
    listen 80;
    server_name ocr.yourdomain.com;

    # 反向代理到 FastAPI
    location / {
        proxy_pass http://ocr_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 长轮询超时设置
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }

    # 健康检查直接透传
    location /health {
        proxy_pass http://ocr_backend;
        access_log off;
    }
}
```

### 日志查看

```bash
# Docker 日志
docker logs -f ocr-service

# 容器内日志
docker exec -it ocr-service tail -f /app/logs/app.log
```

### 监控建议

| 指标 | 监控方式 | 告警阈值建议 |
|------|----------|-------------|
| 服务存活 | `/health` 端点 | 连续 3 次 5xx 告警 |
| vLLM 可达性 | `/health` 中 `vllm_server_reachable` | 变为 `false` 立即告警 |
| CPU 使用率 | Docker stats / Prometheus | 持续 > 90% 超过 5 分钟 |
| 内存使用率 | Docker stats / Prometheus | 超过 80% 告警 |
| 任务队列积压 | 自定义指标（待扩展） | 排队超过 20 个任务告警 |
| 任务处理耗时 | 日志分析 | 单任务超过 5 分钟告警 |

### 常见问题排查

#### Q1: 任务一直停留在 `queued` 状态

**可能原因**：所有工作协程都在忙，新任务排队等待。

**解决**：
- 检查 `MAX_CONCURRENT_TASKS` 是否过小
- 检查是否有任务卡死（查看日志）
- 适当增大并发数或增加 CPU 核心数

#### Q2: 任务失败，错误为 "Connection refused" 或 vLLM 不可达

**可能原因**：CPU 机器无法连接到 PPU/GPU 机器的 vLLM 服务。

**排查步骤**：
```bash
# 在 CPU 机器上测试连通性
curl http://<PPU机器IP>:8118/health

# 检查防火墙/安全组
telnet <PPU机器IP> 8118

# 检查 .env 中的 VL_REC_SERVER_URL 是否正确
```

#### Q3: PDF 解析结果为空或部分缺失

**可能原因**：PDF 页面分辨率不足，或版面分析模型未正确加载。

**解决**：
- 提高 `pdf_page_to_image` 中的 `dpi` 参数（默认 150，可尝试 200-300）
- 检查日志中是否有模型下载失败的信息
- 确认 PDF 不是扫描件且文字可提取

#### Q4: 内存持续增长

**可能原因**：任务结果缓存未清理，或 PaddlePaddle 内存未释放。

**解决**：
- 定期重启容器（`docker restart ocr-service`）
- 后续可接入 Redis TTL 自动过期
- 限制上传文件大小

#### Q5: PP-DocLayout 模型首次运行下载很慢

**解决**：
- 手动预下载模型到本地，挂载到容器
- 配置国内镜像源加速下载

### 性能调优

| 调优项 | 建议 |
|--------|------|
| `MAX_CONCURRENT_TASKS` | CPU 物理核数 / 2，避免过度竞争 |
| PDF 渲染 DPI | 150 为平衡点，高质量需求可提至 200，但更慢 |
| PaddlePaddle 线程数 | 设置 `OMP_NUM_THREADS` 等于物理核数 |
| vLLM `max-model-len` | 根据文档复杂度调整，避免截断 |
| vLLM `gpu-memory-utilization` | 设为 0.85~0.95，留出余量给 KV cache |

在 Docker 中设置 PaddlePaddle 线程数：

```yaml
# docker-compose.yml 中添加环境变量
environment:
  - OMP_NUM_THREADS=4
  - MKL_NUM_THREADS=4
```

## 🔌 扩展指南

### 接入 Redis 持久化任务状态

当前使用内存字典存储任务状态，重启后丢失。接入 Redis 只需修改 `main.py` 中的任务管理部分：

```python
import redis.asyncio as redis

redis_client = None

@app.on_event("startup")
async def startup():
    global redis_client
    if REDIS_URL:
        redis_client = redis.from_url(REDIS_URL, decode_responses=True)

async def get_task(task_id: str):
    if redis_client:
        data = await redis_client.get(f"task:{task_id}")
        return json.loads(data) if data else None
    # ... 内存回退逻辑

async def set_task(task_id: str, status: str, result=None, error=None):
    data = {"status": status, "result": result, "error": error, ...}
    if redis_client:
        await redis_client.setex(f"task:{task_id}", 3600, json.dumps(data))
    # ... 内存回退逻辑
```

### 添加 WebSocket 实时推送

替代轮询模式，任务完成时主动推送：

```python
from fastapi import WebSocket

@app.websocket("/ws/{task_id}")
async def websocket_endpoint(websocket: WebSocket, task_id: str):
    await websocket.accept()
    while True:
        task = await get_task(task_id)
        if task and task["status"] in ("completed", "failed"):
            await websocket.send_json(task)
            break
        await asyncio.sleep(2)
    await websocket.close()
```

### 添加鉴权中间件

```python
from fastapi.security import APIKeyHeader
from fastapi import Depends, Header

API_KEY = os.getenv("API_KEY", "your-secret-key")
api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")

@app.post("/parse", dependencies=[Depends(verify_api_key)])
async def parse_document(...):
    ...
```

### 添加文件上传限流

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/parse")
@limiter.limit("10/minute")  # 每 IP 每分钟 10 次
async def parse_document(request: Request, ...):
    ...
```

## 📄 License

本项目基于 PaddleOCR 构建，遵循 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。

PaddleOCR 相关模型权重请参考 [PaddleOCR 官方 License](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)。

## 🙏 致谢

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — 提供完整的 OCR 文档解析流水线
- [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) — 提供 CPU 推理框架
- [vLLM](https://github.com/vllm-project/vllm) — 提供高性能 VLM 推理服务

## 📞 支持

- 项目 Issues: `<your-repo-url>/issues`
- PaddleOCR 官方文档: https://www.paddleocr.ai/
- PaddleOCR-VL 文档: https://www.paddleocr.ai/latest/version3.x/pipeline_usage/PaddleOCR-VL.html
