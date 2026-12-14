# PaddleOCR-VL Service

> 基于 PaddleOCR-VL 的生产级文档解析服务。支持纯 CPU + 远程 vLLM 分离部署，以及 **本机 GPU 版面分析 + 本地 vLLM 优先 / 远程 vLLM 分流（vl-router）** 的混合部署（当前生产形态）。

## 📖 项目简介

本项目是一个生产级文档解析服务，将 PDF / 图片中的文字、表格、公式、图表等元素识别并转换为结构化 Markdown 输出。

**核心设计理念**：版面分析在本地完成（默认 CPU，可选本机 NVIDIA GPU 加速），VLM 推理通过 HTTP 送 vLLM 服务——可纯远程、纯本地，或经 **vl-router** 本地优先 + 远程按份额分流（生产模式：fixed 30% 远程，AIMD 窗口自适应，远程故障自动回落本地）。

### 适用场景

- GPU 机器为 **阿里 PPU** 等非 NVIDIA 硬件，无法运行官方 HPS（基于 Triton + CUDA）方案
- 已有 vLLM 部署的 PaddleOCR-VL 模型服务
- 需要在 CPU 机器上对外提供统一的文档解析 API
- 希望服务化部署，支持异步任务、并发控制、健康检查

### 功能特性

- ✅ PDF 多页自动解析（**分级流水线 + 字节预算闸**：库存在渲染前按内存预算统一控制，与文档页数无关，百页大文档不会 OOM）
- ✅ 图片文档解析（JPG / PNG / BMP / TIFF）
- ✅ 版面分析设备可选：默认 CPU；本机有 NVIDIA GPU 时可构建 GPU 版镜像加速（`LAYOUT_DEVICE`，见「运维指南 → GPU 部署」）
- ✅ VLM 推理位置可选：远程 vLLM 服务；本机 GPU CC ≥ 8.0 时一键起本地 vLLM + 常驻 vl-router（`LOCAL_VLLM=1`），本地优先、远程分流、热切换（见「本地 vLLM 部署」）
- ✅ 目录页质量增强（2026-12）：章号召回、content 块墨迹外扩/点线清理/大块切条、点线死循环检测重试（`CHAPTER_NUM_RECALL` / `LAYOUT_CONTENT_REFINE` / `VLM_LOOP_RETRY`，默认开启可单独回滚）
- ✅ 异步任务队列，非阻塞处理
- ✅ 页级批量调度：多任务页面统一进实例池并行解析（window/staged 双模式），吞吐较旧版单页串行提升数倍
- ✅ 页级实时进度跟踪（处理中任务可查「第 x / 共 y 页」）
- ✅ 内置浏览器监控看板（`/dashboard`）：任务进度、队列积压、完成/失败汇总一屏总览，零外部依赖
- ✅ 健康检查端点，便于容器编排
- ✅ Docker 化部署，开箱即用
- ✅ 结构化输出（Markdown + JSON + 图片，打包 ZIP 下载）
- ✅ 可选 Redis 持久化任务状态、可选 API Key 鉴权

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
│  │                 FastAPI 服务 (:${PORT})                       │  │
│  │  ┌──────────┐  ┌──────────────┐  ┌────────────────────────┐  │  │
│  │  │ /parse   │  │ /status/{id} │  │ /health  /download     │  │  │
│  │  └────┬─────┘  └──────────────┘  └────────────────────────┘  │  │
│  │       │                                                        │  │
│  │       ▼                                                        │  │
│  │  ┌─────────────────────────────────────────────────────────┐   │  │
│  │  │   任务管理器 (异步 + 信号量并发控制)                     │   │  │
│  │  │   PDF: 渲染 → 版面级 → 缓冲池 → 解析级（staged）        │   │  │
│  │  └────────────────────────────┬────────────────────────────┘   │  │
│  │                               ▼                                │  │
│  │  ┌─────────────────────────────────────────────────────────┐   │  │
│  │  │      PaddlePaddle (CPU) 版面分析                        │   │  │
│  │  │      ├── PP-DocLayoutV3 布局检测                        │   │  │
│  │  │      ├── 子图裁剪 & 排序（BGR ndarray 直传，零落盘）    │   │  │
│  │  │      └── 结果合并 & 后处理                              │   │  │
│  │  └────────────────────────────┬────────────────────────────┘   │  │
│  └───────────────────────────────┼────────────────────────────────┘  │
└──────────────────────────────────┼──────────────────────────────────┘
                                   │ HTTP POST /v1/chat/completions
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│              GPU/PPU 机器 (远程 vLLM 服务, VL_REC_SERVER_URL)        │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │              vLLM Server（模型名 = VL_REC_MODEL_NAME）        │  │
│  │  ┌─────────────────────────────────────────────────────────┐  │  │
│  │  │           PaddleOCR-VL (VLM 推理)                       │  │  │
│  │  │  文字识别 / 表格解析 / 公式识别 / 图表理解              │  │  │
│  │  └─────────────────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### 数据流（staged 分级流水线，生产模式）

1. 客户端上传 PDF/图片到 `/parse` 端点，立即返回 `task_id`
2. 上传字节落盘为临时文件 → `pdfinfo` 读页数 → 渲染 worker 逐页渲染为 BGR 数组。**字节预算闸**（`INFLIGHT_MEMORY_BUDGET_MB`）在渲染开始前预占内存额度、页完成时释放——这是全链路唯一库存闸，内部队列无界，结构性防 OOM
3. 三级解耦：**版面级**（`LAYOUT_WORKERS` 个 worker 直调 PP-DocLayoutV3，GPU 上 ~0.05s/页）→ 缓冲池 → **解析级**（`PARSE_WORKERS` 个 worker 持 PaddleOCRVL 实例池，跨页攒批 predict）
4. 检测区域裁剪后经 HTTP 送 vLLM 识别。`LOCAL_VLLM=1` 时目标是常驻 **vl-router**(:8119)：按内容哈希把请求分流到本地 vLLM(:8118) 与远程 EAS（fixed 份额 30%，忙碌门控 + AIMD 窗口自适应，同图恒定同引擎保 prefix cache）
5. 目录页增强在此层生效：章号召回并入裁剪多边形、content 块墨迹外扩/尾点线清理/超大块切条、点线死循环检测后单块重采样重试
6. 所有页面识别结果合并，生成结构化 Markdown / JSON，打包为 `result.zip`
7. 客户端通过 `/status/{task_id}` 轮询（处理中附带页级进度），完成后 `/download/{task_id}/result.zip` 下载；浏览器 `/dashboard` 看板实时查看进度与积压

> 回退开关：`PIPELINE_MODE=window` 回到旧整窗制；`PARSE_POOL_SIZE=1` 且 `PAGE_WINDOW_MAX=1` ≈ 旧版单页串行。

## 📁 项目结构

```
paddleocr-vl-service/
├── main.py              # FastAPI 主程序（API 端点 + 任务调度 + 流式文档处理）
├── dashboard.html       # 单文件监控看板前端（GET /dashboard 提供，原生 JS 零外部依赖）
├── requirements.txt     # Python 依赖清单
├── Dockerfile           # Docker 镜像构建文件（BUILD_TARGET=cpu/gpu 双目标）
├── deploy.sh            # docker run 方式的一键部署脚本（消费 RESULT_STORAGE_HOST_DIR 等部署层配置）
├── .env                 # 环境变量配置（需自行创建，不入库）
├── .env.example         # 环境变量模板
├── docker-compose.yml   # Docker Compose 编排文件（含注释掉的可选 Redis 服务）
├── vllm_config.yml      # 本地 vLLM 引擎调优（gpu-memory-utilization / max-num-seqs）
├── vl-router/           # 常驻路由代理：本地 vLLM 优先 + 远程分流（配置 5s 热加载）
│   ├── vl_router.py     #   代理主程序（水位溢出 + fixed/jsq 主动分流 + AIMD 窗口）
│   ├── config.example.yml  # 配置模板（运行时 conf/vl-router.yml 含密钥，不入库）
│   └── Dockerfile
├── debug/               # offset/deadlock 回归脚本与争议仲裁记录（入库）
├── 实验反馈/            # 外部用户实测反馈与本地验证参考实现（ocr.py）
├── tmp/                 # 运行时临时区：测试 PDF / 实验脚本 / 输出（不入库）
├── official_output/     # 官方服务对照输出（回归基准，不入库）
└── README.md            # 本文件
```

## 🚀 快速开始

### 前置条件

| 组件 | 要求 |
|------|------|
| CPU 机器 | x86_64, 4+ 核心, 8GB+ RAM（建议 16GB） |
| 本机 GPU（可选） | NVIDIA, CC ≥ 7.0, 驱动 ≥ 560, nvidia-container-toolkit；有则版面分析可跑 GPU（见「运维指南 → GPU 部署」） |
| 远程 GPU/PPU 机器 | 已部署 PaddleOCR-VL 的 vLLM 服务（OpenAI 兼容接口），CPU 机器可达 |
| Docker | 20.10+ |
| 首次启动网络 | 需访问 Paddle 官方源下载 PP-DocLayoutV3 模型（约 126 MB，缓存在容器 `/root/.paddlex`） |

### Docker 部署

> 本项目专为「CPU 版面分析 + 远程 vLLM 推理」的分离部署场景设计，**仅支持 Docker 方式部署**：
> PaddlePaddle / PaddleOCR / poppler 等依赖版本组合敏感，镜像内已锁定验证过的组合，
> 不提供裸机 Python 部署路径。

```bash
# 1. 克隆项目
git clone <your-repo-url> paddleocr-vl-service
cd paddleocr-vl-service

# 2. 配置环境变量
cp .env.example .env
vim .env    # 至少填入 VL_REC_SERVER_URL / VL_REC_MODEL_NAME / PORT

# 3. 构建并启动（生产级完整参数见「运维指南 → 部署方式详解」）
docker build -t paddleocr-vl-service .
docker run -d --name ocr-server \
  --restart unless-stopped \
  --env-file .env \
  -p 18808:18808 \
  --memory=16g \
  paddleocr-vl-service
# CPU 默认不限制（按需使用宿主机全部核心）；混部场景可加 --cpus=12 之类留出余量

# 4. 验证
curl http://localhost:18808/health
```

## ⚙️ 配置说明

### 环境变量

**所有应用配置统一在 `.env` 文件中维护**。两种部署方式都从它读取，但机制不同（见「部署方式详解」）。

下表默认值为 `main.py` 代码内置默认（`.env` 未设置时生效）：

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `VL_REC_SERVER_URL` | `http://127.0.0.1:8118/v1` | 远程 vLLM 服务地址（OpenAI 兼容接口） |
| `VL_REC_API_KEY` | _(未设置)_ | vLLM 服务的 API Key（服务端启用鉴权时必填） |
| `VL_REC_MODEL_NAME` | _(未设置)_ | vLLM 上注册的模型名（如 `PaddleOCR-VL-1.6`），必须与服务端一致 |
| `VL_REC_MAX_CONCURRENCY` | _(未设置=paddlex 默认 200)_ | VLM 识别最大并发请求数。本地 vLLM 可按 `vllm_config.yml` 的 `max-num-seqs` 调整；远程托管服务建议保持默认 |
| `LAYOUT_DEVICE` | `auto` | 版面分析设备：`auto`=自动探测（有可用 GPU 用 `gpu:0`，否则 CPU）/ `cpu`=强制 CPU / `gpu:N`=指定 GPU（不可用时启动即失败，不静默降级）。仅 GPU 版镜像生效，见「GPU 部署」 |
| `API_KEY` | _(未设置)_ | 本服务鉴权密钥。设置后所有业务端点要求请求头 `X-API-Key` |
| `MAX_CONCURRENT_TASKS` | `2` | 最大并发任务数。页级批量调度下任务间不再页级串行，该值约束同时活跃的任务数；GPU 版面 + 本地 vLLM 部署实测 8 为均衡值（生产值，见「性能调优」） |
| `PORT` | `8080` | 服务监听端口（容器内外一致，通过 `-p` 映射） |
| `PDF_RENDER_DPI` | `600` | PDF 渲染 DPI 默认值（请求级 `dpi` 字段可覆盖，范围 [144,1000]）。**生产定标 432**（2026-09-20 九档实验：扫描件与 648 内容级等价且快 21%，矢量件上标全保；144 有致命丢失不可用）。开销约 ∝ dpi² |
| `KEEP_REFERENCE` | `true` | 引用文献父块保留开关（服务默认，请求级可用 `/parse` 的 `keep_reference` 字段覆盖）。`true` = 引用整块识别（paddlex 原版会把 reference 父块硬删、引用拆成逐行子块）；`false` = paddlex 原版行为 |
| `AUTO_ROTATE` | `false` | 页面方向自动纠正开关（服务默认，请求级可用 `/parse` 的 `auto_rotate` 字段覆盖）。`true` = 每页检测旋转角度并转正 + result.json 输出页级 `angle`；约慢 ~8%；竖排版文档勿开 |
| `PARSE_POOL_SIZE` | `4` | PaddleOCRVL 实例池上限（懒创建）。与 `PAGE_WINDOW_MAX` 均设 1 ≈ 旧版单页串行（回退开关） |
| `PAGE_WINDOW_MAX` / `PAGE_WINDOW_FILL_MS` | `4` / `200` | 单次 predict 跨页攒批窗口页数 / 凑页等待上限（毫秒） |
| `PIPELINE_MODE` | `window` | `staged` = 版面/缓冲/解析三级解耦（**生产模式**）；`window` = 旧整窗制（回退开关） |
| `LAYOUT_WORKERS` / `LAYOUT_BATCH` | `2` / `1` | staged 版面级 worker 数 / 单批页数（GPU 版面 ~0.05s/页，2 worker 供给富余） |
| `PARSE_WORKERS` | `8` | staged 解析级 worker 数 = 吞吐容量主力（**生产 16**）。实例总数 = LAYOUT_WORKERS + PARSE_WORKERS，需与显存/内存预算联动 |
| `INFLIGHT_MEMORY_BUDGET_MB` | `8192` | 在飞页内存字节预算（MB）——全链路**唯一库存闸**：渲染前预占、页完成释放，结构性防 OOM（最低钳制 1024，不允许关闭）。配套公式 `MEMORY_LIMIT ≈ 本值 + 12GB`；生产 28672 配 40G |
| `INFLIGHT_PAGE_ESTIMATE_MB` / `INFLIGHT_FOOTPRINT_FACTOR` | `240` / `2.2` | 单页 footprint 预估值 / 真实数组放大系数（预算闸校准参数） |
| `FAIR_SHARE` | `false` | `true` = 单任务库存令牌 ≤ 预算/活跃任务数（防大文档独占）；`false` = 纯 FIFO，单任务独跑吃满预算 |
| `PDF_RENDER_TOTAL_STREAMS` / `PDF_RENDER_WORKERS_MAX` | `6` / `3` | 全局渲染流预算 / 单任务渲染并发上限（与页库存解耦） |
| `CHAPTER_NUM_RECALL` | `1` | 目录章号召回：低阈值补检孤儿章号框并入 content 裁剪多边形，防丢章编号（2026-12-10，仅 staged；设 0 回滚） |
| `LAYOUT_CONTENT_REFINE` | `1` | content 块三步 refine：墨迹投影外扩边界 / 抹尾部无页码长点线 / 超大块（>95万px 或 >16行）切条识别回拼（2026-12-11，仅 staged；设 0 回落旧扩边） |
| `VLM_LOOP_RETRY` | `1` | 目录点线死循环检测 + 单块重采样重试（dot_ratio>0.5 且 ≥30 连续点号触发；候选含原输出保最优，健康块 no-op；设 0 回滚） |
| `VLM_MAX_NEW_TOKENS` | _(未设置=paddlex 默认 4096)_ | VLM 生成 token 上限 |
| `MAX_UPLOAD_SIZE` | `52428800` | 单次上传上限（字节，默认 50MB）。流式化后大文件内存安全，生产放宽到 512MB（`536870912`） |
| `REDIS_URL` | _(未设置)_ | Redis 连接地址。设置后任务状态持久化到 Redis；不设置或连接失败自动回退内存存储 |
| `TASK_TTL` | `3600` | `/status` 完整结果载荷的保留时间（秒），**自任务进入终态（completed/failed）起算**；处理中的任务不会被清理（防止长任务运行中状态被误删）。内存模式由后台任务定期清理，防止长期运行内存只增不减；过期后 `/status` 仍返回轻量终态 + 下载指引（见 API 文档） |
| `IMAGE_STORAGE_DIR` | `/app/storage/images` | 结果文件存储目录（容器内路径） |
| `RESULT_TTL_DOWNLOADED_SECONDS` | `3600` | 结果文件保留时长 A（秒）：**已被下载**的任务，自最后一次下载起保留（每次下载刷新） |
| `RESULT_TTL_NOT_DOWNLOADED_SECONDS` | `86400` | 结果文件保留时长 B（秒）：**从未下载**的已完成任务，自完成起保留（48 小时 = `172800`） |
| `LOG_LEVEL` | `INFO` | 日志级别：DEBUG / INFO / WARNING / ERROR |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | `4` | PaddlePaddle CPU 线程数，建议等于分配给容器的 CPU 核数 |

以下为 **容器编排层** 变量（仅被 `docker-compose.yml` 引用，应用本身不读取）：

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `NAME` / `PORT` / `IMAGE_TAG` | `ocr-server-new` / `18806` / `v2` | deploy.sh 部署参数（2026-12-14 起支持 `.env`，优先级：命令行 > .env > 脚本默认）。生产：`ocr-server-local` / `18806` / `gpu` |
| `IMAGE_NAME` / `CONTAINER_NAME` | `paddleocr-vl-service` | compose 构建的镜像名 / 容器名 |
| `GPU_DEVICE` | _(空)_ | deploy.sh 专用：挂载给容器的 GPU 设备号（如 `0` 或 `all`）。留空 = 不挂载 GPU（CPU 模式） |
| `GPU_COUNT` / `GPU_IMAGE_TAG` | `1` / `gpu` | compose GPU 变体专用：挂载 GPU 数量 / GPU 镜像 tag（见 docker-compose.yml 注释块） |
| `LOCAL_VLLM` | _(空)_ | deploy.sh 专用：`1` = 自动创建/复用本机 vLLM 容器 + 常驻 vl-router 并覆盖容器内 `VL_REC_*` 配置（`.env` 原值不动）。⚠️ 留空 = OCR 直连远程 EAS、绕过本地 GPU 与 router——生产混合架构必须设 1，见「本地 vLLM 部署」 |
| `VL_ROUTER` | _(空=常驻)_ | `0` = 排障逃生口：OCR 绕过 router 直连本地 vLLM（需重新部署）。开/关远程后端热编辑 `vl-router/conf/vl-router.yml`（5s 生效，部署不覆盖） |
| `REMOTE_VL_URL` / `REMOTE_VL_MODEL_NAME` / `REMOTE_VL_API_KEY` | _(空)_ | 远程后端引导值（仅首次生成 vl-router.yml 时写入；运行期以该文件为准） |
| `ROUTER_CONTAINER_NAME` / `ROUTER_PORT` / `ROUTER_IMAGE` | `vl-router` / `8119` / `vl-router:latest` | router 容器名 / 端口 / 镜像 |
| `VLLM_CONTAINER_NAME` / `VLLM_IMAGE` / `VLLM_PORT` | `vllm-server` / 官方镜像 / `8118` | 本地 vLLM 容器名 / 镜像 / 监听端口（host 网络） |
| `VLLM_MODEL_NAME` / `VLLM_GPU_DEVICE` | `PaddleOCR-VL-1.6-0.9B` / 跟随 `GPU_DEVICE` | 本地 vLLM 加载的模型名 / 使用的 GPU 设备号 |
| `RESULT_STORAGE_HOST_DIR` | _(空)_ | 结果存储的宿主机目录。**留空 = Docker 命名卷**（compose: `image-storage`；deploy.sh: `ocr-result-storage`）；**指定绝对路径 = bind mount 该目录**（数据在宿主机肉眼可见，可直接备份）。deploy.sh 与 compose 均支持；切换方式前需先迁移旧数据 |
| `CPU_LIMIT` / `MEMORY_LIMIT` | _(空)_ / `16G` | `CPU_LIMIT` **留空 = 不限制 CPU**（按需使用宿主机全部核心，deploy.sh 省略 `--cpus`）；非空 = 硬限制（如 `12.0`，混部时给 vLLM 留 2~4 核）。`MEMORY_LIMIT` 为内存保险丝，建议始终设置（⚠️ compose 的 `deploy.resources` 仅 swarm / `--compatibility` 模式生效，见「Docker Compose 部署」） |
| `CPU_RESERVE` / `MEMORY_RESERVE` | `2.0` / `4G` | 资源预留（仅 swarm 模式生效） |
| `HEALTHCHECK_*` | 见 `.env.example` | compose 健康检查参数 |
| `REDIS_*` | 见 `.env.example` | 可选 Redis 服务参数（compose 中默认注释） |

### 配置步骤

```bash
# 1. 复制配置模板
cp .env.example .env

# 2. 必须修改的核心配置：
#    - VL_REC_SERVER_URL: 你的 vLLM 服务地址
#    - VL_REC_API_KEY:    vLLM 的 API Key（如果启用了鉴权）
#    - VL_REC_MODEL_NAME: vLLM 上注册的模型名
#    - PORT:              服务端口
```

## 📡 API 文档

在线交互式文档：启动后访问 `GET /docs`（Swagger UI）或 `GET /redoc`。

### 1. 上传文档解析

`POST /parse`

**请求**：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` | File | ✅ | 待解析文档，支持 `.pdf` / `.jpg` / `.jpeg` / `.png` / `.bmp` / `.tiff`，大小上限 `MAX_UPLOAD_SIZE` |
| `dpi` | int | ❌ | PDF 渲染分辨率（仅 PDF 生效），范围 `[144, 1000]`。不传用服务默认 `PDF_RENDER_DPI`。开销约 ∝ dpi² |
| `keep_reference` | bool | ❌ | 引用文献父块保留开关。`true` = 引用按完整块识别（推荐，修复 paddlex 把引用拆成逐行子块的问题）；`false` = paddlex 原版行为。不传用服务默认 `KEEP_REFERENCE`（默认开） |
| `auto_rotate` | bool | ❌ | 页面方向自动纠正开关。`true` = 每页检测旋转角度（0/90/180/270°）并转正，`result.json` 每页输出 `angle` 字段；适用于侧扫件/拍歪的图片；约慢 ~8%。⚠️ 竖排版文档会被误判，勿开启。不传用服务默认 `AUTO_ROTATE`（默认关） |

**响应**：

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "message": "Document queued for processing.",
  "polling_url": "/status/550e8400-e29b-41d4-a716-446655440000",
  "download_url": "/download/550e8400-e29b-41d4-a716-446655440000/result.zip"
}
```

**示例**：

```bash
curl -X POST http://localhost:18808/parse -F "file=@./test.pdf"
# 启用鉴权时追加: -H "X-API-Key: <your-key>"
```

---

### 2. 查询任务状态

`GET /status/{task_id}`

**响应（处理中）**：附带页级实时进度 `progress`（PDF 解析出总页数后登记；排队中尚未开始处理时无此字段）：

```json
{
  "status": "processing",
  "result": null,
  "error": null,
  "updated_at": "2026-09-10T08:00:00Z",
  "progress": {
    "total_pages": 40,
    "processed_pages": 12,
    "percent": 30.0,
    "started_at": "2026-09-10T08:00:01Z"
  }
}
```

**响应（完成）**：`result.pages` 按页组织，每页 `elements[0]` 含 `markdown`（字符串）与 `json`（版面解析结果列表）；另附 ZIP 下载信息：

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
            "json": [ { "pruning_boxes": [...], "parsing_res_list": [...], "...": "..." } ]
          }
        ]
      }
    ]
  },
  "error": null,
  "updated_at": "2026-09-10T08:05:00Z",
  "download_url": "/download/{task_id}/result.zip",
  "download_info": {
    "zip_file": "/download/{task_id}/result.zip",
    "description": "Download complete results as ZIP (markdown + images + json)",
    "downloaded": false,
    "retention_seconds": 86400,
    "expires_in_seconds": 86123
  }
}
```

`download_info` 按下载状态区分保留规则：未下载时 `retention_seconds` 为 B（默认 24h）；下载过则变为 A（默认 1h，自最后一次下载起算），`expires_in_seconds` 为实时计算的剩余秒数。

**响应（失败）**：

```json
{
  "status": "failed",
  "result": null,
  "error": "详细错误信息...",
  "updated_at": "2026-09-10T08:00:02Z"
}
```

**响应（状态载荷已过期，但任务确实存在）**：完整结果在终态后保留 `TASK_TTL`（默认 1h）即被清理；此后 `/status` 从任务注册表返回轻量终态——只要结果文件还在 A/B 保留期内，`download_url` 依然可用：

```json
{
  "status": "completed",
  "result": null,
  "error": null,
  "updated_at": "2026-09-11T03:44:03.910379Z",
  "state_expired": true,
  "download_url": "/download/{task_id}/result.zip",
  "download_info": { "downloaded": false, "retention_seconds": 86400, "expires_in_seconds": 78123, "...": "..." },
  "message": "完整解析结果已随状态保留期（TASK_TTL）到期清理；结果文件仍在保留期内，可通过 download_url 下载。"
}
```

只有注册表中也不存在的任务（从未提交，或结果文件也已清理且记录被同步删除）才返回 404。

---

### 3. 健康检查

`GET /health`

**响应**：

```json
{
  "status": "healthy",
  "timestamp": "2026-09-10T08:04:49.246628Z",
  "checks": {
    "redis": { "enabled": false, "reachable": null },
    "vllm": {
      "url": "http://127.0.0.1:8118/v1",
      "model": "PaddleOCR-VL-1.6-0.9B",
      "reachable": true
    }
  },
  "config": {
    "max_concurrent_tasks": 8,
    "pdf_render_dpi": 600,
    "layout_device": "cpu"
  }
}
```

`checks.redis.reachable` 仅在配置了 `REDIS_URL` 时检测；`checks.vllm.reachable` 为对 `VL_REC_SERVER_URL/models` 的实时探测（软信号：不可达不影响 `status: healthy`，但便于部署时快速发现「OCR 正常、VLM 未就绪」的半可用状态；VLM 请求失败仍表现为任务 `failed`）。`config` 回显关键运行参数，便于核对部署配置（`layout_device` 为版面分析实际运行的设备，GPU 部署后应显示 `gpu:0` 等）。

---

### 4. 下载文件

`GET /download/{task_id}/{filename}`

| 文件名 | 说明 |
|--------|------|
| `result.zip` | **完整打包下载**（markdown + json + 所有图片） |
| `img_p{N}_in_image_box_xxx.jpg` | 单个检测到的图像区域（文件名含页号 `p{N}`，避免多页同名覆盖；单图任务无页号） |

```bash
# 下载完整结果包
curl -o result.zip http://localhost:18808/download/{task_id}/result.zip
unzip result.zip -d ocr_result

# 目录结构：
# ocr_result/
# └── result-{task_id}/
#     ├── result.md      # 合并的 markdown 文档
#     ├── result.json    # 结构化 JSON 数据
#     └── imgs/          # 所有检测到的图片（markdown 内以相对路径引用）
```

**状态码语义**（便于客户端处理）：

| 状态码 | 含义 |
|--------|------|
| 404 | 任务不存在（从未提交或状态已过期） |
| 409 | 任务仍在排队/处理中 |
| 410 | 任务已完成但文件已过期被清理（超过保留期 A/B），需重新上传 |
| 422 | 任务处理失败 |

**下载标记**：每次成功下载都会记录到任务注册表（计数 + 最近下载时间），并将该任务的保留期切换为 A 规则（自最后一次下载起算，每次下载刷新）。内部元数据文件 `.meta.json` 不可通过此端点下载。

### 5. 任务列表

`GET /tasks`

查询当前所有任务及状态，区分：排队中 / 处理中 / **已完成且已下载** / **已完成未下载** / 失败。

**查询参数**：

| 参数 | 类型 | 说明 |
|------|------|------|
| `status` | string | 过滤状态：`queued` / `processing` / `completed` / `failed` |
| `downloaded` | bool | 过滤下载标记（隐含 `status=completed`）：`true`=已下载，`false`=未下载 |
| `limit` / `offset` | int | 分页（limit 默认 100，上限 1000） |

**响应**：

```json
{
  "total": 5,
  "limit": 100,
  "offset": 0,
  "counts": {
    "queued": 0,
    "processing": 1,
    "completed_downloaded": 2,
    "completed_not_downloaded": 1,
    "failed": 1
  },
  "concurrency": {
    "max": 2,
    "processing": 1,
    "queued_backlog": 0
  },
  "retention_policy": {
    "downloaded_seconds": 3600,
    "not_downloaded_seconds": 86400
  },
  "tasks": [
    {
      "task_id": "550e8400-...",
      "filename": "report.pdf",
      "filesize": 132692551,
      "pages": 40,
      "status": "completed",
      "progress": null,
      "downloaded": true,
      "download_count": 2,
      "created_at": "2026-09-10T08:00:00Z",
      "completed_at": "2026-09-10T08:05:00Z",
      "failed_at": null,
      "last_downloaded_at": "2026-09-10T08:07:30Z",
      "retention": "downloaded",
      "expires_at": "2026-09-10T09:07:30Z"
    }
  ]
}
```

`counts` 为全量口径汇总（不受过滤参数影响）；`tasks` 按创建时间倒序。`retention`/`expires_at` 仅对已产生结果文件的任务（completed/failed）有值；`progress` 仅处理中任务有值（页级实时进度，结构同 `/status`）；`concurrency` 反映并发槽位占用与排队积压（看板汇总卡片数据源）。

**示例**：

```bash
curl http://localhost:18806/tasks                                  # 全部任务
curl "http://localhost:18806/tasks?status=completed&downloaded=false"  # 已完成但还没人下载的
```

### 6. 单任务详情

`GET /tasks/{task_id}`

按 task_id 聚合单个任务的全貌：注册表元数据（文件名/大小/页数/下载记录/保留期/过期时间）+ 处理中的页级实时进度 + 失败时的错误信息。适合程序化跟踪某个任务的完整生命周期，也是看板详情弹窗的数据源。

**响应（处理中）**：

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "report.pdf",
  "filesize": 13269255,
  "pages": null,
  "status": "processing",
  "progress": { "total_pages": 40, "processed_pages": 12, "percent": 30.0, "started_at": "2026-09-10T08:00:01Z" },
  "error": null,
  "updated_at": "2026-09-10T08:00:00Z",
  "result_available": false,
  "status_url": "/status/550e8400-e29b-41d4-a716-446655440000",
  "downloaded": false,
  "download_count": 0,
  "created_at": "2026-09-10T08:00:00Z",
  "completed_at": null,
  "failed_at": null,
  "last_downloaded_at": null,
  "retention": null,
  "expires_at": null
}
```

**响应（已完成）** 额外携带下载信息（与 `/status` 的 `download_info` 相同）：

```json
{
  "status": "completed",
  "result_available": true,
  "download_url": "/download/{task_id}/result.zip",
  "download_info": { "downloaded": false, "retention_seconds": 86400, "expires_in_seconds": 78123, "...": "..." },
  "...": "..."
}
```

**字段说明**：

| 字段 | 说明 |
|------|------|
| `progress` | 页级实时进度，仅 queued/processing 且已开始处理时有值，终态自动消失 |
| `error` | 失败原因（failed 时有值，注册表来源截断至 200 字符） |
| `result_available` | 完整解析结果载荷是否仍在 `TASK_TTL` 保留期内（可经 `status_url` 获取） |
| `expires_at` / `retention` | 结果文件过期时间与保留规则（completed/failed 且结果目录存在时有值） |

查找顺序：任务注册表 → 状态存储（Redis/内存）；两者都不存在（从未提交，或记录已随结果文件清理）返回 404。

```bash
curl http://localhost:18806/tasks/550e8400-e29b-41d4-a716-446655440000
```

### 7. 监控看板

`GET /dashboard`

浏览器直接打开即可使用的单文件前端看板（`dashboard.html`，原生 JS，无任何外部依赖/CDN，内网离线环境可用）：

```
http://<服务器IP>:18806/dashboard
```

**看板内容**：

| 区域 | 展示内容 | 数据来源 |
|------|---------|---------|
| 顶部状态栏 | 服务健康：vLLM/Redis 可达性、版面设备、并发上限、PDF DPI | `/health`（15s 轮询） |
| 汇总卡片 | 排队积压数、处理中（x/N 槽位）、已完成（已下载/未下载）、失败数、结果保留策略 | `/tasks` 的 `counts` + `concurrency` |
| 实时看板 | 处理中任务进度条（第 x/y 页、百分比、已耗时）；排队任务列表（已等待时长） | `/tasks`（默认 4s 轮询） |
| 任务列表 | 全部任务表格：状态筛选、task_id/文件名搜索、分页、下载次数、文件过期倒计时 | `/tasks` |
| 详情弹窗 | 单任务完整信息 + 原始 JSON + ZIP 下载按钮（处理中自动刷新进度） | `/tasks/{task_id}` |

**使用说明**：

- 页面本身不需要鉴权（纯静态 HTML，不含业务数据）；数据接口遵循全局鉴权规则——服务端启用 `API_KEY` 时，在页面顶部输入密钥即可（保存在浏览器 localStorage，后续请求自动携带 `X-API-Key` 头）
- 自动刷新默认开启（4s，可选 2/4/10/30s），可勾选关闭；「⟳ 刷新」按钮手动触发
- 下载 ZIP 通过带鉴权头的 fetch 完成，启用 API_KEY 时也能正常下载

### 文件存储与任务列表生命周期

| 特性 | 说明 |
|------|------|
| **存储位置** | 容器内 `IMAGE_STORAGE_DIR`；宿主机载体由 `RESULT_STORAGE_HOST_DIR` 决定——留空 = Docker 命名卷（compose: `image-storage`，deploy.sh: `ocr-result-storage`），指定路径 = bind mount 宿主机目录（肉眼可见、可直接备份）。两种方式都跨容器重建保留；若完全不挂载，数据在容器可写层，重建即丢失 |
| **结果文件保留** | 已完成任务：已下载 → 最后一次下载后 A（`RESULT_TTL_DOWNLOADED_SECONDS`，默认 1h）；未下载 → 完成后 B（`RESULT_TTL_NOT_DOWNLOADED_SECONDS`，默认 24h）。失败任务/无标记孤儿目录按 mtime + A 清理 |
| **任务列表** | 内存注册表 + 每个任务目录内的 `.meta.json` 磁盘标记。**删除任务文件时同步删除列表记录**，列表不会无序扩张；服务重启后从磁盘标记自动重建（下载历史不丢） |
| **清扫周期** | 后台任务每 `min(A, B)/2`（≥60s）执行一次：清理过期文件目录 → 删除对应列表记录 → 清理无目录的残留记录 → 清理过期任务状态 |
| **任务状态** | 内存存储（重启丢失，`TASK_TTL` 仅对终态任务计时清理）或 Redis（`REDIS_URL`，TTL=`TASK_TTL`）。`/status` 的完整结果载荷保留 `TASK_TTL`（默认 1h），与结果文件的 A/B 保留期相互独立——状态过期后 `/status` 返回轻量终态（`state_expired: true`）附下载指引，`/download` 在文件保留期内始终可用 |

---

### 任务状态机

```
queued → processing → completed
                    → failed
```

| 状态 | 说明 |
|------|------|
| `queued` | 任务已接收，等待信号量放行（并发已满时排队） |
| `processing` | 流式渲染 + 版面分析 + VLM 推理进行中 |
| `completed` | 处理完成，ZIP 已就绪可下载 |
| `failed` | 处理失败，错误详情在 `error` 字段 |

## 🔧 运维指南

### 部署方式详解：docker run vs docker compose

两种方式共用同一个 `.env` 和同一个镜像，区别在编排层：

| 维度 | `docker run` | `docker compose` |
|------|-------------|------------------|
| 配置形式 | 命令行参数，一次性执行 | `docker-compose.yml` 声明式，可入库、可评审 |
| `.env` 读取 | **必须显式** `--env-file .env`（仅注入容器环境变量） | 自动：既用于 yml 中 `${VAR}` 插值，又通过 `env_file` 注入容器 |
| 资源限制 | `--memory=8g --cpus=4`，**立即生效** | ⚠️ `deploy.resources` 在非 swarm 模式下**默认被忽略**（详见下节） |
| 健康检查 | `--health-cmd` 等命令行参数 | yml 中 `healthcheck:` 块 |
| 更新发布 | 重建镜像后需 `docker rm -f` + `docker run` 手动重建 | `docker compose up -d` 自动检测配置/镜像变化并重建 |
| 多服务编排 | 多个容器需逐条命令管理 | 一条命令同时起 OCR + Redis 等服务 |
| 单变量覆盖 | `-e KEY=VALUE`（优先级高于 `--env-file`），适合灰度 | 改 `.env` 后 `up -d` 重建 |
| 适用场景 | 单容器、快速迭代、**同机多版本灰度**（不同 tag/端口/容器名并存） | 标准生产部署、多服务依赖 |

> ⚠️ **共同注意点**：`.env` 只在**容器创建时**读取。修改 `.env` 后 `docker restart` **不生效**——
> docker run 需要 `rm` + `run` 重建；compose 需要 `up -d` 触发重建。

### docker run 部署（生产实际使用的方式）

**推荐使用 [`deploy.sh`](deploy.sh)**：自动读取 `.env` 中的部署层配置（`NAME` / `PORT` / `IMAGE_TAG` / `LOCAL_VLLM` / `GPU_DEVICE` / `RESULT_STORAGE_HOST_DIR` / `MEMORY_LIMIT` / `CPU_LIMIT`），完成容器重建并等待就绪。参数优先级：**命令行环境变量 > `.env` > 脚本默认值**（2026-12-14 起 NAME/PORT/IMAGE_TAG 支持 .env）：

```bash
# 1. 构建镜像（建议打独立 tag，便于新旧版本共存灰度）
docker build -t paddleocr-vl-service:v2 .

# 2. 一键部署（脚本默认：容器 ocr-server-new，端口 18806，镜像 :v2；
#    生产 .env 已固化 NAME=ocr-server-local / PORT=18806 / IMAGE_TAG=gpu /
#    LOCAL_VLLM=1 / GPU_DEVICE=0，裸跑即复现线上混合链路）
./deploy.sh

# 自定义参数（命令行覆盖 .env）
NAME=ocr-server PORT=18808 IMAGE_TAG=latest ./deploy.sh
```

脚本按 `.env` 的 `RESULT_STORAGE_HOST_DIR` 自动决定**结果存储方式**：

| `RESULT_STORAGE_HOST_DIR` | 存储方式 | 数据位置 |
|---|---|---|
| 留空 | 命名卷 `ocr-result-storage` | `/var/lib/docker/volumes/ocr-result-storage/_data`（Docker 托管，需 root 或 helper 容器查看） |
| 绝对路径 | bind mount 宿主机目录（不存在会自动创建） | 宿主机对应目录，肉眼可见、可直接备份 |

> ⚠️ **切换存储方式前先迁移旧数据**（把所有任务目录整体拷到新位置），否则服务找不到旧任务的结果与列表：
>
> ```bash
> # 例：命名卷 → 宿主机目录
> mkdir -p /home/wangning/data/paddleocr-server
> docker run --rm -v ocr-result-storage:/src:ro \
>   -v /home/wangning/data/paddleocr-server:/dst \
>   alpine sh -c 'cp -a /src/. /dst/'
> ```

`deploy.sh` 内部等价于下面的命令（手动部署照抄即可）：

```bash
docker run -d --name ocr-server-new \
  --restart unless-stopped \
  --env-file .env \
  -e PORT=18806 \
  -p 18806:18806 \
  -v ocr-model-cache:/root/.paddlex \
  -v /home/wangning/data/paddleocr-server:/app/storage/images \
  --memory=16g \
  --health-cmd "curl -sf http://localhost:18806/health || exit 1" \
  --health-interval 30s --health-timeout 5s \
  --health-retries 3 --health-start-period 120s \
  paddleocr-vl-service:v2
# 命名卷方式则把倒数第 4 行换成: -v ocr-result-storage:/app/storage/images
# .env 的 CPU_LIMIT 非空时，deploy.sh 会额外追加 --cpus=<值>；留空 = 不限制 CPU
```

参数要点：

- `--env-file .env`：注入全部应用配置；`-e PORT=18806` 单独覆盖端口（`-e` 优先），端口映射与之保持一致
- `--memory=16g`：**真实生效**的内存硬限制/保险丝（deploy.sh 从 `.env` 的 `MEMORY_LIMIT` 读取）。流式渲染下常态内存 2~3 GiB，8 并发最坏情况（每任务 ~300MB 页缓冲 + 最大 512MB 上传缓冲瞬时叠加）约 9~11 GiB——保险丝设 16G 既防异常拖垮宿主机，也不会误杀正常峰值
- **CPU 默认不限制**（`.env` 的 `CPU_LIMIT` 留空时 deploy.sh 省略 `--cpus`）：推理重活在 GPU/串行流水线上，CPU 侧主要是 PDF 渲染爆发；过小的硬限制（如 8 并发挤 4 核）会限流渲染线程、拖慢整条流水线。与其他 CPU 敏感服务混部时再设 `CPU_LIMIT`，并给 vLLM 等留 2~4 核余量
- `-v ocr-model-cache:/root/.paddlex`：模型缓存跨重建复用；首次启动自动下载 PP-DocLayoutV3（约 126MB），也可从旧容器 `docker cp` 填充该卷实现离线启动
- 结果存储挂载：任务结果跨重建保留；存储内每个任务目录带 `.meta.json` 标记，服务启动时据此自动重建任务列表（下载历史/保留期不丢）
- `--health-start-period 120s`：给模型加载留足宽限期，避免启动期被误判不健康

**新旧版本同机灰度**：不同 tag/端口/容器名可并存（如 `NAME=ocr-canary PORT=18807 IMAGE_TAG=candidate ./deploy.sh`），流量切到新端口验证，稳定后接管正式容器。回滚靠镜像标签惯例：上线前给现行镜像打备份 tag（如 `gpu-pre-xxx` / `gpu-rollback-YYYYMMDD`），异常时用旧 tag 重跑 deploy.sh 即恢复。

### Docker Compose 部署

编排配置以仓库内的 [`docker-compose.yml`](docker-compose.yml) 为准（含镜像名、端口、资源限制、健康检查、存储卷及注释掉的可选 Redis 服务，均通过 `.env` 变量驱动），此处不再重复粘贴。结果存储同样受 `RESULT_STORAGE_HOST_DIR` 控制（留空 → 命名卷 `image-storage`；指定路径 → bind mount）。常用命令：

```bash
docker compose up -d                  # 构建并启动（读取 docker-compose.yml + .env）
docker compose logs -f ocr-service    # 跟踪日志
docker compose down                   # 停止并移除容器（命名卷保留）
```

> ⚠️ **资源限制的坑（重要）**：`docker-compose.yml` 通过 `deploy.resources.limits` 声明的
> CPU/内存限制，在**非 swarm 模式**的 `docker compose up` 下会被**静默忽略**——容器实际
> 无任何限制（本项目旧版服务曾因此在处理大 PDF 时把整台宿主机打到全局 OOM）。
> 两种让限制真正生效的办法：
>
> ```bash
> # 办法 A：兼容模式启动，自动把 deploy.resources 翻译为 mem_limit/cpus
> docker compose --compatibility up -d
> ```
>
> 办法 B：在 yml 的服务下改用顶层字段（compose v2 原生支持）：
>
> ```yaml
> services:
>   ocr-service:
>     mem_limit: 8G
>     cpus: 4.0
> ```
>
> 部署后务必核验：`docker inspect <容器名> --format '{{.HostConfig.Memory}}'`，输出 `0` 即限制未生效。

### GPU 部署（版面分析跑在本机 NVIDIA GPU 上）

默认部署中版面分析（PP-DocLayoutV3）跑在 CPU 上。如果本机有 NVIDIA GPU，可以构建 GPU 版镜像让版面分析跑在 GPU 上，显著降低单页版面检测耗时、释放 CPU 给渲染与并发任务。**VLM 识别仍走远程 vLLM，架构不变。**

#### 前提条件

| 项 | 要求 |
|----|------|
| GPU | NVIDIA，Compute Capability ≥ 7.0（T4/V100/A10/L20/RTX30+ 均可） |
| 宿主机驱动 | ≥ 560（即 `nvidia-smi` 右上角 CUDA Version ≥ 12.6）。驱动较老（仅支持 CUDA 11.8）时改用 cu118 变体镜像，见下文 |
| nvidia-container-toolkit | 已安装并配置（`--gpus` 参数生效的前提），[官方安装指南](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| 宿主机 CUDA toolkit | **无需安装**。CUDA 运行时在镜像内；驱动的用户态库由 toolkit 在容器启动时自动注入 |

#### 构建与部署

```bash
# 1. 构建 GPU 版镜像（基础镜像为飞桨官方 GPU 镜像，内置 CUDA 12.6 + paddlepaddle-gpu）
docker build --build-arg BUILD_TARGET=gpu -t paddleocr-vl-service:gpu .

# 2. 部署方式 A：deploy.sh（.env 或命令行设 GPU_DEVICE）
GPU_DEVICE=0 IMAGE_TAG=gpu ./deploy.sh

# 2. 部署方式 B：手动 docker run
docker run -d --name ocr-server-gpu \
  --gpus '"device=0"' \
  --restart unless-stopped \
  --env-file .env \
  -e LAYOUT_DEVICE=auto \
  -p 18808:18808 \
  -v ocr-model-cache:/root/.paddlex \
  paddleocr-vl-service:gpu

# 2. 部署方式 C：docker compose（取消 docker-compose.yml 中 ocr-service-gpu 的注释）
docker compose up -d ocr-service-gpu
```

`LAYOUT_DEVICE` 行为（`.env` 配置）：

| 取值 | 行为 |
|------|------|
| `auto`（默认） | 探测到可用 GPU → `gpu:0`；否则 CPU。同一份 `.env` 可在 CPU/GPU 机器间通用 |
| `gpu` / `gpu:N` | 强制 GPU；容器内看不到 GPU 时**启动即失败**并打清晰错误日志（防止静默降级到 CPU 后性能问题难排查） |
| `cpu` | 强制 CPU（GPU 镜像上也生效，便于 A/B 对比） |

#### 驱动较老的机器（仅支持 CUDA 11.8）

```bash
docker build --build-arg BUILD_TARGET=gpu \
  --build-arg GPU_BASE_IMAGE=ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddle:3.2.0-gpu-cuda11.8-cudnn8.9 \
  -t paddleocr-vl-service:gpu-cu118 .
```

#### 验证

```bash
docker exec ocr-server-gpu nvidia-smi                                   # 容器内 GPU 可见
docker exec ocr-server-gpu python -c "import paddle; paddle.utils.run_check()"   # paddle GPU 可用
curl http://localhost:18808/health                                      # config.layout_device == "gpu:0"
docker logs ocr-server-gpu 2>&1 | grep -i "Layout device"               # 启动日志确认设备
```

#### 显存占用与共享 GPU

- 版面分析按需分配显存（Paddle 推理默认 auto_growth 分配器，**不会整卡预留**）：PP-DocLayoutV3 模型仅约 126 MB，实测推理峰值显存约 **1 GB**（L20 上 965 MiB）
- 剩余显存可被同机其他任务（vLLM、训练等）正常使用；CUDA 多进程共卡时显存各分各的，算力为时间片轮转，延迟敏感任务并发时可能轻微互相影响
- 多卡机器用 `GPU_DEVICE=N` / `--gpus '"device=N"'` 把本服务钉在指定卡上，其余卡完全留给其他任务

#### 实测性能参考（L20, PP-DocLayoutV3 单页版面检测）

| 设备 | 单页耗时（预热后） | 显存峰值 |
|------|-------------------|---------|
| GPU (L20) | **约 0.05 s** | 965 MiB |
| CPU (4 核, OMP=4) | 约 3.4 s | - |

检测结果两者完全一致；GPU 下版面检测相对 VLM 识别耗时（秒级/区域）几乎可忽略。

#### 本地 vLLM 部署（VLM 推理跑本机 GPU + vl-router 混合分流，生产形态）

版面分析上了 GPU 后，剩余瓶颈是远程 vLLM 的网络与排队耗时（约占单页耗时 70%）。本机 GPU 满足条件时把 vLLM 也跑在本机，并经**常驻 vl-router** 实现本地优先 + 远程分流的混合架构：本地保单任务速度，远程分担溢出/份额负载，远程故障自动回落本地。

**硬性前提**（比版面分析更严格）：

| 项 | 要求 |
|----|------|
| GPU | NVIDIA，**Compute Capability ≥ 8.0**（A10/A100/L20/RTX30+；**T4/V100 不支持**，官方明确 CC 7.x 跑 vLLM 易超时/OOM） |
| 驱动 | 支持 CUDA ≥ 12.6（与版面分析 GPU 化相同要求） |
| 显存 | 模型权重约 2 GB + KV cache；`vllm_config.yml` 默认 `gpu-memory-utilization: 0.3`（48 GB 卡占约 14 GB），与版面分析（约 1 GB）共卡余量充足 |
| 磁盘 | vLLM 镜像约 13 GB + 模型缓存约 2 GB |

**部署（deploy.sh 一键，推荐）**：

```bash
# LOCAL_VLLM=1: 自动创建/复用 vllm-server 容器（host 网络, 端口 8118）
# 与常驻 vl-router（host 网络, 端口 8119），OCR 容器指向 router。
# 生产 .env 已固化这些键，裸跑 ./deploy.sh 即可；显式传参等价：
LOCAL_VLLM=1 NAME=ocr-server-local PORT=18806 IMAGE_TAG=gpu GPU_DEVICE=0 ./deploy.sh
```

要点：

- vLLM 容器用飞桨官方镜像 `paddleocr-genai-vllm-server:latest-nvidia-gpu`，启动命令为 `paddleocr genai_server --model_name PaddleOCR-VL-1.6-0.9B --backend vllm`，模型版本与远程 PAI-EAS 的 1.6 对齐
- **首次启动**需下载模型（约 2 GB）+ vLLM 引擎初始化（1~3 分钟），deploy.sh 会轮询 `/v1/models` 等待就绪（上限 `VLLM_READY_TIMEOUT`，默认 900s）；模型缓存在命名卷 `vllm-model-cache` / `vllm-hf-cache`，重启不再下载
- OCR 容器通过 `host.docker.internal:8119`（host-gateway）访问 **vl-router**，由 router 转发本地 vLLM(:8118) 或远程 EAS；覆盖仅注入容器环境变量，**`.env` 中的远程 vLLM 配置保持不动**
- **router 路由策略**（`vl-router/conf/vl-router.yml`，直接编辑 5s 热加载，部署不覆盖）：兜底为水位溢出（本地 running+waiting <70 全走本地，>100 溢出远程）；主动分流 `split_mode` 生产用 `"fixed"` + `remote_share: 30`（活跃任务 ≥2 且本地负载过门控时，按内容哈希把 30% 请求恒定分给远程，同图同引擎保两侧 prefix cache）。远程容量由 AIMD 窗口自适应（`aimd_target_p95_ms: 5000`），`fallback_to_local: true` 远程故障自动回落
- **开/关远程**：热改该文件 remote 条目的 `enabled: true/false`，无需重启任何容器；`VL_ROUTER=0` 为排障逃生口（OCR 直连本地 vLLM，需重新部署）
- 调优改 `vllm_config.yml`（`gpu-memory-utilization` / `max-num-seqs`）后 `docker restart vllm-server` 生效
- **回退纯远程模式**：去掉 `LOCAL_VLLM=1` 重新部署（OCR 直连 `.env` 的 `VL_REC_SERVER_URL`，绕过本地 GPU 与 router——注意这会放弃混合架构，仅应急用）

```bash
# 验证
curl http://localhost:8118/v1/models                     # vLLM 就绪,模型名 = PaddleOCR-VL-1.6-0.9B
curl http://localhost:8119/health                        # router: mode=local+remote, 两侧 healthy/enabled
curl http://localhost:18806/health                       # checks.vllm.reachable == true
docker logs vllm-server 2>&1 | tail -20                  # vLLM 引擎日志
nvidia-smi                                               # 显存: vLLM(约14GB) + 版面分析(约1GB)
```

**Docker Compose 方式**：取消 `docker-compose.yml` 中 `vllm-server` 与 `ocr-service-gpu` 两个注释块，`.env` 设 `VL_REC_SERVER_URL=http://vllm-server:8118/v1`、`VL_REC_MODEL_NAME=PaddleOCR-VL-1.6-0.9B`、`VL_REC_API_KEY=` 置空，然后 `docker compose up -d`。

### Nginx 反向代理配置（可选示例）

```nginx
upstream ocr_backend {
    server 127.0.0.1:18808;
    # 如需多实例负载均衡：
    # server 127.0.0.1:18806;
}

# 请求体上限必须 >= 应用的 MAX_UPLOAD_SIZE（当前 512MB），否则大文件被 Nginx 先拦截
client_max_body_size 512m;

server {
    listen 80;
    server_name ocr.yourdomain.com;

    location / {
        proxy_pass http://ocr_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 大文件上传 + 长任务，超时给足
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }

    location /health {
        proxy_pass http://ocr_backend;
        access_log off;
    }
}
```

### 日志查看

服务日志全部输出到 **stdout**（无文件日志），统一用 `docker logs` 查看：

```bash
docker logs -f ocr-server-new                          # 实时全量日志
docker logs ocr-server-new 2>&1 | grep "Processing page"   # 大文档逐页进度
docker logs ocr-server-new 2>&1 | grep -E "ERROR|Failed"   # 错误排查
docker stats ocr-server-new                            # 实时 CPU/内存占用
```

`LOG_LEVEL=DEBUG` 可输出更详细日志；`LOG_THIRD_PARTY_DEBUG=true` 进一步放开第三方库 DEBUG 日志（噪音大，仅调试用）。

### 监控建议

| 指标 | 监控方式 | 告警阈值建议 |
|------|----------|-------------|
| 服务存活 | `/health` 端点（或容器 healthcheck 状态） | 连续 3 次失败告警 |
| 任务进度 / 队列积压 | 浏览器打开 `/dashboard` 监控看板（实时进度条 + 积压汇总），或轮询 `/tasks` 的 `counts`/`concurrency` | `queued_backlog` 持续 > 阈值时考虑上调 `MAX_CONCURRENT_TASKS` |
| Redis 可达性 | `/health` 中 `checks.redis.reachable`（启用 Redis 时） | 变为 `false` 告警 |
| 容器内存 | `docker stats` / Prometheus | 常态远低于 `MEMORY_LIMIT`；库存峰值受 `INFLIGHT_MEMORY_BUDGET_MB` 钳制（生产 28G 预算 + 实例/基础 ~12G ≈ 40G 上限），逼近上限即异常 |
| OOM 事件 | `docker inspect` 的 `State.OOMKilled`、宿主机 `dmesg \| grep -i oom` | 出现即告警 |
| CPU 使用率 | `docker stats` | 持续 > 90% 超过 5 分钟 |
| 任务失败率 | 日志中 `Failed` 计数 / `/status` 返回 `failed` 比例 | 突增告警 |
| 单页处理耗时 | 日志相邻 `Processing page` 时间差 | 显著变慢通常指向 vLLM 侧 |

### 常见问题排查

#### Q1: 任务一直停留在 `queued` 状态

**可能原因**：并发信号量已满（`MAX_CONCURRENT_TASKS` 个任务在处理中），新任务排队等待。

**解决**：
- `docker logs` 查看在跑的任务是否卡死（如 vLLM 无响应）
- 大文档处理耗时与页数成正比（数百页可能超过 1 小时），排队属正常现象
- 吞吐不足时上调 `MAX_CONCURRENT_TASKS`（瓶颈通常在远程 vLLM，而非本机 CPU）

#### Q2: 任务失败，错误为 "Connection refused" 或 vLLM 不可达

**排查步骤**：
```bash
# 在容器内测试到 vLLM 服务的连通性
docker exec ocr-server-new curl -sf <VL_REC_SERVER_URL>/models -H "Authorization: Bearer <VL_REC_API_KEY>"

# 核对配置（注意 .env 修改后需重建容器才生效）
docker exec ocr-server-new env | grep VL_REC
```

#### Q3: PDF 解析结果为空或小元素（脚注/上标）缺失

**解决**：
- 提高 `PDF_RENDER_DPI`（生产默认 432 已是质量平台点；600 也可稳定运行，代价是耗时 ∝ dpi² 增长；144 有致命丢失勿用）
- 小于最短边 2000px 的图片会自动 LANCZOS 放大后再检测，无需手动预处理
- 检查启动日志中模型是否加载成功（`PaddleOCRVL initialized successfully`）

#### Q4: 内存占用高 / 容器被 OOM 杀死

当前版本页库存由字节预算闸结构性钳制，处理内存与文档页数无关。若仍出现 OOM：

- `docker inspect <容器> --format '{{.State.OOMKilled}}'` 确认是否真为 OOM
- 检查是否多个大文件**同时上传**（上传阶段每任务瞬时缓冲一份完整文件字节，`MAX_UPLOAD_SIZE` × 并发数即峰值）——调低 `MAX_UPLOAD_SIZE` 或 `MAX_CONCURRENT_TASKS`
- 核对配套公式 `MEMORY_LIMIT ≈ INFLIGHT_MEMORY_BUDGET_MB + 12GB`（实例宿主侧 ~8G + 基础 ~4G）；预算偏大或 LIMIT 偏小都会触顶。降低 `INFLIGHT_MEMORY_BUDGET_MB` 即收紧总库存（吞吐略降）
- 历史背景：旧版（全量渲染）100 页 @600DPI 需 10 GB+ 内存且无任何容器限制，曾把 60 GB 宿主机打到全局 OOM——升级镜像即可根治

#### Q5: 首次启动慢 / 模型下载失败

- 首次启动需下载 PP-DocLayoutV3（约 126 MB）；挂载模型缓存卷（见 docker run 部署）后重建容器不再下载
- 完全离线环境：从任意已下载过模型的容器 `docker cp <容器>:/root/.paddlex ./cache`，再挂载进新容器

### 性能调优

| 调优项 | 建议 |
|--------|------|
| `MAX_CONCURRENT_TASKS` | 页级批量调度下多任务页面统一进流水线并行解析。16 逻辑核 + GPU 版面 + 本地 vLLM（max-num-seqs=128）实测 **8** 为均衡值；再调大吞吐基本不涨，只增加上传缓冲等驻留 |
| `PARSE_WORKERS` | staged 吞吐容量主力：8→16 抬引擎批量占用率换 GEMM 效率（GPU FLOPs 已是墙）；32 已评估否决（纯排队，收益<5%、内存/延迟风险真实）。实例总数 = LAYOUT_WORKERS + PARSE_WORKERS，显存/内存需联动核算 |
| `INFLIGHT_MEMORY_BUDGET_MB` | 唯一库存闸 = 吞吐调节钮：加大让更多页在飞填满引擎批量；配套 `MEMORY_LIMIT ≈ 本值 + 12GB`。生产 28672 配 40G |
| `PDF_RENDER_DPI` | **432 为生产定标**（九档实验质量平台点：扫描件与 648 内容级等价且快 21%）；144 有致命内容丢失不可用 |
| vl-router `split_mode` / `remote_share` | 生产 `"fixed"` + 30%（远程容量≈0.6×本地时理论最优≈37）；`jsq` 按两侧占用率自适应份额；热改 conf 5s 生效无需重建 |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | 影响 CPU 侧算子（含 `LAYOUT_DEVICE=cpu` 时的版面分析）。GPU 版面部署下设 4 即可；纯 CPU 版面建议 = 物理核数（如 8 核机设 8） |
| vLLM `max-model-len` | 根据文档区域复杂度调整，避免长表格/公式截断 |
| vLLM `gpu-memory-utilization` | 0.85~0.95，留余量给 KV cache |

端到端耗时参考（实测，test.pdf@600DPI + L20 本地 vLLM）：旧版单页串行 1.55 s/页 → 页级攒批 K=4,W=4 达 0.34 s/页（4.5×）；staged + PARSE_WORKERS=16 聚合吞吐约 2 页/s（GPU FLOPs 饱和）。轻文档瓶颈在客户端流水线，重文档吃满引擎批量。

## 🔌 扩展指南

### 启用 Redis 持久化任务状态（已实现，默认关闭）

`main.py` 已内置 Redis 支持：设置 `REDIS_URL` 后任务状态写入 Redis（TTL = `TASK_TTL`），未设置或连接失败时自动回退内存存储（服务重启后任务状态丢失；后台任务同样按 `TASK_TTL` 清理过期条目，不会无限增长）。启用步骤：

```bash
# 1. docker-compose.yml 中取消 redis 服务的注释
# 2. .env 中设置：
#    REDIS_URL=redis://ocr-redis:6379/0
# 3. 重建容器（compose: up -d；docker run: rm + run，注意加 --network 与 redis 互通）
# 4. 验证：curl /health 查看 checks.redis.reachable == true
```

### 启用 API Key 鉴权（已实现，默认关闭）

`.env` 中设置 `API_KEY=<密钥>` 并重建容器后，`/parse`、`/status`、`/download` 均要求请求头：

```bash
curl -H "X-API-Key: <密钥>" http://localhost:18808/status/<task_id>
```

`/health` 与 `/` 不鉴权（供负载均衡探活）。

### 添加 WebSocket 实时推送（未实现）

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

### 添加文件上传限流（未实现）

`requirements.txt` 已包含 `slowapi`，可按 IP 限流上传频率：

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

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
