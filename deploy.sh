#!/usr/bin/env bash
# ============================================================
# deploy.sh — 创建/重建 OCR 服务容器（docker run 方式）
#
# 结果存储方式由 .env 的 RESULT_STORAGE_HOST_DIR 决定：
#   - 留空        → Docker 命名卷 ocr-result-storage
#   - 指定绝对路径 → bind mount 该宿主机目录（不存在则自动创建）
#
# 用法:
#   ./deploy.sh                          # 默认: 容器 ocr-server-new, 端口 18806, 镜像 :v2
#   NAME=ocr-server PORT=18808 IMAGE_TAG=latest ./deploy.sh   # 覆盖默认值
#   LOCAL_VLLM=1 GPU_DEVICE=0 IMAGE_TAG=gpu ./deploy.sh       # 本地 vLLM 模式（见下）
#
# 本地 vLLM 模式（LOCAL_VLLM=1，命令行或 .env 设置）:
#   自动创建/复用官方 paddleocr-genai-vllm-server 容器（host 网络, 端口 VLLM_PORT 默认 8118），
#   等待就绪后启动 OCR 容器，并用 -e 覆盖:
#     VL_REC_SERVER_URL -> http://host.docker.internal:8118/v1
#     VL_REC_MODEL_NAME -> VLLM_MODEL_NAME (默认 PaddleOCR-VL-1.6-0.9B)
#     VL_REC_API_KEY    -> 置空（本地服务无鉴权）
#   .env 中的远程 vLLM 配置不被修改，去掉 LOCAL_VLLM 重新部署即回到远程模式。
#   要求: 本机 NVIDIA GPU CC >= 8.0（vLLM 硬性要求）、驱动支持 CUDA >= 12.6。
#
# 注意:
#   - 镜像需先构建: docker build -t paddleocr-vl-service:v2 .
#   - .env 修改后必须重跑本脚本（容器只在创建时读取 env）
#   - 脚本不会迁移数据；切换存储方式前请先拷贝旧任务目录（README 有示例）
# ============================================================
set -euo pipefail
cd "$(dirname "$0")"
SCRIPT_DIR="$(pwd)"

# ---------- 可通过环境变量覆盖的部署参数 ----------
# 优先级：命令行环境变量 > .env > 脚本默认值（2026-12-14 起 NAME/PORT/IMAGE_TAG 支持 .env）
get_env() { grep -E "^$1=" .env | tail -1 | cut -d= -f2- || true; }
NAME="${NAME:-$(get_env NAME)}";           NAME="${NAME:-ocr-server-new}"
PORT="${PORT:-$(get_env PORT)}";           PORT="${PORT:-18806}"
IMAGE_TAG="${IMAGE_TAG:-$(get_env IMAGE_TAG)}"; IMAGE_TAG="${IMAGE_TAG:-v2}"
IMAGE="paddleocr-vl-service:${IMAGE_TAG}"
MODEL_VOLUME="${MODEL_VOLUME:-ocr-model-cache}"
RESULT_VOLUME="${RESULT_VOLUME:-ocr-result-storage}"
# GPU 设备（可选）：非空时以 --gpus 挂载指定 GPU 给容器（需 GPU 版镜像 + nvidia-container-toolkit）
# 优先级：命令行环境变量 > .env 的 GPU_DEVICE > 留空（不挂载 GPU，CPU 部署现状行为）
# 示例: GPU_DEVICE=0 ./deploy.sh        # 挂载 0 号卡
#       GPU_DEVICE=all ./deploy.sh      # 挂载全部 GPU

# ---------- 从 .env 读取（只取部署层需要的键，忽略注释行；get_env 定义见上）----------
HOST_DIR="$(get_env RESULT_STORAGE_HOST_DIR)"
MEM_LIMIT="$(get_env MEMORY_LIMIT)";   MEM_LIMIT="${MEM_LIMIT:-8G}"
# CPU 限制：非空 = docker run --cpus 硬限制；留空 = 不限制，按需使用宿主机全部核心。
# 推理重活在 GPU/串行流水线上，CPU 主要是 PDF 渲染爆发，通常无需硬限制；
# 与其他 CPU 敏感服务混部时再设限（如 CPU_LIMIT=12.0 给 vLLM 留余量）。
CPU_LIMIT="$(get_env CPU_LIMIT)"
GPU_DEVICE="${GPU_DEVICE:-$(get_env GPU_DEVICE)}"

# ---------- 本地 vLLM 参数（命令行 > .env > 默认值）----------
LOCAL_VLLM="${LOCAL_VLLM:-$(get_env LOCAL_VLLM)}"
VLLM_CONTAINER_NAME="${VLLM_CONTAINER_NAME:-$(get_env VLLM_CONTAINER_NAME)}"; VLLM_CONTAINER_NAME="${VLLM_CONTAINER_NAME:-vllm-server}"
VLLM_IMAGE="${VLLM_IMAGE:-$(get_env VLLM_IMAGE)}"; VLLM_IMAGE="${VLLM_IMAGE:-ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-genai-vllm-server:latest-nvidia-gpu}"
VLLM_PORT="${VLLM_PORT:-$(get_env VLLM_PORT)}";     VLLM_PORT="${VLLM_PORT:-8118}"
VLLM_MODEL_NAME="${VLLM_MODEL_NAME:-$(get_env VLLM_MODEL_NAME)}"; VLLM_MODEL_NAME="${VLLM_MODEL_NAME:-PaddleOCR-VL-1.6-0.9B}"
VLLM_GPU_DEVICE="${VLLM_GPU_DEVICE:-$(get_env VLLM_GPU_DEVICE)}"; VLLM_GPU_DEVICE="${VLLM_GPU_DEVICE:-${GPU_DEVICE:-0}}"
VLLM_MODEL_VOLUME="${VLLM_MODEL_VOLUME:-vllm-model-cache}"
VLLM_HF_VOLUME="${VLLM_HF_VOLUME:-vllm-hf-cache}"
# 首次启动需下载模型(~2GB) + vLLM 引擎初始化(1~3 分钟)，等待上限放宽
VLLM_READY_TIMEOUT="${VLLM_READY_TIMEOUT:-900}"

# ---------- vl-router 参数（常驻路由代理；仅 LOCAL_VLLM=1 时生效）----------
# 方案A（2026-09-21 上线）：router 常驻链路——LOCAL_VLLM=1 时默认总是启动 router，
# OCR 容器永远指向它。remotes 为空/禁用时 router 为纯本地直通（开销 ~1ms）。
# 此后开/关远程 vLLM = 热编辑 vl-router/conf/vl-router.yml（5s 生效），OCR 容器零重建。
# VL_ROUTER=0 为排障逃生口：跳过 router，OCR 直连本地 vLLM（旧行为）。
VL_ROUTER="${VL_ROUTER:-$(get_env VL_ROUTER)}"
REMOTE_VL_URL="$(get_env REMOTE_VL_URL)"
REMOTE_VL_MODEL_NAME="$(get_env REMOTE_VL_MODEL_NAME)"; REMOTE_VL_MODEL_NAME="${REMOTE_VL_MODEL_NAME:-PaddleOCR-VL-1.6}"
REMOTE_VL_API_KEY="$(get_env REMOTE_VL_API_KEY)"
ROUTER_CONTAINER_NAME="${ROUTER_CONTAINER_NAME:-$(get_env ROUTER_CONTAINER_NAME)}"; ROUTER_CONTAINER_NAME="${ROUTER_CONTAINER_NAME:-vl-router}"
ROUTER_PORT="${ROUTER_PORT:-$(get_env ROUTER_PORT)}"; ROUTER_PORT="${ROUTER_PORT:-8119}"
ROUTER_IMAGE="${ROUTER_IMAGE:-vl-router:latest}"
# 配置以【目录】挂载（vl-router/conf -> /etc/vl-router）：编辑器保存多为
# 写临时文件+改名（inode 变化），单文件挂载会看不到修改，热加载失效
ROUTER_CONFIG_DIR="$SCRIPT_DIR/vl-router/conf"
ROUTER_CONFIG="$ROUTER_CONFIG_DIR/vl-router.yml"

# ---------- 决定结果存储挂载方式 ----------
if [ -n "$HOST_DIR" ]; then
    mkdir -p "$HOST_DIR"
    STORAGE_MOUNT="$HOST_DIR:/app/storage/images"
    echo "[deploy] 结果存储: bind mount -> $HOST_DIR"
else
    docker volume create "$RESULT_VOLUME" >/dev/null
    STORAGE_MOUNT="$RESULT_VOLUME:/app/storage/images"
    echo "[deploy] 结果存储: 命名卷 -> $RESULT_VOLUME"
fi

# 模型缓存卷（首次为空时，服务启动会自行下载模型）
docker volume create "$MODEL_VOLUME" >/dev/null

# ---------- 本地 vLLM 容器（LOCAL_VLLM=1/true 时启用）----------
VLLM_ENV_ARGS=()
case "${LOCAL_VLLM:-}" in
    1|true|TRUE|yes|on)
        echo "[deploy] 本地 vLLM: 容器 $VLLM_CONTAINER_NAME, 端口 $VLLM_PORT, 模型 $VLLM_MODEL_NAME, GPU $VLLM_GPU_DEVICE"
        if docker ps --format '{{.Names}}' | grep -qx "$VLLM_CONTAINER_NAME"; then
            echo "[deploy] 本地 vLLM: 容器已在运行，复用"
        else
            if docker ps -a --format '{{.Names}}' | grep -qx "$VLLM_CONTAINER_NAME"; then
                echo "[deploy] 本地 vLLM: 启动已停止的容器 ..."
                docker start "$VLLM_CONTAINER_NAME" >/dev/null
            else
                if ! docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
                    echo "[deploy] 本地 vLLM: 镜像不存在，开始拉取（约 13GB，请耐心等待）..."
                    docker pull "$VLLM_IMAGE"
                fi
                docker volume create "$VLLM_MODEL_VOLUME" >/dev/null
                docker volume create "$VLLM_HF_VOLUME" >/dev/null
                echo "[deploy] 本地 vLLM: 创建容器 ..."
                docker run -d --name "$VLLM_CONTAINER_NAME" \
                    --restart unless-stopped \
                    --gpus "\"device=$VLLM_GPU_DEVICE\"" \
                    --network host \
                    --shm-size 8g \
                    -v "$VLLM_MODEL_VOLUME:/root/.paddlex" \
                    -v "$VLLM_HF_VOLUME:/root/.cache" \
                    -v "$SCRIPT_DIR/vllm_config.yml:/tmp/vllm_config.yml:ro" \
                    "$VLLM_IMAGE" \
                    paddleocr genai_server \
                        --model_name "$VLLM_MODEL_NAME" \
                        --host 0.0.0.0 --port "$VLLM_PORT" \
                        --backend vllm \
                        --backend_config /tmp/vllm_config.yml >/dev/null
            fi
        fi
        echo "[deploy] 本地 vLLM: 等待就绪（首次含模型下载 + 引擎初始化，最长 ${VLLM_READY_TIMEOUT}s）..."
        vllm_ready=0
        for i in $(seq 1 "$VLLM_READY_TIMEOUT"); do
            if curl -sf "http://127.0.0.1:$VLLM_PORT/v1/models" >/dev/null 2>&1; then
                vllm_ready=1
                echo "[deploy] 本地 vLLM: ✓ 就绪（用时约 ${i}s）"
                break
            fi
            if [ $((i % 30)) -eq 0 ]; then
                echo "[deploy] 本地 vLLM: 仍在启动... ${i}s（日志: docker logs $VLLM_CONTAINER_NAME）"
            fi
            sleep 1
        done
        if [ "$vllm_ready" -ne 1 ]; then
            echo "[deploy] ✗ 本地 vLLM ${VLLM_READY_TIMEOUT}s 内未就绪，请检查: docker logs $VLLM_CONTAINER_NAME" >&2
            exit 1
        fi
        # ---------- vl-router（常驻）：本地优先 + 远程溢出路由代理 ----------
        case "${VL_ROUTER:-1}" in
            0|false|FALSE|off|no)
                echo "[deploy] vl-router: VL_ROUTER=${VL_ROUTER} → 逃生口模式，OCR 直连本地 vLLM"
                OCR_VL_URL="http://host.docker.internal:$VLLM_PORT/v1"
                ;;
            *)
                echo "[deploy] vl-router: 构建镜像 $ROUTER_IMAGE ..."
                docker build -q -t "$ROUTER_IMAGE" "$SCRIPT_DIR/vl-router" >/dev/null
                mkdir -p "$ROUTER_CONFIG_DIR"
                if [ ! -f "$ROUTER_CONFIG" ]; then
                    echo "[deploy] vl-router: 生成初始配置 $ROUTER_CONFIG"
                    echo "[deploy]           （之后部署不覆盖此文件；直接编辑 5s 内热加载）"
                    if [ -n "$REMOTE_VL_URL" ]; then
                        REMOTES_BLOCK="remotes:
  - name: remote-0
    url: $REMOTE_VL_URL
    model_name: $REMOTE_VL_MODEL_NAME
    api_key: $REMOTE_VL_API_KEY
    window_seed: 32
    enabled: false   # 上线默认纯本地直通；热开远程：改为 true（5s 生效，无需重启任何容器）"
                    else
                        REMOTES_BLOCK="remotes: []   # 未配置 REMOTE_VL_URL：纯本地直通模式，可随时热添加远程后端"
                    fi
                    (
                        umask 077
                        cat > "$ROUTER_CONFIG" <<YML
# vl-router 运行时配置 —— 直接编辑本文件 5s 内热加载（deploy.sh 不覆盖已存在配置）
# 完整注释与全部可调项见 vl-router/config.example.yml
server:
  bind: 0.0.0.0
  port: $ROUTER_PORT

local:
  url: http://127.0.0.1:$VLLM_PORT/v1
  model_name: $VLLM_MODEL_NAME

$REMOTES_BLOCK

routing:
  local_low_water: 70
  local_high_water: 100
  window_min: 8
  window_max: 512
  aimd_target_p95_ms: 800
  aimd_interval_s: 10
  aimd_add_step: 16
  request_timeout_s: 600
  fallback_to_local: true
YML
                    )
                fi
                docker rm -f "$ROUTER_CONTAINER_NAME" >/dev/null 2>&1 || true
                # ulimit 必须显式抬高：容器默认 nofile=1024 与 aiohttp 连接池
                # limit=1024 顶格相等，高并发+远程慢请求积压时 fd 耗尽
                # （2026-12-15 事故：9482 次 accept 失败，抬到 65536 根治）
                docker run -d --name "$ROUTER_CONTAINER_NAME" \
                    --restart unless-stopped \
                    --network host \
                    --ulimit nofile=65536:65536 \
                    -v "$ROUTER_CONFIG_DIR:/etc/vl-router:ro" \
                    "$ROUTER_IMAGE" >/dev/null
                echo "[deploy] vl-router: 等待就绪..."
                router_ready=0
                for i in $(seq 1 30); do
                    if curl -sf "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null 2>&1; then
                        router_ready=1
                        echo "[deploy] vl-router: ✓ 就绪 (127.0.0.1:$ROUTER_PORT)"
                        break
                    fi
                    sleep 1
                done
                if [ "$router_ready" -ne 1 ]; then
                    echo "[deploy] ✗ vl-router 30s 内未就绪: docker logs $ROUTER_CONTAINER_NAME" >&2
                    exit 1
                fi
                OCR_VL_URL="http://host.docker.internal:$ROUTER_PORT/v1"
                ;;
        esac

        # OCR 容器覆盖 vLLM 相关配置（-e 优先于 --env-file；.env 本身不改动）
        # 模型名始终为本地名（= router 的 client_model_name；router 转发远程时自动改写）
        VLLM_ENV_ARGS=(
            --add-host=host.docker.internal:host-gateway
            -e VL_REC_SERVER_URL="$OCR_VL_URL"
            -e VL_REC_MODEL_NAME="$VLLM_MODEL_NAME"
            -e VL_REC_API_KEY=
        )
        ;;
    "")
        ;;
    *)
        echo "[deploy] 远程 vLLM 模式（使用 .env 的 VL_REC_SERVER_URL）"
        ;;
esac

# ---------- 重建容器 ----------
if [ -n "$(docker ps -aq -f name=^/${NAME}$)" ]; then
    echo "[deploy] 移除旧容器 $NAME ..."
    docker rm -f "$NAME" >/dev/null
fi

# ---------- GPU 挂载参数 ----------
GPU_ARGS=()
if [ -n "$GPU_DEVICE" ]; then
    GPU_ARGS=(--gpus "\"device=$GPU_DEVICE\"")
    echo "[deploy] GPU: 挂载设备 $GPU_DEVICE (确认 .env 的 LAYOUT_DEVICE=auto 或 gpu:N)"
else
    echo "[deploy] GPU: 未挂载 (CPU 模式; GPU 部署请设 GPU_DEVICE=0 等)"
fi

# ---------- CPU 限制参数（CPU_LIMIT 留空 = 不传 --cpus，按需使用宿主机全部核心）----------
CPU_ARGS=()
if [ -n "$CPU_LIMIT" ]; then
    CPU_ARGS=(--cpus="$CPU_LIMIT")
fi

echo "[deploy] 启动 $NAME (镜像 $IMAGE, 端口 $PORT, 内存 $MEM_LIMIT, CPU ${CPU_LIMIT:-不限制}) ..."
# ulimit 必须抬到 65536：容器默认 nofile=1024，高并发 + 慢远程时 OCR→router 的
# HTTP 连接池堆积会撑爆 fd 导致创建临时文件失败、整服务不可用（2026-12-18 故障：
# 833 个 ESTABLISHED 连接占满 1024，fd 峰值约 800 量级，默认上限无余量）。
docker run -d --name "$NAME" \
    --restart unless-stopped \
    --ulimit nofile=65536:65536 \
    --env-file .env \
    -e PORT="$PORT" \
    -p "$PORT:$PORT" \
    -v "$MODEL_VOLUME:/root/.paddlex" \
    -v "$STORAGE_MOUNT" \
    "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
    "${VLLM_ENV_ARGS[@]+"${VLLM_ENV_ARGS[@]}"}" \
    --memory="$MEM_LIMIT" \
    "${CPU_ARGS[@]+"${CPU_ARGS[@]}"}" \
    --health-cmd "curl -sf http://localhost:$PORT/health || exit 1" \
    --health-interval 30s --health-timeout 5s \
    --health-retries 3 --health-start-period 120s \
    "$IMAGE" >/dev/null

echo "[deploy] 已启动。等待服务就绪..."
for i in $(seq 1 30); do
    if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
        echo "[deploy] ✓ 服务就绪: http://localhost:$PORT  (容器: $NAME)"
        exit 0
    fi
    sleep 2
done
echo "[deploy] ✗ 60 秒内未就绪，请检查: docker logs $NAME" >&2
exit 1
