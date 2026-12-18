"""
PaddleOCR-VL CPU Service
========================
基于 FastAPI 的文档解析服务，版面分析默认在 CPU 完成（LAYOUT_DEVICE=auto 时
若环境具备 GPU 版 PaddlePaddle + 可用 NVIDIA GPU，自动切换到 GPU 运行），
VLM 推理转发到远程 GPU/PPU 机器上的 vLLM 服务。

启动方式:
    python main.py
    # 或
    uvicorn main:app --host 0.0.0.0 --port 8080

环境变量:
    见 .env.example
"""

import os
import re
import sys
import math
import uuid
import io
import json
import time
import asyncio
import logging
import tempfile
import shutil
import base64
import zipfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from typing import Optional, Union
from pathlib import Path

import numpy as np
import httpx
from PIL import Image as PILImage
from fastapi import (
    FastAPI, UploadFile, File, Form, HTTPException, Request, Depends
)
from fastapi.responses import JSONResponse, FileResponse
from pdf2image import convert_from_path, pdfinfo_from_path

from paddleocr import PaddleOCRVL

# ---------- 日志配置 ----------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# 是否输出第三方调试日志（如 python_multipart 的详细解析日志）
# 设置为 "true" 会输出大量 DEBUG 日志，默认关闭以减少日志噪音
LOG_THIRD_PARTY_DEBUG = os.getenv("LOG_THIRD_PARTY_DEBUG", "false").lower() == "true"

# 配置根日志器
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 降低第三方库的日志级别，减少噪音
# 如果启用了 LOG_THIRD_PARTY_DEBUG，则允许这些库输出 DEBUG 日志
_default_third_party_level = logging.DEBUG if LOG_THIRD_PARTY_DEBUG else logging.WARNING
for logger_name in [
    "httpcore",
    "httpx",
    "httpx2",      # paddlex VLM 识别后端的命名 logger，每个 vLLM 请求打一条 INFO
    "urllib3",
    "openai",        # OpenAI 客户端
    "PIL",
    "pdf2image",
    "paddle",
    "paddlex",
    "uvicorn.access",  # 减少访问日志
    "python_multipart",  # 表单解析详细日志
]:
    logging.getLogger(logger_name).setLevel(_default_third_party_level)

logger = logging.getLogger("paddleocr-vl")

# ⚠️ paddle 在 CUDA 初始化时（_resolve_layout_device 里的 is_compiled_with_cuda/
# device_count 调用）会把 root logger 级别重置为 WARNING——basicConfig 装的 handler
# 还在，但级别被抬高，此后所有应用 INFO 日志（Queued / Processing page / Completed
# 等）被静默丢弃，docker logs 里完全看不到。
# 对策：应用日志器自带显式级别 + 专属 stderr handler，propagate=False，
# 与 root logger 状态彻底解耦，第三方库无论如何重置 root 都不受影响。
logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
_app_log_handler = logging.StreamHandler()  # 默认 stderr，与 docker logs 兼容
_app_log_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))
logger.addHandler(_app_log_handler)
logger.propagate = False

# ---------- 全局配置 ----------
# vLLM 服务地址（保留原始值，健康检查会尝试不同端点）
VL_REC_SERVER_URL = os.getenv(
    "VL_REC_SERVER_URL", "http://127.0.0.1:8118/v1"
).rstrip("/")
VL_REC_API_KEY = os.getenv("VL_REC_API_KEY", "").strip() or None
VL_REC_MODEL_NAME = os.getenv("VL_REC_MODEL_NAME", "").strip() or None
# VLM 识别服务的最大并发请求数（paddlex 默认 200；本地 vLLM 部署可按服务端
# max-num-seqs 与显存情况调整，远程托管服务建议保持默认或调低避免触发限流）
VL_REC_MAX_CONCURRENCY = int(os.getenv("VL_REC_MAX_CONCURRENCY", "0")) or None
MAX_CONCURRENT_TASKS = int(os.getenv("MAX_CONCURRENT_TASKS", "2"))

# ---------- 页级批量调度器配置 ----------
# 旧架构用全局 _pipeline_lock 串行所有 OCR：任何时刻只有 1 页在推理，
# vLLM 长期吃不满（实测单页串行 1.55s/页，Running≤15、Waiting=0）。
# 新架构（实测 test.pdf@600DPI + L20 本地 vLLM）：
#   单实例多页窗口 predict（paddlex 原生跨页攒批）W=4 → 0.68s/页；
#   K 实例并行 × W 页窗口 K=4,W=4 → 0.34s/页（4.5×）。
# PARSE_POOL_SIZE:    PaddleOCRVL 实例池上限（懒创建，每实例 ~1.2GB 显存）。
#                     实例 0 复用模块加载期创建的 pipeline（保留启动 fail-fast）。
# PAGE_WINDOW_MAX:    单次 predict 窗口最大页数（跨页攒批的批大小）。
# PAGE_WINDOW_FILL_MS: 窗口凑页等待上限（毫秒）：待发页不足一窗时稍等再发车。
# 【2026-09-22 路B】页数闸（MAX_INFLIGHT_PAGES）已删除：库存控制收敛为
# 唯一的字节预算闸。库存 = 渲染中+各队列+版面/解析在飞的全部页数组，
# 渲染开始前预占、页完成时释放；内部队列全部无界，队列深度 = 库存分布观测值。
# FAIR_SHARE:         true 时单任务库存令牌数 ≤ (预算/单页估值)/活跃任务数；
#                     默认 false（纯 FIFO，单任务独跑时自动吃满全部预算）。
# 回退开关：PARSE_POOL_SIZE=1 且 PAGE_WINDOW_MAX=1 ≈ 旧版单页串行行为。
PARSE_POOL_SIZE = max(1, int(os.getenv("PARSE_POOL_SIZE", "4")))
PAGE_WINDOW_MAX = max(1, int(os.getenv("PAGE_WINDOW_MAX", "4")))
PAGE_WINDOW_FILL_MS = max(0, int(os.getenv("PAGE_WINDOW_FILL_MS", "200")))
FAIR_SHARE = os.getenv("FAIR_SHARE", "false").strip().lower() in ("1", "true", "yes", "on")
# 在飞页内存字节预算（MB）：全链路【唯一库存闸】（路B架构，结构性防 OOM）。
# 页从渲染开始前预占（估值），渲染完成按 nbytes×FOOTPRINT_FACTOR 校正，
# 页完成时释放。DPI/页面尺寸变化时自动适配。不允许为 0（无闸=秒级 OOM），
# 最低钳制 1024。配套公式：MEMORY_LIMIT ≈ 预算 + 12GB（实例宿主侧 ~8GB + 基础 ~4GB）。
INFLIGHT_MEMORY_BUDGET_MB = max(1024, int(os.getenv("INFLIGHT_MEMORY_BUDGET_MB", "8192")))
# 单页 footprint 预估值（渲染完成前占位用；A4@600DPI uint8≈104MB × 2.2 ≈ 230MB）
INFLIGHT_PAGE_ESTIMATE_MB = max(16, int(os.getenv("INFLIGHT_PAGE_ESTIMATE_MB", "240")))
# 原始数组 → 常驻 footprint 放大系数（predict 期间的 float 转换/裁剪等中间副本）
INFLIGHT_FOOTPRINT_FACTOR = max(1.0, float(os.getenv("INFLIGHT_FOOTPRINT_FACTOR", "2.2")))
# 单任务渲染并发上限（单任务独跑时的爆发力：批量化后解析 ~0.4s/页，
# 串行渲染+BGR ~1.1s/页 会成新瓶颈，需 2~3 路并行跟上）
PDF_RENDER_WORKERS_MAX = max(1, int(os.getenv("PDF_RENDER_WORKERS_MAX", "3")))
# 全局渲染流预算（所有任务合计的目标渲染并发，按活跃任务数均分、单任务封顶
# PDF_RENDER_WORKERS_MAX）。与页槽预算解耦——旧版公式 inflight//任务数 会让
# "调大在飞页"隐式放大渲染并发（24 槽 ×8 任务 → 24 条 600DPI 渲染流过订阅
# CPU/内存带宽，实测吞吐 -4%、峰值内存 25GB+）。渲染只需总能力 ≥ 解析能力
# （~1路≈0.9页/s × 6 ≈ 5.4页/s ≫ 解析上限 ~2页/s），6 为默认甜点。
PDF_RENDER_TOTAL_STREAMS = max(1, int(os.getenv("PDF_RENDER_TOTAL_STREAMS", "6")))

# ---------- 分级流水线（Stage Pipeline，2026-09-21）----------
# PIPELINE_MODE=window: 旧窗口制（4页整窗 predict；版面/VLM 交替产生波次+车队）
# PIPELINE_MODE=staged: 版面级→缓冲池→解析级，各级独立 worker 数/线程池/有界队列。
#   切分点为 paddlex 半内部 API（layout_det_model / get_layout_parsing_results，
#   钉死 paddlex==3.7.2），spike 已验证与 predict() 输出等价（相似度 100%/99.65%）。
# worker 配平依据 spike 实测：版面 0.05s/页（2 worker 供给能力 ~40页/s，富余）；
#   解析冷算 ~4-8s/页 → PARSE_WORKERS 即吞吐容量（8 worker ≈ 1.3-2 页/s）。
#   实例总数 = LAYOUT_WORKERS + PARSE_WORKERS，每个 ~1.2GB 显存，懒创建。
PIPELINE_MODE = os.getenv("PIPELINE_MODE", "window").strip().lower()
LAYOUT_WORKERS = max(1, int(os.getenv("LAYOUT_WORKERS", "2")))
LAYOUT_BATCH = max(1, int(os.getenv("LAYOUT_BATCH", "1")))
PARSE_WORKERS = max(1, int(os.getenv("PARSE_WORKERS", "8")))
# VLM 生成上限：留空 = paddlex 现行默认（4096，spike 核实）；设置后全服务生效
_vlm_mnt = os.getenv("VLM_MAX_NEW_TOKENS", "").strip()
VLM_MAX_NEW_TOKENS = int(_vlm_mnt) if _vlm_mnt else None

REDIS_URL = os.getenv("REDIS_URL", "").strip() or None
API_KEY = os.getenv("API_KEY", "").strip() or None
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "600"))
# 按请求 dpi 表单字段（POST /parse）的允许范围——硬约束，非配置项：
#   下限 144 = paddlex 官方 PDF 渲染默认（zoom 2.0 × 72dpi）；
#   上限 1000 防渲染侧内存事故：预取队列驻留页随 DPI² 膨胀，
#   1000DPI A4 ≈ 290MB/页 × 3页/任务 × 8任务 ≈ 7GB，叠加页槽字节预算
#   8GB 后最坏 ~18GB，24G 限制下仍安全。
# 用户不传 dpi 时用 PDF_RENDER_DPI（默认 600，最优默认值待实验校准）
PDF_DPI_MIN = 144
PDF_DPI_MAX = 1000
# 【路B】渲染预取深度（PDF_PREFETCH_PAGES）已退役：渲染队列无界，
# 库存由字节预算闸在"渲染开始前"统一控制（生产者抢配额即背压点）。
MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_SIZE", str(50 * 1024 * 1024)))
TASK_TTL = int(os.getenv("TASK_TTL", "3600"))
PORT = int(os.getenv("PORT", "8080"))

# Markdown 输出是否保留公式编号：paddlex 在 save_to_markdown 时把相邻的
# formula_number 块合并进公式（LaTeX \tag*{编号}），默认关闭会丢编号。
# 需要 paddlex >= 3.7（save_to_markdown(show_formula_number=...) 参数）。
SHOW_FORMULA_NUMBER = os.getenv("SHOW_FORMULA_NUMBER", "true").strip().lower() in ("1", "true", "yes", "on")

# reference 父块保留开关（默认开，见 _install_keep_reference_patch 的根因说明）。
# 请求级可通过 POST /parse 的 keep_reference 表单字段覆盖本默认值。
KEEP_REFERENCE = os.getenv("KEEP_REFERENCE", "true").strip().lower() in ("1", "true", "yes", "on")

# 页面方向自动纠正开关（默认关，速度优先）：开启后每页渲染完成时跑方向分类
# （度数 0/90/180/270），angle≠0 时矩阵转正再送版面/VLM，angle 记入 result.json
# 的页级字段。请求级可通过 POST /parse 的 auto_rotate 表单字段覆盖。
# ⚠️ 竖排版文档（古文/线装书）会被误判为 90° 旋转而错误转正——按文档类型开启。
AUTO_ROTATE = os.getenv("AUTO_ROTATE", "false").strip().lower() in ("1", "true", "yes", "on")

# 结果文件存储目录与保留策略
IMAGE_STORAGE_DIR = os.getenv("IMAGE_STORAGE_DIR", "/app/storage/images")
# 已完成任务的结果文件保留时长（秒）：
# - 已被下载过：自最后一次下载起保留 A（下载方已拿到结果，短保留）
# - 从未被下载：自完成起保留 B（给足取回窗口，长保留）
RESULT_TTL_DOWNLOADED = int(os.getenv("RESULT_TTL_DOWNLOADED_SECONDS", "3600"))          # A，默认 1 小时
RESULT_TTL_NOT_DOWNLOADED = int(os.getenv("RESULT_TTL_NOT_DOWNLOADED_SECONDS", "86400"))  # B，默认 24 小时

# 支持的文件类型
SUPPORTED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png", "bmp", "tiff", "tif"}

# 确保存储目录存在
os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)

# ---------- 版面分析设备选择 ----------
# LAYOUT_DEVICE 控制 PP-DocLayoutV3 版面分析（及其他本地小模型）运行的设备：
#   auto   - 自动探测：环境装了 GPU 版 PaddlePaddle 且有可用 NVIDIA GPU 时用 gpu:0，否则 cpu
#   cpu    - 强制 CPU（GPU 镜像上也可用，便于灰度对比）
#   gpu    - 使用 GPU 0 号卡（等价于 gpu:0）
#   gpu:N  - 使用第 N 号 GPU；显式指定 GPU 但不可用时启动即失败（不静默降级）
LAYOUT_DEVICE = os.getenv("LAYOUT_DEVICE", "auto").strip().lower()


def _resolve_layout_device(setting: str) -> str:
    """解析 LAYOUT_DEVICE 配置，返回传给 PaddleOCRVL 的 device 字符串。"""
    if setting == "cpu":
        return "cpu"

    # 先校验取值合法性，避免非法配置误报为 GPU 环境问题
    if setting != "auto" and not re.fullmatch(r"gpu(:\d+)?", setting):
        raise ValueError(
            f"Invalid LAYOUT_DEVICE={setting!r}. Expected: auto / cpu / gpu / gpu:N (e.g. gpu:0)."
        )

    # GPU 版 paddle 在容器未挂载 GPU 时 import 即抛 ImportError（libcuda.so.1 由
    # nvidia-container-toolkit 运行时注入），因此 import 也纳入探测范围
    try:
        import paddle
        cuda_ok = paddle.is_compiled_with_cuda()
        gpu_count = paddle.device.cuda.device_count() if cuda_ok else 0
    except Exception as e:
        if setting == "auto":
            logger.warning(
                f"LAYOUT_DEVICE=auto: GPU not usable in this environment ({e}), "
                "layout analysis will run on CPU"
            )
            return "cpu"
        raise RuntimeError(
            f"LAYOUT_DEVICE={setting} but GPU is not usable: {e}. "
            "Run the GPU image with --gpus (requires nvidia-container-toolkit), "
            "or set LAYOUT_DEVICE=cpu/auto."
        ) from e

    if setting == "auto":
        # 自动探测：GPU 可用则用 gpu:0，否则回退 CPU（现有 CPU 部署零感知）
        if cuda_ok and gpu_count > 0:
            logger.info("LAYOUT_DEVICE=auto: GPU detected, layout analysis will run on gpu:0")
            return "gpu:0"
        logger.info("LAYOUT_DEVICE=auto: no usable GPU, layout analysis will run on CPU")
        return "cpu"

    # 显式指定 GPU（gpu / gpu:N）：fail-fast，防止配置了 GPU 却静默跑在 CPU 上
    if setting == "gpu":
        setting = "gpu:0"
    if not cuda_ok:
        raise RuntimeError(
            f"LAYOUT_DEVICE={setting} but PaddlePaddle is compiled WITHOUT CUDA support. "
            "Rebuild the image with --build-arg BUILD_TARGET=gpu, or set LAYOUT_DEVICE=cpu/auto."
        )
    if gpu_count == 0:
        raise RuntimeError(
            f"LAYOUT_DEVICE={setting} but no GPU is visible in this container. "
            "Run with --gpus (requires nvidia-container-toolkit), or set LAYOUT_DEVICE=cpu/auto."
        )
    idx = int(setting.split(":", 1)[1]) if ":" in setting else 0
    if idx >= gpu_count:
        raise RuntimeError(
            f"LAYOUT_DEVICE={setting} but only {gpu_count} GPU(s) visible "
            f"(valid index: 0..{gpu_count - 1})."
        )
    return setting


LAYOUT_DEVICE_RESOLVED = _resolve_layout_device(LAYOUT_DEVICE)

# ---------- 初始化 PaddleOCRVL ----------
# 使用远程 vLLM 后端（本地没有 VLM 模型）；版面分析设备由 LAYOUT_DEVICE 控制
logger.info(f"Initializing PaddleOCRVL with remote vLLM backend: {VL_REC_SERVER_URL}")
logger.info(f"  vLLM API Key: {'Enabled' if VL_REC_API_KEY else 'Disabled'}")
logger.info(f"  vLLM Model: {VL_REC_MODEL_NAME or 'default'}")
logger.info(f"  Layout device: {LAYOUT_DEVICE_RESOLVED} (LAYOUT_DEVICE={LAYOUT_DEVICE})")

pipeline_kwargs = {
    "vl_rec_backend": "vllm-server",
    "vl_rec_server_url": VL_REC_SERVER_URL,
    "device": LAYOUT_DEVICE_RESOLVED,
}
if VL_REC_API_KEY:
    pipeline_kwargs["vl_rec_api_key"] = VL_REC_API_KEY
if VL_REC_MODEL_NAME:
    pipeline_kwargs["vl_rec_api_model_name"] = VL_REC_MODEL_NAME
if VL_REC_MAX_CONCURRENCY:
    pipeline_kwargs["vl_rec_max_concurrency"] = VL_REC_MAX_CONCURRENCY

try:
    pipeline = PaddleOCRVL(**pipeline_kwargs)
    logger.info("PaddleOCRVL initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize PaddleOCRVL: {e}")
    raise

# ---------- 任务管理 ----------
# 内存存储（无 Redis 时回退使用）
_memory_tasks: dict[str, dict] = {}

# Redis 客户端（可选）
redis_client = None


async def _get_redis():
    """延迟初始化 Redis 连接"""
    global redis_client
    if redis_client is None and REDIS_URL:
        import redis.asyncio as redis_async
        redis_client = redis_async.from_url(
            REDIS_URL, decode_responses=True
        )
        logger.info(f"Redis connected: {REDIS_URL}")
    return redis_client


async def get_task(task_id: str) -> Optional[dict]:
    """获取任务状态"""
    r = await _get_redis()
    if r:
        try:
            data = await r.get(f"task:{task_id}")
            return json.loads(data) if data else None
        except Exception as e:
            logger.warning(f"Redis get failed, fallback to memory: {e}")
    return _memory_tasks.get(task_id)


async def set_task(
    task_id: str,
    status: str,
    result: Optional[dict] = None,
    error: Optional[str] = None,
):
    """更新任务状态"""
    data = {
        "status": status,
        "result": result,
        "error": error,
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    r = await _get_redis()
    if r:
        try:
            await r.setex(f"task:{task_id}", TASK_TTL, json.dumps(data))
            return
        except Exception as e:
            logger.warning(f"Redis set failed, fallback to memory: {e}")
    _memory_tasks[task_id] = data


def _prune_memory_tasks() -> int:
    """清理内存存储中过期的任务，对齐 Redis setex(TASK_TTL) 的语义。

    Redis 模式下任务状态在每次 set_task 时刷新 TTL，到期自动过期；
    内存模式此前没有对应机制——每条任务都携带完整结果（全部页面的
    markdown + 版面 JSON，大文档单个任务可达数 MB），长期运行只增不减，
    最终耗尽内存。

    TTL 仅对终态（completed / failed）计时：
    queued/processing 期间 updated_at 不刷新（只在状态变更时写入），
    若对非终态也按 TASK_TTL 清理，处理超过 1 小时的长任务会在运行中
    被误删状态，轮询客户端将对活任务收到 404。
    非终态条目仅设 24h 僵尸兜底（协程异常残留时防止永久占用内存）。
    """
    if not _memory_tasks:
        return 0
    NON_TERMINAL_HARD_LIMIT = 86400  # 非终态条目的僵尸兜底上限（秒）
    now = datetime.now(timezone.utc)
    expired = []
    for tid, data in _memory_tasks.items():
        try:
            updated = datetime.fromisoformat(
                data["updated_at"].replace("Z", "+00:00")
            )
            age = (now - updated).total_seconds()
        except (KeyError, ValueError, AttributeError):
            age = float("inf")  # 无有效时间戳的条目视为过期
        if data.get("status") in ("completed", "failed"):
            if age > TASK_TTL:
                expired.append(tid)
        elif age > NON_TERMINAL_HARD_LIMIT:
            expired.append(tid)
    for tid in expired:
        del _memory_tasks[tid]
    return len(expired)


# ---------- 任务实时进度（页级） ----------
# 仅在任务处理期间驻留内存：process_document 解析出总页数后登记，
# 每处理完一页刷新，进入终态（completed/failed）时立即清除。
# 供 /status/{id}、/tasks、/tasks/{id} 与 /dashboard 看板展示
# 「第 x / 共 y 页」实时进度。
#
# 不写入 Redis / 不落盘：进度是执行进程的实时数据，任务只会在
# 本进程内执行，跨进程无查询意义；服务重启时处理中的任务本身也已中断。
_task_progress: dict[str, dict] = {}


def _progress_view(task_id: str) -> Optional[dict]:
    """构造任务进度的对外视图；无进度（排队未开始 / 已终态）返回 None"""
    p = _task_progress.get(task_id)
    if p is None:
        return None
    total = int(p.get("total_pages") or 0)
    done = int(p.get("processed_pages") or 0)
    return {
        "total_pages": total,
        "processed_pages": done,
        "percent": round(done * 100.0 / total, 1) if total > 0 else None,
        "started_at": p.get("started_at"),
    }


# ---------- 任务注册表（任务列表） ----------
# 与 _memory_tasks（存完整解析结果，供 /status 返回）分离的轻量元数据注册表：
#
#   内存层: _task_registry: dict[task_id, meta]，单条 ~200B，O(1) 查找
#   磁盘层: IMAGE_STORAGE_DIR/{task_id}/.meta.json（任务完成/下载时落盘）
#
# 磁盘标记与结果文件同目录、同生命周期：
#   - 服务重启后从磁盘标记重建注册表，下载历史/完成时间不丢失
#   - 清理任务文件（rmtree 目录）时记录随之消失，并同步删除内存条目，
#     列表不会无序扩张
#
# meta 字段:
#   task_id / filename / filesize / pages
#   status: queued | processing | completed | failed
#   created_at / completed_at / failed_at
#   download_count / downloaded_at(首次) / last_downloaded_at(最近一次)
_task_registry: dict[str, dict] = {}
_META_FILE = ".meta.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _task_dir(task_id: str) -> Path:
    return Path(IMAGE_STORAGE_DIR) / task_id


def _registry_upsert(task_id: str, **fields) -> dict:
    """更新注册表条目（仅内存；持久化时机见 _write_marker 调用点）"""
    entry = _task_registry.setdefault(task_id, {"task_id": task_id})
    entry.update(fields)
    return entry


def _write_marker(task_id: str) -> None:
    """将注册表条目落盘为任务目录内的 .meta.json。

    仅在任务目录已存在时写入（completed/failed/下载时刻）。
    内容为几百字节的小文件，直接同步写，无需线程池。
    """
    entry = _task_registry.get(task_id)
    d = _task_dir(task_id)
    if entry is None or not d.is_dir():
        return
    try:
        (d / _META_FILE).write_text(
            json.dumps(entry, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as e:
        logger.warning(f"[{task_id}] Failed to write meta marker: {e}")


def _read_marker(task_dir: Path) -> Optional[dict]:
    p = task_dir / _META_FILE
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def _registry_load_from_disk() -> int:
    """启动时从磁盘标记重建内存注册表（在线程池中执行）"""
    storage = Path(IMAGE_STORAGE_DIR)
    if not storage.exists():
        return 0
    loaded = 0
    for d in storage.iterdir():
        if not d.is_dir():
            continue
        meta = _read_marker(d)
        if meta and meta.get("task_id"):
            _task_registry[meta["task_id"]] = meta
            loaded += 1
    return loaded


def _entry_deadline(entry: dict, dir_mtime: float) -> float:
    """计算条目对应任务文件的过期时刻（unix 时间戳）。

    规则:
      completed + 已下载   -> last_downloaded_at + RESULT_TTL_DOWNLOADED   (A)
      completed + 未下载   -> completed_at       + RESULT_TTL_NOT_DOWNLOADED (B)
      failed / 字段缺失    -> 目录 mtime          + RESULT_TTL_DOWNLOADED   (A)
    """
    if entry.get("status") == "completed":
        if entry.get("download_count"):
            anchor = _parse_iso(entry.get("last_downloaded_at"))
            if anchor:
                return anchor.timestamp() + RESULT_TTL_DOWNLOADED
        done = _parse_iso(entry.get("completed_at"))
        if done:
            return done.timestamp() + RESULT_TTL_NOT_DOWNLOADED
    return dir_mtime + RESULT_TTL_DOWNLOADED


def _registry_mark_downloaded(task_id: str) -> None:
    """记录一次成功下载：计数 + 刷新最近下载时间（决定 A 保留期起点）"""
    entry = _registry_upsert(task_id)
    entry["download_count"] = int(entry.get("download_count", 0) or 0) + 1
    entry["last_downloaded_at"] = _now_iso()
    if not entry.get("downloaded_at"):
        entry["downloaded_at"] = entry["last_downloaded_at"]
    _write_marker(task_id)  # 目录必然存在（文件刚从该目录读出），同步持久化


def _task_view(entry: dict) -> dict:
    """注册表条目 → 对外任务视图（GET /tasks 列表与 GET /tasks/{id} 详情共用）"""
    tid = entry.get("task_id")
    dl_count = int(entry.get("download_count", 0) or 0)
    st = entry.get("status", "unknown")

    # 计算过期时间：仅对已产生文件目录的任务（completed/failed）有意义
    expires_at = None
    retention = None
    try:
        mtime = _task_dir(tid).stat().st_mtime
    except OSError:
        mtime = None
    if st in ("completed", "failed") and mtime is not None:
        deadline = _entry_deadline(entry, mtime)
        expires_at = (
            datetime.fromtimestamp(deadline, tz=timezone.utc)
            .isoformat().replace("+00:00", "Z")
        )
        if st == "completed":
            retention = "downloaded" if dl_count else "not_downloaded"

    return {
        "task_id": tid,
        "filename": entry.get("filename"),
        "filesize": entry.get("filesize"),
        "pages": entry.get("pages"),
        "dpi": entry.get("dpi"),  # 请求指定的 PDF 渲染分辨率（None = 服务默认）
        "keep_reference": entry.get("keep_reference"),  # reference 父块保留开关（解析后值）
        "auto_rotate": entry.get("auto_rotate"),  # 页面方向自动纠正开关（解析后值）
        "status": st,
        "progress": _progress_view(tid),  # 仅处理中有值（页级实时进度）
        "downloaded": dl_count > 0,
        "download_count": dl_count,
        "created_at": entry.get("created_at"),
        "completed_at": entry.get("completed_at"),
        "failed_at": entry.get("failed_at"),
        "last_downloaded_at": entry.get("last_downloaded_at"),
        "retention": retention,
        "expires_at": expires_at,
    }


# ---------- 并发控制 ----------
semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)

# 阻塞操作的线程池（避免阻塞事件循环）
# PDF 渲染、OCR 推理、文件 I/O 都是同步阻塞操作，必须在线程池中执行
# 流式渲染 + 预取后，每个任务可能同时占用「渲染线程 + 推理线程」，
# 因此上限翻倍并留出 I/O 余量
_blocking_executor = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_TASKS * 2 + 4,
    thread_name_prefix="ocr-blocking",
)

# ---------- 页级批量调度器（替代全局 pipeline 锁） ----------
class MemoryBudget:
    """在飞页内存字节预算闸门（异步、令牌制）。

    与页计数信号量并联的第二道闸门：计数闸调吞吐，字节闸保内存。
    生命周期: acquire(估值) → [adjust(实测值)] → release(令牌)。
    - acquire: 已占用 > 0 且再加估值会超预算时等待；空闲时单页超预算也放行
      （预算是软下限，避免大页永久死锁）
    - adjust: 拿到真实页面数组后按 nbytes×系数 校正记账（可短暂超预算，
      由后续 acquire 的等待自然消化，不阻塞在飞页）
    - release/adjust 允许从同步上下文调用（内部转 create_task）
    """

    def __init__(self, total_bytes: int):
        self._total = max(1, total_bytes)
        self._used = 0
        self._held: dict = {}          # token -> 已记账字节
        self._next_token = 0
        self._cond = asyncio.Condition()

    @property
    def used(self) -> int:
        return self._used

    @property
    def total(self) -> int:
        return self._total

    async def acquire(self, est_bytes: int) -> int:
        est = max(1, int(est_bytes))
        async with self._cond:
            while self._used > 0 and self._used + est > self._total:
                await self._cond.wait()
            token = self._next_token
            self._next_token += 1
            self._held[token] = est
            self._used += est
            self._cond.notify_all()
            return token

    async def adjust(self, token: int, actual_bytes: int) -> None:
        async with self._cond:
            if token not in self._held:
                return
            self._used += int(actual_bytes) - self._held[token]
            self._held[token] = int(actual_bytes)
            self._cond.notify_all()

    async def release(self, token: int) -> None:
        async with self._cond:
            b = self._held.pop(token, 0)
            self._used -= b
            self._cond.notify_all()


# ---------- 流水线可观测性：各环节积压瀑布 ----------
# 背景：paddlex predict() 把「版面→裁剪→VLM扇出→组装」封在一个同步调用里，
# 环节间积压不可见，调优只能靠猜。本探针在 5 个边界加计数（只读，不改行为）：
#   ① 渲染队列（每任务预取队列深度）
#   ② 页槽闸门（等待槽位的派发协程数 + 等待时长）
#   ③ 待发队列（已入调度器、等 worker 凑窗的页数 + 最老页龄）
#   ④ 解析 worker（每 worker 状态：凑窗中/predict中 + 窗口年龄）
#   ⑤ VLM 请求层（客户端在飞 = paddlex内排队 + 网络上 + 引擎内；
#      引擎 Running/Waiting 来自 vLLM /metrics；两者之差 ≈ paddlex 内部
#      信号量(max_concurrency=200/实例)排队的区域请求数——原盲区）
class PipelineProbe:
    def __init__(self):
        self.render_queues: dict = {}            # task_id -> 预取队列
        self.slot_waiters = 0                    # 正在等页槽的派发协程数
        self.slot_wait_samples = deque(maxlen=200)
        self.submit_ts = deque()                 # 待发页提交时刻（FIFO 近似对齐 _pending）
        self.worker_state: dict = {}             # worker_id -> {state,pages,since}
        self.vlm_outstanding = 0                 # 客户端视角在飞 VLM 请求
        self.vlm_calls_total = 0
        self.vlm_latencies = deque(maxlen=300)
        self.engine_running = None               # vLLM /metrics 轮询值
        self.engine_waiting = None
        self.window_durations = deque(maxlen=200)
        # staged 模式专用
        self.layout_durations = deque(maxlen=200)   # 版面级单页耗时(s)
        self.parse_durations = deque(maxlen=200)    # 解析级单页耗时(s)
        self.buffer_pages = 0                       # 版面缓冲池当前深度
        self.render_remaining: dict = {}             # Q1: task_id -> 待渲染页数
        self.buffer_oldest = None                   # 缓冲池最老页入池时刻(monotonic)

    def set_worker(self, k: int, state: str, pages: int = 0):
        self.worker_state[k] = {"state": state, "pages": pages,
                                "since": time.monotonic()}

    def snapshot(self) -> dict:
        now = time.monotonic()
        eng = ((self.engine_running or 0) + (self.engine_waiting or 0)
               if self.engine_running is not None else None)
        lat = sorted(self.vlm_latencies)
        wnd = sorted(self.window_durations)
        sw = sorted(self.slot_wait_samples)

        def pct(a, p):
            return round(a[min(len(a) - 1, int(len(a) * p))] * 1000) if a else None
        return {
            "render": {
                "tasks": len(self.render_queues),
                "queued_pages": sum(q.qsize() for q in self.render_queues.values()),
                "per_task": {t[:8]: q.qsize() for t, q in self.render_queues.items()},
            },
            "slot_gate": {
                "waiters": self.slot_waiters,
                "avg_wait_s": round(sum(sw) / len(sw), 2) if sw else None,
                "max_wait_s": round(sw[-1], 2) if sw else None,
            },
            "pending": {
                "pages": len(self.submit_ts),
                "oldest_s": round(now - self.submit_ts[0], 1) if self.submit_ts else 0,
            },
            "workers": {
                str(k): {"state": v["state"], "pages": v["pages"],
                         "age_s": round(now - v["since"], 1)}
                for k, v in self.worker_state.items()
            },
            "vlm": {
                "client_outstanding": self.vlm_outstanding,
                "paddlex_internal_queue": (max(0, self.vlm_outstanding - eng)
                                           if eng is not None else None),
                "engine_running": self.engine_running,
                "engine_waiting": self.engine_waiting,
                "lat_p50_ms": pct(lat, 0.5),
                "lat_p95_ms": pct(lat, 0.95),
                "calls_total": self.vlm_calls_total,
            },
            "windows": {
                "p50_s": round(wnd[len(wnd) // 2], 1) if wnd else None,
                "p90_s": round(wnd[int(len(wnd) * 0.9)], 1) if wnd else None,
            },
            "buffer": {
                "pages": self.buffer_pages,
                "oldest_s": round(now - self.buffer_oldest, 1)
                if self.buffer_oldest else 0,
            },
            "q1_unrendered": sum(self.render_remaining.values()),
            "q4_vlm_inflight": self.vlm_outstanding,
            "stages": {
                "layout_p50_s": (round(sorted(self.layout_durations)[
                    len(self.layout_durations) // 2], 2)
                    if self.layout_durations else None),
                "layout_p90_s": (round(sorted(self.layout_durations)[
                    int(len(self.layout_durations) * 0.9)], 2)
                    if self.layout_durations else None),
                "parse_p50_s": (round(sorted(self.parse_durations)[
                    len(self.parse_durations) // 2], 2)
                    if self.parse_durations else None),
                "parse_p90_s": (round(sorted(self.parse_durations)[
                    int(len(self.parse_durations) * 0.9)], 2)
                    if self.parse_durations else None),
            },
        }


pipeline_probe = PipelineProbe()


def _install_vlm_probe():
    """包装 paddlex GenAIClient.create_chat_completion：客户端在飞/延迟计数。"""
    try:
        from paddlex.inference.models.common.genai import GenAIClient
        orig = GenAIClient.create_chat_completion
        if getattr(orig, "_vlm_probe", False):
            return

        def wrapped(self, messages, *, return_future=False, **kwargs):
            pipeline_probe.vlm_outstanding += 1
            pipeline_probe.vlm_calls_total += 1
            t0 = time.monotonic()

            def _done(_=None):
                pipeline_probe.vlm_outstanding -= 1
                pipeline_probe.vlm_latencies.append(time.monotonic() - t0)
            try:
                out = orig(self, messages, return_future=return_future, **kwargs)
            except Exception:
                _done()
                raise
            if return_future and hasattr(out, "add_done_callback"):
                out.add_done_callback(_done)
                return out
            _done()
            return out

        wrapped._vlm_probe = True
        GenAIClient.create_chat_completion = wrapped
        logger.info("Pipeline probe: VLM client counter installed")
    except Exception as e:
        logger.warning(f"Pipeline probe: VLM counter install failed: {e}")


_install_vlm_probe()


# ---------- reference 父块保留（paddlex filter_overlap_boxes 修复，2026-09-24）----------
# 根因：paddlex 的 filter_overlap_boxes（paddleocr_vl/uilts.py）函数开头硬删所有
# label=reference 的版面框——那本是覆盖完整多行引用的父块。父块被删后只剩逐行
# reference_content 子块，引用被拆成单行分别送 VLM（调用次数翻倍、断行拼接易错）。
# 修复：reference 父块与 reference_content 子块一起参与标准重叠去重——子块面积小
# 且几乎被父块包含 → 子块被删、父块保留，引用整块送 VLM 识别。
# 实现：包装而非复制 paddlex 源码——把 reference 框临时改名为 reference_content
# （重叠去重中的中性标签，与 reference 唯一的区别是不被开头硬删），调用原版函数
# 裁决，再把幸存者改回 reference 标签。paddlex 升级后本包装依旧按签名调用原函数，
# 不存在源码拷贝漂移问题。
# 开关传递：filter_overlap_boxes 在 executor 线程内被同步调用，用 threading.local
# 按线程传递（staged 的 _stage_crop / window 的 predict 调用点进入 paddlex 前设置；
# 未设置时回落服务默认 KEEP_REFERENCE）。
_KEEP_REFERENCE_TLS = threading.local()
_ORIG_FILTER_OVERLAP_BOXES = None
# 任务级开关注册表：task_id → keep_reference（process_document 登记、终态注销，
# 调度器按页所属 task_id 查询）。dict 读写 GIL 安全；登记先于页面提交、注销后于
# 全部页 future 完成（process_document 的 finally），无窗口期竞态。
_TASK_KEEP_REF: dict = {}


def _filter_overlap_boxes_keep_reference(layout_det_res, layout_shape_mode):
    """filter_overlap_boxes 包装：线程开关关闭时透传原版；开启时保留 reference 父块。"""
    if not getattr(_KEEP_REFERENCE_TLS, "keep", KEEP_REFERENCE):
        return _ORIG_FILTER_OVERLAP_BOXES(layout_det_res, layout_shape_mode)

    # 无 reference 框（绝大多数页面）→ 零改动直通
    ref_coords = set()
    renamed = []
    for box in layout_det_res.get("boxes", []):
        if box.get("label") == "reference":
            coord = box.get("coordinate")
            if coord is not None:
                ref_coords.add(tuple(coord))
            renamed.append(dict(box, label="reference_content"))
        else:
            renamed.append(box)
    if not ref_coords:
        return _ORIG_FILTER_OVERLAP_BOXES(layout_det_res, layout_shape_mode)

    out = _ORIG_FILTER_OVERLAP_BOXES(
        dict(layout_det_res, boxes=renamed), layout_shape_mode)
    # 原版入口有 deepcopy，改回标签不会波及调用方输入
    for box in out.get("boxes", []):
        if (box.get("label") == "reference_content"
                and tuple(box.get("coordinate", ())) in ref_coords):
            box["label"] = "reference"
    return out


def _install_keep_reference_patch():
    """替换 paddlex 的 filter_overlap_boxes（uilts 定义处 + 所有 from-import 绑定）。"""
    global _ORIG_FILTER_OVERLAP_BOXES
    try:
        import paddlex.inference.pipelines.paddleocr_vl.uilts as _uilts
    except ImportError as e:
        logger.warning(f"keep-reference patch: paddlex uilts 不可导入，跳过: {e}")
        return
    orig = _uilts.filter_overlap_boxes
    if getattr(orig, "_keep_ref_patch", False):
        return  # 已安装（热重载防重入）
    _ORIG_FILTER_OVERLAP_BOXES = orig
    _filter_overlap_boxes_keep_reference._keep_ref_patch = True
    patched = _filter_overlap_boxes_keep_reference
    _uilts.filter_overlap_boxes = patched
    # pipeline.py 等模块顶部 `from .uilts import filter_overlap_boxes` 持有独立
    # 绑定（predict() 路径与 benchmarked 包装方法均经它调用），逐一替换
    rebound = ["uilts"]
    for mod in list(sys.modules.values()):
        if mod is not _uilts and getattr(mod, "filter_overlap_boxes", None) is orig:
            mod.filter_overlap_boxes = patched
            rebound.append(getattr(mod, "__name__", "?"))
    logger.info(
        f"keep-reference patch installed: filter_overlap_boxes patched in "
        f"{rebound} (default={'keep' if KEEP_REFERENCE else 'drop'})")


_install_keep_reference_patch()


# ---------- 页面方向自动纠正（auto_rotate，2026-09-24）----------
# 渲染层方案：页面渲染成 BGR 后、提交调度器前做方向分类+转正。两种
# PIPELINE_MODE（staged/window）通吃，不依赖 paddlex predict 内部流程
# （staged 直调 layout_det_model 会绕过 doc_preprocessor，故不能只传
# use_doc_orientation_classify 给实例）。分类用 paddlex doc_preprocessor
# 子管线（内含 PP-DocOrientation 小模型 ~32MB，GPU 推理几十 ms/页），
# 单份共享实例 + 锁串行调用。angle（实测输出为度数 0/90/180/270，非 0-3）
# 逆数据流记录：(task_id, page_label) → 度数，组装 pages 时查表写入 result.json。
_DOC_ORI_PIPELINE = None
_DOC_ORI_CALL_LOCK = threading.Lock()
_DOC_ORI_INIT_LOCK = threading.Lock()
# 任务级开关（同 _TASK_KEEP_REF 模式：process_document 登记、终态注销）
_TASK_AUTO_ROTATE: dict = {}
# 页级角度记录：(task_id, page_label) → angle 度数（None = 未测/失败）
_TASK_PAGE_ANGLE: dict = {}


def _get_doc_ori_pipeline():
    """懒加载共享的方向分类子管线（失败标记 False 不再重试，功能优雅降级）。"""
    global _DOC_ORI_PIPELINE
    if _DOC_ORI_PIPELINE is not None:
        return _DOC_ORI_PIPELINE or None
    with _DOC_ORI_INIT_LOCK:
        if _DOC_ORI_PIPELINE is not None:
            return _DOC_ORI_PIPELINE or None
        try:
            from paddlex import create_pipeline
            _DOC_ORI_PIPELINE = create_pipeline(
                "doc_preprocessor", device=LAYOUT_DEVICE_RESOLVED)
            logger.info("auto-rotate: doc_preprocessor pipeline ready "
                        f"(device={LAYOUT_DEVICE_RESOLVED})")
        except Exception as e:
            logger.warning(f"auto-rotate: classify pipeline init failed: {e}")
            _DOC_ORI_PIPELINE = False
    return _DOC_ORI_PIPELINE or None


def _classify_and_rotate(arr: np.ndarray, task_id: str, page_label: str):
    """方向分类 + 转正（executor 线程内执行）。返回 (ndarray, angle|None)。"""
    if not _TASK_AUTO_ROTATE.get(task_id, False):
        return arr, None
    try:
        pipe = _get_doc_ori_pipeline()
        if pipe is None:
            return arr, None
        # 单实例模型，锁串行（几十 ms/页 × ~2页/s，无竞争压力）
        with _DOC_ORI_CALL_LOCK:
            r = list(pipe([arr], use_doc_orientation_classify=True,
                          use_doc_unwarping=False))[0]
        angle = r.get("angle")
        out = r.get("output_img")
        if angle is not None and out is not None:
            # 90° 的倍数旋转是无损矩阵变换；0 度时 output_img 即原图（直接传 arr 免拷贝）
            _TASK_PAGE_ANGLE[(task_id, page_label)] = int(angle)
            return (out if angle != 0 else arr), int(angle)
        _TASK_PAGE_ANGLE[(task_id, page_label)] = None
        return arr, None
    except Exception as e:
        logger.warning(
            f"[{task_id}] orientation classify failed on {page_label}: {e}")
        _TASK_PAGE_ANGLE[(task_id, page_label)] = None
        return arr, None

_RE_ENG_RUNNING = re.compile(
    r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M)
_RE_ENG_WAITING = re.compile(
    r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M)


async def _engine_metrics_poller():
    """轮询 vLLM /metrics（2s）：引擎真实队列 Running/Waiting（⑤的引擎侧）。"""
    base = re.sub(r"/v1/?$", "", VL_REC_SERVER_URL)
    client = httpx.AsyncClient(timeout=2.0)
    try:
        while True:
            await asyncio.sleep(2)
            try:
                r = await client.get(base + "/metrics")
                if r.status_code == 200:
                    t = r.text
                    pipeline_probe.engine_running = int(
                        sum(float(m) for m in _RE_ENG_RUNNING.findall(t)))
                    pipeline_probe.engine_waiting = int(
                        sum(float(m) for m in _RE_ENG_WAITING.findall(t)))
                else:
                    pipeline_probe.engine_running = None
                    pipeline_probe.engine_waiting = None
            except Exception:
                pipeline_probe.engine_running = None
                pipeline_probe.engine_waiting = None
    finally:
        await client.aclose()


def _predict_with_keep(instance, inputs, keep_reference: bool):
    """window 模式的 predict 入口：进 paddlex 前设线程开关（filter_overlap_boxes
    在本线程内被同步调用，能读到）。markdown_ignore_labels=[]: md 包含全部检出
    内容（paddlex 默认忽略 number/footnote/header/footer/aside_text 等 7 类标签）。
    """
    _KEEP_REFERENCE_TLS.keep = bool(keep_reference)
    return list(instance.predict(inputs, markdown_ignore_labels=[]))


# PaddleOCRVL 单实例非线程安全 → 每个实例绑定一个 worker 协程严格串行调用；
# 并发来自「多页窗口批量 predict（跨页攒批）」+「多实例池」两个维度。
class PageBatchScheduler:
    """全局页窗口调度器：所有任务的页面统一在此攒批、派发、路由回传。

    机制:
      - 库存闸（路B）: MemoryBudget 字节预算是全链路唯一闸门——页在【渲染
        开始前】预占配额（估值），渲染后按实测校正，页完成时释放；预算满时
        生产者阻塞在抢配额处（唯一背压点）。内部队列全部无界，队列深度
        即库存在各环节的真实分布（可观测）。页数信号量已删除。
      - 窗口组装: 空闲 worker 从待发队列取至多 PAGE_WINDOW_MAX 页一次 predict；
        不足一窗时最多等 PAGE_WINDOW_FILL_MS 凑页
      - 实例池: 懒创建至 PARSE_POOL_SIZE 个；积压出现即唤醒下一个 worker
      - 结果路由: predict(多页) 按输入顺序返回（已实测验证），按位置 zip 回传；
        另做首尾页尺寸一致性校验，异常时触发逐页重试兜底，绝不静默错配
      - 失败隔离: 整窗失败 → 单页窗口逐页重试一次 → 仍失败才把异常抛给该页
      - 调度公平: FIFO 先到先得——单任务独跑自动占满全部实例与预算
        （单任务多页并发 OCR）；多任务自动均摊。FAIR_SHARE=true 时再对
        单任务令牌数设 (预算/单页估值)/活跃任务数 上限
      - 渲染解耦: 渲染并发由 PDF_RENDER_TOTAL_STREAMS 独立控制
    """

    def __init__(self, first_instance, executor: ThreadPoolExecutor):
        self._instances = [first_instance]        # 实例 0 = 模块加载期创建的 pipeline
        self._executor = executor
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending: asyncio.Queue = asyncio.Queue()  # (task_id, input_ref, future) | None(关闭哨兵)
        # 路B：字节预算是唯一库存闸（页数信号量已删除）
        self._budget = MemoryBudget(INFLIGHT_MEMORY_BUDGET_MB << 20)
        self._inflight = 0                              # 在飞页数（=预算令牌数，观测用）
        self._workers: list = []
        self._inflight_by_task: dict[str, int] = {}
        self._token_owner: dict = {}   # token -> task_id（守恒对账：任务结束强制回收）
        self._active_tasks: set = set()                 # 处于解析阶段的任务（自适应渲染并发用）
        self._closing = False
        self._windows_run = 0
        self._pages_done = 0

    # ----- 生命周期 -----

    async def start(self):
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        self._ensure_worker(0)

    async def close(self):
        self._closing = True
        for _ in list(self._workers):
            await self._pending.put(None)   # 每个 worker 一个关闭哨兵
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    # ----- 任务登记（活跃任务数：公平分享与渲染自适应的分母）-----

    def task_started(self, task_id: str):
        self._active_tasks.add(task_id)

    def task_finished(self, task_id: str):
        self._active_tasks.discard(task_id)
        self._inflight_by_task.pop(task_id, None)
        # 守恒兜底：强制回收该任务名下未归还的令牌——无论哪条路径漏还，任务结束
        # 即回收，杜绝孤儿令牌累积关闭字节闸（2026-12-01 全链路死锁事故根因兜底）
        leaked = [t for t, tid in self._token_owner.items() if tid == task_id]
        for t in leaked:
            logger.warning(
                f"[leak-guard] reclaim leaked page-slot token {t} "
                f"of finished task {task_id[:8]}"
            )
            self.release_page_slot(task_id, t)
        # 泄漏守护：全部任务结束而库存未清零 = 有令牌未归还（守恒对账）
        if not self._active_tasks and self._inflight > 0:
            logger.warning(
                f"[leak-guard] all tasks finished but inflight={self._inflight} "
                f"(budget_used={self._budget.used >> 20}MB) — 疑似库存令牌泄漏，请检查"
            )

    @property
    def active_task_count(self) -> int:
        return max(1, len(self._active_tasks))

    def suggested_render_workers(self) -> int:
        """单任务渲染并发建议值：由全局渲染流预算均分（与页槽预算解耦）。

        总渲染流 ≈ PDF_RENDER_TOTAL_STREAMS，按活跃任务数均分；单任务独跑
        封顶 PDF_RENDER_WORKERS_MAX（渲染需跟上解析），多任务收敛防
        600DPI 渲染流过订阅 CPU/内存带宽（渲染只需总能力 ≥ 解析能力）。
        """
        return max(
            1, min(PDF_RENDER_WORKERS_MAX,
                   -(-PDF_RENDER_TOTAL_STREAMS // self.active_task_count))
        )

    def stats(self) -> dict:
        return {
            "pool_size": PARSE_POOL_SIZE,
            "instances_created": len(self._instances),
            "workers": len(self._workers),
            "window_max": PAGE_WINDOW_MAX,
            "active_tasks": len(self._active_tasks),
            "inflight_pages": self._inflight,
            "inflight_bytes_mb": (self._budget.used >> 20) if self._budget else None,
            "memory_budget_mb": INFLIGHT_MEMORY_BUDGET_MB or None,
            "pending_pages": self._pending.qsize(),
            "pages_done": self._pages_done,
            "windows_run": self._windows_run,
            "fair_share": FAIR_SHARE,
        }

    # ----- 库存闸（路B：字节预算唯一闸门，渲染开始前预占）-----

    async def acquire_page_slot(self, task_id: str):
        """预占一页库存配额，返回令牌（页完成时凭令牌释放）。

        全链路唯一背压点：预算满时在此阻塞（渲染随之停摆）。
        库存覆盖页的完整生命期：渲染中→队列→版面→缓冲→解析→完成。
        """
        pipeline_probe.slot_waiters += 1
        _t0 = time.monotonic()
        try:
            while True:
                if FAIR_SHARE:
                    est = max(1, INFLIGHT_PAGE_ESTIMATE_MB << 20)
                    cap = max(1, (self._budget.total // est) // self.active_task_count)
                    if self._inflight_by_task.get(task_id, 0) >= cap:
                        await asyncio.sleep(0.05)
                        continue
                token = await self._budget.acquire(INFLIGHT_PAGE_ESTIMATE_MB << 20)
                self._token_owner[token] = task_id
                self._inflight += 1
                self._inflight_by_task[task_id] = self._inflight_by_task.get(task_id, 0) + 1
                return token
        finally:
            pipeline_probe.slot_waiters -= 1
            pipeline_probe.slot_wait_samples.append(time.monotonic() - _t0)

    def release_page_slot(self, task_id: str, token=None):
        self._token_owner.pop(token, None)
        self._inflight -= 1
        c = self._inflight_by_task.get(task_id, 0)
        if c <= 1:
            self._inflight_by_task.pop(task_id, None)
        else:
            self._inflight_by_task[task_id] = c - 1
        self._budget_op("release", token)

    def adjust_slot_footprint(self, token, raw_nbytes: int):
        """拿到真实页面数组后，把预占估值校正为 nbytes×放大系数。"""
        if token is None or raw_nbytes <= 0:
            return
        actual = int(raw_nbytes * INFLIGHT_FOOTPRINT_FACTOR)
        self._budget_op("adjust", token, actual)

    def _budget_op(self, op: str, token, *args):
        """从同步上下文调度字节预算操作（done_callback / finally 均可调用）。"""
        if token is None or self._budget is None or self._loop is None:
            return
        try:
            self._loop.create_task(getattr(self._budget, op)(token, *args))
        except RuntimeError:
            pass  # 事件循环已关闭（进程退出路径），记账无需再修正

    # ----- 提交 -----

    async def submit_page(self, task_id: str, input_ref) -> list:
        """提交一页（调用方须已持有页槽），阻塞至该页结果返回。

        返回该页的 predict 结果列表（通常 1 个 PaddleOCRVLResult）。
        """
        fut = self._loop.create_future()
        pipeline_probe.submit_ts.append(time.monotonic())
        await self._pending.put((task_id, input_ref, fut))
        # 积压加深 → 懒扩容下一个实例 worker（不阻塞提交方，创建在线程池进行）
        backlog = self._pending.qsize()
        if backlog >= PAGE_WINDOW_MAX and len(self._workers) < PARSE_POOL_SIZE:
            self._ensure_worker(len(self._workers))
        return await fut

    # ----- worker / 实例池 -----

    def _ensure_worker(self, k: int):
        if self._closing or k >= PARSE_POOL_SIZE or len(self._workers) > k:
            return
        self._workers.append(asyncio.create_task(self._worker(k)))

    async def _get_instance(self, k: int):
        """懒创建第 k 个实例（线程池执行，避免阻塞事件循环；~1s + ~1.2GB 显存）"""
        while len(self._instances) <= k:
            idx = len(self._instances)
            logger.info(
                f"[scheduler] creating pipeline instance #{idx} (pool={PARSE_POOL_SIZE})"
            )
            inst = await self._loop.run_in_executor(
                self._executor, lambda: PaddleOCRVL(**pipeline_kwargs)
            )
            self._instances.append(inst)
        return self._instances[k]

    async def _worker(self, k: int):
        try:
            instance = await self._get_instance(k)
        except Exception as e:
            # 实例 0 恒在（模块加载期创建），扩容失败只损失并发度不影响可用性
            logger.error(f"[scheduler] instance #{k} creation failed: {e}")
            return
        while not self._closing:
            window = None
            try:
                pipeline_probe.set_worker(k, "collect")
                window = await self._collect_window(k)
                if window is None:      # 关闭哨兵
                    break
                if not window:
                    continue
                pipeline_probe.set_worker(k, "predict", len(window))
                await self._run_window(instance, window)
            except asyncio.CancelledError:
                pipeline_probe.worker_state.pop(k, None)
                # close()/进程退出：窗口内未决 future 一并取消（提交方随之解除阻塞）
                for _t, _i, fut in (window or []):
                    if not fut.done():
                        fut.cancel()
                raise
            except Exception as e:
                # 双保险（_run_window 内部已捕获并逐页重试）：任何意外都不允许
                # 让窗口内 future 悬空，否则提交方将永久阻塞、页槽泄漏
                logger.exception(f"[scheduler] worker #{k} unexpected error: {e}")
                for _t, _i, fut in (window or []):
                    if not fut.done():
                        fut.set_exception(e)

    async def _collect_window(self, k: int) -> Optional[list]:
        """取一个窗口的页：首块必等；不足一窗时最多再等 PAGE_WINDOW_FILL_MS 凑页。

        窗口内允许混合不同尺寸/DPI 的页面（predict 接受异构 ndarray 列表，
        回传顺序哨兵 _order_sane 逐页自检，混窗安全）。
        """
        first = await self._pending.get()
        if first is None:
            await self._pending.put(None)   # 哨兵回填，让其他 worker 也能退出
            return None
        window = [first]
        if pipeline_probe.submit_ts:
            pipeline_probe.submit_ts.popleft()
        deadline = self._loop.time() + PAGE_WINDOW_FILL_MS / 1000.0
        while len(window) < PAGE_WINDOW_MAX and not self._closing:
            remaining = deadline - self._loop.time()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(self._pending.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if item is None:
                await self._pending.put(None)
                break
            window.append(item)
            if pipeline_probe.submit_ts:
                pipeline_probe.submit_ts.popleft()
        # 仍有积压 → 懒扩容（下一个 worker 自己会去创建实例）
        if self._pending.qsize() > 0:
            self._ensure_worker(k + 1)
        return window

    async def _run_window(self, instance, window: list):
        inputs = [e[1] for e in window]
        # reference 父块保留：predict 整窗一次调用，无法逐页切换开关——
        # 全窗一致则精确生效；混合时回落服务默认（罕见：仅不同开关的任务撞窗）
        flags = {_TASK_KEEP_REF.get(t, KEEP_REFERENCE)
                 for (t, _i, _f) in window}
        if len(flags) == 1:
            keep = flags.pop()
        else:
            keep = KEEP_REFERENCE
            logger.warning(
                f"[scheduler] mixed keep_reference in window "
                f"({len(window)}p), fallback to default"
            )
        t0 = self._loop.time()
        try:
            results = await self._loop.run_in_executor(
                self._executor,
                # markdown_ignore_labels=[]: md 包含全部检出内容（paddlex 默认
                # 忽略 number/footnote/header/footer/aside_text 等 7 类标签）
                lambda: _predict_with_keep(instance, inputs, keep)
            )
            if len(results) != len(window) or not self._order_sane(window, results):
                raise RuntimeError(
                    f"predict returned {len(results)}/{len(window)} results "
                    "or order/shape mismatch"
                )
            self._windows_run += 1
            for (_tid, _inp, fut), res in zip(window, results):
                self._pages_done += 1
                if not fut.done():
                    fut.set_result([res])
        except asyncio.CancelledError:
            for _tid, _inp, fut in window:
                if not fut.done():
                    fut.cancel()
            raise
        except Exception as e:
            logger.warning(
                f"[scheduler] window({len(window)}p) failed: "
                f"{type(e).__name__}: {e}; retrying per-page"
            )
            await self._retry_per_page(instance, window)
        finally:
            elapsed = self._loop.time() - t0
            pipeline_probe.window_durations.append(elapsed)
            logger.info(
                f"[scheduler] window {len(window)}p done in {elapsed:.2f}s "
                f"({elapsed / max(1, len(window)):.2f}s/page, inflight={self._inflight})"
            )

    async def _retry_per_page(self, instance, window: list):
        """窗口整体失败后的兜底：逐页单独重试一次，把失败范围缩到真正的坏页"""
        for _tid, input_ref, fut in window:
            if fut.done():
                continue
            try:
                results = await self._loop.run_in_executor(
                    self._executor,
                    lambda i=input_ref, k=_TASK_KEEP_REF.get(
                        _tid, KEEP_REFERENCE): _predict_with_keep(
                        instance, [i], k)
                )
                if not fut.done():
                    fut.set_result(results)
                    self._pages_done += 1
            except Exception as e2:
                if not fut.done():
                    fut.set_exception(e2)

    @staticmethod
    def _order_sane(window: list, results: list) -> bool:
        """回传顺序哨兵：首尾页结果尺寸应与输入数组一致（仅 ndarray 输入可校验）。

        paddlex 升级若改变返回顺序/数量，这里触发逐页重试兜底，绝不静默错配。
        """
        for entry, res in ((window[0], results[0]), (window[-1], results[-1])):
            arr = entry[1]
            if not isinstance(arr, np.ndarray):
                continue
            try:
                j = res.json
                r = j.get("res", j) if isinstance(j, dict) else {}
                w, h = r.get("width"), r.get("height")
            except Exception:
                continue
            if w is not None and h is not None and (
                w != arr.shape[1] or h != arr.shape[0]
            ):
                return False
        return True


# ---------- 分级流水线（PIPELINE_MODE=staged）----------
# 与 predict() 等价的 model_settings（spike 逐字段核实 2026-09-21）
_STAGED_MODEL_SETTINGS = {
    "use_doc_preprocessor": False,
    "use_layout_detection": True,
    "use_chart_recognition": False,
    "use_seal_recognition": False,
    "use_ocr_for_image_block": False,
    "format_block_content": False,
    "merge_layout_blocks": True,
    "markdown_ignore_labels": [],
    "return_layout_polygon_points": True,
}


def _as_bgr_array(ref):
    """str 路径回退（PIL 解码失败的上传图片）→ cv2 读成 BGR ndarray。"""
    if isinstance(ref, str):
        import cv2
        arr = cv2.imread(ref)
        if arr is None:
            raise RuntimeError(f"cannot read image file: {ref}")
        return arr
    return ref


def _stage_layout(pipe, imgs: list) -> list:
    """S3 版面级：直调 layout_det_model（绕过 predict 外壳，省 ~0.7-1.2s/次开销）。"""
    return list(pipe.layout_det_model(
        imgs, threshold=None, layout_nms=None, layout_unclip_ratio=None,
        layout_merge_bboxes_mode=None, layout_shape_mode="auto",
        filter_overlap_boxes=False,
    ))


# ---------- BUG1 目录章号召回（2026-12-10，未上线）----------
# PP-DocLayoutV3 把孤立粗体章号识为低分 number/aside_text 框（实测 0.06-0.074），
# 低于 draw_threshold 0.5 被丢弃，幸存 content 块左缘把章号列挡在裁剪外 → VLM 丢编号。
# 修复：补一遍低阈值检测仅取孤儿章号框，几何过滤（左缘外、纵向在 content 内）后
# 并入 content 块的 coordinate + polygon_points（prepare_page 按多边形裁剪）。
# 正常页无孤儿框 → 不动 det → 裁剪逐字节不变（42 页正常语料 0 触发实测）。
# 回滚：env CHAPTER_NUM_RECALL=0。仅 staged 路径。
CHAPTER_NUM_RECALL = os.getenv("CHAPTER_NUM_RECALL", "1").strip().lower() not in (
    "0", "false", "no", "off")
_RECALL_ORPHAN_LABELS = ("number", "aside_text")
_RECALL_MIN_SCORE = 0.03


def _recall_chapter_numbers(pipe, img, det):
    """召回低分章号框并入相邻 content 裁剪框；无孤儿框时原样返回 det。"""
    if not CHAPTER_NUM_RECALL:
        return det
    contents = [b for b in det.get("boxes", [])
                if b.get("label") == "content" and b.get("score", 0) > 0.5]
    if not contents:
        return det
    low = list(pipe.layout_det_model(
        [img], threshold=_RECALL_MIN_SCORE, layout_nms=None,
        layout_unclip_ratio=None, layout_merge_bboxes_mode=None,
        layout_shape_mode="auto", filter_overlap_boxes=False))[0]
    orphans = [b for b in low.get("boxes", [])
               if b.get("label") in _RECALL_ORPHAN_LABELS
               and _RECALL_MIN_SCORE <= b.get("score", 0) < 0.5]
    if not orphans:
        return det
    # 原始坐标快照：避免就地改写 x0 污染后续孤儿的邻接判定
    orig = {id(c): list(c["coordinate"]) for c in contents}
    for o in orphans:
        ox0, oy0, ox1, oy1 = o["coordinate"]
        for c in contents:
            cx0, cy0, cx1, cy1 = orig[id(c)]
            if oy0 >= cy0 - 20 and oy1 <= cy1 + 20 and ox1 <= cx0 + 30 and ox0 < cx0:
                new_x0 = min(cx0, ox0)
                if new_x0 == c["coordinate"][0]:
                    continue
                c["coordinate"][0] = new_x0
                pp = c.get("polygon_points")
                if pp is not None:
                    pp = np.asarray(pp, dtype=float)
                    # 防御（2026-12-15 审计）：paddlex extract_custom_vertices
                    # 全凹多边形时返回空 list → asarray 得 (0,) 一维空数组，
                    # pp[:,0] 抛 IndexError。形状非 (N≥1,2) 时跳过 polygon 改写，
                    # 仅保留 coordinate 扩边（裁剪仍正确，polygon 由 prepare_page 兜底）。
                    if pp.ndim == 2 and pp.shape[0] >= 1 and pp.shape[1] >= 2:
                        left = pp[:, 0].min()
                        pp[pp[:, 0] == left, 0] = new_x0
                        c["polygon_points"] = pp
                logger.info(
                    f"[chapter-recall] merged {o.get('label')} "
                    f"score={o.get('score', 0):.3f} content x0 {cx0}->{new_x0}")
    return det


# ---------- 内容块 refine：墨迹外扩① + 抹无页码尾点线② + 超阈切条③（2026-12-11）----------
# 移植自实验反馈/ocr.py 本地验证稳定的三步预处理，仅作用于 label==content 块。
# ① 像素墨迹投影外扩（不依赖检测分数，覆盖无低分框的漏扩）；② 仅抹"最后高字形之后
# 的纯点线尾带"（有页码行保留）；③ >950k px 或 >16 行按行间空白切条、识别后回拼。
# 正常散文/公式页标签为 text/inline_formula 等、无 content 大块 → 不命中（吞吐实测 unaffected）。
# 回滚：env LAYOUT_CONTENT_REFINE=0（回落 CHAPTER_NUM_RECALL 旧扩边）。
LAYOUT_CONTENT_REFINE = os.getenv("LAYOUT_CONTENT_REFINE", "1").strip().lower() not in (
    "0", "false", "no", "off")
CONTENT_MAX_PIXELS = 950_000
CONTENT_MAX_LINES = 16
CONTENT_MIN_LINES = 6


def _rect_corners(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _expand_content_box(gray, box, all_boxes):
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    band_h = y2 - y1
    if band_h <= 0 or x2 <= x1:
        return [x1, y1, x2, y2]
    x_lo_limit, x_hi_limit = 0, w
    y_lo_limit, y_hi_limit = 0, h
    for ob in all_boxes:
        ox1, oy1, ox2, oy2 = [int(round(v)) for v in ob]
        if [ox1, oy1, ox2, oy2] == [x1, y1, x2, y2]:
            continue
        if min(y2, oy2) - max(y1, oy1) > 4:
            if ox2 <= x1 + 4:
                x_lo_limit = max(x_lo_limit, ox2)
            elif ox1 >= x2 - 4:
                x_hi_limit = min(x_hi_limit, ox1)
        if min(x2, ox2) - max(x1, ox1) > 4:
            if oy2 <= y1 + 4:
                y_lo_limit = max(y_lo_limit, oy2)
            elif oy1 >= y2 - 4:
                y_hi_limit = min(y_hi_limit, oy1)
    col_ink = (gray[y1:y2, :] < 235).sum(axis=0)
    edge_thresh = max(4, int(0.25 * band_h))
    c = 0
    while c < x1 and col_ink[c] >= edge_thresh:
        c += 1
    x_lo_limit = max(x_lo_limit, c)
    c = w - 1
    while c >= x2 and col_ink[c] >= edge_thresh:
        c -= 1
    x_hi_limit = min(x_hi_limit, c + 1)
    border_thresh = int(0.50 * band_h)
    max_expand = max(48, int(0.12 * w))
    max_gap = max(36, int(0.08 * w))
    pad = max(6, int(0.008 * w))
    found_left = None
    gap = 0
    for col in range(x1 - 1, max(x_lo_limit, x1 - max_expand) - 1, -1):
        ink = int(col_ink[col])
        if 2 <= ink <= border_thresh:
            found_left = col
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
    new_x1 = max(x_lo_limit, found_left - pad) if found_left is not None else x1
    found_right = None
    gap = 0
    for col in range(x2, min(x_hi_limit, x2 + max_expand)):
        ink = int(col_ink[col])
        if 2 <= ink <= border_thresh:
            found_right = col
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
    new_x2 = min(x_hi_limit, found_right + 1 + pad) if found_right is not None else x2
    new_y1, new_y2 = y1, y2
    for _ in range(8):
        if new_y1 <= y_lo_limit:
            break
        if int((gray[new_y1, new_x1:new_x2] < 235).sum()) >= 2:
            new_y1 -= 1
        else:
            break
    for _ in range(8):
        if new_y2 >= y_hi_limit:
            break
        if int((gray[new_y2 - 1, new_x1:new_x2] < 235).sum()) >= 2:
            new_y2 += 1
        else:
            break
    return [new_x1, new_y1, new_x2, new_y2]


def _find_text_line_bands(ink_mask, box_w, y_offset=0):
    row_ink = ink_mask.sum(axis=1)
    in_line = row_ink > max(2, int(0.003 * box_w))
    lines = []
    start = None
    for r, flag in enumerate(in_line):
        if flag and start is None:
            start = r
        elif not flag and start is not None:
            if r - start >= 5:
                lines.append((y_offset + start, y_offset + r))
            start = None
    if start is not None and len(in_line) - start >= 5:
        lines.append((y_offset + start, y_offset + len(in_line)))
    return lines


def _split_tall_content_box(gray, box, max_pixels=CONTENT_MAX_PIXELS,
                            max_lines=CONTENT_MAX_LINES, min_lines=CONTENT_MIN_LINES):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0 or box_h <= 0:
        return [[x1, y1, x2, y2]]
    lines = _find_text_line_bands(gray[y1:y2, x1:x2] < 235, box_w, y_offset=y1)
    n_lines = len(lines)
    if n_lines <= min_lines or (box_w * box_h <= max_pixels and n_lines <= max_lines):
        return [[x1, y1, x2, y2]]
    span_h = max(1, lines[-1][1] - lines[0][0])
    avg_pitch = span_h / n_lines
    eff_max = min(max_lines, max(min_lines, int(max_pixels / max(box_w * avg_pitch, 1.0))))
    strips = []
    cur_start = 0
    cur_top = y1
    while cur_start < n_lines:
        rem = n_lines - cur_start
        if rem <= eff_max and box_w * (y2 - cur_top) <= max_pixels:
            strips.append([x1, cur_top, x2, y2])
            break
        hi = cur_start
        for idx in range(cur_start, n_lines - 1):
            count = idx - cur_start + 1
            if count > eff_max:
                break
            mid_y = (lines[idx][1] + lines[idx + 1][0]) // 2
            if box_w * (mid_y - cur_top) <= max_pixels or count <= min_lines:
                hi = idx
            else:
                break
        lo = max(cur_start + max(3, min_lines // 2) - 1, hi - max(2, eff_max // 2))
        lo = min(lo, hi)
        # 尾轮保护（2026-12-15 越界事故）：行少框大（大留白页少量文字）时
        # count<=min_lines 豁免会把 hi 推到最后一行，lines[k+1] 越界整任务失败。
        # 剩余行已无内部间隙可切 → 整体作为最后一条 strip 收尾（超像素由
        # VLM 前降采样帽兜底）。移植源 实验反馈/ocr.py 同有此隐患。
        if hi >= n_lines - 1:
            strips.append([x1, cur_top, x2, y2])
            break
        n_strips_est = max(2, math.ceil(rem / max(eff_max, 1)))
        target_len = rem / n_strips_est
        candidates = []
        for k in range(lo, hi + 1):
            gap_h = lines[k + 1][0] - lines[k][1]
            if gap_h > 0:
                candidates.append((k, gap_h))
        if not candidates:
            strips.append([x1, cur_top, x2, y2])
            break
        max_gap_h = max(g for _, g in candidates)
        best_k = min(
            (c for c in candidates if c[1] >= 0.8 * max_gap_h),
            key=lambda c: (-c[1] if max_gap_h >= 1.5 * min(g for _, g in candidates) else 0,
                           abs((c[0] - cur_start + 1) - target_len)),
        )[0]
        split_y = (lines[best_k][1] + lines[best_k + 1][0]) // 2
        strips.append([x1, cur_top, x2, split_y])
        cur_top = split_y
        cur_start = best_k + 1
    return strips


def _strip_unterminated_dot_leaders(image_arr, box):
    h, w = image_arr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    box_w = x2 - x1
    if box_w <= 0 or y2 <= y1:
        return
    region = image_arr[y1:y2, x1:x2]
    gray = region.mean(axis=2) if region.ndim == 3 else region
    ink = gray < 235
    lines = _find_text_line_bands(ink, box_w)
    min_tail_span = max(60, int(0.08 * box_w))
    for ly0, ly1 in lines:
        lh = ly1 - ly0
        band = ink[ly0:ly1, :]
        has_ink = band.any(axis=0)
        if not has_ink.any():
            continue
        ys_top = np.argmax(band, axis=0)
        ys_bot = lh - 1 - np.argmax(band[::-1, :], axis=0)
        col_h = np.where(has_ink, ys_bot - ys_top + 1, 0)
        tall_thresh = max(7, int(0.35 * lh))
        tall_cols = np.where(col_h >= tall_thresh)[0]
        if len(tall_cols) == 0:
            continue
        last_tall = int(tall_cols[-1])
        text_end = last_tall + 1
        while text_end < box_w and has_ink[text_end]:
            text_end += 1
        tail = band[:, text_end:]
        if tail.shape[1] == 0:
            continue
        tail_cols = np.where(tail.any(axis=0))[0]
        if len(tail_cols) < 10 or int(tail_cols[-1] - tail_cols[0]) < min_tail_span:
            continue
        tail_rows = np.where(tail.sum(axis=1) >= 4)[0]
        if len(tail_rows) == 0:
            continue
        r0, r1 = int(tail_rows[0]), int(tail_rows[-1])
        if (r1 - r0 + 1) <= max(7, int(0.32 * lh)):
            lead_end = 0
            for c in range(min(6, tail.shape[1])):
                if tail[:max(0, r0 - 1), c].any() or tail[r1 + 2:, c].any():
                    lead_end = c + 1
            cut_x = min(box_w, text_end + lead_end)
            region[ly0:ly1, cut_x:] = 255


# 裁片尺寸守卫阈值（2026-12-18 故障）：墨迹外扩/切条在极端情况下可能产出
# 宽或高极小（如 1348×4px）的退化 content 裁片，被 paddlex PaddleOCRVLProcessor
# 以 400 拒绝，单页失败拖垮整本书。此处过滤掉极端长条裁片（<10px）避免其
# 进入 VLM。合法正文/公式裁片远大于此阈值，不影响正常识别。
MIN_CROP_EDGE = 10

def _pixel_size_ok(px_size) -> bool:
    """PIL 裁片尺寸守卫：宽和高均 ≥ MIN_CROP_EDGE（px_size=(w,h)）。

    仅用于"模型已报 400 后"的事后裁决（2026-12-18 修正版）：模型能识别的
    小裁片照常通过（不误伤），只有"模型报错 + 边确实过小"才忽略该退化块。
    """
    try:
        w, h = (int(v) for v in px_size)
    except (TypeError, ValueError):
        return False
    return w >= MIN_CROP_EDGE and h >= MIN_CROP_EDGE


def _refine_layout_boxes(image_arr, boxes):
    # 空白页/零检测框页：paddlex LayoutAnalysisProcess.apply 返回 np.array([])
    # 而非 list；numpy>=2.2 对空数组布尔判断抛 ValueError（2026-12-14 事故，
    # 移植自 实验反馈/ocr.py 的 `if not boxes` 在旧 numpy 仅警告）。len() 通吃。
    if boxes is None or len(boxes) == 0:
        return boxes, []
    gray = (image_arr.mean(axis=2).astype(np.uint8)
            if image_arr.ndim == 3 else image_arr.astype(np.uint8))
    all_coords = [b["coordinate"] for b in boxes if "coordinate" in b]
    new_boxes = []
    split_groups = []
    for b in boxes:
        if b.get("label") != "content" or "coordinate" not in b:
            new_boxes.append(b)
            continue
        expanded = _expand_content_box(gray, b["coordinate"], all_coords)
        _strip_unterminated_dot_leaders(image_arr, expanded)
        strips = _split_tall_content_box(gray, expanded)
        if len(strips) > 1:
            split_groups.append({"parent_bbox": expanded, "child_bboxes": strips})
        for sub_coord in strips:
            nb = dict(b)
            nb["coordinate"] = sub_coord
            corners = _rect_corners(sub_coord)
            if nb.get("quad") is not None:
                nb["quad"] = corners
            if nb.get("polygon_points") is not None:
                nb["polygon_points"] = corners
            new_boxes.append(nb)
    next_order = 1
    for nb in new_boxes:
        if nb.get("order") is not None:
            nb["order"] = next_order
            next_order += 1
    return new_boxes, split_groups


def _bbox_close(a, b, tol=3):
    return len(a) == 4 and len(b) == 4 and all(abs(x - y) <= tol for x, y in zip(a, b))


def _merge_split_content_blocks(blocks, split_groups):
    """把切条识别结果按 child 顺序回拼为父 content 块（PaddleOCRVLBlock 适配）。"""
    if not split_groups or not blocks:
        return
    for group in split_groups:
        children = group["child_bboxes"]
        parent = group["parent_bbox"]
        matched = []
        child_pos = 0
        for idx, blk in enumerate(blocks):
            if child_pos >= len(children):
                break
            if getattr(blk, "label", None) == "content" and _bbox_close(
                    getattr(blk, "bbox", []), children[child_pos]):
                matched.append(idx)
                child_pos += 1
        if len(matched) < 2:
            continue
        first = blocks[matched[0]]
        parts = [re.sub(r"\n{2,}", "\n", (getattr(blocks[i], "content", "") or "").strip())
                 for i in matched]
        first.content = "\n".join(p for p in parts if p)
        first.bbox = list(parent)
        corners = _rect_corners(parent)
        if getattr(first, "quad", None) is not None:
            first.quad = corners
        if getattr(first, "polygon_points", None) is not None:
            first.polygon_points = corners
        for idx in reversed(matched[1:]):
            blocks.pop(idx)


# ---------- 扩面死循环检测：点线 + 递增编号 + 通用重复短语（全部块类型）----------
_RUNAWAY_COUNTER_MIN_RUN = 8
_REPEAT_PHRASE_MIN_RUN = 20
_COUNTER_TOKEN = re.compile(r"\b(\d+(?:\.\d+)*)\.(\d+)\b")
_REPEAT_PHRASE = re.compile(r"(\S{1,12}?)(?:\s*\1){%d,}" % (_REPEAT_PHRASE_MIN_RUN - 1))


def _find_runaway_counter_loop(text, min_run=_RUNAWAY_COUNTER_MIN_RUN):
    for line in text.splitlines():
        if "<table" in line or "</td>" in line:
            continue
        matches = [(m.group(1), int(m.group(2))) for m in _COUNTER_TOKEN.finditer(line)]
        if len(matches) < min_run:
            continue
        run = 1
        for i in range(1, len(matches)):
            prev_pref, prev_n = matches[i - 1]
            cur_pref, cur_n = matches[i]
            if cur_pref == prev_pref and cur_n == prev_n + 1:
                run += 1
                if run >= min_run:
                    return True
            else:
                run = 1
    return False


def _is_loop_pathology(text: str) -> bool:
    """点线 run / 递增编号 run / 通用重复短语 run，任一命中即病态（全块类型）。"""
    if not text:
        return False
    if _is_dot_loop(text):
        return True
    if _find_runaway_counter_loop(text):
        return True
    return bool(_REPEAT_PHRASE.search(text))


def _stage_crop(pipe, img, det, keep_reference: bool):
    """S3b 裁剪级：版面检测完成后裁剪区域，产出 VLM 待识别条目。

    返回 (blocks, vlm_entries, has_spotting, drop_figures)。
    blocks = 全部版面块（含图片等非VLM块）；vlm_entries = 需发VLM的区域。

    keep_reference: reference 父块保留开关（True=引用整块送 VLM）。prepare_page
    内部会同步调用 filter_overlap_boxes，进 paddlex 前设线程开关即可被其读到。
    """
    MIN_PX, MAX_PX = 112896, 1003520
    IMAGE_LABELS = ["image", "image_caption", "chart", "chart_caption", "seal"]
    cfg = {
        "layout_shape_mode": "auto",
        "merge_layout_blocks": True,
        "image_labels": IMAGE_LABELS + ["chart", "seal"],
        "use_chart_recognition": False,
        "use_seal_recognition": False,
        "ocr_min_pixels": MIN_PX, "ocr_max_pixels": MAX_PX,
        "table_min_pixels": MIN_PX, "table_max_pixels": MAX_PX,
        "chart_min_pixels": MIN_PX, "chart_max_pixels": MAX_PX,
        "formula_min_pixels": MIN_PX, "formula_max_pixels": MAX_PX,
        "seal_min_pixels": MIN_PX, "seal_max_pixels": MAX_PX,
    }
    _KEEP_REFERENCE_TLS.keep = bool(keep_reference)
    if LAYOUT_CONTENT_REFINE:
        new_boxes, split_groups = _refine_layout_boxes(img, det.get("boxes", []))
        det["boxes"] = new_boxes
        det["_split_groups"] = split_groups
    else:
        det = _recall_chapter_numbers(pipe, img, det)
    result = pipe._paddleocr_vl_prepare_page_serial_benchmarked(
        (0, img, det, [], cfg))
    (_i, blocks, vlm_entries, has_spotting, drop_figures) = result
    return blocks, vlm_entries, has_spotting, drop_figures


# ---------- BUG2 目录点线死循环：检测 + 单块重试（2026-12-10，未上线）----------
# 密集点线目录块在 greedy 解码下概率性陷入"……"重复循环、吃光 max_new_tokens，
# 后续条目全丢。vLLM 引擎级 run-to-run 非确定性使同参数重跑即可离开循环吸引子，
# 故重试=重采样（plain 重滚 + temp 采样），候选集含原输出、保留最优 →
# 健康块 no-op、质量退化构造为 0；假阳性只多付延迟。仅 staged 路径（生产模式）。
# 回滚：env VLM_LOOP_RETRY=0。实测门槛 dot_ratio>0.5 + ≥30 连续点号 run，
# 健康点线(0.22-0.30)与循环(~0.9)分离清晰，正常书 20 页 0 触发。
VLM_LOOP_RETRY = os.getenv("VLM_LOOP_RETRY", "1").strip().lower() not in (
    "0", "false", "no", "off")
_LOOP_DOT_RUN = re.compile(r"(?:[…\.·]\s*){30,}")
_LOOP_CJK = re.compile(r"[一-鿿]")


def _dot_ratio(text: str) -> float:
    ns = sum(1 for ch in text if not ch.isspace())
    # 字符集只含省略号/句点/间隔号（2026-12-15 审计：原 "…\.·" 在普通字符串里
    # 含字面反斜杠，LaTeX 公式的反斜杠被误计为点号，抬高 dot_ratio 致假阳性）
    d = sum(1 for ch in text if ch in "….·")
    return d / max(1, ns)


def _entry_lines(text: str) -> int:
    """含 ≥2 个汉字的行数=真实条目数，用作重试质量评分（越多越好）。"""
    return sum(1 for ln in text.splitlines() if len(_LOOP_CJK.findall(ln)) >= 2)


def _is_dot_loop(text: str) -> bool:
    return _dot_ratio(text) > 0.5 and bool(_LOOP_DOT_RUN.search(text))


def _run_vlm_with_crop_guard(pipe, batch_dict, has_spotting, vlm_kwargs):
    """整批 VLM 识别 + 事后尺寸守卫（2026-12-18 修正版）。

    正常路径：调 paddlex 原 batch 并发识别（性能无损）。
    异常路径（任一块 400 等 BadRequestError）：退化到逐块重发，精确定位坏块；
      坏块边 < MIN_CROP_EDGE 视为畸形退化块 → 置空结果忽略（模型已确诊报错，
      不误伤能识别的正常块）；块不小仍报错 → 属真实异常，原样上抛。
    """
    import openai
    try:
        pipe._paddleocr_vl_run_vl_recognition_batches(
            batch_dict, has_spotting, vlm_kwargs)
        return
    except openai.BadRequestError:
        logger.warning(
            "[crop-guard] batch VLM 400; degrade to per-block to locate bad crop")
    except Exception:
        # 非 BadRequestError（传输/超时等）不归因于裁片，保持批量失败
        raise

    # 退化路径：对每个 pixel 桶逐块识别；坏块占位、好块保留
    for pixel_key, bd in batch_dict.items():
        images = bd.get("images") or []
        queries = bd.get("queries") or []
        results = bd.get("vlm_results") or [{} for _ in images]
        for idx, (img, query) in enumerate(zip(images, queries)):
            base = dict(min_pixels=pixel_key[0], max_pixels=pixel_key[1],
                        max_new_tokens=vlm_kwargs.get("max_new_tokens") or 4096)
            try:
                r = list(pipe.vl_rec_model.predict(
                    [{"image": img, "query": query}], **base))[0]
                results[idx] = r
            except openai.BadRequestError as e:
                try:
                    px = img.size
                except AttributeError:
                    px = (0, 0)
                if not _pixel_size_ok(px):
                    # 模型报错 + 边确实过小 → 退化块，忽略（空占位保持索引对齐）
                    logger.warning(
                        f"[crop-guard] ignore degenerate crop size={px!s} "
                        f"idx={idx} pixel={pixel_key}: {str(e)[:120]}")
                    results[idx] = {"result": ""}
                    continue
                raise
            except Exception:
                raise
        bd["vlm_results"] = results


def _retry_loop_block(pipe, pixel_key, bd: dict, idx: int) -> bool:
    """对确诊病态块重采样两次，保留最优（含原输出）。返回是否替换。"""
    image = bd["images"][idx]
    query = bd["queries"][idx]
    orig = bd["vlm_results"][idx].get("result") or ""
    best_text, best_score = orig, _entry_lines(orig)
    base = dict(min_pixels=pixel_key[0], max_pixels=pixel_key[1],
                max_new_tokens=VLM_MAX_NEW_TOKENS or 4096)
    for extra in ({}, {"temperature": 0.7}):
        try:
            r = list(pipe.vl_rec_model.predict(
                [{"image": image, "query": query}], **base, **extra))[0]
            t = r.get("result") or ""
        except Exception as e:
            logger.warning(f"[loop-retry] retry failed (extra={extra}): {e}")
            continue
        s = _entry_lines(t)
        if s > best_score:
            best_text, best_score = t, s
    if best_text != orig:  # 值比较（is 比较在重试文本恰与原同值时误报替换）
        bd["vlm_results"][idx]["result"] = best_text
        return True
    return False


def _stage_vlm_and_assemble(pipe, blocks, vlm_entries, has_spotting, drop_figures, img,
                            split_groups=None):
    """S5+S6: VLM 识别 + 组装（消费裁剪产出，一次性完成）。

    内部调用 paddlex 的 aggregate → run_vlm → assemble 三步，
    与 get_layout_parsing_results 的后半段完全一致（spike 验证等价）。
    """
    from paddlex.inference.pipelines.paddleocr_vl.result import PaddleOCRVLResult
    # 1. 聚合为按像素分组的批次
    page_results = [(_i_val, blocks, vlm_entries, has_spotting, drop_figures)
                    for _i_val in [0]]
    (_blocks_list, _has_spot, _drop_set, batch_dict, id2pixel) = \
        pipe._paddleocr_vl_aggregate_vlm_batches(page_results)
    # 2. VLM 识别（内部并发发送所有区域请求并等待）
    vlm_kwargs = {"repetition_penalty": None, "temperature": None, "top_p": None,
                  "min_pixels": None, "max_pixels": None,
                  "max_new_tokens": VLM_MAX_NEW_TOKENS}
    _run_vlm_with_crop_guard(pipe, batch_dict, _has_spot, vlm_kwargs)
    # 2b. 死循环检测（点线/递增编号/重复短语，全块类型）+ 单块重试
    # （健康块 no-op；替换发生在组装消费 vlm_results 前；输入已经过 refine/切条）
    if VLM_LOOP_RETRY:
        for pixel_key, bd in batch_dict.items():
            for idx, vr in enumerate(bd.get("vlm_results", [])):
                if _is_loop_pathology(vr.get("result") or ""):
                    if _retry_loop_block(pipe, pixel_key, bd, idx):
                        logger.info(
                            f"[loop-retry] block recovered pixel={pixel_key} idx={idx}")
    # 3. 组装
    IMAGE_LABELS = ["image", "image_caption", "chart", "chart_caption", "seal"]
    vis_labels = IMAGE_LABELS + ["seal", "chart"]
    parsing_lists, table_lists, spotting_list = \
        pipe._paddleocr_vl_assemble_parsing_results(
            _blocks_list, batch_dict, id2pixel, _drop_set, vis_labels)
    # 3b. 切条回拼为父 content 块
    _merge_split_content_blocks(parsing_lists[0], split_groups or [])
    # 4. 包装
    return PaddleOCRVLResult({
        "input_path": None,
        "page_index": None,
        "page_count": None,
        "width": img.shape[1],
        "height": img.shape[0],
        "doc_preprocessor_res": {"output_img": img},
        "layout_det_res": None,   # 已消费，不再需要
        "table_res_list": table_lists[0],
        "parsing_res_list": parsing_lists[0],
        "spotting_res": spotting_list[0],
        "imgs_in_doc": [],
        "model_settings": dict(_STAGED_MODEL_SETTINGS),
    })


class StagedScheduler(PageBatchScheduler):
    """分级流水线调度器（Q3架构）：版面+裁剪级 → Q3(待VLM) → VLM+组装级。

    页生命周期：
      派发(占库存) → _pending(待版面) → 版面worker(layout_det_model +
      _stage_crop 裁剪) → _q3(待VLM识别，含裁剪后的区域集合) →
      VLM worker(_stage_vlm_and_assemble: 逐区域VLM + 组装) →
      future 决议 → 库存令牌由 done_callback 归还。
    """

    def __init__(self, first_instance, executor: ThreadPoolExecutor):
        super().__init__(first_instance, executor)
        self._q3: asyncio.Queue = asyncio.Queue()
        self._q3_ts: deque = deque()
        self._layout_workers: list = []
        self._vlm_workers: list = []
        self._inst_lock = asyncio.Lock()
        self._layout_exec = ThreadPoolExecutor(
            max_workers=LAYOUT_WORKERS, thread_name_prefix="layout")
        self._vlm_exec = ThreadPoolExecutor(
            max_workers=PARSE_WORKERS, thread_name_prefix="vlm")
        self._layout_batches = 0

    async def start(self):
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        for k in range(LAYOUT_WORKERS):
            self._layout_workers.append(asyncio.create_task(self._layout_worker(k)))
        for j in range(PARSE_WORKERS):
            self._vlm_workers.append(asyncio.create_task(self._vlm_worker(j)))

    async def close(self):
        self._closing = True
        for _ in list(self._layout_workers):
            await self._pending.put(None)
        for _ in list(self._vlm_workers):
            await self._q3.put(None)
        for w in self._layout_workers + self._vlm_workers:
            w.cancel()
        await asyncio.gather(self._layout_workers + self._vlm_workers,
                             return_exceptions=True)
        self._layout_workers.clear()
        self._vlm_workers.clear()
        while not self._pending.empty():
            it = self._pending.get_nowait()
            if it is not None and not it[2].done():
                it[2].cancel()
        while not self._q3.empty():
            it = self._q3.get_nowait()
            if it is not None and not it[4].done():
                it[4].cancel()

    async def _get_instance(self, k: int):
        async with self._inst_lock:
            while len(self._instances) <= k:
                idx = len(self._instances)
                logger.info(
                    f"[staged] creating pipeline instance #{idx} "
                    f"(layout={LAYOUT_WORKERS} vlm={PARSE_WORKERS})")
                inst = await self._loop.run_in_executor(
                    self._executor, lambda: PaddleOCRVL(**pipeline_kwargs))
                self._instances.append(inst)
        return self._instances[k]

    async def submit_page(self, task_id: str, input_ref) -> list:
        fut = self._loop.create_future()
        pipeline_probe.submit_ts.append(time.monotonic())
        await self._pending.put((task_id, input_ref, fut))
        return await fut

    def _sync_q3_probe(self):
        pipeline_probe.buffer_pages = self._q3.qsize()
        pipeline_probe.buffer_oldest = self._q3_ts[0] if self._q3_ts else None

    # ----- S3 版面+裁剪级 -----

    async def _layout_worker(self, k: int):
        key = f"L{k}"
        pipe = None
        try:
            while not self._closing:
                pipeline_probe.set_worker(key, "collect")
                first = await self._pending.get()
                if first is None:
                    await self._pending.put(None)
                    break
                if pipeline_probe.submit_ts:
                    pipeline_probe.submit_ts.popleft()
                batch = [first]
                try:
                    if pipe is None:
                        pipe = (await self._get_instance(k)).paddlex_pipeline
                    (tid, _ref, fut) = batch[0]
                    arr = _as_bgr_array(_ref)
                    pipeline_probe.set_worker(key, "layout", 1)
                    t0 = self._loop.time()
                    # 版面检测 + 裁剪（一次 executor 调用完成两步）
                    det = (await self._loop.run_in_executor(
                        self._layout_exec,
                        lambda: _stage_layout(pipe, [arr])))[0]
                    blocks, vlm_entries, has_spot, drop_figs = (
                        await self._loop.run_in_executor(
                            self._layout_exec,
                            lambda: _stage_crop(
                                pipe, arr, det,
                                _TASK_KEEP_REF.get(tid, KEEP_REFERENCE))))
                    pipeline_probe.layout_durations.append(
                        self._loop.time() - t0)
                    self._layout_batches += 1
                    # Q3 条目 = (task_id, arr, det, blocks, vlm_entries, has_spot, drop_figs, fut)
                    if not fut.done():
                        await self._q3.put((tid, arr, det, blocks,
                                            vlm_entries, has_spot, drop_figs, fut))
                        self._q3_ts.append(time.monotonic())
                        self._sync_q3_probe()
                except asyncio.CancelledError:
                    for _t, _r, fut in batch:
                        if not fut.done():
                            fut.cancel()
                    raise
                except Exception as e:
                    logger.exception(f"[staged] layout worker #{k} error: {e}")
                    for _t, _r, fut in batch:
                        if not fut.done():
                            fut.set_exception(e)
        except asyncio.CancelledError:
            pipeline_probe.worker_state.pop(key, None)
            raise

    # ----- S5 VLM+组装级 -----

    async def _vlm_worker(self, j: int):
        key = f"V{j}"
        pipe = None
        try:
            while not self._closing:
                pipeline_probe.set_worker(key, "wait_q3")
                item = await self._q3.get()
                if self._q3_ts:
                    self._q3_ts.popleft()
                self._sync_q3_probe()
                if item is None:
                    await self._q3.put(None)
                    break
                (tid, arr, det, blocks, vlm_entries, has_spot, drop_figs, fut) = item
                if fut.done():
                    continue
                try:
                    if pipe is None:
                        pipe = (await self._get_instance(
                            LAYOUT_WORKERS + j)).paddlex_pipeline
                    pipeline_probe.set_worker(key, "vlm", 1)
                    t0 = self._loop.time()
                    try:
                        res = await self._loop.run_in_executor(
                            self._vlm_exec,
                            lambda: _stage_vlm_and_assemble(
                                pipe, blocks, vlm_entries, has_spot, drop_figs, arr,
                                det.get("_split_groups")))
                    except Exception:
                        logger.warning(
                            f"[staged] VLM failed task={tid[:8]}; retry once")
                        res = await self._loop.run_in_executor(
                            self._vlm_exec,
                            lambda: _stage_vlm_and_assemble(
                                pipe, blocks, vlm_entries, has_spot, drop_figs, arr,
                                det.get("_split_groups")))
                    pipeline_probe.parse_durations.append(self._loop.time() - t0)
                    self._pages_done += 1
                    if not fut.done():
                        fut.set_result([res])
                except asyncio.CancelledError:
                    if not fut.done():
                        fut.cancel()
                    raise
                except Exception as e:
                    logger.exception(f"[staged] VLM worker #{j} error: {e}")
                    if not fut.done():
                        fut.set_exception(e)
        except asyncio.CancelledError:
            pipeline_probe.worker_state.pop(key, None)
            raise

    def stats(self) -> dict:
        s = super().stats()
        s.update({
            "mode": "staged",
            "pool_size": LAYOUT_WORKERS + PARSE_WORKERS,
            "instances_created": len(self._instances),
            "workers": len(self._layout_workers) + len(self._vlm_workers),
            "window_max": 1,
            "layout_workers": LAYOUT_WORKERS,
            "parse_workers": PARSE_WORKERS,
            "buffer_pages": self._q3.qsize(),
            "buffer_capacity": None,
            "windows_run": self._layout_batches,
        })
        return s


# 调度器单例：实例 0 复用模块加载期创建的 pipeline（保留启动 fail-fast 语义）
# PIPELINE_MODE=staged 时启用分级流水线（版面/缓冲/解析三级解耦）
if PIPELINE_MODE == "staged":
    scheduler = StagedScheduler(pipeline, _blocking_executor)
else:
    scheduler = PageBatchScheduler(pipeline, _blocking_executor)

# ---------- FastAPI 应用 ----------
app = FastAPI(
    title="PaddleOCR-VL CPU Service",
    description=(
        "文档解析服务：版面分析默认在 CPU 完成（配置 LAYOUT_DEVICE 后可用本地 GPU），"
        "VLM 推理转发到远程 vLLM 服务。"
        "支持 PDF 多页解析和图片文档解析，输出结构化 Markdown / JSON。"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------- 启动 / 关闭钩子 ----------

@app.on_event("startup")
async def startup():
    logger.info("=" * 60)
    logger.info("  PaddleOCR-VL CPU Service starting...")
    logger.info(f"  vLLM Server : {VL_REC_SERVER_URL}")
    logger.info(f"  Layout Dev  : {LAYOUT_DEVICE_RESOLVED}")
    logger.info(f"  Max Tasks   : {MAX_CONCURRENT_TASKS}")
    logger.info(
        f"  Parse Pool  : K={PARSE_POOL_SIZE} instances (lazy), window={PAGE_WINDOW_MAX}p "
        f"(fill {PAGE_WINDOW_FILL_MS}ms), "
        f"fair_share={FAIR_SHARE}"
    )
    logger.info(
        f"  Pipeline    : mode={PIPELINE_MODE}"
        + (f" (layout={LAYOUT_WORKERS}x{LAYOUT_BATCH}p, parse={PARSE_WORKERS}, "
           f"buffer=unbounded)" if PIPELINE_MODE == "staged" else "")
    )
    logger.info(
        f"  PDF DPI     : default={PDF_RENDER_DPI} "
        f"(per-request override: POST /parse form field 'dpi', "
        f"range [{PDF_DPI_MIN}, {PDF_DPI_MAX}])"
    )
    logger.info(
        f"  Mem Gate    : byte_budget={INFLIGHT_MEMORY_BUDGET_MB}MB (唯一库存闸, "
        f"est {INFLIGHT_PAGE_ESTIMATE_MB}MB/page x{INFLIGHT_FOOTPRINT_FACTOR}), "
        f"render_streams={PDF_RENDER_TOTAL_STREAMS} "
        f"(per-task<= {PDF_RENDER_WORKERS_MAX})"
    )
    logger.info(f"  Redis       : {'Enabled' if REDIS_URL else 'Disabled (memory)'}")
    logger.info(f"  API Key     : {'Enabled' if API_KEY else 'Disabled'}")
    logger.info(
        f"  Result TTL  : downloaded={RESULT_TTL_DOWNLOADED}s, "
        f"not-downloaded={RESULT_TTL_NOT_DOWNLOADED}s"
    )
    logger.info("=" * 60)

    # 预热 Redis
    await _get_redis()

    # 启动页级批量调度器（worker 0 立即就绪；其余实例按积压懒创建）
    await scheduler.start()

    # 流水线可观测性：vLLM 引擎队列轮询（Running/Waiting，2s 周期）
    asyncio.create_task(_engine_metrics_poller())

    # 从磁盘标记重建任务注册表（重启后任务列表/下载历史不丢失）
    loop = asyncio.get_event_loop()
    loaded = await loop.run_in_executor(_blocking_executor, _registry_load_from_disk)
    if loaded:
        logger.info(f"  Task registry: restored {loaded} entries from disk markers")

    # 启动定期清理后台任务（任务文件 + 内存任务状态）
    asyncio.create_task(image_cleanup_loop())


async def image_cleanup_loop():
    """
    后台定期清理任务：
    1. 磁盘：按保留规则删除过期任务文件目录，并同步删除注册表中的记录
       - completed + 已下载: 最后一次下载后 A 秒（RESULT_TTL_DOWNLOADED）
       - completed + 未下载: 完成后 B 秒（RESULT_TTL_NOT_DOWNLOADED）
       - failed / 无标记孤儿目录: mtime 后 A 秒
    2. 注册表：清理无目录的残留记录（非完成态超过 B 秒 / 完成态但目录已消失）
    3. 内存任务状态：删除 _memory_tasks 中超过 TASK_TTL 秒未更新的条目
       （对齐 Redis 模式的过期语义，防止内存存储只增不减）

    每隔 min(A, B) / 2 秒执行一次（至少 60 秒）。
    """
    cleanup_interval = max(
        60, min(RESULT_TTL_DOWNLOADED, RESULT_TTL_NOT_DOWNLOADED) // 2
    )
    while True:
        try:
            await asyncio.sleep(cleanup_interval)
            await cleanup_task_files()
            _sweep_registry_entries()
            pruned = _prune_memory_tasks()
            if pruned:
                logger.info(
                    f"Memory task store: pruned {pruned} expired tasks, "
                    f"{len(_memory_tasks)} remaining"
                )
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Periodic cleanup failed: {e}")


async def cleanup_task_files():
    """按保留规则清理过期任务文件目录，并同步删除注册表记录"""
    storage_path = Path(IMAGE_STORAGE_DIR)
    if not storage_path.exists():
        return

    now_ts = datetime.now(timezone.utc).timestamp()
    cleaned = 0
    loop = asyncio.get_event_loop()

    for task_dir in list(storage_path.iterdir()):
        if not task_dir.is_dir():
            continue
        try:
            mtime = task_dir.stat().st_mtime
        except FileNotFoundError:
            continue  # 竞态：目录刚被删除

        meta = _read_marker(task_dir)
        if meta:
            deadline = _entry_deadline(meta, mtime)
            reason = (
                f"downloaded x{meta.get('download_count', 0)}"
                if meta.get("download_count") else "not downloaded"
            )
        else:
            # 无标记 = 从未成功完成的孤儿目录（处理中断/旧版本残留），从宽按 A 清理
            deadline = mtime + RESULT_TTL_DOWNLOADED
            reason = "orphan (no marker)"

        if now_ts > deadline:
            # shutil.rmtree 是阻塞操作，在线程池中执行
            await loop.run_in_executor(
                _blocking_executor,
                lambda d=task_dir: shutil.rmtree(d, ignore_errors=True)
            )
            # 同步删除注册表记录，防止列表无序扩张
            _task_registry.pop(task_dir.name, None)
            cleaned += 1
            logger.info(
                f"Removed expired task files: {task_dir.name} "
                f"({reason}, overdue {now_ts - deadline:.0f}s)"
            )

    if cleaned > 0:
        logger.info(f"Task file cleanup: removed {cleaned} expired task directories")


def _sweep_registry_entries():
    """清理注册表中没有对应目录的残留记录。

    - completed/failed 但目录已不存在（已被清理或手工删除）：立即删除记录
    - queued/processing 且创建时间超过 B（不可能仍在正常处理）：删除记录
    """
    now_ts = datetime.now(timezone.utc).timestamp()
    stale = []
    for tid, entry in _task_registry.items():
        status = entry.get("status")
        if status in ("completed", "failed"):
            if not _task_dir(tid).is_dir():
                stale.append(tid)
        else:
            created = _parse_iso(entry.get("created_at"))
            if created and now_ts - created.timestamp() > RESULT_TTL_NOT_DOWNLOADED:
                stale.append(tid)
    for tid in stale:
        del _task_registry[tid]
    if stale:
        logger.info(f"Task registry: swept {len(stale)} stale entries, {len(_task_registry)} remaining")


@app.on_event("shutdown")
async def shutdown():
    global redis_client
    if redis_client:
        await redis_client.close()
        logger.info("Redis connection closed")

    # 停止页级批量调度器（在飞窗口跑完/取消后 worker 退出）
    await scheduler.close()
    logger.info("Page batch scheduler stopped")

    # 关闭阻塞操作线程池
    _blocking_executor.shutdown(wait=True)
    logger.info("Blocking executor shut down")

    logger.info("PaddleOCR-VL CPU Service stopped")

# ---------- 鉴权依赖（可选） ----------

async def verify_api_key(request: Request):
    """如果配置了 API_KEY，则验证请求头中的 X-API-Key"""
    if not API_KEY:
        return  # 未启用鉴权
    key = request.headers.get("X-API-Key", "")
    if key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")

# ---------- 辅助函数 ----------

def _validate_file(filename: str, filesize: int):
    """校验上传文件"""
    if filesize > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {filesize} > {MAX_UPLOAD_SIZE} bytes",
        )
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: .{ext}. "
                   f"Supported: {SUPPORTED_EXTENSIONS}",
        )

def _get_pdf_page_count(pdf_path: str) -> int:
    """读取 PDF 总页数（poppler pdfinfo，阻塞但极轻量）"""
    return int(pdfinfo_from_path(pdf_path)["Pages"])


def _render_pdf_page(pdf_path: str, page_num: int, dpi: int) -> PILImage.Image:
    """
    仅渲染 PDF 的指定单页为 PIL 图像（阻塞，在线程池中执行）。

    使用 pdf2image (poppler-utils) 的 first_page/last_page 参数做单页渲染，
    与一次性批量渲染的输出逐字节一致（同一渲染器、同一参数），
    但峰值内存从 O(全文档) 降为 O(单页)。

    use_cropbox=True：pdftoppm 默认按 MediaBox 渲染（其 -h 原文："-cropbox: use the
    crop box rather than media box"），而 fitz/pdfium/pdf.js 等消费方默认按 CropBox
    渲染。对 CropBox⊂MediaBox 的书（抽样约 15%，多为带裁切边的 InDesign 商业书），
    默认行为使画布含 CB 外的出血/版记区：返回坐标相对消费方帧整体偏移一个 CB 原点
    （2026-11-18 偏移事故，debug/OFFSET-BUG-REPORT.md；注意真实偏移为两轴各
    CBx0/MBy1−CBy1，报告原文"仅 y 偏 MB_h−CB_h"的模型是错的），且 InDesign slug
    （如 '前言.indd'、排版时间戳）会被 OCR 成幽灵块。改按 CB 渲染后画布与坐标和
    消费方对齐；MB==CB 的书（约 85%）该参数为 no-op。旋转页的 box 换算由 poppler
    内部处理，回归见 debug/offset_regression.py。
    """
    pages = convert_from_path(
        pdf_path, dpi=dpi, first_page=page_num, last_page=page_num,
        use_cropbox=True,
    )
    return pages[0]


def _render_pdf_page_to_bgr(
    pdf_path: str, page_num: int, dpi: int, task_id: str
) -> np.ndarray:
    """渲染单页并就地转为 BGR ndarray（阻塞，在线程池中执行）。

    把渲染与 BGR 转换合并为同一个线程池任务：转换开销（600 DPI 大页约
    0.5s/页的通道翻转 + 连续化拷贝）被预取队列完全隐藏，消费端拿到即可
    直接送 pipeline，不再占用消费侧的串行墙钟时间。
    """
    img = _render_pdf_page(pdf_path, page_num, dpi)
    try:
        return _prepare_bgr_array(img, task_id, f"p{page_num}")
    finally:
        # 转换完成后立即释放 PIL 大页图（600 DPI 单页 ~234MB）
        img.close()


async def _render_pages_producer(
    pdf_path: str, page_count: int, dpi: int,
    queue: asyncio.Queue, task_id: str,
):
    """
    预取生产者：OCR 处理第 i 页的同时，在线程池中并行渲染并转换后续页面。

    队列协议（路B）:
      (page_num, np.ndarray, token)  渲染+BGR 完成的页面数组及其库存令牌
      None                           全部页面处理完毕（结束哨兵）
      Exception                      渲染/转换失败（由消费端重新抛出）

    路B 库存控制（替代旧"预取深度+页槽"两级设计）:
      - 每页【渲染开始前】向调度器预占字节预算（估值），渲染完成按实测
        nbytes×系数校正；预算满时阻塞在抢占处 = 全链路唯一背压点
      - 队列无界：总库存被字节闸锁死，队列深度即库存分布观测值
      - 渲染并发 = scheduler.suggested_render_workers()，随活跃任务数自适应
      - 令牌随队列项下传，页完成（或取消/失败）时由消费端归还，
        生产者异常路径自行归还在飞渲染的令牌（守恒不变量）
    """
    loop = asyncio.get_event_loop()
    inflight: list = []   # [(page_num, future, token)]，按页号有序（保证入队顺序 = 页序）
    page_num = 0
    held_token = None     # 已抢占但尚未挂到 inflight 的令牌（异常时须归还）
    try:
        for page_num in range(1, page_count + 1):
            workers = scheduler.suggested_render_workers()
            # 路B：渲染前先占库存配额（预算满则在此阻塞 → 渲染停摆）
            held_token = await scheduler.acquire_page_slot(task_id)
            # 渲染并发达到上限：先等最早的一页完成并入队（FIFO 保序）
            while len(inflight) >= workers:
                pn, fut, tk = inflight.pop(0)
                try:
                    arr = await fut
                except BaseException:
                    # 已 pop 的令牌不在 inflight 里，异常回滚清单覆盖不到，须就地归还
                    # （2026-12-01 死锁根因：渲染失败/取消在此每次泄漏一枚令牌）
                    scheduler.release_page_slot(task_id, tk)
                    raise
                scheduler.adjust_slot_footprint(tk, arr.nbytes)
                await queue.put((pn, arr, tk))
            fut = loop.run_in_executor(
                _blocking_executor,
                _render_pdf_page_to_bgr, pdf_path, page_num, dpi, task_id
            )
            inflight.append((page_num, fut, held_token))
            held_token = None
            if task_id in pipeline_probe.render_remaining:
                pipeline_probe.render_remaining[task_id] -= 1
        while inflight:
            pn, fut, tk = inflight.pop(0)
            try:
                arr = await fut
            except BaseException:
                scheduler.release_page_slot(task_id, tk)  # 同上手尾 drain 的已 pop 令牌
                raise
            scheduler.adjust_slot_footprint(tk, arr.nbytes)
            await queue.put((pn, arr, tk))
        await queue.put(None)
    except asyncio.CancelledError:
        # 消费端失败或任务取消：取消在飞渲染并归还其令牌，正常清理退出
        for _, fut, tk in inflight:
            fut.cancel()
            scheduler.release_page_slot(task_id, tk)
        if held_token is not None:
            scheduler.release_page_slot(task_id, held_token)
        raise
    except Exception as e:
        for _, fut, tk in inflight:
            fut.cancel()
            scheduler.release_page_slot(task_id, tk)
        if held_token is not None:
            scheduler.release_page_slot(task_id, held_token)
        logger.error(f"[{task_id}] PDF render failed at page {page_num}: {e}")
        await queue.put(e)

def _pil_to_bgr_array(img: PILImage.Image) -> np.ndarray:
    """PIL 图像 → OpenCV imread 约定的 BGR uint8 numpy 数组。

    pipeline.predict 内部使用 ReadImage(format="BGR")，对 ndarray 输入
    直接原样返回（不做通道转换），因此必须传 BGR。
    这与旧路径「存 PNG → OpenCV 读回 BGR」逐像素一致（PNG 无损）：
    - RGBA/L/P 等模式统一 convert("RGB")（丢弃 alpha 不合成，与 cv2.IMREAD_COLOR 一致）
    - RGB → BGR 通道翻转
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    # 负 stride 视图部分底层算子不接受，转为连续内存
    return np.ascontiguousarray(arr[:, :, ::-1])


def _prepare_bgr_array(img: PILImage.Image, task_id: str, page_label: str) -> np.ndarray:
    """（阻塞，在线程池执行）按需放大 + 转 BGR 数组。

    PP-DocLayoutV3 需要足够分辨率才能准确检测版面结构：
    最短边不足 2000 像素时放大到 2000（PDF 页 600 DPI 渲染后远超此值，不会触发）。
    """
    w, h = img.size
    min_dimension = 2000
    if min(w, h) < min_dimension:
        scale = min_dimension / min(w, h)
        new_size = (int(w * scale), int(h * scale))
        try:
            img = img.resize(new_size, PILImage.LANCZOS)
            logger.info(
                f"[{task_id}] Upscaled {page_label}: {w}x{h} → "
                f"{new_size[0]}x{new_size[1]} ({scale:.2f}x)"
            )
        except Exception as e:
            logger.warning(f"[{task_id}] Upscale failed on {page_label}: {e}, using original size")
    return _pil_to_bgr_array(img)


def _rename_images_with_page(tmp_dir: Path, page_label: str) -> dict:
    """给单页导出的图片文件名插入页号，返回 {旧文件名: 新文件名}。

    paddlex 按区域 bbox 命名图片（img_in_image_box_x1_y1_x2_y2.jpg），不含页号；
    多页任务把所有页的图片扁平汇总（存储目录 / ZIP 的 imgs/）时，不同页同 bbox
    会重名互相覆盖。这里在单页临时目录内改名消歧：img_in_... → img_p{N}_in_...
    （如 img_p12_in_image_box_342_495_1548_1142.jpg）。
    单图任务（page_label 非 p{N} 形式）只有一页、无重名风险，保持原名。
    """
    if not re.fullmatch(r"p\d+", page_label):
        return {}
    imgs_dir = tmp_dir / "imgs"
    if not imgs_dir.is_dir():
        return {}
    rename_map = {}
    for img_file in sorted(imgs_dir.iterdir()):
        m = re.match(r"^img_in_(.+)$", img_file.name)
        if img_file.is_dir() or not m:
            continue
        old_name = img_file.name
        new_name = f"img_{page_label}_in_{m.group(1)}"
        img_file.rename(img_file.with_name(new_name))
        rename_map[old_name] = new_name
    return rename_map


async def _process_single_image(
    img: Union[PILImage.Image, str, np.ndarray], task_id: str, page_label: str,
    output_dir: Optional[Path] = None
) -> list[dict]:
    """对单页图像执行两阶段流水线：PP-DocLayoutV3 版面检测 + VLM 逐区域识别。

    输入:
      - np.ndarray: PDF 流式路径（预取生产者已在线程池中完成渲染 + BGR 转换），
        直接送入 pipeline，消费侧零 CPU 预处理
      - PIL.Image: 上传图片解码结果，放大检查 + BGR 转换后送入 pipeline
      - str: 文件路径回退（PIL 无法解码的上传文件，由 pipeline 内部 OpenCV 自行读取，
        与旧版行为一致），调用方负责文件清理
    """
    loop = asyncio.get_event_loop()

    if isinstance(img, str):
        input_ref = img
    elif isinstance(img, np.ndarray):
        # 已是 BGR ndarray（渲染 + 转换在预取生产者线程中完成），直传
        input_ref = img
    else:
        # 放大检查 + 通道转换（CPU 操作，在线程池执行）
        input_ref = await loop.run_in_executor(
            _blocking_executor, _prepare_bgr_array, img, task_id, page_label
        )
        # 尽早释放大图，ndarray 转换完成后 PIL 对象不再需要
        img.close()

    # auto_rotate 开启：方向分类 + 转正（小模型，executor 线程内锁串行执行）。
    # 文件路径回退（罕见，PIL 解码失败）无法在位转正，记 angle=None 跳过。
    if _TASK_AUTO_ROTATE.get(task_id):
        if isinstance(input_ref, np.ndarray):
            input_ref, _ang = await loop.run_in_executor(
                _blocking_executor, _classify_and_rotate,
                input_ref, task_id, page_label
            )
        else:
            _TASK_PAGE_ANGLE[(task_id, page_label)] = None

    elements = []
    tmp_output_dir = f"/tmp/{task_id}_{page_label}_output"
    os.makedirs(tmp_output_dir, exist_ok=True)

    try:
        # 两阶段流水线（PDF 和 PNG 完全一致）：
        # 1. 本地 PP-DocLayoutV3 做版面检测，切割出文字/表格/公式/图表区域
        # 2. 每个区域单独送 vLLM 做 VLM 识别

        # 提交到全局页批调度器：与其他页面（本任务后续页 / 其他任务页）同窗攒批，
        # paddlex 对多页窗口先批量做版面、再把全部区域的 VLM 请求并发派发（跨页攒批），
        # 由实例池并行执行。单实例内的串行由 worker 绑定保证（PaddleOCRVL 非线程安全）。
        output = await scheduler.submit_page(task_id, input_ref)

        # 保存所有结果到临时目录（与原项目一致）
        region_count = 0
        for res in output:
            res.save_to_json(save_path=tmp_output_dir)
            res.save_to_markdown(save_path=tmp_output_dir, show_formula_number=SHOW_FORMULA_NUMBER)
            region_count += 1

        # 用 glob 查找保存的文件（与原项目一致）
        tmp_dir = Path(tmp_output_dir)

        # 图片文件名插入页号（paddlex 按 bbox 命名，跨页同名扁平汇总时会互相覆盖）；
        # md/json 中的 imgs/ 引用按映射同步替换
        rename_map = _rename_images_with_page(tmp_dir, page_label)

        # ========== 图片持久化存储 ==========
        # 创建任务专属的图片存储目录
        task_image_dir = Path(IMAGE_STORAGE_DIR) / task_id
        task_image_dir.mkdir(parents=True, exist_ok=True)

        # 复制图片到持久化目录（阻塞 I/O，在线程池执行）
        temp_imgs_dir = tmp_dir / "imgs"
        if temp_imgs_dir.exists():
            for img_file in temp_imgs_dir.glob("*"):
                shutil.copy2(img_file, task_image_dir / img_file.name)

            # 如果指定了 output_dir，也复制一份用于打包
            if output_dir:
                output_imgs_dir = output_dir / "imgs"
                output_imgs_dir.mkdir(parents=True, exist_ok=True)
                for img_file in temp_imgs_dir.glob("*"):
                    shutil.copy2(img_file, output_imgs_dir / img_file.name)

            logger.info(f"[{task_id}] Saved {len(list(temp_imgs_dir.glob('*')))} images to {task_image_dir}")

        # 读取所有 markdown 文件
        md_content = ""
        md_files = list(tmp_dir.glob("*.md"))
        for md_file in md_files:
            content = md_file.read_text(encoding="utf-8")
            for old_name, new_name in rename_map.items():
                content = content.replace(old_name, new_name)
            # 保持相对路径：imgs/xxx.jpg（用于 ZIP 包内引用）
            # 不需要替换路径，原始路径就是 imgs/
            md_content += content + "\n"

        # 读取所有 json 文件
        json_data = []
        json_files = list(tmp_dir.glob("*.json"))
        for json_file in json_files:
            text = json_file.read_text(encoding="utf-8")
            # json 的 block_content 内嵌 imgs/ 引用，文件名只含数字/下划线，
            # 纯文本替换不破坏 JSON 结构
            for old_name, new_name in rename_map.items():
                text = text.replace(old_name, new_name)
            data = json.loads(text)
            json_data.append(data)

        # 合并所有结果
        elements.append({
            "markdown": md_content,
            "json": json_data,
        })

        logger.info(
            f"[{task_id}] Processed {page_label}: "
            f"{region_count} regions, {len(md_content)} chars"
        )

    except Exception as e:
        logger.exception(f"[{task_id}] Pipeline failed on {page_label}: {e}")
        raise
    finally:
        # 清理临时输出目录（不再产生临时 PNG 输入文件）
        if os.path.exists(tmp_output_dir):
            shutil.rmtree(tmp_output_dir, ignore_errors=True)

    return elements


async def _run_page(
    page_arr: np.ndarray, page_num: int, page_count: int,
    task_id: str, task_temp_path: Path,
) -> list:
    """单页派发单元：作为独立协程急切派发，消费端不等待其完成。

    解析经全局调度器自动攒批（多页窗口 + 实例池并行），页与页之间乱序完成；
    进度按「完成页数」累加，调用方最后按页号收齐组装。
    """
    try:
        elements = await _process_single_image(
            page_arr, task_id, f"p{page_num}",
            output_dir=task_temp_path / f"page_{page_num}",
        )
    finally:
        # 尽早释放大页数组（600 DPI 单页 ~234MB）
        page_arr = None
    prog = _task_progress.get(task_id)
    if prog is not None:
        prog["processed_pages"] = min(
            page_count, int(prog.get("processed_pages") or 0) + 1
        )
    logger.info(f"[{task_id}] Page {page_num}/{page_count} completed")
    return elements


async def process_document(
    file_bytes: bytes, filename: str, task_id: str,
    dpi: Optional[int] = None,
    keep_reference: Optional[bool] = None,
    auto_rotate: Optional[bool] = None,
):
    """后台处理文档的主逻辑。

    dpi: 本任务 PDF 渲染分辨率（仅对 PDF 生效；图片任务无此概念）。
    None = 服务默认 PDF_RENDER_DPI。
    keep_reference: reference 父块保留开关。None = 服务默认 KEEP_REFERENCE。
    auto_rotate: 页面方向自动纠正开关。None = 服务默认 AUTO_ROTATE。
    """
    loop = asyncio.get_event_loop()
    render_dpi = int(dpi or PDF_RENDER_DPI)
    keep_ref = KEEP_REFERENCE if keep_reference is None else bool(keep_reference)
    auto_rot = AUTO_ROTATE if auto_rotate is None else bool(auto_rotate)
    try:
        await set_task(task_id, "processing")
        _registry_upsert(task_id, status="processing")
        # 任务级开关登记（页面提交前；staged/window 调度器按页所属 task 查询）
        _TASK_KEEP_REF[task_id] = keep_ref
        # auto_rotate 任务级登记 + 首次开启时预加载方向分类模型（避免首页处理时才加载）
        _TASK_AUTO_ROTATE[task_id] = auto_rot
        if auto_rot:
            await loop.run_in_executor(
                _blocking_executor, _get_doc_ori_pipeline)
        # 登记活跃任务（调度器公平分享与渲染并发自适应的分母）
        scheduler.task_started(task_id)
        ext = filename.rsplit(".", 1)[-1].lower()
        all_pages = []

        # 创建任务专属的临时目录，用于收集所有页面的输出
        task_temp_dir = tempfile.mkdtemp(prefix=f"ocr_{task_id}_")
        task_temp_path = Path(task_temp_dir)

        if ext == "pdf":
            # ===== 流式渲染 + 预取 =====
            # 上传的 PDF 字节先落盘（poppler 需要文件路径按页随机访问）
            tmp_pdf_fd, tmp_pdf_path = tempfile.mkstemp(
                prefix=f"ocr_{task_id}_", suffix=".pdf"
            )
            try:
                with os.fdopen(tmp_pdf_fd, "wb") as f:
                    f.write(file_bytes)
                # 释放上传字节，后续只需文件路径
                del file_bytes

                page_count = await loop.run_in_executor(
                    _blocking_executor, _get_pdf_page_count, tmp_pdf_path
                )
                logger.info(
                    f"[{task_id}] Processing PDF: {filename}, "
                    f"{page_count} pages (streaming, dpi={render_dpi})"
                )

                # 登记页级实时进度（/status、/tasks、看板进度条数据源）
                _task_progress[task_id] = {
                    "total_pages": page_count,
                    "processed_pages": 0,
                    "started_at": _now_iso(),
                }

                # 路B：渲染队列无界——总库存由字节预算闸在渲染前锁死，
                # 队列深度即"库存分布"观测值（峰值内存与文档总页数无关）
                queue: asyncio.Queue = asyncio.Queue()
                pipeline_probe.render_queues[task_id] = queue
                pipeline_probe.render_remaining[task_id] = page_count
                producer = asyncio.create_task(
                    _render_pages_producer(
                        tmp_pdf_path, page_count, render_dpi, queue, task_id
                    )
                )

                # ===== 急切派发 + 乱序完成 + 按页号收齐 =====
                # 库存配额已由生产者在渲染前预占，令牌随队列项传递；
                # 派发端只管取页建协程，令牌在页协程结束时归还。
                page_tasks: dict = {}
                try:
                    dispatched = 0
                    while True:
                        item = await queue.get()
                        if item is None:  # 结束哨兵
                            break
                        if isinstance(item, Exception):  # 渲染失败
                            raise item
                        page_num, page_arr, slot_token = item
                        item = None  # 解除元组引用
                        dispatched += 1
                        logger.info(
                            f"[{task_id}] Dispatched page {page_num}/{page_count} "
                            f"(dispatched={dispatched})"
                        )
                        pt = asyncio.create_task(_run_page(
                            page_arr, page_num, page_count, task_id,
                            task_temp_path
                        ))
                        page_tasks[page_num] = pt
                        # 页协程结束（成功/失败/取消）时归还库存令牌
                        pt.add_done_callback(
                            lambda _f, _tid=task_id, _tok=slot_token:
                                scheduler.release_page_slot(_tid, _tok)
                        )

                    # 全部页已派发：等待完成（可能乱序），按页号升序组装
                    for pn in sorted(page_tasks):
                        elements = await page_tasks[pn]
                        entry = {"page": pn, "elements": elements}
                        if _TASK_AUTO_ROTATE.get(task_id):
                            # 仅 auto_rotate 任务输出页级角度（0/90/180/270，None=未测）
                            entry["angle"] = _TASK_PAGE_ANGLE.get(
                                (task_id, f"p{pn}"))
                        all_pages.append(entry)
                finally:
                    # 失败/取消：终结未完成页协程（其令牌由 done_callback 归还）
                    for pt in page_tasks.values():
                        if not pt.done():
                            pt.cancel()
                    if page_tasks:
                        await asyncio.gather(*page_tasks.values(),
                                             return_exceptions=True)
                    # 消费端退出（正常/异常）都要停掉生产者，避免线程泄漏
                    if not producer.done():
                        producer.cancel()
                    try:
                        await producer
                    except (asyncio.CancelledError, Exception):
                        pass
                    # 路B防泄漏：排空队列中已渲染未派发的残留页（各持一枚令牌）
                    while not queue.empty():
                        leftover = queue.get_nowait()
                        if isinstance(leftover, tuple) and len(leftover) == 3:
                            scheduler.release_page_slot(task_id, leftover[2])
                    pipeline_probe.render_queues.pop(task_id, None)
                    pipeline_probe.render_remaining.pop(task_id, None)
            finally:
                if os.path.exists(tmp_pdf_path):
                    os.remove(tmp_pdf_path)
        else:
            logger.info(f"[{task_id}] Processing image: {filename}")
            # 登记页级实时进度（单图任务固定 1 页）
            _task_progress[task_id] = {
                "total_pages": 1,
                "processed_pages": 0,
                "started_at": _now_iso(),
            }
            fallback_path = None
            try:
                try:
                    img = PILImage.open(io.BytesIO(file_bytes))
                    img.load()  # 立即解码，暴露损坏文件错误
                except Exception as e:
                    # PIL 无法解码（损坏/罕见格式）：回退为落盘文件，
                    # 由 pipeline 内部 OpenCV 自行读取（与旧版行为一致）
                    logger.warning(
                        f"[{task_id}] PIL decode failed: {e}, fallback to file path"
                    )
                    fallback_path = os.path.join(task_temp_dir, f"{task_id}_img.png")
                    await loop.run_in_executor(
                        _blocking_executor,
                        lambda p=fallback_path, b=file_bytes: Path(p).write_bytes(b)
                    )
                    img = fallback_path
                # 图片任务同样经调度器（单页窗口）：与 PDF 共用攒批/实例池路径
                slot_token = await scheduler.acquire_page_slot(task_id)
                try:
                    # PIL 图像可按尺寸校正字节预算；文件路径回退则维持估值
                    if hasattr(img, "size"):
                        scheduler.adjust_slot_footprint(
                            slot_token, img.size[0] * img.size[1] * 3
                        )
                    elements = await _process_single_image(
                        img, task_id, "img",
                        output_dir=task_temp_path / "page_1"
                    )
                finally:
                    scheduler.release_page_slot(task_id, slot_token)
                entry = {"page": 1, "elements": elements}
                if _TASK_AUTO_ROTATE.get(task_id):
                    entry["angle"] = _TASK_PAGE_ANGLE.get((task_id, "img"))
                all_pages.append(entry)
                prog = _task_progress.get(task_id)
                if prog is not None:
                    prog["processed_pages"] = 1
            finally:
                if fallback_path and os.path.exists(fallback_path):
                    os.remove(fallback_path)

        result = {"pages": all_pages}
        total_elements = sum(len(p["elements"]) for p in all_pages)

        # ========== 打包成 ZIP 文件 ==========
        # 注意：必须先创建 ZIP，再设置状态为 completed，避免竞态条件
        zip_path = Path(IMAGE_STORAGE_DIR) / task_id / "result.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)

        # 创建 ZIP 内的根目录名
        zip_root = f"result-{task_id}"

        # ZIP 打包涉及文件 I/O，在线程池执行
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_blocking_executor, lambda: _create_zip(
            task_temp_path, zip_path, zip_root, all_pages, result
        ))

        logger.info(f"[{task_id}] Created ZIP: {zip_path}")
        logger.info(
            f"[{task_id}] Completed: {len(all_pages)} pages, "
            f"{total_elements} elements"
        )

        # 清理临时目录
        shutil.rmtree(task_temp_dir, ignore_errors=True)

        # 最后才设置状态为 completed，确保 ZIP 文件已就绪
        await set_task(task_id, "completed", result=result)

        # 注册表：标记完成并落盘 .meta.json（B 保留期从 completed_at 起算；
        # 目录此刻必然存在——ZIP 刚写入其中）
        _registry_upsert(
            task_id, status="completed",
            completed_at=_now_iso(), pages=len(all_pages)
        )
        _write_marker(task_id)

    except Exception as e:
        logger.exception(f"[{task_id}] Failed: {e}")
        await set_task(task_id, "failed", error=str(e))
        # 注册表：标记失败（目录若存在则落盘标记，清理按 A 规则处理残留文件）
        _registry_upsert(
            task_id, status="failed",
            failed_at=_now_iso(), error=str(e)[:200]
        )
        _write_marker(task_id)
    finally:
        # 终态（成功/失败）即清除进度条目，防止内存残留
        _task_progress.pop(task_id, None)
        # 任务级 reference 开关注销（此刻全部页 future 已收口，无查询方竞态）
        _TASK_KEEP_REF.pop(task_id, None)
        # auto_rotate 开关与页级角度注销（大任务页数多，按键前缀清理）
        _TASK_AUTO_ROTATE.pop(task_id, None)
        for _k in [k for k in _TASK_PAGE_ANGLE if k[0] == task_id]:
            _TASK_PAGE_ANGLE.pop(_k, None)
        # 注销活跃任务（调度器公平分享/渲染自适应的分母随之更新）
        scheduler.task_finished(task_id)


def _create_zip(task_temp_path: Path, zip_path: Path, zip_root: str, all_pages: list, result: dict):
    """创建 ZIP 包的阻塞函数（在线程池中执行）"""
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        # 合并所有页面的 markdown 为一个文件
        combined_md = ""
        for page_data in all_pages:
            page_num = page_data["page"]
            for elem in page_data["elements"]:
                combined_md += elem.get("markdown", "") + "\n\n"

        # 写入 markdown（使用相对路径引用图片）
        zf.writestr(f"{zip_root}/result.md", combined_md)

        # 写入 JSON
        zf.writestr(f"{zip_root}/result.json", json.dumps(result, ensure_ascii=False, indent=2))

        # 写入所有图片
        for page_dir in task_temp_path.iterdir():
            if page_dir.is_dir():
                imgs_dir = page_dir / "imgs"
                if imgs_dir.exists():
                    for img_file in imgs_dir.glob("*"):
                        arcname = f"{zip_root}/imgs/{img_file.name}"
                        zf.write(img_file, arcname)

async def run_with_semaphore(task_id: str, coro):
    """带信号量保护的任务执行"""
    async with semaphore:
        await coro

# ---------- API 端点 ----------

@app.post(
    "/parse",
    summary="上传文档进行解析",
    description="支持 PDF / JPG / PNG / BMP / TIFF，返回 task_id 用于轮询结果",
    dependencies=[Depends(verify_api_key)] if API_KEY else [],
)
async def parse_document(
    file: UploadFile = File(..., description="待解析的文档文件"),
    dpi: Optional[int] = Form(
        None,
        description=(
            "PDF 渲染分辨率（可选，仅对 PDF 生效）。"
            f"范围 [{PDF_DPI_MIN}, {PDF_DPI_MAX}]，不传默认 {PDF_RENDER_DPI}。"
            "速度与内存开销约 ∝ dpi²：调小显著提速（视觉 token、渲染、版面分析同步变轻），"
            "但过小可能漏检上标/角注等小元素；调大反之"
        ),
    ),
    keep_reference: Optional[bool] = Form(
        None,
        description=(
            "reference 父块保留开关（可选）。"
            "true = 引用文献按完整块识别（推荐：paddlex 原版会把引用拆成逐行子块，"
            "断行拼接易错）；false = paddlex 原版行为。"
            f"不传默认 {'保留' if KEEP_REFERENCE else '拆行'}（服务默认，env KEEP_REFERENCE）"
        ),
    ),
    auto_rotate: Optional[bool] = Form(
        None,
        description=(
            "页面方向自动纠正开关（可选）。"
            "true = 每页渲染后自动检测旋转角度（0/90/180/270°）并转正，"
            "result.json 每页输出 angle 字段；适用于侧扫件/拍歪的图片。"
            "代价：每页多一次方向分类（整本约慢 ~8%）。"
            "⚠️ 竖排版文档（古文/线装书）会被误判转正，勿开启。"
            f"不传默认 {'开启' if AUTO_ROTATE else '关闭'}（服务默认，env AUTO_ROTATE）"
        ),
    ),
):
    # 读取文件
    file_bytes = await file.read()
    filesize = len(file_bytes)

    # 校验
    _validate_file(file.filename, filesize)
    if dpi is not None and not (PDF_DPI_MIN <= dpi <= PDF_DPI_MAX):
        raise HTTPException(
            status_code=422,
            detail=f"dpi must be within [{PDF_DPI_MIN}, {PDF_DPI_MAX}], got {dpi}",
        )
    # Optional[bool] 由 FastAPI 解析（true/false/1/0，非法值自动 422）；
    # 此处只做语义归一：None → 服务默认
    keep_ref = KEEP_REFERENCE if keep_reference is None else bool(keep_reference)
    auto_rot = AUTO_ROTATE if auto_rotate is None else bool(auto_rotate)

    # 创建任务
    task_id = str(uuid.uuid4())
    await set_task(task_id, "queued")

    # 注册表：登记任务元数据（进入任务列表，供 /tasks 查询）
    _registry_upsert(
        task_id,
        filename=file.filename,
        filesize=filesize,
        status="queued",
        created_at=_now_iso(),
        download_count=0,
        dpi=dpi,  # 请求级 PDF 渲染分辨率（None = 服务默认 PDF_RENDER_DPI），供看板展示
        keep_reference=keep_ref,  # 请求级 reference 父块保留开关（None = 服务默认）
        auto_rotate=auto_rot,  # 请求级页面方向自动纠正开关（None = 服务默认）
    )

    # 后台执行任务（直接使用 asyncio.create_task，不用 BackgroundTasks）
    async def _task():
        await process_document(
            file_bytes, file.filename, task_id, dpi, keep_reference, auto_rotate)

    asyncio.create_task(run_with_semaphore(task_id, _task()))

    logger.info(
        f"[{task_id}] Queued: {file.filename} ({filesize/1024:.1f} KB"
        f"{f', dpi={dpi}' if dpi is not None else ''}"
        f", keep_reference={keep_ref}"
        f"{', auto_rotate=true' if auto_rot else ''})"
    )

    return JSONResponse({
        "task_id": task_id,
        "status": "queued",
        "message": "Document queued for processing.",
        "polling_url": f"/status/{task_id}",
        "download_url": f"/download/{task_id}/result.zip",  # 任务完成后可用
    })

def _download_info(task_id: str) -> Optional[dict]:
    """构造已完成任务的下载信息（保留期按注册表下载状态区分 A/B 规则）。

    注册表无此任务或结果目录已不存在时返回 None。
    """
    entry = _task_registry.get(task_id)
    d = _task_dir(task_id)
    if entry is None or not d.is_dir():
        return None
    downloaded = bool(entry.get("download_count"))
    try:
        mtime = d.stat().st_mtime
    except OSError:
        mtime = datetime.now(timezone.utc).timestamp()
    deadline = _entry_deadline(entry, mtime)
    return {
        "zip_file": f"/download/{task_id}/result.zip",
        "description": "Download complete results as ZIP (markdown + images + json)",
        "downloaded": downloaded,
        "retention_seconds": (
            RESULT_TTL_DOWNLOADED if downloaded else RESULT_TTL_NOT_DOWNLOADED
        ),
        "expires_in_seconds": max(
            0, int(deadline - datetime.now(timezone.utc).timestamp())
        ),
    }


@app.get(
    "/status/{task_id}",
    summary="查询任务状态与结果",
    dependencies=[Depends(verify_api_key)] if API_KEY else [],
)
async def get_status(task_id: str):
    task = await get_task(task_id)
    if task is None:
        # 状态载荷不存在：可能已被 TASK_TTL 清理，也可能任务从未存在。
        # 查注册表区分——任务确实存在时返回轻量终态 + 下载指引，
        # 避免裸 404 让客户端误以为任务丢失。
        entry = _task_registry.get(task_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Task not found")

        status = entry.get("status", "unknown")
        resp = {
            "status": status,
            "result": None,
            "error": entry.get("error") if status == "failed" else None,
            "updated_at": (
                entry.get("completed_at")
                or entry.get("failed_at")
                or entry.get("created_at")
            ),
            "state_expired": True,
        }
        info = _download_info(task_id) if status == "completed" else None
        if info:
            resp["download_url"] = f"/download/{task_id}/result.zip"
            resp["download_info"] = info
            resp["message"] = (
                "完整解析结果已随状态保留期（TASK_TTL）到期清理；"
                "结果文件仍在保留期内，可通过 download_url 下载。"
            )
        else:
            resp["message"] = (
                "任务元数据来自任务注册表；完整结果与结果文件均已清理，"
                "如需内容请重新上传解析。"
            )
        return JSONResponse(resp)

    # 非终态时附加页级实时进度（轮询客户端与看板进度条使用）
    if task.get("status") in ("queued", "processing"):
        prog = _progress_view(task_id)
        if prog is not None:
            task["progress"] = prog

    # 任务完成时添加下载信息（保留期按注册表的下载状态区分 A/B 规则）
    if task.get("status") == "completed":
        info = _download_info(task_id)
        if info:
            task["download_url"] = f"/download/{task_id}/result.zip"
            task["download_info"] = info

    return JSONResponse(task)

@app.get(
    "/health",
    summary="健康检查",
    description="检查服务存活状态",
)
async def health_check():
    # 检查 Redis（如果配置了）
    redis_ok = True
    if REDIS_URL:
        try:
            r = await _get_redis()
            await r.ping()
        except Exception:
            redis_ok = False

    # 探测 vLLM 服务可达性（软信号：不可达不影响本服务 healthy 状态，
    # 但会如实上报，便于部署时快速发现「OCR 正常、VLM 未就绪」的半可用状态）
    vllm_reachable = False
    try:
        headers = {"Authorization": f"Bearer {VL_REC_API_KEY}"} if VL_REC_API_KEY else {}
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{VL_REC_SERVER_URL}/models", headers=headers)
            vllm_reachable = resp.status_code == 200
    except Exception:
        vllm_reachable = False

    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "checks": {
            "redis": {
                "enabled": bool(REDIS_URL),
                "reachable": redis_ok if REDIS_URL else None,
            },
            "vllm": {
                "url": VL_REC_SERVER_URL,
                "model": VL_REC_MODEL_NAME,
                "reachable": vllm_reachable,
            },
        },
        "config": {
            "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
            "pdf_render_dpi": PDF_RENDER_DPI,
            "keep_reference": KEEP_REFERENCE,
            "auto_rotate": AUTO_ROTATE,
            "layout_device": LAYOUT_DEVICE_RESOLVED,
            "parse_pool_size": PARSE_POOL_SIZE,
            "page_window_max": PAGE_WINDOW_MAX,
            "memory_budget_mb": INFLIGHT_MEMORY_BUDGET_MB,
        },
        # 页级批量调度器实时状态（实例池/窗口/在飞页/累计完成）
        "scheduler": scheduler.stats(),
        # 流水线环节积压瀑布（渲染/页槽/待发/解析worker/VLM 五段可观测）
        "pipeline": pipeline_probe.snapshot(),
    }

# ---------- vl-router 状态代理（看板展示用，只读） ----------
# 看板前端与本服务同源（浏览器只访问本服务端口）；router 的 /stats 在另一端口
# 且无鉴权，不应让浏览器跨域直连、更不应为此对公网开放端口。这里服务端代拉：
# 目标链路上是 vl-router 且可达 → available=true + 原样转发 stats；
# 直连 vLLM（无 /stats 接口）或 router 未运行 → available=false。
@app.get(
    "/router-stats",
    summary="vl-router 状态代理（看板用）",
    description=(
        "服务端代理拉取 vLLM 目标地址同源的 /stats（vl-router 专属接口）。"
        "返回 available=false 表示当前为直连 vLLM 模式或 router 不可达。"
    ),
    dependencies=[Depends(verify_api_key)] if API_KEY else [],
)
async def router_stats():
    base = VL_REC_SERVER_URL.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{base}/stats")
            if resp.status_code == 200:
                data = resp.json()
                # 形状校验：确认对端确实是 vl-router（而非恰好有 /stats 的其他服务）
                if isinstance(data, dict) and "remotes" in data and "local" in data:
                    return {"available": True, "stats": data}
    except Exception:
        pass
    return {"available": False, "stats": None}

@app.get("/", summary="服务信息")
async def root():
    return {
        "service": "PaddleOCR-VL CPU Service",
        "version": "1.0.0",
        "endpoints": {
            "parse": "POST /parse",
            "status": "GET /status/{task_id}",
            "tasks": "GET /tasks (任务列表：状态/下载标记/过期时间)",
            "task_detail": "GET /tasks/{task_id} (单任务详情：元数据 + 实时进度)",
            "download": "GET /download/{task_id}/{filename} (图片或 ZIP)",
            "health": "GET /health",
            "dashboard": "GET /dashboard (浏览器任务监控看板)",
            "docs": "GET /docs",
        },
    }

# ---------- 监控看板页面 ----------
# 单文件前端（与本文件同目录的 dashboard.html），浏览器访问 /dashboard：
# 任务实时进度、队列积压、完成/失败汇总、任务列表与详情。
# 页面本身不鉴权（纯静态 HTML，不含数据）；页面调用的数据接口
# 遵循全局鉴权规则——启用 API_KEY 时在页面顶部输入密钥即可。
_DASHBOARD_FILE = Path(__file__).resolve().parent / "dashboard.html"


@app.get(
    "/dashboard",
    summary="任务监控看板（浏览器访问）",
    description="单文件前端看板：实时展示任务进度、队列积压、完成/失败汇总与任务列表。",
)
async def dashboard_page():
    if not _DASHBOARD_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"dashboard.html not found (expected at {_DASHBOARD_FILE})",
        )
    return FileResponse(str(_DASHBOARD_FILE), media_type="text/html")

@app.get(
    "/download/{task_id}/{filename}",
    summary="下载任务生成的文件",
    description="下载 OCR 处理过程中生成的文件（图片、ZIP 包等）",
)
async def download_image(task_id: str, filename: str):
    """
    下载指定任务的文件。

    支持的文件类型：
    - 图片文件：img_p{N}_in_image_box_xxx.jpg（含页号，N 为 PDF 页号）等
    - ZIP 包：result.zip（包含所有 markdown、json 和图片）

    结果文件保留规则（已完成任务）：
    - 被下载过：自最后一次下载起保留 RESULT_TTL_DOWNLOADED_SECONDS（默认 1 小时）
    - 从未下载：自完成起保留 RESULT_TTL_NOT_DOWNLOADED_SECONDS（默认 24 小时）
    每次成功下载都会刷新保留期并记录到任务列表（GET /tasks 可查）。
    """
    # 安全检查：防止路径穿越攻击；内部元数据标记不对外提供
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if filename == _META_FILE:
        raise HTTPException(status_code=400, detail="Invalid filename")

    # 构建文件路径
    file_path = Path(IMAGE_STORAGE_DIR) / task_id / filename

    # 检查文件是否存在
    if not file_path.exists():
        # 检查任务状态，提供更友好的错误信息
        task = await get_task(task_id)
        if task is None:
            raise HTTPException(
                status_code=404,
                detail=f"Task not found or expired. Task ID: {task_id}"
            )

        task_status = task.get("status", "unknown")
        if task_status == "queued":
            raise HTTPException(
                status_code=409,
                detail="Task is still queued. Please wait for processing to complete."
            )
        elif task_status == "processing":
            raise HTTPException(
                status_code=409,
                detail="Task is still processing. Please wait for completion."
            )
        elif task_status == "failed":
            error_msg = task.get("error", "Unknown error")
            raise HTTPException(
                status_code=422,
                detail=f"Task failed: {error_msg}"
            )
        elif task_status == "completed":
            # 任务完成但文件不存在（可能已过期或被清理）
            raise HTTPException(
                status_code=410,
                detail="File has expired and been cleaned up. Please re-upload the document."
            )
        else:
            raise HTTPException(
                status_code=404,
                detail=f"File not found. Task status: {task_status}"
            )

    # 根据文件类型返回正确的 media_type
    if filename.endswith(".zip"):
        media_type = "application/zip"
    elif filename.endswith((".jpg", ".jpeg")):
        media_type = "image/jpeg"
    elif filename.endswith(".png"):
        media_type = "image/png"
    else:
        media_type = "application/octet-stream"

    # 记录下载事件：刷新保留期起点（A 规则）并更新任务列表
    _registry_mark_downloaded(task_id)

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type=media_type
    )


@app.get(
    "/tasks",
    summary="任务列表",
    description=(
        "查询当前所有任务及状态：queued / processing / completed（区分已下载/未下载）/ failed。"
        "每条记录附带保留规则与过期时间；按创建时间倒序，支持过滤与分页。"
    ),
    dependencies=[Depends(verify_api_key)] if API_KEY else [],
)
async def list_tasks(
    status: Optional[str] = None,
    downloaded: Optional[bool] = None,
    limit: int = 100,
    offset: int = 0,
):
    """任务列表查询。

    查询参数:
      status:     queued | processing | completed | failed（可选）
      downloaded: true=已完成且下载过 / false=已完成未下载（可选，隐含 completed）
      limit/offset: 分页（limit 默认 100，上限 1000）
    """
    valid_status = ("queued", "processing", "completed", "failed")
    if status is not None and status not in valid_status:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status filter: {status}. Valid: {valid_status}",
        )
    limit = max(1, min(limit, 1000))
    offset = max(0, offset)

    entries = list(_task_registry.values())

    # ===== 汇总计数（全量口径，不受过滤参数影响）=====
    counts = {
        "queued": 0,
        "processing": 0,
        "completed_downloaded": 0,
        "completed_not_downloaded": 0,
        "failed": 0,
    }
    for e in entries:
        st = e.get("status", "unknown")
        if st == "completed":
            if int(e.get("download_count", 0) or 0) > 0:
                counts["completed_downloaded"] += 1
            else:
                counts["completed_not_downloaded"] += 1
        elif st in counts:
            counts[st] += 1

    # ===== 过滤 =====
    if status is not None:
        entries = [e for e in entries if e.get("status") == status]
    if downloaded is not None:
        entries = [
            e for e in entries
            if e.get("status") == "completed"
            and ((int(e.get("download_count", 0) or 0) > 0) == downloaded)
        ]

    # ===== 排序 + 分页（ISO-8601 Z 格式字符串可直接按字典序比较）=====
    entries.sort(key=lambda e: e.get("created_at") or "", reverse=True)
    total = len(entries)
    page_entries = entries[offset: offset + limit]

    return JSONResponse({
        "total": total,
        "limit": limit,
        "offset": offset,
        "counts": counts,
        # 队列积压与并发槽位占用（看板汇总卡片数据源）
        "concurrency": {
            "max": MAX_CONCURRENT_TASKS,
            "processing": counts["processing"],
            "queued_backlog": counts["queued"],
        },
        "retention_policy": {
            "downloaded_seconds": RESULT_TTL_DOWNLOADED,
            "not_downloaded_seconds": RESULT_TTL_NOT_DOWNLOADED,
        },
        "tasks": [_task_view(e) for e in page_entries],
    })

@app.get(
    "/tasks/{task_id}",
    summary="查询单个任务详情",
    description=(
        "按 task_id 聚合任务全貌：注册表元数据（文件名/大小/页数/下载记录/保留期/过期时间）"
        " + 处理中的页级实时进度 + 失败时的错误信息。"
        "注册表条目已清理但状态载荷仍在时返回可用的部分信息；两者都不存在返回 404。"
    ),
    dependencies=[Depends(verify_api_key)] if API_KEY else [],
)
async def get_task_detail(task_id: str):
    entry = _task_registry.get(task_id)
    state = await get_task(task_id)

    if entry is None and state is None:
        raise HTTPException(status_code=404, detail="Task not found")

    # 状态优先取实时状态载荷（Redis/内存），其次注册表（重启后从磁盘标记恢复）
    status = (
        (state or {}).get("status")
        or (entry or {}).get("status")
        or "unknown"
    )

    if entry is not None:
        resp = _task_view(entry)
    else:
        # 注册表条目已被清理但状态载荷仍在（如 Redis 模式下结果文件已过期删除）
        resp = {
            "task_id": task_id,
            "filename": None,
            "filesize": None,
            "pages": None,
            "dpi": None,
            "downloaded": False,
            "download_count": 0,
            "created_at": None,
            "completed_at": None,
            "failed_at": None,
            "last_downloaded_at": None,
            "retention": None,
            "expires_at": None,
        }

    resp["status"] = status
    resp["progress"] = _progress_view(task_id)
    resp["error"] = (state or {}).get("error") or (entry or {}).get("error")
    resp["updated_at"] = (state or {}).get("updated_at")
    # 完整解析结果是否仍在状态保留期（TASK_TTL）内，可经 /status/{task_id} 获取
    resp["result_available"] = bool(state and state.get("result"))
    resp["status_url"] = f"/status/{task_id}"

    if status == "completed":
        info = _download_info(task_id)
        if info:
            resp["download_url"] = f"/download/{task_id}/result.zip"
            resp["download_info"] = info

    return JSONResponse(resp)

# ---------- 入口 ----------
if __name__ == "__main__":
    import uvicorn
    # 注意：必须传 app 对象而非字符串 "main:app"。
    # 传字符串会让 uvicorn 重新 import main 模块，模块级代码（含 PaddleOCRVL
    # 模型加载）执行两次，导致两份模型常驻内存，第一份永不释放。
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level="warning",  # uvicorn 自身日志级别
        access_log=False,  # 禁用访问日志（健康检查等请求不再输出）
    )
