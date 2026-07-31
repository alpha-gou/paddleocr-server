"""
PaddleOCR-VL CPU Service
========================
基于 FastAPI 的文档解析服务，版面分析在 CPU 完成，
VLM 推理转发到远程 GPU/PPU 机器上的 vLLM 服务。

启动方式:
    python main.py
    # 或
    uvicorn main:app --host 0.0.0.0 --port 8080

环境变量:
    见 .env.example
"""

import os
import uuid
import json
import asyncio
import logging
import tempfile
import shutil
import base64
import zipfile
from datetime import datetime, timezone, timedelta
from typing import Optional
from pathlib import Path

from fastapi import (
    FastAPI, UploadFile, File, HTTPException, Request
)
from fastapi.responses import JSONResponse, FileResponse
from pdf2image import convert_from_path

from paddleocr import PaddleOCRVL

# ---------- 日志配置 ----------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# 配置根日志器
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 降低第三方库的日志级别，减少噪音
for logger_name in [
    "httpcore",
    "httpx",
    "urllib3",
    "openai",        # OpenAI 客户端
    "PIL",
    "pdf2image",
    "paddle",
    "paddlex",
    "uvicorn.access",  # 减少访问日志
]:
    logging.getLogger(logger_name).setLevel(logging.WARNING)

logger = logging.getLogger("paddleocr-vl")

# ---------- 全局配置 ----------
# vLLM 服务地址（保留原始值，健康检查会尝试不同端点）
VL_REC_SERVER_URL = os.getenv(
    "VL_REC_SERVER_URL", "http://127.0.0.1:8118/v1"
).rstrip("/")
VL_REC_API_KEY = os.getenv("VL_REC_API_KEY", "").strip() or None
VL_REC_MODEL_NAME = os.getenv("VL_REC_MODEL_NAME", "").strip() or None
MAX_CONCURRENT_TASKS = int(os.getenv("MAX_CONCURRENT_TASKS", "2"))
REDIS_URL = os.getenv("REDIS_URL", "").strip() or None
API_KEY = os.getenv("API_KEY", "").strip() or None
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "600"))
MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_SIZE", str(50 * 1024 * 1024)))
TASK_TTL = int(os.getenv("TASK_TTL", "3600"))
PORT = int(os.getenv("PORT", "8080"))

# 图片存储目录和 TTL
IMAGE_STORAGE_DIR = os.getenv("IMAGE_STORAGE_DIR", "/app/storage/images")
IMAGE_TTL_SECONDS = int(os.getenv("IMAGE_TTL_SECONDS", "3600"))  # 默认 1 小时

# 支持的文件类型
SUPPORTED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png", "bmp", "tiff", "tif"}

# 确保存储目录存在
os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)

# ---------- 初始化 PaddleOCRVL ----------
# 使用远程 vLLM 后端（本地没有 VLM 模型）
logger.info(f"Initializing PaddleOCRVL with remote vLLM backend: {VL_REC_SERVER_URL}")
logger.info(f"  vLLM API Key: {'Enabled' if VL_REC_API_KEY else 'Disabled'}")
logger.info(f"  vLLM Model: {VL_REC_MODEL_NAME or 'default'}")

pipeline_kwargs = {
    "vl_rec_backend": "vllm-server",
    "vl_rec_server_url": VL_REC_SERVER_URL,
}
if VL_REC_API_KEY:
    pipeline_kwargs["vl_rec_api_key"] = VL_REC_API_KEY
if VL_REC_MODEL_NAME:
    pipeline_kwargs["vl_rec_api_model_name"] = VL_REC_MODEL_NAME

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


# ---------- 并发控制 ----------
semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)

# ---------- FastAPI 应用 ----------
app = FastAPI(
    title="PaddleOCR-VL CPU Service",
    description=(
        "文档解析服务：版面分析在 CPU 完成，VLM 推理转发到远程 vLLM 服务。"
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
    logger.info(f"  Max Tasks   : {MAX_CONCURRENT_TASKS}")
    logger.info(f"  PDF DPI     : {PDF_RENDER_DPI}")
    logger.info(f"  Redis       : {'Enabled' if REDIS_URL else 'Disabled (memory)'}")
    logger.info(f"  API Key     : {'Enabled' if API_KEY else 'Disabled'}")
    logger.info(f"  Image TTL   : {IMAGE_TTL_SECONDS}s")
    logger.info("=" * 60)

    # 预热 Redis
    await _get_redis()

    # 启动图片清理后台任务
    asyncio.create_task(image_cleanup_loop())


async def image_cleanup_loop():
    """
    后台任务：定期清理过期的图片目录。

    每隔 IMAGE_TTL_SECONDS / 2 秒检查一次，
    删除超过 IMAGE_TTL_SECONDS 秒未修改的任务图片目录。
    """
    cleanup_interval = IMAGE_TTL_SECONDS // 2
    while True:
        try:
            await asyncio.sleep(cleanup_interval)
            await cleanup_expired_images()
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Image cleanup failed: {e}")


async def cleanup_expired_images():
    """清理过期的图片目录"""
    storage_path = Path(IMAGE_STORAGE_DIR)
    if not storage_path.exists():
        return

    now = datetime.now(timezone.utc)
    cleaned = 0

    for task_dir in storage_path.iterdir():
        if not task_dir.is_dir():
            continue

        # 获取目录修改时间
        mtime = datetime.fromtimestamp(task_dir.stat().st_mtime, tz=timezone.utc)
        age_seconds = (now - mtime).total_seconds()

        if age_seconds > IMAGE_TTL_SECONDS:
            shutil.rmtree(task_dir, ignore_errors=True)
            cleaned += 1
            logger.info(f"Cleaned expired image directory: {task_dir.name} (age: {age_seconds:.0f}s)")

    if cleaned > 0:
        logger.info(f"Image cleanup: removed {cleaned} expired task directories")


@app.on_event("shutdown")
async def shutdown():
    global redis_client
    if redis_client:
        await redis_client.close()
        logger.info("Redis connection closed")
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

def pdf_to_images(pdf_bytes: bytes, dpi: int = 600) -> list[tuple[int, bytes]]:
    """
    将 PDF 所有页面渲染为 PNG 图片。
    使用 pdf2image (poppler-utils)，与原项目保持一致，渲染质量更高。

    Returns:
        list of (page_number, png_bytes)
    """
    images = []
    # 创建临时文件保存 PDF
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_pdf:
        tmp_pdf.write(pdf_bytes)
        tmp_pdf_path = tmp_pdf.name

    try:
        # 使用 pdf2image 转换，与原项目一致
        pil_images = convert_from_path(tmp_pdf_path, dpi=dpi)
        for page_num, pil_img in enumerate(pil_images, start=1):
            # 保存为 PNG 字节
            import io
            img_byte_arr = io.BytesIO()
            pil_img.save(img_byte_arr, format='PNG')
            img_bytes = img_byte_arr.getvalue()
            images.append((page_num, img_bytes))
    finally:
        # 清理临时文件
        if os.path.exists(tmp_pdf_path):
            os.remove(tmp_pdf_path)

    return images

async def _process_single_image(
    img_bytes: bytes, ext: str, task_id: str, page_label: str,
    output_dir: Optional[Path] = None
) -> list[dict]:
    """对单张图片执行两阶段流水线：PP-DocLayoutV3 版面检测 + VLM 逐区域识别"""

    # 对于 PNG/JPG 等图片，先放大到足够分辨率再进行版面分析
    # PP-DocLayoutV3 需要足够分辨率才能准确检测版面结构
    tmp_path = f"/tmp/{task_id}_{page_label}.png"  # 统一输出 PNG

    try:
        from PIL import Image as PILImage
        import io

        # 打开图片
        img = PILImage.open(io.BytesIO(img_bytes))
        w, h = img.size

        # 目标：最短边至少 2000 像素（与原项目 600 DPI 效果接近）
        min_dimension = 2000
        if min(w, h) < min_dimension:
            scale = min_dimension / min(w, h)
            new_size = (int(w * scale), int(h * scale))
            img = img.resize(new_size, PILImage.LANCZOS)
            logger.info(f"[{task_id}] Upscaled image: {w}x{h} → {new_size[0]}x{new_size[1]} ({scale:.2f}x)")

        # 保存为高质量 PNG
        img.save(tmp_path, "PNG", optimize=True)

    except Exception as e:
        logger.warning(f"[{task_id}] Image preprocessing failed: {e}, using original")
        with open(tmp_path, "wb") as f:
            f.write(img_bytes)

    elements = []
    tmp_output_dir = f"/tmp/{task_id}_{page_label}_output"
    os.makedirs(tmp_output_dir, exist_ok=True)

    try:
        # 两阶段流水线（PDF 和 PNG 完全一致）：
        # 1. 本地 PP-DocLayoutV3 做版面检测，切割出文字/表格/公式/图表区域
        # 2. 每个区域单独送 vLLM 做 VLM 识别

        # 调用 Pipeline（只调用一次，直接遍历结果）
        output = pipeline.predict(tmp_path)

        # 保存所有结果到临时目录（与原项目一致）
        region_count = 0
        for res in output:
            res.save_to_json(save_path=tmp_output_dir)
            res.save_to_markdown(save_path=tmp_output_dir)
            region_count += 1

        # 用 glob 查找保存的文件（与原项目一致）
        tmp_dir = Path(tmp_output_dir)

        # ========== 图片持久化存储 ==========
        # 创建任务专属的图片存储目录
        task_image_dir = Path(IMAGE_STORAGE_DIR) / task_id
        task_image_dir.mkdir(parents=True, exist_ok=True)

        # 复制图片到持久化目录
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
            # 保持相对路径：imgs/xxx.jpg（用于 ZIP 包内引用）
            # 不需要替换路径，原始路径就是 imgs/
            md_content += content + "\n"

        # 读取所有 json 文件
        json_data = []
        json_files = list(tmp_dir.glob("*.json"))
        for json_file in json_files:
            data = json.loads(json_file.read_text(encoding="utf-8"))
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
        # 清理临时文件
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if os.path.exists(tmp_output_dir):
            shutil.rmtree(tmp_output_dir, ignore_errors=True)

    return elements

async def process_document(
    file_bytes: bytes, filename: str, task_id: str
):
    """后台处理文档的主逻辑"""
    try:
        await set_task(task_id, "processing")
        ext = filename.rsplit(".", 1)[-1].lower()
        all_pages = []

        # 创建任务专属的临时目录，用于收集所有页面的输出
        task_temp_dir = tempfile.mkdtemp(prefix=f"ocr_{task_id}_")
        task_temp_path = Path(task_temp_dir)

        if ext == "pdf":
            pages = pdf_to_images(file_bytes, dpi=PDF_RENDER_DPI)
            logger.info(f"[{task_id}] Processing PDF: {filename}, {len(pages)} pages")
            for idx, (page_num, img_bytes) in enumerate(pages):
                logger.info(f"[{task_id}] Processing page {idx+1}/{len(pages)}")
                elements = await _process_single_image(
                    img_bytes, "png", task_id, f"p{page_num}",
                    output_dir=task_temp_path / f"page_{page_num}"
                )
                all_pages.append({"page": page_num, "elements": elements})
        else:
            logger.info(f"[{task_id}] Processing image: {filename}")
            elements = await _process_single_image(
                file_bytes, ext, task_id, "img",
                output_dir=task_temp_path / "page_1"
            )
            all_pages.append({"page": 1, "elements": elements})

        result = {"pages": all_pages}
        await set_task(task_id, "completed", result=result)
        total_elements = sum(len(p["elements"]) for p in all_pages)

        # ========== 打包成 ZIP 文件 ==========
        zip_path = Path(IMAGE_STORAGE_DIR) / task_id / "result.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)

        # 创建 ZIP 内的根目录名
        zip_root = f"result-{task_id}"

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

        logger.info(f"[{task_id}] Created ZIP: {zip_path}")
        logger.info(
            f"[{task_id}] Completed: {len(all_pages)} pages, "
            f"{total_elements} elements"
        )

        # 清理临时目录
        shutil.rmtree(task_temp_dir, ignore_errors=True)

    except Exception as e:
        logger.exception(f"[{task_id}] Failed: {e}")
        await set_task(task_id, "failed", error=str(e))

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
):
    # 读取文件
    file_bytes = await file.read()
    filesize = len(file_bytes)

    # 校验
    _validate_file(file.filename, filesize)

    # 创建任务
    task_id = str(uuid.uuid4())
    await set_task(task_id, "queued")

    # 后台执行任务（直接使用 asyncio.create_task，不用 BackgroundTasks）
    async def _task():
        await process_document(file_bytes, file.filename, task_id)

    asyncio.create_task(run_with_semaphore(task_id, _task()))

    logger.info(
        f"[{task_id}] Queued: {file.filename} ({filesize/1024:.1f} KB)"
    )

    return JSONResponse({
        "task_id": task_id,
        "status": "queued",
        "message": "Document queued for processing.",
        "polling_url": f"/status/{task_id}",
        "download_url": f"/download/{task_id}/result.zip",  # 任务完成后可用
    })

@app.get(
    "/status/{task_id}",
    summary="查询任务状态与结果",
    dependencies=[Depends(verify_api_key)] if API_KEY else [],
)
async def get_status(task_id: str):
    task = await get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    # 任务完成时添加下载信息
    if task.get("status") == "completed":
        task["download_url"] = f"/download/{task_id}/result.zip"
        task["download_info"] = {
            "zip_file": f"/download/{task_id}/result.zip",
            "description": "Download complete results as ZIP (markdown + images + json)",
            "expires_in_seconds": IMAGE_TTL_SECONDS
        }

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

    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "checks": {
            "redis": {
                "enabled": bool(REDIS_URL),
                "reachable": redis_ok if REDIS_URL else None,
            },
        },
        "config": {
            "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
            "pdf_render_dpi": PDF_RENDER_DPI,
        },
    }

@app.get("/", summary="服务信息")
async def root():
    return {
        "service": "PaddleOCR-VL CPU Service",
        "version": "1.0.0",
        "endpoints": {
            "parse": "POST /parse",
            "status": "GET /status/{task_id}",
            "download": "GET /download/{task_id}/{filename} (图片或 ZIP)",
            "health": "GET /health",
            "docs": "GET /docs",
        },
    }

@app.get(
    "/download/{task_id}/{filename}",
    summary="下载任务生成的文件",
    description="下载 OCR 处理过程中生成的文件（图片、ZIP 包等）",
)
async def download_image(task_id: str, filename: str):
    """
    下载指定任务的文件。

    支持的文件类型：
    - 图片文件：img_in_image_box_xxx.jpg 等
    - ZIP 包：result.zip（包含所有 markdown、json 和图片）

    文件在任务完成后保留 IMAGE_TTL_SECONDS 秒（默认 1 小时），
    超时后自动清理。
    """
    # 安全检查：防止路径穿越攻击
    if ".." in filename or "/" in filename or "\\" in filename:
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

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type=media_type
    )

# ---------- 兼容 Depends 导入 ----------
from fastapi import Depends  # noqa: E402  (确保依赖函数可用)

# ---------- 入口 ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=PORT,
        log_level="warning",  # uvicorn 自身日志级别
        access_log=False,  # 禁用访问日志（健康检查等请求不再输出）
    )
