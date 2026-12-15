#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vl-router — 本地优先 + 水位溢出 + 远程 AIMD 自适应的 vLLM 路由代理
====================================================================
部署在 OCR 服务（paddlex GenAIClient，仅支持单一 server_url）与多个 vLLM 后端之间：

    OCR 容器 ──/v1/chat/completions──▶ vl-router ──▶ 本地 vLLM（首选）
                                              └────▶ 远程 vLLM ×N（本地水位超限才溢出）

路由规则（逐请求）：
  1. 每秒轮询本地 vLLM /metrics，load = num_requests_running + num_requests_waiting；
  2. load < local_low_water   → 本地开放（滞回恢复）
     load > local_high_water  → 本地关闭（进入溢出）
     两者之间                 → 维持原状态（防临界抖动）；
  3. 本地关闭时溢出到远程：在 enabled 且 inflight < AIMD 窗口的远程中，
     选 inflight/window 比值最小者；
  4. 远程窗口全满 → 新请求仍走本地（vLLM 内部排队比压垮远程/触发限流更优）；
  5. 本地探活连续失败 → 全量降级远程（容灾）；远程错误/限流 → 窗口乘性收缩，
     流量自动回退本地（天然背压）。

AIMD 自适应窗口（回答"远程扩容后如何动态调整比例"——不需要人工调）：
  每 aimd_interval_s 评估该远程的 p95 延迟与错误数：
    无错误且 p95 ≤ aimd_target_p95_ms        → window += aimd_add_step（加性增）
    有错误(429/5xx/超时) 或 p95 > 目标×1.5   → window ×= 0.5         （乘性减）
  远程扩容 → 同样在飞数下延迟下降 → 窗口自动上探 → 远程份额自动增大；
  远程缩容/限流 → 延迟抬头 → 窗口自动收缩 → 流量退回本地。

热加载：每 5s 轮询配置文件 mtime，变化即原子换表，无需重启。
  - remote 条目 name+url 均未变 → 保留其窗口/统计状态（改 api_key、window_seed 不重置）；
  - 新增或 url 变化的条目 → 从 window_seed 重新爬坡；
  - 配置解析失败 → 保留旧配置继续服务，仅记 ERROR；
  - server.bind/port 变更需重启容器生效（其余字段全部热生效）。

模型名与鉴权：
  - 客户端统一使用 client_model_name（默认 = local.model_name）；
  - 路由到某后端时若其 model_name 与请求体不一致则改写 body 的 model 字段；
  - 仅对配置了 api_key 的后端注入 Authorization 头（本地 vLLM 无鉴权，远程 EAS 有）。

安全：本代理自身无鉴权且持有远程 API Key，监听地址/端口应仅暴露于可信网络
（默认随 host 网络绑 0.0.0.0:8119，与本机 vLLM 8118 现状一致；如需收紧改 server.bind）。
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
import zlib
from dataclasses import dataclass, field, fields

import aiohttp
import yaml
from aiohttp import web

LOG = logging.getLogger("vl-router")

CONFIG_PATH = os.getenv("VL_ROUTER_CONFIG", "/etc/vl-router/vl-router.yml")
RELOAD_POLL_S = float(os.getenv("VL_ROUTER_RELOAD_POLL_S", "5"))
METRICS_POLL_S = float(os.getenv("VL_ROUTER_METRICS_POLL_S", "1"))
SUMMARY_LOG_S = float(os.getenv("VL_ROUTER_SUMMARY_LOG_S", "30"))
LOCAL_MISS_LIMIT = int(os.getenv("VL_ROUTER_LOCAL_MISS_LIMIT", "3"))

_RE_RUNNING = re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M)
_RE_WAITING = re.compile(r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.M)

# 触发重试/回退的上游状态码（幂等 OCR 请求，重试安全）
_RETRY_STATUS = frozenset({401, 403, 404, 408, 425, 429, 500, 502, 503, 504})

# 允许 dashboard 前端（不同端口源）跨域直读 /health 与 /stats 的水位数据。
# 两个端点均为只读运行状态，不含任何密钥；如需收紧可改为按白名单回显 Origin。
_CORS_HEADERS = {"Access-Control-Allow-Origin": "*"}


# ---------------------------------------------------------------- 配置模型

@dataclass(frozen=True)
class BackendCfg:
    name: str
    url: str                 # 形如 http://host:port/v1（构造时自动补全）
    model_name: str
    api_key: str = ""
    window_seed: int = 32    # 仅远程使用：AIMD 窗口初值
    enabled: bool = True     # 仅远程使用：单条摘除开关


@dataclass(frozen=True)
class RoutingCfg:
    local_low_water: int = 70       # 滞回下水位：低于则恢复本地优先
    local_high_water: int = 100     # 滞回上水位：高于则溢出到远程
    window_min: int = 8
    window_max: int = 512
    aimd_target_p95_ms: float = 2000.0  # 远程健康 p95 实测 1~3s，目标过严(旧800ms)会把
                                        # 窗口误杀到下限、远程吃不到负载（2026-09-21 教训）
    aimd_interval_s: float = 10.0
    aimd_add_step: int = 16
    request_timeout_s: float = 600.0
    fallback_to_local: bool = True  # 远程窗口全满时新请求是否回本地排队
    # --- 主动分流（2026-09-21 定型：fixed 为主，auto/ESC 保留为实验档）---
    # fixed：门控通过时按固定份额 remote_share 分流（可预测）；
    #        容量动态由 AIMD 窗口承担（远程扩容→窗口自动扩大→实际吃量自动上升）。
    # auto ：ESC 爬山寻优份额——对 ±30% 吞吐噪声不鲁棒，降级为实验选项。
    # 共同门控：活跃任务≥split_min_tasks 且 本地负载EWMA≥split_min_local_load，
    #           否则 share=0（本地没吃满时分流只有远程尾延迟成本、无腾SM收益）。
    # 共同护栏：AIMD 窗口上限 + 延迟护栏(远程p95>本地p95×guard → 砍10pp)。
    # 路由：内容哈希阈值（crc32%1000 < share×10），同图恒定同引擎，两侧缓存不作废。
    split_mode: str = "off"             # off | fixed | jsq | auto
    remote_share: float = 25.0          # fixed 模式：门控通过时的固定份额 %
    share_max: float = 60.0             # jsq/auto 模式份额上限 %
    local_capacity: int = 128           # 本地引擎容量（=max_num_seqs，jsq 归一化用）
    jsq_min_local_ratio: float = 0.5    # jsq 门控：本地占用率低于此值不分流（本地没满时纯亏）
    share_step: float = 5.0             # P&O 步长（百分点）
    esc_period_s: float = 120.0         # 爬山评估周期（长周期平均掉内容密度噪声）
    esc_epsilon: float = 0.15           # 吞吐改善判定阈值（实测噪声±30%，过小会把噪声当改善盲爬）
    split_min_tasks: int = 2            # 活跃任务数硬门控：< 该值 share 归零（保单任务速度）
    split_min_workload_pages: int = 30  # P0（2026-12-15）：工作量门控——单任务但全链路
                                        # 剩余页数 ≥ 该值 = 吞吐型负载（整本书），视同多任务
                                        # 放行分流；小文档仍保延迟不分流。0 = 关闭本特性（回滚）。
    split_min_local_load: int = 48      # 本地忙碌门控：本地负载EWMA低于此值 share 归零。
                                        # 本地引擎没满时分流只有远程尾延迟成本、没有腾SM收益；
                                        # 48≈max_num_seqs(128)的37%：拥塞态100+必开，快态7~35必关
    split_latency_guard: float = 2.0    # 远程p95 > 本地p95×该倍数 → 份额砍 10pp 并换向
    # --- P1（2026-12-15）：fixed 份额自适应 + 延迟护栏 ---
    # 依据 40min 线上采集：83% 时段远程 p95 ≤ 本地（均值比 0.69），远程长期吃不饱
    # （load_ratio 均值 0.16）。健康时份额从 remote_share 阶梯上探至 share_max，
    # 劣化时立即砍回。false = 恒守 remote_share（原行为，热回滚开关）。
    share_adaptive: bool = True
    share_step_up: float = 5.0          # 健康周期份额上探步长（百分点）
    share_step_down: float = 10.0       # 护栏触发份额下调步长（百分点）
    share_probe_interval_s: float = 30.0  # 自适应评估周期（秒）
    share_healthy_ratio: float = 1.0    # 远程p95 ≤ 本地×该值 = 健康，可上探
    share_recover_ratio: float = 1.5    # 劣化态解除阈值：远程p95 < 本地×该值才回 base
                                        # （recover~guard 之间为滞回带：保持现状防震荡）
    # --- P1.1（2026-12-15）：窗口占用率护栏 + 绝对延迟上限 ---
    # AIMD 缩窗是远程劣化的早期信号（快于 p95）；窗口快满时升份额只会制造
    # split_capped 回流压堵本地。占用率>hold 停止上探，>cut 主动回落。
    share_window_hold: float = 0.8      # 远程 inflight/window > 该值 → 份额冻结不上探
    share_window_cut: float = 0.9       # > 该值 → 份额每周期 -step_up（泄压阀小则关阀门）
    share_remote_p95_cap_ms: float = 8000.0  # 远程 p95 绝对上限：超过无条件降（防比值误判）
    ocr_health_url: str = "http://127.0.0.1:18806/health"


@dataclass(frozen=True)
class Config:
    bind: str
    port: int
    local: BackendCfg | None
    remotes: tuple[BackendCfg, ...]
    routing: RoutingCfg
    client_model_name: str

    @staticmethod
    def _norm_url(u: str) -> str:
        u = (u or "").strip().rstrip("/")
        if not u:
            raise ValueError("backend url is empty")
        if not u.endswith("/v1"):
            u += "/v1"
        return u

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError("config root must be a mapping")

        srv = raw.get("server") or {}
        bind = str(srv.get("bind", os.getenv("VL_ROUTER_BIND", "0.0.0.0")))
        port = int(srv.get("port", os.getenv("VL_ROUTER_PORT", "8119")))

        loc_raw = raw.get("local") or None
        local = None
        if loc_raw:
            local = BackendCfg(
                name="local",
                url=cls._norm_url(loc_raw["url"]),
                model_name=str(loc_raw["model_name"]),
                api_key=str(loc_raw.get("api_key") or ""),
            )

        remotes = []
        for i, r in enumerate(raw.get("remotes") or []):
            remotes.append(BackendCfg(
                name=str(r.get("name") or f"remote-{i}"),
                url=cls._norm_url(r["url"]),
                model_name=str(r["model_name"]),
                api_key=str(r.get("api_key") or ""),
                window_seed=int(r.get("window_seed", 32)),
                enabled=bool(r.get("enabled", True)),
            ))
        names = [r.name for r in remotes]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate remote names: {names}")

        if local is None and not remotes:
            raise ValueError("config must define `local` and/or at least one remote")

        rt_raw = dict(raw.get("routing") or {})
        # YAML 1.1 语义坑：裸写 off/no/false 会被解析为布尔 False
        if "split_mode" in rt_raw:
            if rt_raw["split_mode"] is False:
                rt_raw["split_mode"] = "off"
            elif rt_raw["split_mode"] is True:
                rt_raw["split_mode"] = "auto"
        known = {f.name for f in fields(RoutingCfg)}
        unknown = set(rt_raw) - known
        if unknown:
            LOG.warning("routing: ignoring unknown keys %s", sorted(unknown))
        routing = RoutingCfg(**{k: v for k, v in rt_raw.items() if k in known})
        if routing.local_low_water > routing.local_high_water:
            raise ValueError("local_low_water must be <= local_high_water")
        if routing.split_mode not in ("off", "auto", "fixed", "jsq"):
            raise ValueError(
                f"split_mode must be off/fixed/jsq/auto, got {routing.split_mode!r}")

        client_model = str(
            raw.get("client_model_name")
            or (local.model_name if local else next(
                (r.model_name for r in remotes if r.enabled), remotes[0].model_name))
        )
        return cls(bind=bind, port=port, local=local, remotes=tuple(remotes),
                   routing=routing, client_model_name=client_model)

    def mask(self, b: BackendCfg) -> dict:
        return {
            "name": b.name, "url": b.url, "model_name": b.model_name,
            "api_key": (f"set(len={len(b.api_key)})" if b.api_key else "none"),
            "enabled": b.enabled,
        }


# ---------------------------------------------------------------- 运行时状态

class RemoteRT:
    """单个远程后端的运行时状态：AIMD 窗口 + 在飞/统计。"""

    def __init__(self, cfg: BackendCfg, routing: RoutingCfg):
        self.cfg = cfg
        self.window = float(min(max(cfg.window_seed, routing.window_min), routing.window_max))
        self.inflight = 0
        self.forwarded = 0
        self.failed = 0
        self.p95_ms: float | None = None
        self.last_cycle_errs = 0        # 上个 AIMD 周期错误数（供日志）
        self._lat: list[float] = []     # 本 AIMD 周期内的延迟样本(ms)
        self._errs = 0                  # 本周期内错误数（429/5xx/超时/连接失败）

    def record_latency(self, ms: float) -> None:
        self._lat.append(ms)

    def record_error(self) -> None:
        self._errs += 1
        self.failed += 1

    def aimd_tick(self, routing: RoutingCfg) -> str | None:
        """周期评估；返回窗口变化描述（None = 无变化/无样本）。"""
        samples, self._lat = self._lat, []
        errs, self._errs = self._errs, 0
        self.last_cycle_errs = errs
        if samples:
            s = sorted(samples)
            self.p95_ms = s[min(len(s) - 1, int(len(s) * 0.95))]
        if not samples and not errs:
            return None
        old = self.window
        target = routing.aimd_target_p95_ms
        if errs > 0 or (self.p95_ms is not None and self.p95_ms > target * 1.5):
            self.window = max(float(routing.window_min), self.window * 0.5)
        elif self.p95_ms is not None and self.p95_ms <= target:
            self.window = min(float(routing.window_max), self.window + routing.aimd_add_step)
        if self.window != old:
            return f"{old:.0f}->{self.window:.0f}"
        return None

    @property
    def load_ratio(self) -> float:
        return self.inflight / max(self.window, 1.0)

    def stats(self) -> dict:
        return {
            "url": self.cfg.url, "model_name": self.cfg.model_name,
            "enabled": self.cfg.enabled, "window": round(self.window, 1),
            "inflight": self.inflight, "forwarded": self.forwarded,
            "failed": self.failed,
            "p95_ms": round(self.p95_ms, 1) if self.p95_ms is not None else None,
        }


class LocalRT:
    """本地后端的运行时状态：/metrics 水位 + 滞回开关。"""

    def __init__(self, cfg: BackendCfg | None):
        self.cfg = cfg
        self.healthy = False
        self.running = 0
        self.waiting = 0
        self.load_ewma = 0.0      # 负载 EWMA（τ≈20s），分流"本地忙碌门控"的信号
        self.open = True          # 滞回状态：True=本地优先，False=溢出中
        self.inflight = 0
        self.forwarded = 0
        self.failed = 0
        self.p95_ms: float | None = None
        self._lat: list[float] = []
        self._misses = 0

    def record_latency(self, ms: float) -> None:
        # 仅用于观测（本地无 AIMD）：滚动窗口 p95
        self._lat.append(ms)
        if len(self._lat) > 200:
            del self._lat[:100]
        s = sorted(self._lat)
        self.p95_ms = s[min(len(s) - 1, int(len(s) * 0.95))]

    def record_error(self) -> None:
        self.failed += 1

    @property
    def load(self) -> int:
        # /metrics 可用时用引擎真实队列；不可用时退化为代理侧在飞计数
        return max(self.running + self.waiting, self.inflight) if self.healthy else self.inflight

    def stats(self) -> dict:
        if not self.cfg:
            return {"configured": False}
        return {
            "configured": True, "url": self.cfg.url, "healthy": self.healthy,
            "running": self.running, "waiting": self.waiting,
            "load": self.load, "open": self.open,
            "inflight": self.inflight, "forwarded": self.forwarded,
            "failed": self.failed,
            "p95_ms": round(self.p95_ms, 1) if self.p95_ms is not None else None,
        }


class UpstreamError(Exception):
    def __init__(self, status: int, body: bytes, backend: str):
        super().__init__(f"upstream {backend} returned {status}")
        self.status = status
        self.body = body
        self.backend = backend


class SplitController:
    """ESC（爬山）自适应分流控制器。

    目标函数 = OCR 服务真实吞吐 pages/s（从 OCR /health 的 scheduler.pages_done
    差分获得）。每 esc_period_s 执行一次 P&O（扰动观察）：
      - 本周期吞吐 > 上周期 ×(1+ε) → 沿当前方向再走一步
      - 否则（变差或持平）→ 反向
    硬门控（优先于爬山，即时生效）：
      - active_tasks < split_min_tasks → share=0（单任务不分流，保延迟）
      - 吞吐 ≈ 0（空闲）→ share 冻结
    护栏与加速：
      - 延迟护栏：远程 p95 > 本地 p95 × guard → share -= 10pp 并反向（快于爬山周期）
      - 扩容 boost：远程 p95 较 EWMA 基线骤降 ≥30%（EAS 扩容信号）→ 方向置 +
        并立即 +1 步，加快吃掉新容量
    份额只决定"内容哈希 < share 的请求走远程"，哈希阈值随份额单调扩张，
    已路由到远程的内容保持不变（两边 prefix cache 均不作废）。
    """

    def __init__(self) -> None:
        self.share = 0.0            # 当前份额 %
        self.dir = 1                # P&O 方向
        self.gate = "init"          # init|single_task|idle|active|off
        self.history: list = []     # [{ts, share, pps}] 最近 8 个周期
        self.boosts = 0
        self.guard_cuts = 0
        self._last_pps: float | None = None
        self._remote_p95_ewma: float | None = None
        # P1：fixed 自适应状态
        self._degraded = False          # 护栏触发后进入劣化态（需恢复到 recover 阈值才解除）
        self._last_probe = 0.0

    def fixed_update(self, routing: "RoutingCfg", local_p95: float | None,
                     remote_p95: float | None, now: float,
                     remote_load_ratio: float | None = None) -> None:
        """P1：fixed 模式份额自适应（每 share_probe_interval_s 评估一次）。

        健康（远程p95 ≤ 本地×healthy_ratio）→ +step_up 上探至 share_max；
        劣化（远程p95 > 本地×guard）→ -step_down 且进入 degraded 态；
        degraded 态需远程p95 < 本地×recover_ratio 才解除（滞回防震荡）；
        任一侧 p95 缺失 → 保守回到 base 份额。
        P1.1 护栏（优先于升降）：
          - 远程 p95 > 绝对上限 → 视同劣化砍份额（防"本地也慢比值好看"误判）
          - 窗口占用率 > cut → 每周期回落 step_up；> hold → 冻结不上探
        门控循环每 5s 调本函数，内部按周期节流；force_zero 不受影响。
        """
        base = routing.remote_share
        if not routing.share_adaptive:
            self.share = base
            self._degraded = False
            return
        if now - self._last_probe < routing.share_probe_interval_s:
            return                      # 周期内保持现份额（门控循环高频调用）
        self._last_probe = now
        if local_p95 is None or remote_p95 is None or local_p95 <= 0:
            if self.share != base:
                LOG.info("split adaptive: p95 missing -> base %.0f%%", base)
            self.share = base
            self._degraded = False
            return
        ratio = remote_p95 / local_p95
        # P1.1：绝对延迟上限——远程太慢时无条件视同劣化（不看比值）
        over_cap = remote_p95 > routing.share_remote_p95_cap_ms
        if ratio > routing.split_latency_guard or over_cap:
            self._degraded = True
            new = max(base * 0.5, self.share - routing.share_step_down)
            if new != self.share:
                LOG.info("split latency guard: remote/local=%.2f%s "
                         "-> share %.0f%%->%.0f%% (degraded)",
                         ratio, " (p95 cap)" if over_cap else "",
                         self.share, new)
                self.guard_cuts += 1
            self.share = new
            return
        # P1.1：窗口占用率护栏——AIMD 缩窗/快满时限制份额（早于 p95 的信号）
        if remote_load_ratio is not None:
            if remote_load_ratio > routing.share_window_cut:
                new = max(base, self.share - routing.share_step_up)
                if new != self.share:
                    LOG.info("split window guard: util=%.0f%% > %.0f%% "
                             "-> share %.0f%%->%.0f%%",
                             100 * remote_load_ratio, 100 * routing.share_window_cut,
                             self.share, new)
                self.share = new
                return
            if remote_load_ratio > routing.share_window_hold:
                return                  # 冻结：不升不降，等窗口余量恢复
        if self._degraded:
            if ratio < routing.share_recover_ratio:
                # 恢复到 recover 阈值以下（含健康区）→ 解除劣化态回 base；
                # recover(1.2)~guard(2.0) 之间保持 degraded 与现份额（滞回防震荡）
                self._degraded = False
                LOG.info("split adaptive: recovered (ratio=%.2f) -> base %.0f%%",
                         ratio, base)
                self.share = base
            else:
                self.share = max(base * 0.5, min(self.share, base))
            return
        if ratio <= routing.share_healthy_ratio:
            new = min(routing.share_max, max(base, self.share) + routing.share_step_up)
            if new != self.share:
                LOG.info("split adaptive: healthy (ratio=%.2f) share %.0f%%->%.0f%%",
                         ratio, self.share, new)
            self.share = new
        else:
            # 滞回带（healthy~guard 之间）：回落一步但不低于 base
            new = max(base, self.share - routing.share_step_up)
            if new != self.share:
                LOG.info("split adaptive: neutral (ratio=%.2f) share %.0f%%->%.0f%%",
                         ratio, self.share, new)
            self.share = new

    def force_zero(self, gate: str) -> None:
        if self.share != 0.0 or self.gate != gate:
            LOG.info("split gate=%s -> share 0%% (was %.0f%%)", gate, self.share)
        self.share = 0.0
        self.gate = gate
        self._last_pps = None       # 门控期间的吞吐不参与下次比较

    def jsq_update(self, routing: "RoutingCfg", local_ratio: float,
                   remote_ratio: float | None, remote_p95: float | None,
                   local_p95: float | None, active_tasks: int) -> None:
        """jsq 模式：每秒由 metrics 轮询驱动，按两侧容量归一化负载计算目标份额。

        share_target = share_max × (local_ratio − remote_ratio)/local_ratio
        - local_ratio  = 本地(running+waiting)/local_capacity（引擎真实占用）
        - remote_ratio = 远程在飞/AIMD窗口（窗口即容量估计，EAS 扩容→窗口涨→
          ratio 降→份额自动升，无需人工调比例）
        - 远程无启用后端 → 0；本地占用 < jsq_min_local_ratio → 0（本地没满不分流）
        - 延迟护栏：远程 p95 > 本地 p95 × guard → 份额递减（每次 -5pp）
        - EWMA(α=0.3) 平滑，防止秒级噪声抖动路由
        """
        if active_tasks < routing.split_min_tasks:
            self.force_zero("single_task" if active_tasks == 1 else "idle")
            return
        if remote_ratio is None:
            self.force_zero("no_remote")
            return
        if local_ratio < routing.jsq_min_local_ratio:
            self.force_zero("local_idle")
            return
        if (remote_p95 and local_p95
                and remote_p95 > local_p95 * routing.split_latency_guard):
            if self.share > 0:
                self.share = max(0.0, self.share - 5.0)
                self.gate = "latency_guard"
                self.guard_cuts += 1
            else:
                self.gate = "latency_guard"
            return
        span = max(local_ratio, 0.01)
        target = routing.share_max * min(1.0, max(0.0, (local_ratio - remote_ratio) / span))
        prev = self.share
        self.share = 0.7 * prev + 0.3 * target
        if self.share < 0.5:
            self.share = 0.0
        self.gate = "active"
        if abs(self.share - prev) >= 3.0:
            LOG.info("split jsq: local_ratio=%.2f remote_ratio=%.2f -> share %.0f%%->%.0f%%",
                     local_ratio, remote_ratio, prev, self.share)

    def step(self, routing: "RoutingCfg", pps: float,
             remote_p95: float | None, local_p95: float | None) -> None:
        """每个 ESC 周期调用一次。pps: 本周期 OCR 吞吐（页/秒）。"""
        self.gate = "active"
        # --- 延迟护栏（优先于爬山）---
        if (remote_p95 and local_p95 and remote_p95 > local_p95 * routing.split_latency_guard
                and self.share > 0):
            self.share = max(0.0, self.share - 10.0)
            self.dir = -1
            self.guard_cuts += 1
            LOG.info("split latency guard: remote p95=%.0fms > %.1fx local(%.0fms) "
                     "-> share=%.0f%%", remote_p95, routing.split_latency_guard,
                     local_p95, self.share)
        # --- 扩容 boost：远程 p95 骤降 = EAS 扩容信号 ---
        if remote_p95:
            if (self._remote_p95_ewma and remote_p95 < self._remote_p95_ewma * 0.7
                    and self.share > 0
                    and local_p95 and remote_p95 < local_p95 * 1.5):
                # 三重条件：较自身基线骤降 + 绝对值确实快于本地 → 才是真扩容，
                # 防止远程 p95 采样噪声（如 2.2s→1.1s→2.9s 抖动）误触发上探
                self.dir = 1
                self.share = min(routing.share_max, self.share + routing.share_step)
                self.boosts += 1
                LOG.info("split boost: remote p95 dropped %.0f->%.0fms (scale-up?) "
                         "-> share=%.0f%%", self._remote_p95_ewma, remote_p95, self.share)
            a = self._remote_p95_ewma
            self._remote_p95_ewma = remote_p95 if a is None else a * 0.7 + remote_p95 * 0.3
        # --- P&O 爬山 ---
        prev = self._last_pps
        self._last_pps = pps
        if prev is None:
            # 首个忙碌周期无对比基线：冷启动试探 +1 步，开始产生 A/B 数据
            self.dir = 1
            self.share = min(routing.share_max, self.share + routing.share_step)
        elif prev > 0:
            improved = pps > prev * (1.0 + routing.esc_epsilon)
            worsened = pps < prev * (1.0 - routing.esc_epsilon)
            if improved:
                pass                      # 保持方向
            elif worsened:
                self.dir = -self.dir      # 变差 → 反向
            else:
                self.dir = -self.dir      # 持平（平台区）→ 反向探测另一侧
            new_share = self.share + self.dir * routing.share_step
            self.share = min(routing.share_max, max(0.0, new_share))
            if self.share == 0.0:
                self.dir = 1              # 触底后下次只能向上
        self.history.append({"ts": int(time.time()), "share": round(self.share, 1),
                             "pps": round(pps, 2)})
        if len(self.history) > 8:
            self.history.pop(0)
        LOG.info("split ESC: pps=%.2f (prev=%s) share=%.0f%% dir=%+d",
                 pps, f"{prev:.2f}" if prev is not None else "-", self.share, self.dir)

    def stats(self) -> dict:
        return {
            "share": round(self.share, 1), "dir": self.dir, "gate": self.gate,
            "boosts": self.boosts, "guard_cuts": self.guard_cuts,
            "history": self.history[-8:],
        }


# ---------------------------------------------------------------- 路由器

class Router:
    def __init__(self) -> None:
        self.config: Config | None = None
        self.local: LocalRT = LocalRT(None)
        self.remotes: dict[str, RemoteRT] = {}
        self.session: aiohttp.ClientSession | None = None
        self.counts: dict[str, int] = {}
        self.reloads = 0
        self.started = time.time()
        # --- 主动分流（ESC）状态 ---
        self.split = SplitController()
        self.ocr = {"healthy": False, "active_tasks": 0, "pages_done": None,
                    "pps": 0.0, "last_poll": 0.0, "pps_window": [],
                    "workload_pages": 0}

    # ---------- 配置应用（含状态迁移） ----------

    def apply_config(self, cfg: Config, initial: bool = False) -> None:
        new_remotes: dict[str, RemoteRT] = {}
        for rc in cfg.remotes:
            old = self.remotes.get(rc.name)
            if old and old.cfg.url == rc.url and old.cfg.model_name == rc.model_name:
                old.cfg = rc          # 保留窗口与统计（api_key/seed/enabled 热更新）
                new_remotes[rc.name] = old
            else:
                new_remotes[rc.name] = RemoteRT(rc, cfg.routing)
        dropped = set(self.remotes) - set(new_remotes)
        self.remotes = new_remotes

        if cfg.local and self.local.cfg and self.local.cfg.url == cfg.local.url:
            self.local.cfg = cfg.local
        else:
            self.local = LocalRT(cfg.local)

        self.config = cfg
        if cfg.routing.split_mode == "off":
            # 热关分流：立即清零份额，不等周期任务醒来
            self.split.share = 0.0
            self.split.gate = "off"
        mode = ("local+remote" if cfg.local and cfg.remotes
                else "local-only" if cfg.local else "remote-only")
        enabled = sum(1 for r in cfg.remotes if r.enabled)
        LOG.info(
            "config %s: mode=%s local=%s remotes=%d(enabled=%d) waters=[%d,%d] "
            "client_model=%s%s",
            "loaded" if initial else "reloaded", mode,
            cfg.local.url if cfg.local else "-",
            len(cfg.remotes), enabled,
            cfg.routing.local_low_water, cfg.routing.local_high_water,
            cfg.client_model_name,
            f" dropped={sorted(dropped)}" if dropped else "",
        )

    # ---------- 后端选择 ----------

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    def _pick_remote(self, respect_window: bool = True) -> RemoteRT | None:
        cands = [r for r in self.remotes.values() if r.cfg.enabled]
        if not cands:
            return None
        if respect_window:
            under = [r for r in cands if r.inflight < r.window]
            if under:
                return min(under, key=lambda r: (r.load_ratio, r.inflight))
            return None
        return min(cands, key=lambda r: (r.load_ratio, r.inflight))

    def choose(self, body_crc: int = 0) -> tuple[BackendCfg, object, str]:
        """返回 (后端配置, 运行时状态, 决策原因)。body_crc 用于内容哈希分流。"""
        cfg = self.config
        has_remote = any(r.cfg.enabled for r in self.remotes.values())

        # 无远程：纯本地直通（与旧行为一致）
        if not has_remote:
            if not self.local.cfg:
                raise UpstreamError(503, b'{"error":"no backend configured"}', "router")
            self._count("to_local(no_remote)")
            return self.local.cfg, self.local, "no_remote"

        # 本地不可用：全量降级远程（容灾）
        if not self.local.cfg or not self.local.healthy:
            r = self._pick_remote(respect_window=False)
            self._count(f"to_remote({r.cfg.name}:local_down)")
            return r.cfg, r, "local_down"

        # 本地水位超限：溢出（原有兜底层，优先于主动分流）
        if not self.local.open:
            r = self._pick_remote(respect_window=True)
            if r:
                self._count(f"to_remote({r.cfg.name}:overflow)")
                return r.cfg, r, "overflow"
            if cfg.routing.fallback_to_local:
                self._count("to_local(remote_full)")
                return self.local.cfg, self.local, "remote_full"
            r = self._pick_remote(respect_window=False)
            self._count(f"to_remote({r.cfg.name}:forced)")
            return r.cfg, r, "forced_overflow"

        # 主动分流（ESC 份额 × 内容哈希阈值）：同一裁剪图恒定路由到同一引擎，
        # 两侧 prefix cache 各自保持完整；份额爬升时哈希带单调扩张不作废已建缓存
        sp = self.split
        if (cfg.routing.split_mode in ("auto", "fixed", "jsq") and sp.share > 0
                and (body_crc % 1000) < sp.share * 10):
            r = self._pick_remote(respect_window=True)
            if r:
                self._count(f"to_remote({r.cfg.name}:split)")
                return r.cfg, r, "split"
            # 远程窗口无余量 → 落回本地（AIMD 安全帽自然限流）
            self._count("to_local(split_capped)")

        self._count("to_local(open)")
        return self.local.cfg, self.local, "local_open"

    def _failover_order(self, primary: BackendCfg) -> list:
        """主选失败后的回退候选序列（不计数，真正重试时由调用方计数）。"""
        out = []
        if primary.name != "local" and self.local.cfg and self.local.healthy:
            out.append(self.local)                       # 远程失败 → 回本地
        elif primary.name == "local":
            r = self._pick_remote(respect_window=False)  # 本地失败 → 挑最闲远程
            if r:
                out.append(r)
        return out

    # ---------- 请求转发 ----------

    async def _forward_once(self, request: web.Request, rt, body: bytes) -> web.StreamResponse:
        cfg = self.config
        bcfg = rt.cfg
        url = bcfg.url + "/chat/completions"
        headers = {"Content-Type": request.headers.get("Content-Type", "application/json")}
        if bcfg.api_key:
            headers["Authorization"] = bcfg.api_key
        timeout = aiohttp.ClientTimeout(total=cfg.routing.request_timeout_s, sock_connect=10)

        t0 = time.perf_counter()
        rt.inflight += 1
        try:
            async with self.session.post(url, data=body, headers=headers, timeout=timeout) as up:
                if up.status in _RETRY_STATUS or up.status >= 500:
                    err_body = await up.read()
                    rt.record_error()
                    raise UpstreamError(up.status, err_body, bcfg.name)
                ct = up.headers.get("Content-Type", "application/json")
                if up.status < 400:
                    rt.forwarded += 1
                if "text/event-stream" in ct:
                    # 流式透传（paddlex 现用非流式；保留兼容）
                    resp = web.StreamResponse(status=up.status, headers={
                        "Content-Type": ct, "Cache-Control": "no-cache"})
                    await resp.prepare(request)
                    async for chunk in up.content.iter_any():
                        await resp.write(chunk)
                    await resp.write_eof()
                    rt.record_latency((time.perf_counter() - t0) * 1000)
                    return resp
                data = await up.read()
                rt.record_latency((time.perf_counter() - t0) * 1000)
                return web.Response(status=up.status, body=data,
                                    content_type=ct.split(";")[0] or "application/json")
        except UpstreamError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            rt.record_error()
            raise UpstreamError(502, json.dumps(
                {"error": {"message": f"upstream {bcfg.name} transport error: {e!r}",
                           "type": "upstream_transport_error"}}).encode(), bcfg.name)
        finally:
            rt.inflight -= 1

    async def handle_chat(self, request: web.Request) -> web.StreamResponse:
        raw = await request.read()
        try:
            doc = json.loads(raw)
        except Exception:
            return web.json_response(
                {"error": {"message": "invalid JSON body", "type": "bad_request"}}, status=400)

        try:
            bcfg, rt, reason = self.choose(zlib.crc32(raw) & 0xFFFFFFFF)
        except UpstreamError as e:
            return web.Response(status=e.status, body=e.body, content_type="application/json")

        # 模型名改写按【每次尝试的目标后端】分别进行：主选与回退后端的
        # served_model_name 可能不同（本地 0.9B 名 vs 远程 EAS 名），
        # 若只按主选改写一次，回退请求会因 model 不匹配被目标 404 拒绝
        attempts = [(bcfg, rt)] + [(x.cfg, x) for x in self._failover_order(bcfg)]
        first_err: UpstreamError | None = None
        for i, (_, art) in enumerate(attempts):
            if i > 0:
                self._count(f"failover(->{art.cfg.name})")
            out_body = raw
            if isinstance(doc, dict) and doc.get("model") != art.cfg.model_name:
                doc_i = dict(doc)
                doc_i["model"] = art.cfg.model_name
                out_body = json.dumps(doc_i, ensure_ascii=False).encode()
            try:
                resp = await self._forward_once(request, art, out_body)
                if i > 0:
                    LOG.info("failover succeeded via %s", art.cfg.name)
                return resp
            except UpstreamError as e:
                if first_err is None:
                    first_err = e
                LOG.warning("upstream %s failed (status=%s), attempt %d/%d",
                            art.cfg.name, e.status, i + 1, len(attempts))
                continue
        self._count("errors_exhausted")
        LOG.error("all attempts failed for request (last: %s)", first_err)
        return web.Response(status=first_err.status or 502, body=first_err.body,
                            content_type="application/json")

    # ---------- 辅助端点 ----------

    async def handle_models(self, request: web.Request) -> web.Response:
        # 合成应答：客户端只关心 data[0].id（paddlex 回退逻辑）与 200 状态（main.py 健康检查）
        cfg = self.config
        return web.json_response({
            "object": "list",
            "data": [{
                "id": cfg.client_model_name, "object": "model",
                "created": int(time.time()), "owned_by": "vl-router",
                "root": cfg.client_model_name, "parent": None, "permission": [],
            }],
        })

    async def handle_health(self, request: web.Request) -> web.Response:
        cfg = self.config
        local_ok = bool(cfg.local and self.local.healthy)
        remote_ok = any(r.cfg.enabled for r in self.remotes.values())
        ok = local_ok or remote_ok
        mode = ("local+remote" if cfg.local and remote_ok
                else "local-only" if cfg.local else "remote-only")
        return web.json_response({
            "status": "healthy" if ok else "degraded", "mode": mode,
            "local": self.local.stats(),
            "remotes": {n: r.stats() for n, r in self.remotes.items()},
        }, status=200 if ok else 503, headers=_CORS_HEADERS)

    async def handle_stats(self, request: web.Request) -> web.Response:
        cfg = self.config
        return web.json_response({
            "uptime_s": int(time.time() - self.started),
            "config_reloads": self.reloads,
            "mode": ("local+remote" if cfg.local and cfg.remotes
                     else "local-only" if cfg.local else "remote-only"),
            "client_model_name": cfg.client_model_name,
            "routing": {
                "local_low_water": cfg.routing.local_low_water,
                "local_high_water": cfg.routing.local_high_water,
                "window_range": [cfg.routing.window_min, cfg.routing.window_max],
                "aimd_target_p95_ms": cfg.routing.aimd_target_p95_ms,
                "fallback_to_local": cfg.routing.fallback_to_local,
                "split_mode": cfg.routing.split_mode,
                "share_max": cfg.routing.share_max,
                "split_min_tasks": cfg.routing.split_min_tasks,
            },
            "local": self.local.stats(),
            "remotes": {n: r.stats() for n, r in self.remotes.items()},
            "split": self.split.stats(),
            "ocr": {k: v for k, v in self.ocr.items() if k != "pps_window"},
            "counts": dict(sorted(self.counts.items())),
        }, headers=_CORS_HEADERS)

    # ---------- 后台任务 ----------

    async def _reload_poller(self) -> None:
        last_mtime = None
        while True:
            await asyncio.sleep(RELOAD_POLL_S)
            try:
                mtime = os.path.getmtime(CONFIG_PATH)
            except OSError:
                continue
            if mtime == last_mtime:
                continue
            last_mtime = mtime
            try:
                cfg = Config.load(CONFIG_PATH)
            except Exception as e:
                LOG.error("config reload failed, keeping previous config: %s", e)
                continue
            try:
                old = self.config
                self.apply_config(cfg)
                self.reloads += 1
                if old and (cfg.bind, cfg.port) != (old.bind, old.port):
                    LOG.warning("server.bind/port changed (%s:%d -> %s:%d): "
                                "restart the router container to take effect",
                                old.bind, old.port, cfg.bind, cfg.port)
            except Exception as e:
                LOG.error("apply_config failed: %s", e)

    async def _metrics_poller(self) -> None:
        while True:
            await asyncio.sleep(METRICS_POLL_S)
            lrt = self.local
            cfg = self.config
            if not lrt.cfg:
                continue
            base = re.sub(r"/v1/?$", "", lrt.cfg.url)
            try:
                async with self.session.get(
                        base + "/metrics",
                        timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status != 200:
                        raise aiohttp.ClientError(f"/metrics status {r.status}")
                    text = await r.text()
                running = sum(float(m) for m in _RE_RUNNING.findall(text))
                waiting = sum(float(m) for m in _RE_WAITING.findall(text))
                was_healthy = lrt.healthy
                lrt.healthy = True
                lrt.running = int(running)
                lrt.waiting = int(waiting)
                # 负载 EWMA（α=0.05 @1s 轮询 → τ≈20s）：滤掉波次震荡，
                # 供分流"本地忙碌门控"判断引擎是否真饱和
                lrt.load_ewma = 0.95 * lrt.load_ewma + 0.05 * (running + waiting)
                lrt._misses = 0
                if not was_healthy:
                    lrt.open = True
                    LOG.info("local backend recovered (load=%d)", lrt.load)
                # 滞回开关
                load = lrt.running + lrt.waiting
                if load < cfg.routing.local_low_water:
                    if not lrt.open:
                        LOG.info("local open again (load=%d < %d)", load,
                                 cfg.routing.local_low_water)
                    lrt.open = True
                elif load > cfg.routing.local_high_water:
                    if lrt.open:
                        LOG.info("local saturated, overflowing (load=%d > %d)", load,
                                 cfg.routing.local_high_water)
                    lrt.open = False
                # jsq 模式：每秒按容量归一化负载更新分流份额
                if cfg.routing.split_mode == "jsq":
                    enabled = [r for r in self.remotes.values() if r.cfg.enabled]
                    if enabled:
                        best = min(enabled, key=lambda r: r.load_ratio)
                        remote_ratio: float | None = min(1.5, best.load_ratio)
                        remote_p95 = best.p95_ms
                    else:
                        remote_ratio = None
                        remote_p95 = None
                    local_ratio = min(
                        1.5, (lrt.running + lrt.waiting)
                        / max(cfg.routing.local_capacity, 1))
                    self.split.jsq_update(cfg.routing, local_ratio, remote_ratio,
                                          remote_p95, lrt.p95_ms,
                                          self.ocr["active_tasks"])
            except Exception:
                lrt._misses += 1
                if lrt.healthy and lrt._misses >= LOCAL_MISS_LIMIT:
                    lrt.healthy = False
                    lrt.open = False
                    LOG.warning("local backend unreachable (%d consecutive misses), "
                                "failing over to remotes", lrt._misses)

    async def _aimd_ticker(self) -> None:
        while True:
            await asyncio.sleep(self.config.routing.aimd_interval_s)
            for name, r in list(self.remotes.items()):
                try:
                    change = r.aimd_tick(self.config.routing)
                    if change:
                        LOG.info("remote %s AIMD window %s (p95=%s errs_in_cycle=%d)",
                                 name, change,
                                 f"{r.p95_ms:.0f}ms" if r.p95_ms is not None else "-",
                                 r.last_cycle_errs)
                except Exception as e:
                    LOG.error("aimd tick failed for %s: %s", name, e)

    async def _ocr_poller(self) -> None:
        """每 5s 拉取 OCR 服务 /health：active_tasks（分流门控）与 pages_done（ESC 目标函数）。

        pages_done 为 OCR 进程累计值，重启会归零 → 检测到回退即重建基线。
        """
        while True:
            await asyncio.sleep(5)
            cfg = self.config
            if cfg.routing.split_mode == "off":
                self.ocr["healthy"] = False
                continue
            try:
                async with self.session.get(
                        cfg.routing.ocr_health_url,
                        timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status != 200:
                        raise aiohttp.ClientError(f"status {r.status}")
                    data = await r.json()
                sched = (data or {}).get("scheduler") or {}
                pipe_probe = (data or {}).get("pipeline") or {}
                now = time.time()
                tasks = int(sched.get("active_tasks") or 0)
                # P0：总工作量 = 待渲染 + 待版面 + 缓冲池 + 在飞页（全链路剩余库存）。
                # 字段缺失按 0 保守处理（退化为纯任务数门控，不会误开）。
                workload = (int(pipe_probe.get("q1_unrendered") or 0)
                            + int(sched.get("pending_pages") or 0)
                            + int(sched.get("buffer_pages") or 0)
                            + int(sched.get("inflight_pages") or 0))
                done = sched.get("pages_done")
                o = self.ocr
                o["workload_pages"] = workload
                prev_done, prev_ts = o["pages_done"], o["last_poll"]
                if done is not None:
                    if prev_done is None or done < prev_done or prev_ts <= 0:
                        pass                      # 首个样本或 OCR 重启回退 → 只重建基线
                    else:
                        dt = now - prev_ts
                        if dt > 0:
                            inst = (done - prev_done) / dt
                            w = o["pps_window"]
                            w.append((now, inst))
                            cutoff = now - 30.0   # 30s 滑动窗平滑
                            while w and w[0][0] < cutoff:
                                w.pop(0)
                            o["pps"] = sum(x[1] for x in w) / len(w)
                    o["pages_done"] = done
                o["active_tasks"] = tasks
                o["last_poll"] = now
                o["healthy"] = True
                # 硬门控即时生效（不等 ESC 周期）：单任务/空闲 → 份额归零。
                # P0：任务数不足但工作量达阈（整本书单任务）→ 吞吐型负载放行；
                # 后续 idle/local_idle 门控照常兜底。
                big_single = (tasks >= 1
                              and cfg.routing.split_min_workload_pages > 0
                              and workload >= cfg.routing.split_min_workload_pages)
                if tasks < cfg.routing.split_min_tasks and not big_single:
                    self.split.force_zero("single_task" if tasks == 1 else "idle")
                elif o["pps"] < 0.05 and not any(
                        r2.inflight for r2 in self.remotes.values()):
                    self.split.force_zero("idle")
                elif (self.local.cfg and self.local.healthy and
                        self.local.load_ewma < cfg.routing.split_min_local_load):
                    # 核心门控：本地引擎没吃满 → 分流无腾SM收益、纯付远程尾延迟
                    self.split.force_zero("local_idle")
                else:
                    # 门控通过
                    if cfg.routing.split_mode == "fixed":
                        # P1：份额自适应（含延迟护栏）；share_adaptive=false 恒守 base
                        rem_p95 = next((r.p95_ms for r in self.remotes.values()
                                        if r.cfg.enabled and r.p95_ms is not None), None)
                        rem_rt = next((r for r in self.remotes.values()
                                       if r.cfg.enabled), None)
                        rem_util = rem_rt.load_ratio if rem_rt else None
                        self.split.fixed_update(cfg.routing, self.local.p95_ms,
                                                rem_p95, now, rem_util)
                        if self.split.gate != "active":
                            LOG.info("split fixed: gate passed, share -> %.0f%%",
                                     self.split.share)
                        self.split.gate = "active"
                    elif (cfg.routing.split_mode != "jsq"
                            and self.split.gate != "active"):
                        self.split.gate = "active"   # auto: share 由 ESC 周期驱动
                        # jsq: 标签与份额均由每秒的 jsq_update 驱动，此处不覆写
            except Exception:
                self.ocr["healthy"] = False       # OCR 不可达 → 保守：不分流
                self.split.force_zero("ocr_unreachable")

    async def _esc_ticker(self) -> None:
        """ESC 爬山周期：用上一周期的 OCR 吞吐评估当前 share 并扰动。

        冷启动加速：share=0 且忙碌时用 30s 短周期尽快开始试探，
        之后回到 esc_period_s 正常周期（保证吞吐差分样本量）。
        """
        while True:
            cfg = self.config
            o = self.ocr
            period = cfg.routing.esc_period_s
            if (self.split.share == 0.0 and o["healthy"] and o["pps"] > 0.05
                    and o["active_tasks"] >= cfg.routing.split_min_tasks):
                period = min(period, 30.0)
            await asyncio.sleep(period)
            cfg = self.config
            if cfg.routing.split_mode == "off":
                self.split.gate = "off"
                self.split.share = 0.0
                continue
            if cfg.routing.split_mode != "auto":
                continue    # fixed：份额由门控循环直接设定，无需爬山
            o = self.ocr
            if not o["healthy"] or o["pps"] < 0.05:
                continue                          # 空闲/不可达：不评估不扰动
            if o["active_tasks"] < cfg.routing.split_min_tasks:
                continue                          # 门控期间不爬山
            rem_p95 = [r.p95_ms for r in self.remotes.values()
                       if r.cfg.enabled and r.p95_ms is not None]
            self.split.step(
                cfg.routing, o["pps"],
                max(rem_p95) if rem_p95 else None,
                self.local.p95_ms)

    async def _summary_logger(self) -> None:
        last_snapshot = None
        while True:
            await asyncio.sleep(SUMMARY_LOG_S)
            snapshot = (tuple(sorted(self.counts.items())),
                        self.local.forwarded, self.local.failed)
            if snapshot == last_snapshot:
                continue    # 无流量则保持安静
            last_snapshot = snapshot
            lrt = self.local
            remotes_brief = ", ".join(
                f"{n}:w={r.window:.0f}/in={r.inflight}/ok={r.forwarded}/err={r.failed}"
                f"/p95={'-' if r.p95_ms is None else f'{r.p95_ms:.0f}ms'}"
                for n, r in self.remotes.items())
            LOG.info(
                "summary | local healthy=%s load=%d open=%s ok=%d err=%d | %s | %s",
                lrt.healthy, lrt.load, lrt.open, lrt.forwarded, lrt.failed,
                remotes_brief or "remotes: none",
                " ".join(f"{k}={v}" for k, v in sorted(self.counts.items())),
            )


# ---------------------------------------------------------------- 入口

def main() -> None:
    logging.basicConfig(
        level=os.getenv("VL_ROUTER_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [vl-router] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        cfg = Config.load(CONFIG_PATH)
    except Exception as e:
        LOG.error("failed to load config %s: %s", CONFIG_PATH, e)
        sys.exit(1)

    router = Router()
    router.apply_config(cfg, initial=True)
    for b in ([cfg.local] if cfg.local else []) + list(cfg.remotes):
        LOG.info("backend %s: %s model=%s key=%s", b.name, b.url, b.model_name,
                 "set" if b.api_key else "none")

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", router.handle_chat)
    app.router.add_get("/v1/models", router.handle_models)
    app.router.add_get("/health", router.handle_health)
    app.router.add_get("/stats", router.handle_stats)

    async def on_startup(app: web.Application) -> None:
        router.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=1024, ttl_dns_cache=300),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
        app["bg"] = [
            asyncio.create_task(router._reload_poller()),
            asyncio.create_task(router._metrics_poller()),
            asyncio.create_task(router._aimd_ticker()),
            asyncio.create_task(router._ocr_poller()),
            asyncio.create_task(router._esc_ticker()),
            asyncio.create_task(router._summary_logger()),
        ]

    async def on_cleanup(app: web.Application) -> None:
        for t in app.get("bg", []):
            t.cancel()
        await asyncio.gather(*app.get("bg", []), return_exceptions=True)
        if router.session:
            await router.session.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    LOG.info("listening on %s:%d (config=%s, hot-reload every %.0fs)",
             cfg.bind, cfg.port, CONFIG_PATH, RELOAD_POLL_S)
    web.run_app(app, host=cfg.bind, port=cfg.port, print=None, access_log=None,
                handle_signals=True)


if __name__ == "__main__":
    main()
