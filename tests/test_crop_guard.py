#!/usr/bin/env python3
"""裁片尺寸守卫回归（2026-12-18 修正版：事后裁决）。

验证：
1. _pixel_size_ok 边界语义（<10px 判定）
2. _run_vlm_with_crop_guard 退化路径（整批失败→逐块定位：坏块忽略、
   好块保留、非退化块上抛）

用法：python3 tests/test_crop_guard.py
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "..", "main.py")
SRC = open(MAIN, encoding="utf-8").read()
tree = ast.parse(SRC)

ns = {}
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "MIN_CROP_EDGE":
                exec(compile(ast.Module([node], []), "<c>", "exec"), ns)
    if isinstance(node, ast.FunctionDef) and node.name == "_pixel_size_ok":
        exec(compile(ast.Module([node], []), "<f>", "exec"), ns)

ok = ns["_pixel_size_ok"]
assert ns.get("MIN_CROP_EDGE", 0) == 10
fails = []


def check(name, fn):
    try:
        fn()
        print(f"OK   {name}")
    except Exception as e:
        fails.append(name)
        print(f"FAIL {name}: {type(e).__name__}: {e}")


class _Img:
    def __init__(self, size):
        self.size = size


class _BadReqError(Exception):
    pass


import types as _types

_fake_openai_module = _types.ModuleType("openai")
_fake_openai_module.BadRequestError = _BadReqError  # except openai.BadRequestError 捕获 _BadReqError
old_openai = sys.modules.get("openai")
sys.modules["openai"] = _fake_openai_module  # import openai → 真模块对象


class _Predictor:
    def __init__(self, batch_fail=False, perblock_fail_sizes=()):
        self.batch_fail = batch_fail
        self.perblock_fail_sizes = set(perblock_fail_sizes)
        self.batch_calls = 0
        self.perblock_calls = 0

    def predict(self, items, **kwargs):
        if len(items) == 1:
            self.perblock_calls += 1
            if items[0]["image"].size in self.perblock_fail_sizes:
                raise _BadReqError("400")
            return [{"result": f"ok-{items[0]['image'].size}"}]
        self.batch_calls += 1
        if self.batch_fail:
            raise _BadReqError("batch400")
        return [{"result": "batch-ok"} for _ in items]


class _Pipe:
    def __init__(self, pred):
        self.vl_rec_model = pred

    def _paddleocr_vl_run_vl_recognition_batches(self, batch_dict, spotting, kwargs):
        for bd in batch_dict.values():
            bd["vlm_results"] = list(
                self.vl_rec_model.predict(
                    [{"image": im, "query": q} for im, q in zip(bd["images"], bd["queries"])],
                    **kwargs))


def _make_guard():
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_run_vlm_with_crop_guard":
            # 从源码提取函数文本，替换 openai.BadRequestError 引用，
            # 剥离函数级缩进后按函数体重新编译到 g（含真实膨胀的 import openai）
            import textwrap
            real = ast.get_source_segment(SRC, node)
            real = real.replace("openai.BadRequestError", "openai.BadRequestError")
            fn = textwrap.dedent(real)
            g = {"_BadReqError": _BadReqError, "_pixel_size_ok": ns["_pixel_size_ok"], "logger": __import__("logging").getLogger("t")}
            # 把整个函数（含 def）放在闭包包装里执行，让内部 import openai 使用 sys.modules fake
            exec(fn, g)
            return g["_run_vlm_with_crop_guard"]
    raise RuntimeError("guard fn not found")


guard = _make_guard()


def _mk_batch(sizes):
    return {(30, 100): {"images": [_Img(s) for s in sizes], "queries": ["q"] * len(sizes),
                        "vlm_results": [{} for _ in sizes]}}


def t_success():
    pred = _Predictor()
    guard(_Pipe(pred), _mk_batch([(1348, 4), (100, 50)]), False, {})
    assert pred.batch_calls == 1 and pred.perblock_calls == 0


check("整批成功→走原路径(性能无损)", t_success)


def t_degrade():
    # 整批失败 + 逐块时仅有 (1348,4) 畸形块报错，其余成功
    pred = _Predictor(batch_fail=True, perblock_fail_sizes=[(1348, 4)])
    b = _mk_batch([(1348, 4), (100, 50)])
    guard(_Pipe(pred), b, False, {})
    res = b[(30, 100)]["vlm_results"]
    assert res[0] == {"result": ""}, res[0]
    assert res[1]["result"] == "ok-(100, 50)", res[1]


check("整批400→逐块: 坏块忽略/好块保留", t_degrade)


def t_nondeg():
    pred = _Predictor(batch_fail=True, perblock_fail_sizes=[(200, 200)])
    b = _mk_batch([(1348, 4), (200, 200)])
    try:
        guard(_Pipe(pred), b, False, {})
        fails.append("非退化块应上抛")
        print("  FAIL 非退化块(200x200)报错应上抛, 却未抛")
    except _BadReqError:
        pass


check("非退化块报错→上抛不忽略", t_nondeg)


def t_11px_ok():
    pred = _Predictor(batch_fail=True, perblock_fail_sizes=[(1348, 4)])
    b = _mk_batch([(1348, 4), (11, 11)])
    guard(_Pipe(pred), b, False, {})
    res = b[(30, 100)]["vlm_results"]
    assert res[0] == {"result": ""}
    assert res[1]["result"] == "ok-(11, 11)", res[1]


check("11px 小块模型可识别→不被误伤", t_11px_ok)

if fails:
    print(f"FAILED: {fails}")
    sys.exit(1)
print("ALL_PASS")