#!/usr/bin/env python3
"""裁片尺寸守卫回归（2026-12-18 故障）。

背景：墨迹外扩/切条在极端情况下产出宽或高极小（如 1348x4px）的退化 content
裁片，被 paddlex PaddleOCRVLProcessor 以 400 拒绝，单页失败拖垮整本书。
守卫 _crop_size_ok 过滤掉 < MIN_CROP_EDGE(10px) 的极端长条裁片。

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
    if isinstance(node, ast.FunctionDef) and node.name == "_crop_size_ok":
        exec(compile(ast.Module([node], []), "<f>", "exec"), ns)

ok = ns["_crop_size_ok"]
assert ns.get("MIN_CROP_EDGE", 0) == 10, f"MIN_CROP_EDGE={ns.get('MIN_CROP_EDGE')}"

cases = [
    # (坐标, 期望, 场景)
    ([0, 0, 1348, 4], False, "原故障 1348x4 横长条"),
    ([0, 0, 4, 1348], False, "竖长条 4x1348"),
    ([0, 0, 1348, 11], True, "11px 合法（用户阈值要求）"),
    ([0, 0, 11, 1348], True, "11px 竖"),
    ([100, 50, 250, 130], True, "正常裁片"),
    (None, False, "None"),
    ("bad", False, "非数字"),
    ([0, 0, 1348, -5], False, "负高度"),
    ([0, 0, 9, 9], False, "邻界 9x9 拒绝"),
    ([0, 0, 10, 10], True, "恰好 10x10 放行"),
    ([10.4, 20.6, 1348.2, 1300.0], True, "浮点正常框"),
]

fails = []
for coord, expect, name in cases:
    got = ok(coord)
    if got != expect:
        fails.append(name)
        print(f"FAIL {name}: {coord} -> {got} (期望 {expect})")
    else:
        print(f"OK   {name}: {coord} -> {got}")

if fails:
    print(f"FAILED: {fails}")
    sys.exit(1)
print("ALL_PASS")