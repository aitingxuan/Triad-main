#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IAD 双专家 LLM 融合可行性探针 — 诊断脚本（LLaVA-1.6-OV）

用途：
  在 MVTec 等目标域上，让 LLaVA-1.6-OV 观察 RGB + 专家 A 热图 + 专家 B 热图，
  判断哪个专家的异常图更接近 GT 缺陷区域，并输出多维度诊断报告。

核心设计（与现有 SMFA 管线对齐，不改原仓库代码）：
  - 输入仅为部署时可获得的信号（RGB + 两张校准后专家热图），绝不向模型泄漏 GT。
  - GT 仅用于离线生成“谁更接近”的 oracle 标签（B3/B2b 风格）与事后打分。
  - 支持按类别、按分歧难度分层统计；给出 capture rate 与轻量基线对比，作为 go/no-go 闸门。

运行示例（在有 LLaVA 权重的 A100 上）：
  python vlm_expert_diagnose.py ^
    --dumps-dir /path/to/dumps ^
    --expert-a-npz /path/to/expert_a.npz ^
    --expert-b-npz /path/to/expert_b.npz ^
    --categories bottle,cable ^
    --model-path /path/to/llava-v1.6-ov-7b ^
    --size 224 --input-mode side_by_side ^
    --out diagnose_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from transformers import AutoProcessor, AutoModelForVision2Seq

try:
    import yaml
except Exception:  # pragma: no cover - 配置可选
    yaml = None


# --------------------------------------------------------------------------- #
# 配置（无本地硬编码路径，全部通过 CLI / YAML 传入）
# --------------------------------------------------------------------------- #
def load_config(path: str | None) -> dict:
    if path is None:
        return {}
    if yaml is None:
        raise RuntimeError("未安装 PyYAML，无法读取配置文件：pip install pyyaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cfg_get(cfg: dict, dotted: str, default=None):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    cat: str
    stem: str
    tag: str
    label: int
    rgb: np.ndarray | None          # (H,W,3) uint8 RGB
    gt: np.ndarray | None           # (H,W) float32 {0,1}
    map_a: np.ndarray | None        # (H,W) float32 原始 map
    map_b: np.ndarray | None        # (H,W) float32 原始 map


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def load_index(dumps_dir: Path, cat: str) -> dict:
    idx_path = dumps_dir / cat / "index.json"
    with open(idx_path, encoding="utf-8") as f:
        return json.load(f)


def load_expert_map(npz_path: Path, stem: str, size: int) -> np.ndarray | None:
    if not npz_path.exists():
        return None
    with np.load(npz_path) as z:
        if stem not in z.files:
            return None
        arr = np.asarray(z[stem], dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.squeeze()
    if arr.shape != (size, size):
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)
    return arr


def load_gt(gt_path: str | None, size: int) -> np.ndarray | None:
    if gt_path is None or not os.path.exists(gt_path):
        return None
    g = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_NEAREST)
    return (g > 127).astype(np.float32)


def load_rgb(rgb_path: str | None, size: int) -> np.ndarray | None:
    if rgb_path is None or not os.path.exists(rgb_path):
        return None
    im = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    im = cv2.resize(im, (size, size))
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def collect_samples(
    dumps_dir: Path,
    cats: list[str],
    expert_a_npz: Path,
    expert_b_npz: Path,
    size: int,
    max_per_cat: int | None = None,
) -> list[Sample]:
    samples: list[Sample] = []
    for cat in cats:
        index = load_index(dumps_dir, cat)
        stems = list(index.keys())
        if max_per_cat is not None:
            stems = stems[:max_per_cat]
        for s in stems:
            info = index[s]
            tag = info.get("tag", "good")
            label = 0 if tag == "good" else 1
            rgb = load_rgb(info.get("path"), size)
            gt = load_gt(info.get("gt"), size) if label == 1 else np.zeros((size, size), np.float32)
            map_a = load_expert_map(expert_a_npz, s, size)
            map_b = load_expert_map(expert_b_npz, s, size)
            if rgb is None or map_a is None or map_b is None:
                continue
            samples.append(Sample(cat, s, tag, label, rgb, gt, map_a, map_b))
    return samples


# --------------------------------------------------------------------------- #
# 校准与可视化输入组装
# --------------------------------------------------------------------------- #
def percentile_calibrate(maps: np.ndarray, lo_p: float = 1.0, hi_p: float = 99.0) -> np.ndarray:
    """maps: (K,H,W) -> [0,1] 逐通道百分位裁剪（与现有 calibration.py 一致）。"""
    out = np.empty_like(maps, dtype=np.float32)
    for k in range(maps.shape[0]):
        lo, hi = np.percentile(maps[k], [lo_p, hi_p])
        span = max(hi - lo, 1e-6)
        out[k] = np.clip((maps[k] - lo) / span, 0.0, 1.0)
    return out


def colorize_heatmap(m: np.ndarray) -> np.ndarray:
    """单通道 [0,1] -> 伪彩 uint8 (H,W,3) RGB。"""
    m8 = np.clip(m, 0.0, 1.0)
    m8 = (m8 * 255).astype(np.uint8)
    color = cv2.applyColorMap(m8, cv2.COLORMAP_JET)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def _fit(im: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(im, (size, size))


def build_vlm_input(rgb: np.ndarray, map_a: np.ndarray, map_b: np.ndarray,
                    mode: str = "side_by_side", size: int = 224) -> np.ndarray:
    """把 RGB + 两张校准后热图合成一张 VLM 可读的 RGB 图。
    mode:
      side_by_side: [RGB | heatA | heatB] 横向拼接（推荐，信息最完整）
      overlay_a:    RGB + 热图 A alpha 叠加，右侧附热图 B
      diff_overlay: 四宫格：左上 RGB、右上 A、左下 B、右下 |A-B| 差图叠加
    """
    rgb_fit = _fit(rgb, size)
    ha = _fit(colorize_heatmap(map_a), size)
    hb = _fit(colorize_heatmap(map_b), size)

    if mode == "side_by_side":
        canvas = np.concatenate([rgb_fit, ha, hb], axis=1)  # (H, 3W, 3)
    elif mode == "overlay_a":
        overlay = cv2.addWeighted(rgb_fit, 0.6, ha, 0.4, 0)
        hb_small = cv2.resize(hb, (size // 2, size // 2))
        canvas = np.zeros((size, size + size // 2, 3), dtype=np.uint8)
        canvas[:, :size] = overlay
        canvas[:, size:] = cv2.resize(hb_small, (size // 2, size))
    elif mode == "diff_overlay":
        diff = np.abs(map_a - map_b)
        diff_c = _fit(colorize_heatmap(diff), size)
        overlay = cv2.addWeighted(rgb_fit, 0.5, diff_c, 0.5, 0)
        canvas = np.zeros((size * 2, size * 2, 3), dtype=np.uint8)
        canvas[:size, :size] = rgb_fit
        canvas[:size, size:] = ha
        canvas[size:, :size] = hb
        canvas[size:, size:] = overlay
    else:
        canvas = np.concatenate([rgb_fit, ha, hb], axis=1)
    return canvas


# --------------------------------------------------------------------------- #
# Oracle 标签（离线，仅用于打分，绝不进 Prompt）
# --------------------------------------------------------------------------- #
def _pixel_auroc(scores: np.ndarray, y: np.ndarray) -> float:
    s = scores.ravel().astype(np.float64)
    y = y.ravel().astype(np.int64)
    if y.min() == y.max():
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def oracle_label_per_image(map_a: np.ndarray, map_b: np.ndarray, gt: np.ndarray) -> str:
    """整图 best-IoU 代理：用 pixel AUROC 比较，返回 'A'/'B'。平局归 A。"""
    sa = _pixel_auroc(map_a, gt)
    sb = _pixel_auroc(map_b, gt)
    return "A" if sa >= sb else "B"


def disagreement_level(map_a: np.ndarray, map_b: np.ndarray) -> float:
    return float(np.mean(np.abs(map_a - map_b)))


# --------------------------------------------------------------------------- #
# VLM 推理（LLaVA-1.6-OV）
# --------------------------------------------------------------------------- #
_QWEN2_7B = dict(
    intermediate_size=18944, num_hidden_layers=28, num_attention_heads=28,
    num_key_value_heads=4, head_dim=128, max_position_embeddings=32768,
    rms_norm_eps=1e-6, hidden_act="silu", rope_theta=1000000.0,
    tie_word_embeddings=False, vocab_size=152064, attention_bias=True,
)
_SIGLIP_SO400M = dict(
    hidden_size=1152, num_hidden_layers=27, num_attention_heads=16,
    intermediate_size=4304, patch_size=14, image_size=384,
)


def _read_ckpt_meta(model_path: str) -> dict:
    """从 safetensors 索引里读真实维度，避免被 config.json 的默认值误导。"""
    import glob
    import re
    meta: dict[str, int] = {}
    try:
        from safetensors import safe_open
    except Exception:
        return meta
    idx = os.path.join(model_path, "model.safetensors.index.json")
    name2file = None
    if os.path.exists(idx):
        name2file = json.load(open(idx, encoding="utf-8"))["weight_map"]
        names = list(name2file.keys())
    else:
        names = []
        for fn in glob.glob(os.path.join(model_path, "*.safetensors")):
            with safe_open(fn, framework="pt") as f:
                names.extend(list(f.keys()))

    for name in names:
        if "language_model" in name:
            m = re.search(r"\.layers\.(\d+)\.", name)
            if m:
                meta["n_layers"] = max(meta.get("n_layers", 0), int(m.group(1)) + 1)
        if name.endswith("embed_tokens.weight") and name2file is not None:
            with safe_open(os.path.join(model_path, name2file[name]), framework="pt") as f:
                shp = f.get_slice(name).get_shape()
            meta["vocab_size"], meta["text_hidden"] = int(shp[0]), int(shp[1])
    # 没有索引时用一个文件读 embed 形状
    if "text_hidden" not in meta and name2file is None:
        for fn in glob.glob(os.path.join(model_path, "*.safetensors")):
            with safe_open(fn, framework="pt") as f:
                for name in f.keys():
                    if name.endswith("embed_tokens.weight"):
                        shp = f.get_slice(name).get_shape()
                        meta["vocab_size"], meta["text_hidden"] = int(shp[0]), int(shp[1])
    return meta


class LLaVAExpertJudge:
    def __init__(self, model_path: str, device: str = "cuda:0",
                 dtype: str = "bfloat16", load_in_4bit: bool = False):
        self.model_path = model_path
        self.device = device

        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            raw = json.load(f)
        meta = _read_ckpt_meta(model_path)

        vis_raw = raw.get("vision_config") or {}
        vis_type = str(vis_raw.get("model_type", "")).lower()
        is_onevision = ("image_newline" in raw
                        or "onevision" in str(raw.get("model_type", "")).lower()
                        or vis_type.startswith("siglip")
                        or meta.get("text_hidden") == 3584)

        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                       "float32": torch.float32}.get(dtype, torch.bfloat16)
        kwargs = dict(torch_dtype=torch_dtype, device_map="auto")
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )

        if is_onevision:
            from transformers import LlavaOnevisionForConditionalGeneration as ModelCls
            from transformers.models.llava_onevision.configuration_llava_onevision import (
                LlavaOnevisionConfig,
            )
            # 按权重真实维度重建 config，避免 model_type=llava 被解析成默认 4096
            tc = dict(raw.get("text_config") or {})
            tc.setdefault("model_type", "qwen2")
            if "text_hidden" in meta:
                tc["hidden_size"] = meta["text_hidden"]
            if "vocab_size" in meta:
                tc["vocab_size"] = meta["vocab_size"]
            if "n_layers" in meta:
                tc["num_hidden_layers"] = meta["n_layers"]
            if tc.get("hidden_size") == 3584:
                for k, v in _QWEN2_7B.items():
                    tc.setdefault(k, v)
            vc = dict(vis_raw)
            vc.setdefault("model_type", "siglip_vision_model")
            for k, v in _SIGLIP_SO400M.items():
                vc.setdefault(k, v)

            ov_kwargs = dict(vision_config=vc, text_config=tc)
            if raw.get("image_token_index") is not None:
                ov_kwargs["image_token_index"] = int(raw["image_token_index"])
            if raw.get("image_seq_length") is not None:
                ov_kwargs["image_seq_length"] = int(raw["image_seq_length"])
            if raw.get("vision_feature_select_strategy"):
                ov_kwargs["vision_feature_select_strategy"] = raw["vision_feature_select_strategy"]
            cfg = LlavaOnevisionConfig(**ov_kwargs)
            print(f"[load] onevision  text_hidden={cfg.text_config.hidden_size} "
                  f"layers={cfg.text_config.num_hidden_layers} vocab={cfg.text_config.vocab_size} "
                  f"vision_hidden={cfg.vision_config.hidden_size} "
                  f"image_token_index={cfg.image_token_index}")
            self.model = ModelCls.from_pretrained(model_path, config=cfg, **kwargs)
        else:
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_path, trust_remote_code=True, **kwargs)
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if getattr(self.processor, "patch_size", None) is None:
            self.processor.patch_size = int(_SIGLIP_SO400M["patch_size"])
        if getattr(self.processor, "vision_feature_select_strategy", None) is None:
            self.processor.vision_feature_select_strategy = raw.get(
                "vision_feature_select_strategy", "default") or "default"

    @staticmethod
    def build_prompt(stem: str, process_hint: str = "") -> str:
        ctx = f"\nProduction process context: {process_hint}" if process_hint else ""
        return (
            "You are an industrial anomaly inspection assistant.\n"
            "You are given ONE composite image containing three panels:\n"
            "  [LEFT]   = RGB input image\n"
            "  [MIDDLE] = Expert A anomaly heatmap (brighter = more anomalous)\n"
            "  [RIGHT]  = Expert B anomaly heatmap (brighter = more anomalous)\n"
            "The ground-truth defect mask is NOT shown to you.\n"
            "Task: judge which expert's heatmap better highlights the true defective region.\n"
            "Answer with exactly ONE token: A or B.\n"
            "If uncertain, still pick the one that looks more plausible.\n"
            f"Sample: {stem}{ctx}\n"
            "Answer:"
        )

    def judge(self, image_rgb: np.ndarray, stem: str, process_hint: str = "") -> tuple[str, str]:
        """返回 (pred, raw_response)，pred in {'A','B','UNKNOWN'}"""
        pil = PILImage.fromarray(image_rgb.astype(np.uint8))
        prompt = self.build_prompt(stem, process_hint)
        inputs = self.processor(text=prompt, images=[pil], return_tensors="pt")
        dev = next(self.model.parameters()).device
        inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                num_beams=1,
            )
        input_len = inputs["input_ids"].shape[1]
        gen = out[:, input_len:]
        raw = self.processor.tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
        pred = self._parse_ab(raw)
        return pred, raw.strip()

    @staticmethod
    def _parse_ab(text: str) -> str:
        t = text.upper()
        for ch in t:
            if ch in ("A", "B"):
                return ch
        if "EXPERT A" in t or "EXPERTA" in t:
            return "A"
        if "EXPERT B" in t or "EXPERTB" in t:
            return "B"
        return "UNKNOWN"


# --------------------------------------------------------------------------- #
# 轻量基线
# --------------------------------------------------------------------------- #
def baseline_confidence(map_a: np.ndarray, map_b: np.ndarray) -> str:
    """选该专家图整体响应更强的（置信度启发式）。"""
    return "A" if float(map_a.mean()) >= float(map_b.mean()) else "B"


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def best_iou_f1(m: np.ndarray, g: np.ndarray, nth: int = 40) -> tuple[float, float]:
    m = np.asarray(m, dtype=np.float64).reshape(-1)
    g = np.asarray(g, dtype=np.float64).reshape(-1).astype(bool)
    P = int(g.sum())
    Nn = g.size - P
    if P == 0:
        return 0.0, 0.0
    if Nn == 0:
        return 1.0, 1.0
    pos = np.sort(m[g])
    neg = np.sort(m[~g])
    lo, hi = float(m.min()), float(m.max())
    if hi <= lo:
        return 0.0, 0.0
    ths = np.linspace(lo, hi, nth + 2)[1:-1]
    bi = bf = 0.0
    for t in ths:
        TP = P - int(np.searchsorted(pos, t, side="left"))
        FP = Nn - int(np.searchsorted(neg, t, side="left"))
        FN = P - TP
        den = TP + FP + FN
        if den > 0:
            iou = TP / den
            if iou > bi:
                bi = iou
        d2 = 2 * TP + FP + FN
        if d2 > 0:
            f1 = 2 * TP / d2
            if f1 > bf:
                bf = f1
    return bi, bf


def capture_rate_sim(samples: list[Sample], preds: list[str],
                     maps_norm: dict[str, np.ndarray]) -> dict:
    """
    模拟按 VLM 判断做逐图专家选择后的融合增益。
    与 best_single、B3 像素天花板对比，算 capture rate。
    """
    best_single_ious: list[float] = []
    vlm_ious: list[float] = []
    b3_ious: list[float] = []

    for s, pred in zip(samples, preds):
        if s.gt is None or s.label == 0:
            continue
        m = maps_norm.get(s.stem)
        if m is None:
            continue
        ma, mb = m[0], m[1]
        iou_a, _ = best_iou_f1(ma, s.gt)
        iou_b, _ = best_iou_f1(mb, s.gt)
        best_single_ious.append(max(iou_a, iou_b))
        vlm_ious.append(iou_a if pred == "A" else iou_b)
        better = np.where(np.abs(ma - s.gt) <= np.abs(mb - s.gt), ma, mb)
        iou_b3, _ = best_iou_f1(better, s.gt)
        b3_ious.append(iou_b3)

    n = len(vlm_ious)
    if n == 0:
        return {"capture_rate": None, "n": 0}

    avg_best_single = float(np.mean(best_single_ious))
    avg_vlm = float(np.mean(vlm_ious))
    avg_b3 = float(np.mean(b3_ious))
    oracle_gain = max(avg_b3 - avg_best_single, 1e-9)
    vlm_gain = max(avg_vlm - avg_best_single, 0.0)
    capture = vlm_gain / oracle_gain if oracle_gain > 0 else 0.0

    return {
        "capture_rate": capture,
        "n": n,
        "avg_best_single_iou": avg_best_single,
        "avg_vlm_iou": avg_vlm,
        "avg_b3_iou": avg_b3,
    }


# --------------------------------------------------------------------------- #
# 主诊断流程
# --------------------------------------------------------------------------- #
def run_diagnose(args, cfg: dict) -> dict:
    dumps_dir = Path(args.dumps_dir)
    if args.categories == "all":
        cats = sorted([d.name for d in dumps_dir.iterdir()
                       if d.is_dir() and (d / "index.json").exists()])
    else:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]

    size = int(args.size)
    expert_a = Path(args.expert_a_npz)
    expert_b = Path(args.expert_b_npz)

    samples = collect_samples(dumps_dir, cats, expert_a, expert_b, size,
                              max_per_cat=args.max_per_cat)
    if not samples:
        print("[ERROR] 未采集到任何样本，请检查 dumps_dir / categories / npz 路径。")
        return {}

    # 校准两张图（用于 VLM 输入可视化与 capture rate 模拟）
    stack = np.stack([np.stack([s.map_a, s.map_b], axis=0) for s in samples], axis=0)  # (N,2,H,W)
    cal = percentile_calibrate(stack, lo_p=1.0, hi_p=99.0)
    maps_norm = {s.stem: cal[i] for i, s in enumerate(samples)}

    # Oracle 标签（离线，不进 Prompt）
    oracle_labels: list[str] = []
    disagreement: list[float] = []
    for s in samples:
        if s.label == 1 and s.gt is not None:
            oracle_labels.append(oracle_label_per_image(s.map_a, s.map_b, s.gt))
        else:
            oracle_labels.append("A")
        disagreement.append(disagreement_level(s.map_a, s.map_b))

    disagreement = np.array(disagreement)
    defect_mask = np.array([s.label == 1 for s in samples])
    diff_tertiles = [0.0, 0.0, 0.0]
    if defect_mask.any():
        d_vals = disagreement[defect_mask]
        q33, q66 = np.quantile(d_vals, [1 / 3, 2 / 3])
        diff_tertiles = [float(q33), float(q66)]

    def difficulty_idx(d: float) -> str:
        if d <= diff_tertiles[0]:
            return "easy"
        elif d <= diff_tertiles[1]:
            return "medium"
        return "hard"

    # 初始化 VLM
    model_path = args.model_path or cfg_get(cfg, "vlm.model_path", None)
    if not model_path:
        raise ValueError("必须通过 --model_path 或 config.vlm.model_path 指定 LLaVA 权重路径")
    judge = LLaVAExpertJudge(
        model_path=model_path,
        device=args.device,
        dtype=args.dtype,
        load_in_4bit=bool(args.load_in_4bit),
    )
    process_hint = cfg_get(cfg, "vlm.process_hint", "") or ""

    preds: list[str] = []
    raws: list[str] = []
    for i, s in enumerate(samples):
        canvas = build_vlm_input(s.rgb, maps_norm[s.stem][0], maps_norm[s.stem][1],
                                 mode=args.input_mode, size=size)
        pred, raw = judge.judge(canvas, s.stem, process_hint=process_hint)
        preds.append(pred)
        raws.append(raw)
        if (i + 1) % 10 == 0 or (i + 1) == len(samples):
            print(f"[progress] {i + 1}/{len(samples)}  stem={s.stem} pred={pred} raw={raw[:40]!r}")

    # ---------- 诊断统计 ----------
    defect_indices = [i for i, s in enumerate(samples) if s.label == 1]
    n_defect = len(defect_indices)

    correct_defect = 0
    conf_mat = {"A": {"A": 0, "B": 0, "UNKNOWN": 0},
                "B": {"A": 0, "B": 0, "UNKNOWN": 0}}
    per_cat: dict[str, list[int]] = {}
    per_diff: dict[str, list[int]] = {"easy": [0, 0], "medium": [0, 0], "hard": [0, 0]}

    baseline_conf_correct = 0
    rng = np.random.default_rng(42)

    for i in defect_indices:
        s = samples[i]
        true_label = oracle_labels[i]
        pred = preds[i]
        if true_label in conf_mat and pred in conf_mat[true_label]:
            conf_mat[true_label][pred] += 1
        if pred == true_label:
            correct_defect += 1

        cat = s.cat
        per_cat.setdefault(cat, [0, 0])
        per_cat[cat][1] += 1
        if pred == true_label:
            per_cat[cat][0] += 1

        diff_level = difficulty_idx(disagreement[i])
        per_diff[diff_level][1] += 1
        if pred == true_label:
            per_diff[diff_level][0] += 1

        if baseline_confidence(s.map_a, s.map_b) == true_label:
            baseline_conf_correct += 1

    acc_defect = correct_defect / n_defect if n_defect else 0.0
    acc_conf = baseline_conf_correct / n_defect if n_defect else 0.0

    cap = capture_rate_sim(samples, preds, maps_norm)

    report = {
        "config": {
            "dumps_dir": str(dumps_dir),
            "expert_a": str(expert_a),
            "expert_b": str(expert_b),
            "categories": cats,
            "size": size,
            "model_path": model_path,
            "input_mode": args.input_mode,
            "n_samples": len(samples),
            "n_defect": n_defect,
        },
        "oracle_label_mode": "per-image best IoU proxy (pixel AUROC, defect images only)",
        "overall": {
            "accuracy_defect": acc_defect,
            "n_defect": n_defect,
            "n_correct_defect": correct_defect,
        },
        "baselines": {
            "confidence_mean": acc_conf,
        },
        "confusion_matrix": conf_mat,
        "per_category": {k: {"accuracy": v[0] / v[1] if v[1] else 0.0, "n": v[1]}
                         for k, v in per_cat.items()},
        "per_difficulty": {k: {"accuracy": v[0] / v[1] if v[1] else 0.0, "n": v[1]}
                           for k, v in per_diff.items()},
        "difficulty_tertiles": diff_tertiles,
        "capture_rate_sim": cap,
        "raw_predictions": [
            {"stem": samples[i].stem, "cat": samples[i].cat, "pred": preds[i],
             "oracle": oracle_labels[i], "raw": raws[i], "disagreement": float(disagreement[i])}
            for i in defect_indices
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("VLM 双专家诊断报告摘要")
    print("=" * 60)
    print(f"缺陷样本数      : {n_defect}")
    print(f"VLM 准确率      : {acc_defect:.3f} ({correct_defect}/{n_defect})")
    print(f"基线-置信度    : {acc_conf:.3f}")
    print(f"混淆矩阵        : {conf_mat}")
    print(f"按类别准确率    : {report['per_category']}")
    print(f"按难度准确率    : {report['per_difficulty']}")
    print(f"Capture rate    : {cap.get('capture_rate')}")
    print(f"报告已保存      : {out_path}")
    return report


def main():
    ap = argparse.ArgumentParser(description="LLaVA-1.6-OV 双 IAD 专家融合可行性诊断")
    ap.add_argument("--config", type=str, default=None, help="YAML 配置文件（路径占位符，勿硬编码本地路径）")
    ap.add_argument("--dumps-dir", type=str, required=True, help="IAD dumps 根目录（含 <cat>/index.json）")
    ap.add_argument("--expert-a-npz", type=str, required=True, help="专家 A 的 npz（key=stem, val=HxW）")
    ap.add_argument("--expert-b-npz", type=str, required=True, help="专家 B 的 npz（key=stem, val=HxW）")
    ap.add_argument("--categories", type=str, default="all", help="逗号分隔类别，如 bottle,cable 或 all")
    ap.add_argument("--model-path", type=str, default=None, help="LLaVA-1.6-OV 权重路径或 HF repo id")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--load-in-4bit", action="store_true", help="4bit 量化加载，省显存")
    ap.add_argument("--size", type=int, default=224, help="输入图像分辨率")
    ap.add_argument("--input-mode", type=str, default="side_by_side",
                    choices=["side_by_side", "overlay_a", "diff_overlay"],
                    help="VLM 视觉输入组装方式")
    ap.add_argument("--max-per-cat", type=int, default=None, help="每类最多样本数（调试用）")
    ap.add_argument("--out", type=str, default="./diagnose_report.json", help="诊断报告输出路径")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_diagnose(args, cfg)


if __name__ == "__main__":
    main()