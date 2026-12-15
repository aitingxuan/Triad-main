"""Reference-comparison two-pass experiment (minimal-intrusion, single new file).

Experiment scheme (matches the discussion):
  Pass 1 : greedy A/B readout (ab_tau=0.5) on the v0 question for every sample
           -> letter1, p_A1.
  Pool   : per-subset "confident-normal" references mined from pass-1 outputs.
           Gate: pass-1 says strong normal (letter == "B" and p_A <= good_conf),
           optionally ANDed with expert global score being low (expert_low).
           No GT is used to pick references (reference selection is GT-free).
  Pass 2 : only for triggered samples (band gate OR disagreement with expert
           global verdict; GT is only used to *define* the expert threshold via
           --expert-thr-from-gt, and only for evaluation afterwards).
           ref-mode:
             compare : test image + K normal references -> comparative A/B question
                       (the proposal).
             refs_orig: same images, but original question applied to the FIRST
                       image only (control: only extra normal images, no compare).
             readd   : original question re-asked on test image alone (control:
                       pure re-ask, no new evidence).
             none    : keep pass-1 answer (baseline C0).
  Final : pass-2 answer if triggered, else pass-1 answer.

Output : one JSON list (--to) compatible with collect_acc.py (has "conversations"
         with last gpt = final letter A/B, plus "gt"/"subset"), plus a flip
         summary printed to stdout.

Run from: D:/triad/Triad-main/llava_eval   (so `from evaluate import ...` resolves)
Example (device side):
    python eval_ref_compare.py \
        --model-path ./checkpoints/llava-siglip-so400m-onevision-qwen2-7b--<exp>_1epoch_4x8x4_1e-5 \
        --ds mvtec --data_path ./evaluation/mvtec \
        --from question_musc.jsonl --to results/refcmp/ans_compare.json \
        --text-src config:v0 --subset all \
        --ref-mode compare --ref-k 4 --trigger disagree --expert-thr-from-gt \
        --good-conf 0.2 --seed 0
    python collect_acc.py results/refcmp/ans_compare.json   # acc/TNR/recall
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

# Resolve sibling modules when run as: python llava_eval/eval_ref_compare.py
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from evaluate import (  # noqa: E402
    data_read,
    _resolve_prompt,
    SUPPORTED_QSET,
)
from simple_model_worker import SimpleModelWrapper  # noqa: E402

# LLaVA default image token used by this repo (llava.constants.DEFAULT_IMAGE_TOKEN).
DEFAULT_IMAGE_TOKEN = "<image>"


def _youden(scores, labels):
    """threshold maximizing (tpr - fpr); positive = score >= tau (defects high)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    P, N = int((y == 1).sum()), int((y == 0).sum())
    if P == 0 or N == 0:
        return None
    order = np.argsort(-s)
    ys, sv = y[order], s[order]
    tp = fp = 0
    best_j, best_t = -2.0, float(sv[0]) + 1.0
    i, n = 0, len(sv)
    while i < n:
        j = i
        while j < n and sv[j] == sv[i]:
            tp += int(ys[j] == 1)
            fp += int(ys[j] == 0)
            j += 1
        J = tp / P - fp / N
        if J > best_j:
            best_j, best_t = J, float(sv[i])
        i = j
    return float(best_t)


def _open_image(data_dir, img_rel):
    return Image.open(os.path.join(data_dir, img_rel)).convert("RGB")


def _expert_verdict(musc, thr):
    if musc is None or thr is None:
        return None
    return bool(float(musc) >= float(thr))


def main() -> None:
    ap = argparse.ArgumentParser()
    # model / data (accept both hyphen and underscore spellings)
    ap.add_argument("--model-path", "--model_path", type=str, required=True)
    ap.add_argument("--model-base", "--model_base", type=str, default=None)
    ap.add_argument("--model-name", "--model_name", type=str, default=None)
    ap.add_argument("--use-flash-attn", "--use_flash_attn", action="store_true")
    ap.add_argument("--overwrite-image-aspect-ratio", "--overwrite_image_aspect_ratio", type=str, default=None)
    ap.add_argument("--ds", type=str, default="mvtec")
    ap.add_argument("--data-path", "--data_path", type=str, default="./evaluation/")
    ap.add_argument("--text-src", "--text_src", type=str, default="config:v0")
    ap.add_argument("--subset", type=str, default="all")
    ap.add_argument("--from", type=str, default="question_musc.jsonl", dest="question_file")
    ap.add_argument("--to", type=str, default="answer_refcmp.json", dest="answer_file")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", "--top_p", type=float, default=0.7, dest="top_p")
    ap.add_argument("--max-new-tokens", "--max_new_tokens", type=int, default=512, dest="max_new_tokens")
    # experiment
    ap.add_argument("--ref-mode", "--ref_mode", type=str, default="compare",
                    choices=["none", "readd", "refs_orig", "compare"], dest="ref_mode")
    ap.add_argument("--ref-k", "--ref_k", type=int, default=4, dest="ref_k")
    ap.add_argument("--trigger", type=str, default="band",
                    choices=["band", "disagree", "both"])
    ap.add_argument("--band-lo", "--band_lo", type=float, default=0.4, dest="band_lo")
    ap.add_argument("--band-hi", "--band_hi", type=float, default=0.7, dest="band_hi")
    ap.add_argument("--expert-thr-from-gt", "--expert_thr_from_gt", action="store_true", dest="expert_thr_from_gt")
    ap.add_argument("--expert-thr-json", "--expert_thr_json", type=str, default=None, dest="expert_thr_json")
    ap.add_argument("--expert-thr", "--expert_thr", type=float, default=None, dest="expert_thr")
    ap.add_argument("--pool-gate", "--pool_gate", type=str, default="llm", choices=["llm", "both"], dest="pool_gate")
    ap.add_argument("--good-conf", "--good_conf", type=float, default=0.2, dest="good_conf")
    ap.add_argument("--pool-thr", "--pool_thr", type=float, default=None, dest="pool_thr")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---------- worker ----------
    worker = SimpleModelWrapper(
        model_path=args.model_path,
        model_base=args.model_base,
        model_name=args.model_name,
        device="cuda",
        use_flash_attn=args.use_flash_attn,
        image_aspect_ratio=args.overwrite_image_aspect_ratio,
    )
    m = worker.model  # SimpleModelWorker (has last_ab_decision)
    tmpl = worker.template_name

    # ---------- data ----------
    ds_name = args.ds
    data_dir = args.data_path
    if data_dir.endswith("/") and not data_dir.endswith(ds_name + "/"):
        data_dir = os.path.join(data_dir, ds_name)
    question_path = os.path.join(data_dir, args.question_file)
    all_datas = data_read(question_path)
    subsets = None if args.subset == "all" else [s.strip() for s in args.subset.split(",")]
    eval_datas = [d for d in all_datas[args.start:]
                  if (subsets is None or d["subset"] in subsets)]
    if args.limit is not None:
        eval_datas = eval_datas[: args.limit]

    # ---------- expert thresholds (only for trigger / optional pool gate) ----------
    thr = {}
    if args.expert_thr_from_gt:
        per = defaultdict(lambda: ([], []))
        for d in eval_datas:
            musc = d.get("musc_scores")
            gt = d.get("gt")
            if musc is None or gt is None:
                continue
            per[d["subset"]][0].append(float(musc))
            per[d["subset"]][1].append(int(gt))
        for c, (scores, labels) in per.items():
            t = _youden(scores, labels)
            if t is not None:
                thr[c] = t
        thr_lines = ", ".join(f"{c}:{round(t, 4)}" for c, t in thr.items())
        print(f"[ref-compare] expert thresholds from GT: {{{thr_lines}}}")
    elif args.expert_thr_json:
        thr = json.load(open(args.expert_thr_json, encoding="utf-8"))
        print(f"[ref-compare] expert thresholds from json: {args.expert_thr_json}")
    elif args.expert_thr is not None:
        thr = {"__global__": float(args.expert_thr)}
    if args.trigger in ("disagree", "both") and not thr:
        raise SystemExit("--trigger disagree/both requires --expert-thr-from-gt or --expert-thr-json or --expert-thr")

    def expert_thr_for(subset):
        if "__global__" in thr:
            return thr["__global__"]
        return thr.get(subset)

    # ---------- pass 1 ----------
    rng = np.random.default_rng(args.seed)
    pool = defaultdict(list)  # subset -> [dict(ref)]
    pass1 = {}  # sample_index -> dict
    for idx, d in enumerate(eval_datas):
        subset = d["subset"]
        img_rel = d["image"]
        img = _open_image(data_dir, img_rel)
        text = _resolve_prompt(SUPPORTED_QSET.get(ds_name, {}).get("v0"), subset,
                               fallback_generic=True)
        inputs = {
            "images": [img],
            "text": text,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "stop": None,
            "use_pad_when_db": False,
            "masks": None,
            "boxes_list": None,
            "ab_tau": 0.5,
            "requery": None,
            "subset": subset,
            "sample_id": d.get("id") or d.get("origin_path") or img_rel,
            "conv_template": tmpl,
            "main_text": text,
        }
        state, out = worker.single_qa(inputs)  # (state, letter) for ab_tau path
        lad = m.last_ab_decision or {}
        p_a = lad.get("p_A")
        p_b = lad.get("p_B")
        letter1 = str(lad.get("pred_letter") or out or "A").strip().upper()
        musc = d.get("musc_scores")
        gt = d.get("gt")
        ev = _expert_verdict(musc, expert_thr_for(subset))
        p_a_f = float(p_a) if p_a is not None else float("nan")

        trigger = False
        band = args.band_lo <= p_a_f <= args.band_hi if p_a == p_a else False
        disagree = False
        if ev is not None:
            disagree = (letter1 == "A") != ev
        if args.trigger == "band":
            trigger = band
        elif args.trigger == "disagree":
            trigger = disagree
        else:
            trigger = band or disagree

        pass1[idx] = {
            "id": d.get("id"),
            "subset": subset,
            "origin_path": d.get("origin_path"),
            "image": img_rel,
            "gt": gt,
            "musc_scores": musc,
            "letter1": letter1,
            "p_A1": p_a_f,
            "p_B1": float(p_b) if p_b is not None else float("nan"),
            "expert_verdict": ev,
            "band": band,
            "disagree": disagree,
            "trigger": trigger,
        }

        # pool candidate: confident normal from pass-1
        conf_good = (letter1 == "B") and (p_a == p_a) and (p_a_f <= args.good_conf)
        if conf_good:
            if args.pool_gate == "both":
                ev_pool = _expert_verdict(musc, expert_thr_for(subset) if args.pool_thr is None else args.pool_thr)
                if ev_pool is not None and ev_pool:  # expert says defect -> not a normal ref
                    continue
            pool[subset].append({
                "id": d.get("id"),
                "image": img_rel,
                "path": os.path.join(data_dir, img_rel),
                "p_A": p_a_f,
            })

    triggered_count = sum(1 for r in pass1.values() if r["trigger"])
    pool_parts = [f"{k}:{len(v)}" for k, v in pool.items()]
    pool_summary = ", ".join(pool_parts)
    print(
        f"[ref-compare] pass1 done n={len(eval_datas)} "
        f"triggered={triggered_count} pool sizes={{{pool_summary}}}"
    )

    # ---------- pass 2 ----------
    def build_ref_text(subset_name, n_refs, mode):
        name = str(subset_name or "object").replace("_", " ")
        tokens = (DEFAULT_IMAGE_TOKEN + "\n") * (n_refs + 1)
        if mode == "compare":
            q = (tokens +                 f"The first image shows a test {name}. The next {n_refs} images are KNOWN-NORMAL examples of the same product (no defects).\n"
                 "Question: Is there any real defect in the FIRST image that is NOT present in the normal examples?\n"
                 "A. Yes, the first image has a real defect (not explained by the normal examples).\n"
                 "B. No, the first image looks consistent with the normal examples (no real defect).\n"
                 "Answer with the option's letter from the given choices directly.")
        elif mode == "refs_orig":
            q = (tokens +
                 f"The first image is the test {name}; the next {n_refs} images are normal examples of the same product (known good).\n"
                 f"Are there any defects on the {name} in the FIRST image?\n"
                 "A. Yes\nB. No\nAnswer with the option's letter from the given choices directly.")
        else:
            raise ValueError(f"build_ref_text unsupported mode={mode!r}")
        return q

    v0_prompt_cache = {}
    def v0_prompt_for(subset_name):
        if subset_name not in v0_prompt_cache:
            v0_prompt_cache[subset_name] = _resolve_prompt(
                SUPPORTED_QSET.get(ds_name, {}).get("v0"), subset_name,
                fallback_generic=True)
        return v0_prompt_cache[subset_name]

    answers = []
    n_corrected = n_newwrong = n_stillwrong = n_triggered = 0
    n_fp_fixed = n_fn_fixed = n_def_kept = n_good_kept = n_good_broken = 0

    for idx, d in enumerate(eval_datas):
        r = pass1[idx]
        subset = r["subset"]
        trigger = r["trigger"]
        letter1 = r["letter1"]
        gt = r["gt"]
        pass1_right = (gt is not None) and ((gt == 1 and letter1 == "A") or (gt == 0 and letter1 == "B"))

        final_letter = letter1
        final_source = "pass1"
        refs_used = []
        human_text = v0_prompt_for(subset)

        if trigger and args.ref_mode != "none":
            mode = args.ref_mode
            if mode == "readd":
                # control C1: re-ask original question on the test image only
                q = v0_prompt_for(subset)
                test_imgs = [_open_image(data_dir, r["image"])]
                final_source = "readd"
            else:
                cand = [c for c in pool[subset] if c["id"] != r["id"]]
                take = min(args.ref_k, len(cand))
                if take <= 0:
                    q = None
                    test_imgs = None
                    final_source = "pass1_no_pool"
                else:
                    order = rng.permutation(len(cand))[:take]
                    refs = [cand[i] for i in order]
                    refs_used = [c["image"] for c in refs]
                    test_imgs = [_open_image(data_dir, r["image"])] + [
                        _open_image(data_dir, c["image"]) for c in refs
                    ]
                    q = build_ref_text(subset, take, mode)
                    human_text = q
                    final_source = mode

            if q is not None:
                inputs = {
                    "images": test_imgs,
                    "text": q,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_new_tokens": args.max_new_tokens,
                    "stop": None,
                    "use_pad_when_db": len(test_imgs) > 1,
                    "masks": None,
                    "boxes_list": None,
                    "ab_tau": 0.5,
                    "requery": None,
                    "subset": subset,
                    "sample_id": (d.get("id") or d.get("origin_path") or r["image"]) + f"|ref{args.ref_mode}",
                    "conv_template": tmpl,
                    "main_text": q,
                }
                try:
                    state2, out2 = worker.single_qa(inputs)
                    lad2 = m.last_ab_decision or {}
                    letter2 = str(lad2.get("pred_letter") or out2 or "A").strip().upper()
                    p_a2 = lad2.get("p_A")
                    r["p_A2"] = float(p_a2) if p_a2 is not None else float("nan")
                except Exception as exc:  # never let one sample kill the run
                    print(f"[ref-compare] pass2 failed for {r['id']}: {exc!r}; keep pass1", file=sys.stderr)
                    letter2 = letter1
                    r["p_A2"] = float("nan")
                final_letter = letter2
                r["refs"] = refs_used
        r["final_letter"] = final_letter
        r["final_source"] = final_source

        if trigger:
            n_triggered += 1
            if not pass1_right and gt is not None and ((gt == 1 and final_letter == "A") or (gt == 0 and final_letter == "B")):
                n_corrected += 1
            if pass1_right and gt is not None and ((gt == 1 and final_letter == "B") or (gt == 0 and final_letter == "A")):
                n_newwrong += 1
            if not pass1_right and gt is not None and ((gt == 1 and final_letter == "B") or (gt == 0 and final_letter == "A")):
                n_stillwrong += 1

            # bucket detail
            if gt == 0 and letter1 == "A":
                if final_letter == "B":
                    n_fp_fixed += 1
                else:
                    n_good_broken += 0  # remains FP
            elif gt == 1 and letter1 == "B":
                if final_letter == "A":
                    n_fn_fixed += 1
            elif gt == 1 and letter1 == "A":
                if final_letter == "A":
                    n_def_kept += 1
            elif gt == 0 and letter1 == "B":
                if final_letter == "B":
                    n_good_kept += 1
                else:
                    n_good_broken += 1

        # build output entry compatible with collect_acc.py
        entry = {
            "id": r["id"],
            "subset": subset,
            "origin_path": r["origin_path"],
            "image": r["image"],
            "gt": gt,
            "musc_scores": r["musc_scores"],
            "expert_verdict": r["expert_verdict"],
            "trigger": r["trigger"],
            "band": r["band"],
            "disagree": r["disagree"],
            "pass1_letter": letter1,
            "p_A1": r["p_A1"],
            "refs": refs_used,
            "final_letter": final_letter,
            "final_source": final_source,
            "conversations": [
                {"from": "human", "value": human_text},
                {"from": "gpt", "value": final_letter},
            ],
        }
        answers.append(entry)

    answer_path = args.answer_file  # relative to CWD (consistent across versions)
    ans_dir = os.path.dirname(os.path.abspath(answer_path))
    if ans_dir:
        os.makedirs(ans_dir, exist_ok=True)
    with open(answer_path, "w", encoding="utf-8") as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)

    # ---------- summary ----------
    n = len(answers)
    if n:
        acc1 = sum(1 for r in pass1.values()
                   if r["gt"] is not None and ((r["gt"] == 1 and r["letter1"] == "A") or (r["gt"] == 0 and r["letter1"] == "B"))) / n
        accf = sum(1 for a in answers
                   if a["gt"] is not None and ((a["gt"] == 1 and a["final_letter"] == "A") or (a["gt"] == 0 and a["final_letter"] == "B"))) / n
        # TNR / recall on final
        tp = fp = tn = fn = 0
        for a in answers:
            g = a["gt"]; p = a["final_letter"]
            if g == 1 and p == "A": tp += 1
            elif g == 0 and p == "A": fp += 1
            elif g == 0 and p == "B": tn += 1
            elif g == 1 and p == "B": fn += 1
        tnr = tn / (tn + fp) if (tn + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")

        print("\n=== ref-compare summary ===")
        print(f"mode={args.ref_mode} trigger={args.trigger} ref_k={args.ref_k} seed={args.seed}")
        print(f"n={n}   pass1_acc={acc1:.4f}   final_acc={accf:.4f}   TNR={tnr:.4f}   recall={rec:.4f}")
        print(f"triggered={n_triggered}  corrected(pass1 wrong->right)={n_corrected}  "
              f"broken(pass1 right->wrong)={n_newwrong}  still_wrong={n_stillwrong}")
        print(f"FP_halluc fixed={n_fp_fixed}   FN_expert fixed={n_fn_fixed}   "
              f"true defect kept={n_def_kept}   correct good kept={n_good_kept}   correct good broken={n_good_broken}")
        print(f"wrote {answer_path} ({len(answers)} entries)")


if __name__ == "__main__":
    main()
