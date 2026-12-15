#! /bin/bash
# Reference-comparison experiment wrapper (two-pass: pass-1 first answer +
# reference-anchored comparative re-examination on triggered samples).
#
# Usage (run from Triad-main/):
#   bash scripts/eval_refcompare.sh <model_path> <model_name> <gpu> <dataset> \
#        <expert> <text_src> <subset> <ref_mode> [ref_k] [trigger] \
#        [band_lo] [band_hi] [expert_thr_from_gt] [good_conf] [seed]
#
#   ref_mode : none | readd | refs_orig | compare
#              none      = pass-1 only (baseline C0)
#              readd     = re-ask original question, no references (control C1)
#              refs_orig = show K normal references but ask original Q (control C2)
#              compare   = show K normal references + comparative Q (treatment T)
#   ref_k    : number of normal references (ignored for none/readd)
#   trigger  : band | disagree | both   (ignored for none)
#   expert_thr_from_gt : 1 = compute expert threshold via Youden on gt (default)
#                        0 = no expert threshold (band trigger only)
#
# Examples (C0..T):
#   bash scripts/eval_refcompare.sh $MODEL $NAME 0 mvtec _musc config:v0 all none 0 band
#   bash scripts/eval_refcompare.sh $MODEL $NAME 0 mvtec _musc config:v0 all readd 0 band
#   bash scripts/eval_refcompare.sh $MODEL $NAME 0 mvtec _musc config:v0 all refs_orig 4 band
#   bash scripts/eval_refcompare.sh $MODEL $NAME 0 mvtec _musc config:v0 all compare 4 disagree

model_path=$1
model_name=$2
gpu=$3
dataset=$4
expert=$5
text_src=$6
subset=$7
ref_mode=$8
ref_k=${9:-4}
trigger=${10:-band}
band_lo=${11:-0.4}
band_hi=${12:-0.7}
expert_thr_from_gt=${13:-1}
good_conf=${14:-0.2}
seed=${15:-0}

export CUDA_VISIBLE_DEVICES=$gpu
if [[ $CUDA_VISIBLE_DEVICES == '' ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi

# common file convention (same layout as eval_triad_0shot_*.sh)
d_path=./evaluation/$dataset
word_on=$subset
model_p=results/$model_name

# `none` mode does not use references / trigger; force a legal trigger value.
if [[ "$ref_mode" == "none" ]]; then
    ref_k=0
    trigger="band"
fi

decode_tag="_rm${ref_mode}_rk${ref_k}_trg${trigger}"
ans_path=$model_p/ans_${dataset}_${word_on}_0shot_randomroi${expert}_${text_src#config:}${decode_tag}.json
csv_path=$model_path/result_${dataset}_${expert}_${ref_mode}_${ref_k}_${trigger}.csv

mkdir -p "$model_p"

echo "refcompare $model_name dataset=$dataset subset=$subset GPU=$gpu"
echo "  mode=$ref_mode ref_k=$ref_k trigger=$trigger text_src=$text_src"
echo "  -> ans: $d_path/$ans_path"
echo "  -> csv: $csv_path"

ET_FLAG=""
if [[ "$expert_thr_from_gt" == "1" ]]; then
    ET_FLAG="--expert-thr-from-gt"
fi

python llava_eval/eval_ref_compare.py \
    --model-path "$model_path" \
    --ds "$dataset" \
    --data_path "$d_path" \
    --text_src "$text_src" \
    --subset "$subset" \
    --from "question${expert}.jsonl" \
    --to "$ans_path" \
    --ref-mode "$ref_mode" \
    --ref-k "$ref_k" \
    --trigger "$trigger" \
    --band-lo "$band_lo" \
    --band-hi "$band_hi" \
    $ET_FLAG \
    --good-conf "$good_conf" \
    --seed "$seed"

python llava_eval/collect_acc.py "$d_path/$ans_path" > "$csv_path"
echo "wrote $csv_path"
