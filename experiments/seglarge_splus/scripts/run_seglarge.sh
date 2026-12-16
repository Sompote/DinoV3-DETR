#!/bin/bash
# COCO training of DinoV3DETRSegLarge + ViT-S+ (dinov3_windowed_splus). Run inside tmux on the held card.
# Usage: bash run_seglarge.sh <out_subdir> <epochs> <batch> <accum> [extra train_seglarge.py args]
# Re-running with the same out_subdir resumes from last.ckpt. Does NOT release the card.
P=/scratch/sompote.you/dinov3detr
OUT=$1; EPOCHS=$2; BATCH=$3; ACCUM=$4; shift 4
LOG=$P/logs/seglarge/$OUT.log
echo "=== $(date -Is) start out=$OUT epochs=$EPOCHS batch=$BATCH accum=$ACCUM extra=$* ===" | tee -a $LOG
labrun bash -c "source $P/env.sh && cd $P && exec $P/venv/bin/python $P/configs/train_seglarge.py \
  --data $P/data/coco2017 --out $P/ckpt/seglarge_splus/$OUT --epochs $EPOCHS --batch $BATCH --accum $ACCUM $*" 2>&1 | tee -a $LOG
RC=${PIPESTATUS[0]}
echo "=== $(date -Is) exit code $RC (card NOT released) ===" | tee -a $LOG
