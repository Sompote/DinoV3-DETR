#!/bin/bash
# Round-3 training run (2026-12-12), 512 px. Never calls lab-release.
# Variant V0+rf64+cudnn (0.916 ms/img measured, batch 32 fp16 eager, cuDNN depthwise; Seg-S 0.767 with the same).
# 12 epochs from the fine-tune best EMA; lr 1e-4 (head) / 1.5e-4 (encoder, layer-decayed); 1 warmup epoch; cosine to
# 0.05x; batch 8 x 2; EMA 0.993 + parallel EMA 0.99912; crop fix (#1792 behaviour, torchvision backend); matcher point
# ratio 8. Scored: pycocotools on EMA 0.993, EMA 0.99912 and raw weights; recall diagnostic; latency.
P=/scratch/sompote.you/dinov3detr; L=$P/logs/r3
FT=$P/ckpt/coco_seg_small_ft/checkpoint_best_ema.pth
V=b1+sta+detail+rf64+tapln5+g2581+fastrope+cudnn
N=r3_full; O=$P/ckpt/$N
step() { local n=$1; shift; echo "=== $(date -Is) START $n" | tee -a $L/pipeline.log
  labrun bash -c "source $P/env.sh && cd $P/configs && exec $P/venv/bin/python $*" > $L/$n.log 2>&1
  echo "=== $(date -Is) END $n rc=$?" | tee -a $L/pipeline.log; }
step train_$N train_ab5.py --variant $V --out $O --data $P/data/coco2017 --init-weights $FT --epochs 12 --batch 8 --accum 2 \
  --workers 16 --lr 1e-4 --lr-encoder 1.5e-4 --lr-scheduler cosine --min-factor 0.05 --warmup-epochs 1 --ckpt-interval 2 \
  --resolution 512 --matcher-ratio 8 --ema-long-decay 0.99912
if [ ! -f $O/last_ema.pth ]; then echo "=== $(date -Is) $N produced no last_ema.pth: stopping" | tee -a $L/pipeline.log; exit 1; fi
step raw_$N extract_raw.py $O/last.ckpt $O/last_raw.pth
for W in last_ema last_ema_long last_raw; do
  [ -f $O/$W.pth ] && step eval_${N}_$W pcoco_eval5.py --kind ours --weights $O/$W.pth --tag ${N}_$W --variant $V --res 512 --device cuda
done
step diag_$N recall_diag5.py --kind ours --tag $N --weights $O/last_ema.pth --variant $V --res 512
step lat_${N}_cudnn latency5.py --kind ours --res 512 --variant $V --weights $O/last_ema.pth --bs 32 --warmup 20 --runs 200
step lat_${N}_default latency5.py --kind ours --res 512 --variant ${V%+cudnn} --weights $O/last_ema.pth --bs 32 --warmup 20 --runs 200
step lat_rf_cudnn_final latency5.py --kind rf --variant cudnn --bs 32 --warmup 20 --runs 200
echo "=== $(date -Is) R3 TRAIN DONE (card NOT released)" | tee -a $L/pipeline.log
