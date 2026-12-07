@echo off
REM Resume after planned pause at 03:02 IST 24 Nov. p1 is complete (all 5 folds; summary.json merged from summary_folds123.json + summary_folds45.json).
REM p2 was stopped in fold 1 (epoch 10 of 30, nothing saved; log kept as logs_p2_aborted_fold1_ep10.txt), so p2 restarts from fold 1.
cd /d "%~dp0"
python train.py p2_kc_full_e30_s1 --aug capsule --mtl 1 --attn 1 --epochs 30 --init kc --ema 0.998 --seed 1 > logs_p2.txt 2>&1
python train.py p3_kc_full_e30_s2 --aug capsule --mtl 1 --attn 1 --epochs 30 --init kc --ema 0.998 --seed 2 > logs_p3.txt 2>&1
python train.py p0_imnet_full_e30_s0 --aug capsule --mtl 1 --attn 1 --epochs 30 --init imagenet --ema 0.998 --seed 0 > logs_p0.txt 2>&1
python push_stats.py > results_push.txt 2>&1
