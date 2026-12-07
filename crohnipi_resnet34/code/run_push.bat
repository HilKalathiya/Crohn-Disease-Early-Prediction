@echo off
REM Push-for-accuracy queue (ResNet-34 only). Stage 1: Kvasir-Capsule pre-training; Stage 2: 3 seeds of the final recipe; ablation without Stage 1.
cd /d "%~dp0"
python pretrain_kc.py --epochs 8 > logs_kc.txt 2>&1
python train.py p1_kc_full_e30_s0 --aug capsule --mtl 1 --attn 1 --epochs 30 --init kc --ema 0.998 --seed 0 > logs_p1.txt 2>&1
python train.py p2_kc_full_e30_s1 --aug capsule --mtl 1 --attn 1 --epochs 30 --init kc --ema 0.998 --seed 1 > logs_p2.txt 2>&1
python train.py p3_kc_full_e30_s2 --aug capsule --mtl 1 --attn 1 --epochs 30 --init kc --ema 0.998 --seed 2 > logs_p3.txt 2>&1
python train.py p0_imnet_full_e30_s0 --aug capsule --mtl 1 --attn 1 --epochs 30 --init imagenet --ema 0.998 --seed 0 > logs_p0.txt 2>&1
python push_stats.py > results_push.txt 2>&1
