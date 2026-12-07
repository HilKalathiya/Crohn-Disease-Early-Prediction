@echo off
cd /d "%~dp0"
:wait
if not exist results.txt (timeout /t 120 /nobreak >nul & goto wait)
python train.py x1_aug_e30 --aug capsule --epochs 30 > logs_x1.txt 2>&1
python train.py x2_baseline_seed1 --aug flip --seed 1 > logs_x2.txt 2>&1
python train.py x3_aug_mtl_attn_seed1 --aug capsule --mtl 1 --attn 1 --seed 1 > logs_x3.txt 2>&1
python train.py x4_baseline_320 --aug flip --res 320 > logs_x4.txt 2>&1
python analyze.py > results_all.txt 2>&1
