@echo off
REM Runs the 5 configurations (5 folds each) one after another. Logs go to logs_*.txt.
REM Requires: pip install torch torchvision timm pandas pillow scikit-learn scipy
cd /d "%~dp0"
python train.py r0_baseline --aug flip > logs_r0.txt 2>&1
python train.py r1_aug --aug capsule > logs_r1.txt 2>&1
python train.py r2_aug_mtl --aug capsule --mtl 1 > logs_r2.txt 2>&1
python train.py r3_aug_mtl_attn --aug capsule --mtl 1 --attn 1 > logs_r3.txt 2>&1
python train.py r4_full_320 --aug capsule --mtl 1 --attn 1 --res 320 > logs_r4.txt 2>&1
python analyze.py > results.txt 2>&1
