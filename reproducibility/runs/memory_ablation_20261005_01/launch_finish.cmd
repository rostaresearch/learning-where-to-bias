@echo off
cd /d "%~dp0"
python memory_ablation.py --seeds 12 --workers 1 >> run.log 2>> run.err
