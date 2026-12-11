@echo off
cd /d "%~dp0..\..\.."
python reproducibility\runs\mgcv3_pi13_20261013_01\supervise.py >> reproducibility\runs\mgcv3_pi13_20261013_01\supervise_stdout.log 2>&1
