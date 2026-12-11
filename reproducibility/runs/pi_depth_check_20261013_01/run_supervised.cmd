@echo off
rem Runs run_check.py until it prints ALL DONE; restarts it if the process dies (finished runs are skipped).
cd /d "%~dp0..\..\.."
set PYTHONPATH=src
set N=0
:loop
set /a N+=1
echo %date% %time% attempt %N% >> reproducibility\runs\pi_depth_check_20261013_01\supervise.log
python reproducibility\runs\pi_depth_check_20261013_01\run_check.py >> reproducibility\runs\pi_depth_check_20261013_01\run.log 2>&1
findstr /c:"ALL DONE" reproducibility\runs\pi_depth_check_20261013_01\run.log >nul && goto done
if %N% GEQ 12 goto done
timeout /t 20 /nobreak >nul
goto loop
:done
echo %date% %time% supervisor end after %N% attempts >> reproducibility\runs\pi_depth_check_20261013_01\supervise.log
