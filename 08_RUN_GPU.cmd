@echo off
setlocal
pushd "%~dp0"
if not exist ".venv-gpu\Scripts\python.exe" goto setup
".venv-gpu\Scripts\python.exe" "gpu\check_gpu.py"
if errorlevel 1 goto failed
".venv-gpu\Scripts\python.exe" -m model.explore65 --device cuda
if errorlevel 1 goto failed
".venv-gpu\Scripts\python.exe" "gpu\status.py" --save
if errorlevel 1 goto failed
".venv-gpu\Scripts\python.exe" -m model.residual_study --device cuda
if errorlevel 1 goto failed
".venv-gpu\Scripts\python.exe" "gpu\status.py" --save
if errorlevel 1 goto failed
echo Both experiments finished. Read runs\RUN_FOLDER\CHAT_STATUS.md.
goto success
:setup
echo Run 07_SETUP_GPU.cmd first.
goto failed
:failed
set "result=1"
goto finish
:success
set "result=0"
:finish
if /I not "%~1"=="--no-pause" pause
popd
endlocal & exit /b %result%
