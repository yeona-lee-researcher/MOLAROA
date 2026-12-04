@echo off
setlocal
pushd "%~dp0"
set "result=1"
if not exist ".venv-gpu\Scripts\python.exe" goto missing
".venv-gpu\Scripts\python.exe" "gpu\check_gpu.py"
if errorlevel 1 goto done
".venv-gpu\Scripts\python.exe" "gpu\tabm_night.py" --device cuda
set "result=%errorlevel%"
goto done
:missing
echo Run 07_SETUP_GPU.cmd first.
:done
if /I not "%~1"=="--no-pause" pause
popd
endlocal & exit /b %result%
