@echo off
setlocal
pushd "%~dp0"
set "result=1"
if not exist ".venv-gpu\Scripts\python.exe" goto missing
".venv-gpu\Scripts\python.exe" "gpu\research.py" --device cuda
if errorlevel 1 goto done
".venv-gpu\Scripts\python.exe" "gpu\explore_more.py" --device cuda
if errorlevel 1 goto done
".venv-gpu\Scripts\python.exe" "gpu\next_hypothesis.py" --device cuda
set "result=%errorlevel%"
goto done
:missing
echo Run 07_SETUP_GPU.cmd first.
:done
if /I not "%~1"=="--no-pause" pause
popd
endlocal & exit /b %result%
