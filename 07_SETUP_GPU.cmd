@echo off
setlocal
pushd "%~dp0"
if exist ".venv-gpu\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 goto pythonPath
py -3.12 -m venv ".venv-gpu"
if not errorlevel 1 goto install
:pythonPath
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv ".venv-gpu"
    if not errorlevel 1 goto install
)
python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))"
if errorlevel 1 goto noPython
python -m venv ".venv-gpu"
if errorlevel 1 goto failed
:install
".venv-gpu\Scripts\python.exe" "gpu\setup.py"
if errorlevel 1 goto failed
echo Setup and a real GPU training step passed.
goto success
:noPython
echo Install 64-bit Python 3.12 for Windows, then run this file again.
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
