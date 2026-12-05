@echo off
setlocal
cd /d "%~dp0"
set PYTHON_EXE=.venv\Scripts\python.exe
if not exist "%PYTHON_EXE%" (
  echo [ERROR] Active .venv not found at %PYTHON_EXE%.
  exit /b 1
)
"%PYTHON_EXE%" -m core.runtime
start "CHIMERA Process B (FlyGym Main Thread)" "%PYTHON_EXE%" bricks\brick6_neuromechfly\process_b_runner.py --ticks 3000
echo Starting CHIMERA Process A Mission Control on http://127.0.0.1:8765 ...
"%PYTHON_EXE%" -m uvicorn ui.server:app --host 127.0.0.1 --port 8765
