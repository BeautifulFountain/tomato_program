@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
for %%S in (prep.py split.py preprocess.py) do (
 "%PY%" %%S || exit /b 1
)
