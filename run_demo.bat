@echo off
python -m pip install -e .
if errorlevel 1 exit /b 1
msf-train --config configs/demo.yaml
