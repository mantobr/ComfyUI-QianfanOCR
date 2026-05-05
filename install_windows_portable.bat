@echo off
setlocal
cd /d %~dp0

REM Try common ComfyUI portable layout: ComfyUI_windows_portable\python_embeded\python.exe
set PYTHON_EXE=..\..\python_embeded\python.exe
if exist "%PYTHON_EXE%" goto install

REM Try if this node is under ComfyUI\custom_nodes and python_embeded is one level above ComfyUI
set PYTHON_EXE=..\..\..\python_embeded\python.exe
if exist "%PYTHON_EXE%" goto install

REM Fallback to system python
set PYTHON_EXE=python

:install
"%PYTHON_EXE%" -m pip install --upgrade pip
"%PYTHON_EXE%" -m pip install -r requirements.txt

echo.
echo Done. Restart ComfyUI.
pause
