@echo off
rem Runs a plan saved with "Save plan..." in Complete_Test_Gui.py on this PC's NVIDIA GPU, from wherever this
rem clone sits (e.g. a USB stick), via scripts\complete_test_run.py:
rem     scripts\run_on_gpu.cmd plans\plan_modified.json [--out DIR] [--room]
rem Results go to artifacts\complete_test\ in this clone; open them with "Open results..." in the GUI.
rem First run on a PC needs internet: Python, the packages and CUDA torch (~3 GB) go to this PC's own disk
rem (%LOCALAPPDATA%\dad-gpu-venv), not to the stick. torch 2.14.1+cu130 runs on RTX 50xx (Blackwell).
setlocal
cd /d "%~dp0.."
set "UV=%CD%\tools\uv.exe"
if not exist "%UV%" set "UV=uv"
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\dad-gpu-venv"

if not exist "%UV_PROJECT_ENVIRONMENT%\cuda.ok" (
    echo Setting up Python and CUDA torch on this PC, first run only...
    "%UV%" sync --frozen --no-install-package torch || exit /b 1
    "%UV%" pip install --python "%UV_PROJECT_ENVIRONMENT%" "torch==2.14.1+cu130" --extra-index-url https://download.pytorch.org/whl/cu130 || exit /b 1
    echo ok> "%UV_PROJECT_ENVIRONMENT%\cuda.ok"
)

"%UV%" run --no-sync python -c "import sys, torch; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found (NVIDIA driver missing or too old for CUDA 13.0)'); sys.exit(0 if ok else 1)" || exit /b 1
if not defined DAD_SCRIPT set "DAD_SCRIPT=scripts\complete_test_run.py"
"%UV%" run --no-sync python %DAD_SCRIPT% %*
