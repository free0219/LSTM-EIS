@echo off
setlocal

if defined TF_PYTHON (
    set "PYTHON_CMD=%TF_PYTHON%"
) else (
    set "PYTHON_CMD=python"
)

%PYTHON_CMD% -c "import tensorflow" >nul 2>nul
if errorlevel 1 (
    echo ERROR: TensorFlow is not available in the selected Python interpreter.
    echo Set TF_PYTHON to a Python executable with TensorFlow installed.
    exit /b 1
)

echo Using Python: %PYTHON_CMD%
%PYTHON_CMD% "%~dp0codex_run_dataset.py" %*
exit /b %ERRORLEVEL%
