@echo off
setlocal
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
set "SPS_PYTHON=runtime\python\python.exe"
if not exist "%SPS_PYTHON%" set "SPS_PYTHON=.venv\Scripts\python.exe"
if not exist "%SPS_PYTHON%" (
  echo Python runtime missing. Extract the entire offline archive or follow the source setup guide.
  popd
  if "%~1"=="" pause
  exit /b 1
)
"%SPS_PYTHON%" -I -B -X utf8 scripts\member_c_handoff.py %*
set "SPS_EXIT=%ERRORLEVEL%"
popd
if "%~1"=="" pause
exit /b %SPS_EXIT%
