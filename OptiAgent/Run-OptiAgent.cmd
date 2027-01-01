@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if "%~1"=="" (
  python -B -m optiagent demo --trace
) else (
  python -B -m optiagent solve "%~f1" --trace --budget 128
)
set "status=%errorlevel%"
popd
if /I not "%OPTIAGENT_NO_PAUSE%"=="1" pause
exit /b %status%
