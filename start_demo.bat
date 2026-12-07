@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
if defined CONDA_PREFIX goto run
if defined VIRTUAL_ENV goto run
where conda >nul 2>nul
if not errorlevel 1 call conda activate researchagent

:run
python -m research.deep.workbench_demo --preload --port 8768 --open-browser %*
set "RESEARCHAGENT_EXIT=%ERRORLEVEL%"
if not "%RESEARCHAGENT_EXIT%"=="0" (
  echo [ResearchAgent] Startup failed. Check the message above and docs\windows.md.
  pause
)
exit /b %RESEARCHAGENT_EXIT%
