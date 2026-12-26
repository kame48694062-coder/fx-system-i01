@echo off
rem I-01 hourly run (dry run, no orders). Called by Windows Task Scheduler every hour at minute 00.
rem Steps and settings: docs/spec_run_live.md
cd /d "%~dp0..\.."
set PYTHONPATH=src
set PYTHONUTF8=1
if not exist logs\live mkdir logs\live
echo ---- %DATE% %TIME% >> logs\live\run_live.log
python -m fxsys.execution.run_live >> logs\live\run_live.log 2>&1
echo exit %ERRORLEVEL% >> logs\live\run_live.log
