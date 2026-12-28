@echo off
cd /d "%~dp0"
echo Only continue if every image is confirmed smoke and has no drawn annotation boxes or text.
set /p confirmed=Type YES to confirm: 
if /I not "%confirmed%"=="YES" exit /b 1
python prepare_round02.py split --confirm-smoke-only-raw
pause
