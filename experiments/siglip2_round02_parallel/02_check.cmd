@echo off
cd /d "%~dp0"
docker compose -f docker-compose.train.yml build
if errorlevel 1 exit /b 1
docker compose -f docker-compose.train.yml run --rm -e CHECK_ONLY=1 siglip2-round02-parallel
pause
