@echo off
cd /d "%~dp0"
docker compose -f docker-compose.train.yml build --no-cache
pause
