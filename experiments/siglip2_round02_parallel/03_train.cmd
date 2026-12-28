@echo off
cd /d "%~dp0"
docker compose -f docker-compose.train.yml run --rm siglip2-round02-parallel
pause
