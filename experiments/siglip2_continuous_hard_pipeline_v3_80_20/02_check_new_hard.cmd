@echo off
cd /d "%~dp0"
docker compose -f docker-compose.train.yml run --rm -e CHECK_ONLY=1 siglip2-continuous-hard
pause
