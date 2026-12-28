@echo off
setlocal enabledelayedexpansion

if "%SCHEDULER_PORT%"=="" set SCHEDULER_PORT=8080
set "DASHBOARD_URL=http://localhost:%SCHEDULER_PORT%"
set "HEALTH_URL=%DASHBOARD_URL%/api/health"

echo ====================================================================
echo  IoV-MEC Safe ^& Carbon-Aware DRL Kaynak Zamanlama Platformu
echo ====================================================================

set "DOCKER_BIN=docker"
where docker >nul 2>&1
if errorlevel 1 (
    if exist "C:\Program Files\Docker\Docker\resources\bin\docker.exe" (
        set "DOCKER_BIN=C:\Program Files\Docker\Docker\resources\bin\docker.exe"
    ) else (
        goto :LOCAL_MODE
    )
)

"%DOCKER_BIN%" info >nul 2>&1
if errorlevel 1 (
    echo [UYARI] Docker kurulu ancak Docker Engine calismiyor. Yerel Python moduna geciliyor...
    goto :LOCAL_MODE
)

echo [DOCKER] 7 konteynerli kume derleniyor ve baslatiliyor (Port: %SCHEDULER_PORT%)...
"%DOCKER_BIN%" compose up --build -d
if errorlevel 1 (
    echo [HATA] Docker Compose baslatilamadi.
    exit /b 1
)

echo [BEKLENIYOR] Scheduler saglik kontrolu (%HEALTH_URL%)...
set /a TRIES=0
:WAIT_LOOP
set /a TRIES+=1
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%HEALTH_URL%' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 goto :READY
if %TRIES% GEQ 30 (
    echo [UYARI] Saglik kontrolu zaman asimina ugradi; yine de arayuz aciliyor.
    goto :READY
)
timeout /t 2 /nobreak >nul
goto :WAIT_LOOP

:READY
echo.
echo [HAZIR] Web Dashboard aciliyor: %DASHBOARD_URL%
start "" "%DASHBOARD_URL%"
echo.
echo Kumeyi durdurmak icin : docker compose down
echo Canli loglar icin     : docker compose logs -f scheduler
echo ====================================================================
exit /b 0

:LOCAL_MODE
echo [YEREL MOD] Docker bulunamadi/kapali. 6 mikroservis Python ile baslatiliyor...
echo [BILGI] Web Dashboard: %DASHBOARD_URL%
start "" /b cmd /c "timeout /t 4 /nobreak >nul && start "" "%DASHBOARD_URL%""
python -m cluster.run_local_cluster
endlocal
