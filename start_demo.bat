@echo off
rem PharmaGuard local demo (CPU, this PC only): camera server (HTTPS for iPhone) + dashboard, then prints the links.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

rem Optional "every object" scan (YOLOE, display only - alerts unchanged). Slower: ~1 s per scan, people tracking
rem roughly halves. Ask (default No after 8 s), or pass "objects" to skip the question: start_demo.bat objects
if /i "%~1"=="objects" set PG_ITEMS=1
if not defined PG_ITEMS (
  choice /c NY /t 8 /d N /m "Show EVERY object (bottles, boxes, phones...)? Slower. N = fast"
  if errorlevel 2 (set PG_ITEMS=1) else (set PG_ITEMS=0)
)
if "%PG_ITEMS%"=="1" (
  if not defined PG_ITEMS_IMGSZ set PG_ITEMS_IMGSZ=960
  if not defined PG_ITEMS_SHOW set PG_ITEMS_SHOW=all
  echo Every-object scan: ON ^(slower^)
) else (
  echo Every-object scan: off ^(fastest^)
)

rem Fastest CPU settings (these are also the code defaults; set here so they never drift).
set PG_MAX_IN_FLIGHT=1
set PG_CAM=phone1

set CAMPY=%~dp0pharmguard-camera\server\.venv\Scripts\python.exe
if not exist "%CAMPY%" (echo Camera venv missing: %CAMPY% & pause & exit /b 1)
if not exist "%~dp0pharmguard-camera\server\certs\cert.pem" echo WARNING: no certs\cert.pem - iPhone needs HTTPS (see pharmguard-camera\README.md)

echo Starting camera server (window "PG camera server") ...
start "PG camera server" /min /d "%~dp0pharmguard-camera\server" cmd /k ""%CAMPY%" main.py"
echo Starting dashboard (window "PG dashboard") ...
start "PG dashboard" /min /d "%~dp0" cmd /k "python main.py --local --port 7860 --config configs/demo_shelf.yaml"

echo Waiting for both servers (model load takes ~20-40 s on CPU) ...
:wait
ping -n 4 127.0.0.1 >nul
curl -sk -o nul https://127.0.0.1:8443/api/cameras || goto wait
curl -s -o nul http://127.0.0.1:7860/ || goto wait

"%CAMPY%" -c "import socket,qrcode;s=socket.socket(2,2);s.connect(('10.255.255.255',1));ip=s.getsockname()[0];u='https://%%s:8443/?cam=phone1&start=1'%%ip;print();print('='*64);print(' iPhone link:   '+u);print(' Laptop monitor: http://127.0.0.1:8000/monitor');print(' Zone editor:    http://127.0.0.1:8000/zones/phone1');print(' Dashboard:      http://127.0.0.1:7860   (Phone cameras tab; click the page once to unlock sound)');print(' iPhone CA (once): http://%%s:8000/ca.crt  in Safari'%%ip);print('='*64);qrcode.make(u,box_size=14,border=3).save(r'%TEMP%\pharmguard_iphone_qr.png')"
start "" http://127.0.0.1:8000/monitor
start "" "%TEMP%\pharmguard_iphone_qr.png"
echo.
echo THE QR TO SCAN is the picture that just opened. Scan it with the iPhone camera.
echo Keep this window and the two minimized PG windows open. Close the PG windows to stop.
pause
