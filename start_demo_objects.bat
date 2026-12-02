@echo off
rem Same demo as start_demo.bat, plus the "every object" scan (YOLOE, display only - alerts are unchanged).
rem 960 px finds smaller objects; ~1 s per scan on this CPU, boxes refresh about once a second, people tracking slows.
set PG_ITEMS=1
set PG_ITEMS_IMGSZ=960
set PG_ITEMS_SHOW=all
call "%~dp0start_demo.bat"
