@echo off
REM Publish HP HD Camera to MediaMTX.
REM Run from CMD (not PowerShell line-by-line). Or double-click this file.

set FFMPEG=D:\uni notes\ffmpeg-8.1.1-essentials_build\ffmpeg-8.1.1-essentials_build\bin\ffmpeg.exe
set CAMERA=Integrated Camera
set RTSP_URL=rtsp://127.0.0.1:8554/live

REM List cameras if name is wrong:
REM "%FFMPEG%" -list_devices true -f dshow -i dummy

"%FFMPEG%" -f dshow -rtbufsize 100M -thread_queue_size 512 -video_size 640x480 -framerate 15 -i video="%CAMERA%" -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 -b:v 1500k -maxrate 1500k -bufsize 3000k -f rtsp -rtsp_transport tcp "%RTSP_URL%"

pause
