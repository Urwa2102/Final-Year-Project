# Publish HP HD Camera to MediaMTX (PowerShell version)
# Run:  cd D:\pyhtonscripts
#       .\publish_camera.ps1

$FFMPEG = "D:\Downloads\ffmpeg-2026-06-08-git-6028720d70-essentials_build\ffmpeg-2026-06-08-git-6028720d70-essentials_build\bin\ffmpeg.exe"
$CAMERA = "HP HD Camera"
$RTSP_URL = "rtsp://127.0.0.1:8554/live"

# List cameras if name is wrong:
# & $FFMPEG -list_devices true -f dshow -i dummy

& $FFMPEG `
  -f dshow `
  -rtbufsize 100M `
  -thread_queue_size 512 `
  -video_size 640x480 `
  -framerate 15 `
  -i video="$CAMERA" `
  -c:v libx264 `
  -preset ultrafast `
  -tune zerolatency `
  -pix_fmt yuv420p `
  -g 15 `
  -b:v 1500k `
  -maxrate 1500k `
  -bufsize 3000k `
  -f rtsp `
  -rtsp_transport tcp `
  $RTSP_URL
