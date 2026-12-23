@echo off
setlocal
set "OPENCV_BIN=C:\opencv\opencv\build\x64\vc16\bin"
set "VIDEO=%~1"
if not defined VIDEO set "VIDEO=%~dp0..\data\samples_data_vtest.avi"
set "PATH=%OPENCV_BIN%;%PATH%"
"%~dp0opencv_peopledetect.exe" -v="%VIDEO%" %~2
