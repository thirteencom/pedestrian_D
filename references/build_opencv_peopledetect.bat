@echo off
setlocal
set "VSROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
set "OPENCV_ROOT=C:\opencv\opencv\build"
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
cl /nologo /EHsc /std:c++14 /O2 /MD /I"%OPENCV_ROOT%\include" "%~dp0opencv_peopledetect.cpp" /link /LIBPATH:"%OPENCV_ROOT%\x64\vc16\lib" opencv_world4120.lib /OUT:"%~dp0opencv_peopledetect.exe"
if errorlevel 1 exit /b %errorlevel%
echo Built: %~dp0opencv_peopledetect.exe
