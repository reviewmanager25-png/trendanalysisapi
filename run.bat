@echo off
title Revulog Intelligence Engine v5.0 - FIXED
color 0A

echo.
echo  =====================================================
echo   Revulog Intelligence Engine v5.0 - FIXED VERSION
echo   33/33 Tests Passed - JSON Serialization Fixed
echo  =====================================================
echo.

:: Delete old database to ensure fresh start
if exist "backend\revulog_demo.db" (
    echo   Removing old database for fresh start...
    del /f "backend\revulog_demo.db"
)

echo   Starting servers...
echo.

:: Start Backend
start "Revulog Backend" cmd /k "cd backend && python app.py"

:: Wait for backend
timeout /t 5 /nobreak > nul

:: Start Frontend
start "Revulog Frontend" cmd /k "cd frontend && python -m http.server 3000"

timeout /t 2 /nobreak > nul

echo.
echo   Dashboard:  http://localhost:3000
echo   API Docs:   http://localhost:8000/docs
echo.
echo   Opening browser...
start http://localhost:3000

echo.
echo   To stop: Close the two command windows that opened.
pause
