@echo off
echo ============================================================
echo  VyapaarNXT - Launch Both Applications
echo ============================================================
echo.
echo Starting Inventory Management System on http://localhost:5000
echo Starting ML Dynamic Pricing System on http://localhost:8501
echo.

REM --- Launch Inventory Management (Flask, port 5000) ---
start "Inventory Management - Port 5000" cmd /k "cd /d "%~dp0Inventory_management-main\Inventory_management-main" && echo Inventory Management System && echo Access at: http://localhost:5000 && echo. && python run.py"

REM --- Launch ML Dynamic Pricing (Streamlit, port 8501) ---
start "Dynamic Pricing ML - Port 8501" cmd /k "cd /d "%~dp0ml-business-decision-support-system-main\ml-business-decision-support-system-main\Dynamic_Pricing_ML" && echo VyapaarNXT Dynamic Pricing ML && echo Access at: http://localhost:8501 && echo. && streamlit run app.py --server.port 8501"

echo.
echo Both applications are starting in separate windows.
echo.
echo  Dynamic Pricing (ML):   http://localhost:8501
echo  Inventory Management:   http://localhost:5000
echo.
echo Navigation from Dynamic Pricing to Inventory Management:
echo   Click "Inventory Management" in the navbar.
echo.
pause
