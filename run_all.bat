@echo off
rem Regenerate every result, plot-data file and figure, then check every number of the article.
rem   run_all.bat C:\path\to\supplementary_min   all stages (needs the supplementary archive)
rem   run_all.bat                                stages 2 and 3 only (no supplement needed)
rem Set PYTHON to choose the interpreter (default: python).
setlocal
cd /d "%~dp0"
if "%PYTHON%"=="" set PYTHON=python
if "%~1"=="" (
  "%PYTHON%" analysis\scripts\run_all.py --stage2
) else (
  "%PYTHON%" analysis\scripts\run_all.py --supp "%~1"
)
if errorlevel 1 exit /b 1
"%PYTHON%" analysis\scripts\verify_article_numbers.py analysis\results
exit /b %errorlevel%
