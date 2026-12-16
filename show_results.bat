@echo off
REM In bang so lieu tu ket qua co san trong results\
cd /d %~dp0
python analyze.py results\phase1_v2
python analyze_pha.py results\transition
pause
