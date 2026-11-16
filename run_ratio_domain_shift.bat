@echo off
REM ======================================================================
REM  DESAIN RASIO - R14: MEKANISME DOMAIN SHIFT  (PANDUAN_DESAIN_RASIO.md bagian 12)
REM    08b_domain_shift.py: intensitas TBX11K vs RSUD Haji, transfer shortcut, pemisahan domain,
REM    matriks kebingungan CNN. Tanpa pelatihan; +-5-15 menit; GPU tidak diperlukan.
REM  Syarat: tahap 4 (dan sebaiknya tahap 5) selesai. Data: data\RSUD_Haji\data.csv + imgs\
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
python 08b_domain_shift.py --config config_ratio.yaml --csv data\RSUD_Haji\data.csv || goto :error
echo.
echo ======================================================
echo  SELESAI. Kirim isi folder work_ratio\results\domain_shift\ :
echo    domain_shift_report.txt, intensity_summary.csv, shortcut_transfer.csv,
echo    figD1_intensity.png, figD2_confusion_baseline.png, figD3_confusion_strategies.png
echo ======================================================
pause
exit /b 0
:error
echo [GAGAL] Baca pesan di atas dan work_ratio\logs\08b_domain_shift.log
pause
exit /b 1
