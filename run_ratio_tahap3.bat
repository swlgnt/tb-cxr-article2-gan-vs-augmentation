@echo off
REM ======================================================================
REM  DESAIN RASIO - TAHAP 3: analisis  (lihat PANDUAN_DESAIN_RASIO.md bagian 8)
REM    R8   04b_aggregate_ratio.py          rekap + tabel per rasio + gain terhadap baseline
REM    R9   05b_statistical_tests_ratio.py  uji statistik (regresi gain, ART ANOVA, Wilcoxon per rasio)
REM    R10  06b_make_figures_ratio.py       gambar (figR1 = gambar utama)
REM    R11  11_threshold_analysis.py        EKSPLORATIF: penyesuaian ambang setelah pelatihan
REM  Hanya beberapa menit, tanpa GPU. Boleh dijalankan kapan saja, juga saat run belum selesai
REM  (analisis memakai run yang sudah ada; kelengkapan tercatat di grid_status.csv).
REM  JANGAN memakai 05_statistical_tests.py untuk folder work_ratio (lihat panduan).
REM  WAJIB dari "Anaconda Prompt" SETELAH: conda activate tbstudy
REM ======================================================================
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set CFG=config_ratio.yaml
set WD=work_ratio

python -c "import pandas, statsmodels, matplotlib, openpyxl" >nul 2>nul
if errorlevel 1 (
    echo [GAGAL] Environment belum siap. Buka Anaconda Prompt, jalankan: conda activate tbstudy
    pause
    exit /b 1
)
if not exist "%WD%\results\runs" (
    echo [GAGAL] Belum ada run di %WD%\results\runs. Jalankan tahap 1 dulu.
    pause
    exit /b 1
)

echo ===== R8: rekap hasil =====
python 04b_aggregate_ratio.py --config %CFG% || goto :error
echo ===== R9: uji statistik =====
python 05b_statistical_tests_ratio.py --config %CFG% || goto :error
echo ===== R10: gambar =====
python 06b_make_figures_ratio.py --config %CFG% || goto :error
echo ===== R11: analisis ambang ^(eksploratif^) =====
python 11_threshold_analysis.py --config %CFG% || goto :error

echo.
echo ======================================================
echo  TAHAP 3 SELESAI. Lihat:
echo    %WD%\results\stats\stats_ratio_report.txt        ^(laporan utama^)
echo    %WD%\results\tables\results_ratio.xlsx           ^(tabel^)
echo    %WD%\results\tables\grid_status.csv              ^(kelengkapan run^)
echo    %WD%\figures\figR1_gain_vs_ratio_tb_recall.png   ^(gambar utama^)
echo    %WD%\results\threshold\threshold_report.txt     ^(eksploratif^)
echo ======================================================
pause
exit /b 0

:error
echo.
echo [GAGAL] Ada langkah yang error. Baca pesan di atas dan file di folder %WD%\logs
pause
exit /b 1
