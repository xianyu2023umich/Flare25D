#!/bin/zsh
# Test 28: thick target. Default operator + diagnostics at two resolutions and two spectral indices.
cd /Users/xianyu/Documents/research/Flare25D/proto1d
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/opt/miniconda3/envs/qsl_pipeline/bin/python
D=out/thick; mkdir -p $D
NS=100 $PY test_thick_target.py $D 0.3 > $D/log_sc_p0.1.txt 2>&1 &
NS=100 DLNP=0.025 $PY test_thick_target.py $D 0.3 > $D/log_sc_p0.025.txt 2>&1 &
SCATTER=0 NS=100 $PY test_thick_target.py $D 0.3 > $D/log_nosc_p0.1.txt 2>&1 &
SCATTER=0 NS=100 DLNP=0.025 $PY test_thick_target.py $D 0.3 > $D/log_nosc_p0.025.txt 2>&1 &
NS=100 DELTA=6 $PY test_thick_target.py $D 0.3 > $D/log_sc_p0.1_d6.txt 2>&1 &
SCATTER=0 NS=200 $PY test_thick_target.py $D 0.3 > $D/log_nosc_p0.1_n200.txt 2>&1 &
wait
grep -h "RESULT\|min F" $D/log_*.txt | grep -v "print(f" | grep "RESULT\|t = 0.300"
