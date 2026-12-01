#!/bin/zsh
# Test 27 regression: earlier tests rerun with the new physics defaults (see README Test 27)
cd /Users/xianyu/Documents/research/Flare25D/proto1d
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/opt/miniconda3/envs/qsl_pipeline/bin/python
D=out/defaults
$PY test_ei.py > $D/log_ei.txt 2>&1 &
$PY test_coupled.py $D face 2 100 1.0 16 > $D/log_coupled_face.txt 2>&1 &
ONLY=1e10 $PY test_beam_face.py $D > $D/log_beam_face_1e10.txt 2>&1 &
ONLY=1e9 $PY test_beam_face.py $D > $D/log_beam_face_1e9.txt 2>&1 &
$PY test_shock_kinetic.py $D 200 0.1 0 4.0 20 1 > $D/log_shock_ei.txt 2>&1 &
$PY test_conduction.py 1e-3 32 $D > $D/log_cond_k1e-3.txt 2>&1 &
$PY test_conduction.py 1e-2 32 $D > $D/log_cond_k1e-2.txt 2>&1 &
wait
grep -h "RESULT\|FINAL\|E|| /\|sigma(code)\|potential drop\|current residual" $D/log_*.txt
