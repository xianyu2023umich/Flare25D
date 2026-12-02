#!/bin/zsh
# after the GMRES kernel solve: the run that crashed + kernel regressions
cd /Users/xianyu/Documents/research/Flare25D/proto1d
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/opt/miniconda3/envs/qsl_pipeline/bin/python
D=out/thick; R=out/defaults/gmres; mkdir -p $R
NS=100 DLNP=0.025 $PY test_thick_target.py $D 0.3 > $D/log_sc_p0.025.txt 2>&1 &
$PY test_spitzer0d.py > $R/log_spitzer0d.txt 2>&1 &
$PY test_ei.py > $R/log_ei.txt 2>&1 &
$PY test_conduction.py 1e-2 32 $R > $R/log_cond_k1e-2.txt 2>&1 &
ONLY=1e10 $PY test_beam_face.py $R > $R/log_beam_face_1e10.txt 2>&1 &
wait
grep -h "RESULT" $D/log_sc_p0.025.txt $R/log_cond_k1e-2.txt | grep -v "print(f"
grep -h "field-particle kernel\|combined implicit, kernel" $R/log_spitzer0d.txt
grep -h "stiff" -A3 $R/log_ei.txt | head -4; grep -h "^implicit    20" $R/log_ei.txt
grep -h "sigma(code)\|E|| /\|beam flux in cell\|current residual" $R/log_beam_face_1e10.txt
