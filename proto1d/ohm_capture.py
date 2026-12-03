"""
Ohm-consistency check, step 1: rerun Test 21 or Test 19 unchanged and save, at chosen times, everything
FaceField.solve needs (F, dt, nu_D, the slope field Us, the 'hybrid' slope state, ghosts, ion density)
plus the U it solved. ohm_check.py then re-solves the same face problem with f replaced by the tier-1
reconstruction f_G and compares with the tier-1 Ohm's law.

Usage:
  python ohm_capture.py t21 <outdir>            # Test 21: test_coupled.py face 2 100 1.0 16; t = 0.05, 0.25, 1.0
                                                 (env N0, SNAPS, TEND: other density / times, e.g. the collisional hot spot)
  python ohm_capture.py t19 <outdir> 1e10|1e9    # Test 19: test_beam_face.py, last step (+ an early one)
-> <outdir>/cap_<case>_<label>.pkl
"""
import os
import sys
import pickle
import runpy
import numpy as np
import efield_face
from efield_face import FaceField

which, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
_solve = FaceField.solve
CAP = dict(on=False, label=None, case=None)


def save(rec, label):
    fn = f'{outdir}/cap_{CAP["case"]}_{label}.pkl'
    with open(fn, 'wb') as fh:
        pickle.dump(rec, fh)
    print(f'[capture] saved {fn}', flush=True)


def record(self, F, dt, nuD, Us, target):
    return dict(F=F.copy(), dt=dt, nuD=np.array(nuD), Us=None if Us is None else np.array(Us),
                target=None if target is None else np.array(target),
                Ue_prev=getattr(self, '_Ue_prev', None), R=getattr(self, '_R', None),
                ghosts=getattr(self, 'ghosts', None), lean_ni=None if self.lean is None else self.lean['ni'],
                lean=self.lean is not None, slope_U=self.slope_U, relax=self.relax, remap=self.remap)


if which == 't21':
    from coupled import Coupled
    # env N0 (density), SNAPS (comma list of times, s), TEND: e.g. N0=1e11 SNAPS=0.005,0.01,0.02 TEND=0.02
    n0 = float(os.environ.get('N0', 1e10))
    CAP['case'] = 't21' if n0 == 1e10 else f't21N{n0:.0e}'
    snaps = [float(x) for x in os.environ.get('SNAPS', '0.05,0.25,1.0').split(',')]
    tend = os.environ.get('TEND', '1.0')
    _step2 = Coupled.step2
    state = dict(t=0.0, n=0)

    def step2(self, st, dt, use_phi=True):
        t = state['t']
        last = abs(t + dt - float(tend)) < 1e-9 * float(tend)        # the final step: also catch s = tend
        lab = [s for s in snaps if t - 1e-12 <= s < t + dt - 1e-12 or (last and abs(s - float(tend)) < 1e-9)]
        CAP['on'] = bool(lab) or state['n'] == 3
        CAP['label'] = (f't{lab[0]:g}' if lab else 'early')
        out = _step2(self, st, dt, use_phi)
        state['t'] += dt; state['n'] += 1
        return out

    def solve(self, F, dt, nuD, Us=None, target=None, passes=1, **kw):
        rec = record(self, F, dt, nuD, Us, target) if CAP['on'] else None
        dF, U = _solve(self, F, dt, nuD, Us=Us, target=target, passes=passes, **kw)
        if rec is not None:
            rec['U'] = U.copy(); rec['T'] = self.T.copy()
            save(rec, CAP['label']); CAP['on'] = False
        return dF, U

    Coupled.step2 = step2
    FaceField.solve = solve
    sys.argv = ['test_coupled.py', outdir, 'face', '2', '100', tend, '16']
    runpy.run_path('test_coupled.py', run_name='__main__')

elif which == 't19':
    n0 = sys.argv[3]
    os.environ['ONLY'] = n0
    CAP['case'] = f't19_{n0}'
    last = dict(rec=None, n=0, ff=None)

    def solve(self, F, dt, nuD, Us=None, target=None, passes=1, **kw):
        main = target is None                                  # the conductivity run passes a target
        rec = record(self, F, dt, nuD, Us, target) if main else None
        dF, U = _solve(self, F, dt, nuD, Us=Us, target=target, passes=passes, **kw)
        if main:
            if last['ff'] is not self:
                last['ff'], last['n'] = self, 0
            last['n'] += 1
            rec['U'] = U.copy(); rec['T'] = self.T.copy()
            last['rec'] = rec
            if last['n'] == 5:
                save(rec, 'early')
        return dF, U

    FaceField.solve = solve
    sys.argv = ['test_beam_face.py', outdir]
    try:
        runpy.run_path('test_beam_face.py', run_name='__main__')
    finally:
        if last['rec'] is not None:
            save(last['rec'], 'final')
