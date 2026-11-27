"""Test 14: beam slowing-down rate of the e-e energy operator vs Spitzer's test-particle loss
(dE/dt = -(A n/(m v)) [erf x - 4x e^{-x^2}/sqrt(pi)], A = 4 pi e^4 lnL), for T = 0.1, 1 keV and dlnp = 0.1-0.025.
Usage: python test_drag.py"""
import numpy as np
from scipy.special import erf
from grid import MomentumGrid, KEV, ME, QE, C
from collisions import Collisions
n,lnL=1e10,20.; A=4*np.pi*QE**4*lnL
for T in [0.1,1.0]:
  for dlnp in [0.1,0.05,0.025]:
    g=MomentumGrid(Emin_kev=1e-3,Emax_kev=1e3,dlnp=dlnp,nxi=2); col=Collisions(g,lnL)
    M=g.maxwellian_content(n,T); out=[]
    for E in [1,3,10,30,100,300]:
        k=np.argmin(abs(g.eps-E)); F=M.copy(); F[k]+=1e-6*n*g.dxi/2; dt=1e-7
        d=(col._energy_solve_b(F[None],np.array([F.sum()]),np.array([T]),np.array([T]),dt)[0]-F)-(col._energy_solve_b(M[None],np.array([n]),np.array([T]),np.array([T]),dt)[0]-M)
        v=g.v[k]; x=np.sqrt(ME*v*v/(2*T*KEV))
        phys=-A*n/(ME*v)*(erf(x)-4*x/np.sqrt(np.pi)*np.exp(-x*x))/KEV
        out.append(f'{g.eps[k]:.0f}:{np.einsum("kj,k->",d,g.eps)/dt/(1e-6*n)/phys:.3f}')
    print(f'T={T} dlnp={dlnp}:', '  '.join(out))
