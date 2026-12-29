"""Lowest possible angle error (Cramer-Rao bound) of ULA3 and the pentagon per frequency, from Hof's pattern files.
python deck/pentagon/bound.py"""
import h5py, numpy as np
from scipy.interpolate import CubicSpline
b="C:/GitHub/Hof/Auxiliary/Data/AntPatternProcessedData/Final/"; T=8; SNR=10**(20/10)
def files(a): return [b+f"{a}_{r}_nMasts_1.mat" for r in ("Low","Mid","High")]
D={}
for a in ("ULA3","Pentagon_Omni"):
    for f in files(a):
        h=h5py.File(f,"r")["sAntPattern"]; G=h["antGainPattern"][()]; P=h["antPhasePattern"][()]
        if G.ndim==4: e=int(np.argmin(abs(h["elevation_deg"][0]-90))); G=G[:,e];P=P[:,e]
        D[f]=(h["freq_MHz"][0],10**(G/20)*np.exp(1j*np.deg2rad(P)),h["angle_deg"][0])
    print(a,[(D[f][0][0],D[f][0][-1]) for f in files(a)])
def man(a,m,az):
    for f in files(a)[::-1] if a=="ULA3" else files(a)[::-1]:
        fr,A,ang=D[f]
        if fr[0]<=m<=fr[-1]:
            i=int(np.argmin(abs(fr-m)))
            if abs(fr[i]-m)>0.6: return None
            t=np.r_[ang,360]; Z=np.c_[A[:,i],A[:,i,:1]]
            cs=CubicSpline(np.deg2rad(t),Z,axis=1,bc_type="periodic"); x=np.deg2rad(np.mod(az,360))
            return cs(x),cs(x,1)
def crb(a,m,az,sep,ref):
    r=man(a,m,az)
    if r is None: return np.nan
    A1,d1=r; g=np.abs(A1[2]) if ref else 1.0; A1=A1/g; d1=d1/g
    if sep is None:
        d=d1-A1*(np.sum(A1.conj()*d1,0)/np.sum(abs(A1)**2,0)); v=1/(2*T*SNR*np.sum(abs(d)**2,0)); return np.rad2deg(np.sqrt(np.median(v)))
    A2,d2=man(a,m,az+sep); g=np.abs(A2[2]) if ref else 1.0; A2=A2/g; d2=d2/g; out=[]
    for k in range(len(az)):
        A=np.c_[A1[:,k],A2[:,k]]; d=np.c_[d1[:,k],d2[:,k]]
        PA=np.eye(5)-A@np.linalg.pinv(A); H=np.real((d.conj().T@PA@d)*np.eye(2))   # independent sources
        out.append(np.trace(np.linalg.inv(H))/2/(2*T*SNR))
    return np.rad2deg(np.sqrt(np.median(out)))
fr1=np.arange(-60,60.1,4.); full=np.arange(-180,180,6.)
print("error bound [deg], 20 dB at the reference element, 8 snapshots, median over angle; front = +-60 deg")
print("f     | single: ULA3 front, Pent front, Pent circle | 15 deg pair: same | 25 deg pair: same | field gain, single: U,P")
for m in (30,50,80,100,130,150,200,250,310,400,500,600,700,800,1000,1300,1600):
    r=[]
    for sep in (None,15,25):
        f0=fr1 if sep is None else np.arange(-60,60.1-sep,4.)
        r+= [crb("ULA3",m,f0,sep,1),crb("Pentagon_Omni",m,f0,sep,1),crb("Pentagon_Omni",m,full,sep,1)]
    r+=[crb("ULA3",m,fr1,None,0),crb("Pentagon_Omni",m,fr1,None,0)]
    print(f"{m:5d} | "+"  ".join(f"{v:6.2f}" for v in r[:3])+" | "+"  ".join(f"{v:6.2f}" for v in r[3:6])+" | "+"  ".join(f"{v:6.2f}" for v in r[6:9])+" | "+"  ".join(f"{v:6.2f}" for v in r[9:]))
