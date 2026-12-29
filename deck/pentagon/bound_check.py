"""bound.py by a second route: numerical Fisher matrix, trigonometric interpolation, and our own ULA3 steering file.
python deck/pentagon/bound_check.py "<start of a case name, e.g. Pent 150>"   (about 1 min per case)"""
import h5py, numpy as np, scipy.io as sio
b="C:/GitHub/Hof/Auxiliary/Data/AntPatternProcessedData/Final/"
# numerical Fisher information (finite differences, all unknown waveforms as real parameters) with another interpolation
S=sio.loadmat("c:/GitHub/DUNCS/data/simulations/steering/ULA3_Mid_hof.mat",struct_as_record=False,squeeze_me=True)["sSteering"]
phi,AH=S.phi,S.A
def a_hof(t): return AH[:,int(np.argmin(np.abs(phi[lo]-t)))+I0]
I0=int(np.searchsorted(phi,-90)); lo=slice(I0,int(np.searchsorted(phi,90))+1)
def pent(m,reg):
    h=h5py.File(b+f"Pentagon_Omni_{reg}_nMasts_1.mat","r")["sAntPattern"]; i=int(np.argmin(abs(h["freq_MHz"][0]-m))); e=18
    assert h["elevation_deg"][0][e]==90
    A=10**(h["antGainPattern"][:,e,i]/20)*np.exp(1j*np.deg2rad(h["antPhasePattern"][:,e,i])); F=np.fft.fft(A,axis=1); k=np.fft.fftfreq(120,1/120)
    return lambda t:(F*np.exp(1j*k*np.deg2rad(t))).sum(1)/120           # trigonometric interpolation
def ula(m,reg="Mid"):
    h=h5py.File(b+f"ULA3_{reg}_nMasts_1.mat","r")["sAntPattern"]; i=int(np.argmin(abs(h["freq_MHz"][0]-m)))
    A=10**(h["antGainPattern"][:,i]/20)*np.exp(1j*np.deg2rad(h["antPhasePattern"][:,i])); F=np.fft.fft(A,axis=1); k=np.fft.fftfreq(120,1/120)
    return lambda t:(F*np.exp(1j*k*np.deg2rad(t))).sum(1)/120
T=8; rng=np.random.default_rng(0)
def bound(f,ths,snr=100.):
    M=len(ths); out=[]
    for _ in range(1):
        s=np.exp(2j*np.pi*rng.random((M,T)))
        def mu(th,s): 
            A=np.stack([(lambda v:v/abs(v[2]))(f(t)) for t in th],1); return np.sqrt(snr)*(A@s)
        J=[]; h=1e-2
        for k in range(M):
            e=np.zeros(M); e[k]=h; v=(mu(ths+e,s)-mu(ths-e,s))/(2*np.deg2rad(h)); J.append(np.r_[v.real.ravel(),v.imag.ravel()])
        for k in range(M):
            for t in range(T):
                for c in (1,1j):
                    ds=np.zeros((M,T),complex); ds[k,t]=c; v=mu(ths,ds); J.append(np.r_[v.real.ravel(),v.imag.ravel()])
        J=np.array(J); C=np.linalg.inv(2*J@J.T); out.append(np.trace(C[:M,:M])/M)
    return np.mean(out)
fr=np.arange(-60,60.1,8.)
med=lambda f,sep:np.rad2deg(np.sqrt(np.median([bound(f,np.array([t] if sep is None else [t,t+sep])) for t in (fr if sep is None else np.arange(-60,60.1-sep,8.))])))
import sys
W=sys.argv[1]
for name,f in (("ULA3 150, DUNCS steering file",a_hof),("ULA3 150",ula(150)),("Pent 150",pent(150,"Low")),("ULA3 310",ula(310)),("Pent 310",pent(310,"Mid")),("ULA3 500",ula(500)),("Pent 500",pent(500,"Mid"))):
  if name.startswith(W):
    print(f"{name:32s} single {med(f,None):.2f}  15 deg {med(f,15):.2f}  25 deg {med(f,25):.2f}")
