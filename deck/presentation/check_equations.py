"""Numeric test of every replacement derivation (random complex data)."""
import numpy as np
r=np.random.default_rng(1); c=lambda *s:(r.normal(size=s)+1j*r.normal(size=s))/2**.5
N,T,G,M=5,8,40,2; ok=lambda n,a,b,t=1e-6:print(f"{n:58s}",'OK' if np.allclose(a,b,atol=t,rtol=t) else f'DIFFERENT {np.max(np.abs(np.asarray(a)-np.asarray(b))):.3g}')
# ideal array for steering vectors with a derivative
az=np.linspace(-70,70,G); a=lambda t:np.exp(2j*np.pi*.4*np.arange(N)*np.sin(t)); I=np.eye(N)
th=np.deg2rad([-20.,15.]); A=np.stack([a(t) for t in th],1); S=c(M,T)*3; eta=.5
P=lambda A:I-A@np.linalg.pinv(A)
# 14: J is the curvature of E[min_alpha U] = (1/eta) sum ||P(theta) x0||^2 + const (noise part: constant trace)
f=lambda t:np.sum(abs(P(np.stack([a(v) for v in t],1))@A@S)**2)/eta
h=1e-4; H=np.zeros((2,2))
for i in range(2):
    for j in range(2):
        e=np.eye(2)*h; H[i,j]=(f(th+e[i]+e[j])-f(th+e[i]-e[j])-f(th-e[i]+e[j])+f(th-e[i]-e[j]))/(4*h*h)
Ad=np.stack([(a(t+1e-6)-a(t-1e-6))/2e-6 for t in th],1); Dp=P(A)@Ad; Ps=S@S.conj().T/T
ok("14  J = curvature of the surprise",H,2*T/eta*np.real((Dp.conj().T@Dp)*Ps.T),1e-3)
ok("14d step 4: the sum form",2/eta*np.real(np.array([[np.sum(S[m].conj()*S[k])*(Ad[:,m].conj()@P(A)@Ad[:,k]) for k in range(2)] for m in range(2)])),2*T/eta*np.real((Dp.conj().T@Dp)*Ps.T))
# A0.4: the best signal for one angle, by size and phase; the average of the antennas' guesses; any other signal is worse
x1,a1=c(N)*3,c(N); Y=np.vdot(a1,x1); g1=np.vdot(a1,a1).real; p1=np.vdot(x1,x1).real; J1=lambda v:np.sum(abs(x1-a1*v)**2); fY,sz=np.angle(Y),abs(Y)/g1; rs,fs=r.uniform(0,3*sz,50),r.uniform(-np.pi,np.pi,50)
ok("A0.4 step 7: size and phase",[J1(s*np.exp(1j*f)) for s,f in zip(rs,fs)],p1-2*rs*abs(Y)*np.cos(fs-fY)+g1*rs**2)
ok("A0.4 step 8: Y's phase is best for every size",all(J1(s*np.exp(1j*fY))<=J1(s*np.exp(1j*f))+1e-9 for s in rs for f in fs),True)
f1=lambda s:J1(s*np.exp(1j*fY)); hs=1e-3*sz; ok("A0.4 step 9: slope",[(f1(s+hs)-f1(s-hs))/(2*hs) for s in rs],-2*abs(Y)+2*g1*rs,1e-5); ok("A0.4 step 10: bend",[(f1(s+hs)-2*f1(s)+f1(s-hs))/hs**2 for s in rs],2*g1,1e-3)
ab=sz*np.exp(1j*fY); ok("A0.4 step 11: a^H x / |a|^2",ab,Y/g1); w1=abs(a1)**2/g1; ok("A0.4 step 13: weighted average of the guesses",np.sum(w1*x1/a1),ab); ok("A0.4 step 13: weights add up to 1",w1.sum(),1); ok("A0.4 step 14: right angles",np.vdot(a1,x1-a1*ab),0)
ds=c(50)*3; ok("A0.4 step 15: any other signal",[J1(ab+d) for d in ds],J1(ab)+g1*abs(ds)**2); ok("A0.4 step 16: what stays",J1(ab),p1-abs(Y)**2/g1)
# 51/196
Ra=c(M,M); Ra=Ra@Ra.conj().T; w,V=np.linalg.eigh(A@Ra@A.conj().T+eta*I); ok("51/196 weakest eigenvalues = eta",w[:N-M],eta); ok("51/196 A^H e = 0",A.conj().T@V[:,:N-M],0)
# 60/198/200
D=np.stack([a(np.deg2rad(t)) for t in az],1)/N**.5; g=r.uniform(.01,1,G); X=c(N,T); lam=.03; Gm=np.diag(g)
Mg=D@Gm@D.conj().T+lam*I; B=Gm@D.conj().T@np.linalg.solve(Mg,X)
ok("60  slope zero: A^H(X-AB) = lam Gamma^-1 B",D.conj().T@(X-D@B),lam*np.diag(1/g)@B); Xi=(X-D@B)/lam
ok("200 step 2: B = Gamma A^H Xi",Gm@D.conj().T@Xi,B); ok("200 step 3: M Xi = X",Mg@Xi,X)
Br=np.linalg.solve(D.conj().T@D+lam*np.eye(G),D.conj().T@X); ok("198 N x N form",Br,D.conj().T@np.linalg.solve(D@D.conj().T+lam*I,X))
U,s,Vh=np.linalg.svd(D*np.sqrt(g),full_matrices=False); Bs=np.sqrt(g)[:,None]*(Vh.conj().T@((s/(s**2+lam))[:,None]*(U.conj().T@X))); ok("60  SVD form of the textbook answer",Bs,B)
Bc=np.sqrt(g)[:,None]*(Vh.conj().T@((np.sqrt(s)/(s+np.sqrt(lam)))[:,None]*(U.conj().T@X))); cf=np.linalg.norm(X)/np.linalg.norm(D@Bc)
k=np.vdot(Bc,B)/np.vdot(Bc,Bc); print("60  the code's form differs from the textbook by %.1f %% (best scale)"%(100*np.linalg.norm(B-k*Bc)/np.linalg.norm(B)))
# 201: slope of lam_f sum ||B_g||^p
p=.4; lf=.3; rn=lambda B:np.linalg.norm(B,axis=1); q=lambda B:np.sum(abs(X-D@B)**2)+lf*np.sum(rn(B)**p); E=c(G,T); e=1e-6
num=(q(B+e*E)-q(B-e*E))/(2*e); grad=-2*D.conj().T@(X-D@B)+lf*p*(rn(B)**(p-2))[:,None]*B; ok("201 slope of the counting price",num,np.real(np.vdot(grad,E)),1e-4)
# 202/203 IAA
Pw=r.uniform(.1,1,G); RP=(D*Pw)@D.conj().T+1e-3*I; gi=7; ag=D[:,gi]; Rb=RP-Pw[gi]*np.outer(ag,ag.conj()); x=X[:,0]; Ri,Rbi=np.linalg.inv(RP),np.linalg.inv(Rb)
al=(ag.conj()@Rbi@x)/(ag.conj()@Rbi@ag); J=lambda v:np.real((x-ag*v).conj()@Rbi@(x-ag*v)); ok("202 slope zero is the minimum",min(J(al+d) for d in (.01,-.01,.01j,-.01j))>J(al),True)
ok("203 full covariance, same ratio",(ag.conj()@Ri@x)/(ag.conj()@Ri@ag),al); qg=1/(1+Pw[gi]*(ag.conj()@Rbi@ag)); ok("203 steps 3, 4",ag.conj()@Ri,qg*(ag.conj()@Rbi)); ok("203 step 3",ag.conj()@Rbi@RP,(1/qg)*ag.conj())
# 204 majorization, and the shrink rule
L=np.linalg.norm(D,2)**2; es=.9/L; b0=c(G); bh=b0+es*D.conj().T@(x-D@b0); cst=.5*np.sum(abs(x-D@b0)**2)-es/2*np.sum(abs(D.conj().T@(x-D@b0))**2)
ok("204 bowl above the misfit",all(.5*np.sum(abs(x-D@b)**2)<=np.sum(abs(b-bh)**2)/(2*es)+cst+1e-9 for b in (b0+c(G)*z for z in (0,.1,1,5) for _ in range(20))),True); ok("204 they touch at the last answer",.5*np.sum(abs(x-D@b0)**2),np.sum(abs(b0-bh)**2)/(2*es)+cst)
ls=.2; sh=np.maximum(abs(bh)-es*ls,0)*bh/abs(bh); qb=lambda v,z:.5*abs(v-z)**2+es*ls*abs(v); ok("204 shrink is the minimum",all(qb(sh[i],bh[i])<=qb(sh[i]+d,bh[i])+1e-12 for i in range(G) for d in (.01,-.01,.01j,-.01j)),True)
# 206 soft peak
t=np.linspace(-5,5,11); s0=r.uniform(0,1,11); sf=.05; wt=lambda s:np.exp(s/sf)/np.sum(np.exp(s/sf)); pk=lambda s:wt(s)@t; d=np.eye(11)*1e-6
ok("206 slope of the soft peak",[(pk(s0+q)-pk(s0-q))/2e-6 for q in d],wt(s0)*(t-pk(s0))/sf,1e-4)
# 210 MVDR
R=X@X.conj().T/T; Rin=np.linalg.inv(R); lL=1/np.real(ag.conj()@Rin@ag); w=lL*Rin@ag; ok("210 condition kept",ag.conj()@w,1); ok("210 power = multiplier",np.real(w.conj()@R@w),lL)
Q=P(ag[:,None]); ok("210 any other allowed beam is louder",all(np.real((w+Q@z).conj()@R@(w+Q@z))>=lL for z in c(50,N)),True)
# 193, 185, 184, 157
Am=A[:,:1]; an=A[:,1]; n_=P(Am)@an; n_/=np.linalg.norm(n_); ok("193 explained power splits",np.trace((I-P(A))@R).real,np.trace((I-P(Am))@R).real+np.real(n_.conj()@R@n_))
J0=np.sum(abs(P(A)@X)**2); QQ=J0/T; ok("184 trace step",J0,np.trace(P(A)@X@X.conj().T).real); u=lambda z:N*T*np.log(np.pi*z)+T*QQ/z; zz=QQ/N; ok("185 best noise power",u(zz)<min(u(zz*1.01),u(zz*.99)),True); ok("185 put back",u(zz),N*T*np.log(QQ)+N*T*np.log(np.pi/N)+N*T)
nu=np.linalg.eigvalsh(np.array([[2,.7*np.exp(1j)],[.7*np.exp(-1j),2]])); ok("197 two roots",nu,[1.3,2.7])
# the beamscan: from the most probable angle to the strongest beam (one source, Gaussian noise, flat prior)
Dg=D; x1=np.outer(Dg[:,23],c(T)*4)+c(N,T)*.7; al=Dg.conj().T@x1; left=np.array([np.sum(abs(x1-np.outer(Dg[:,g],al[g]))**2) for g in range(G)]); et=.49
lnp=np.array([np.sum(np.log(np.exp(-abs(x1-np.outer(Dg[:,g],al[g]))**2/(50*et))/(np.pi*50*et))) for g in range(G)]); R1=x1@x1.conj().T/T; Pb=np.real(np.sum(Dg.conj()*(R1@Dg),0))
ok("beam 5  ln of the likelihood = -NT ln(pi eta) - J/eta",lnp,-N*T*np.log(np.pi*50*et)-left/(50*et)); ok("beam 7  no other signal leaves less",all(np.sum(abs(x1-np.outer(Dg[:,g],al[g]+.1*c(T)))**2)>left[g] for g in range(G)),True)
ok("beam 8  J_min = whole minus explained",left,np.sum(abs(x1)**2)-np.sum(abs(al)**2,1)); ok("beam 9-10 most probable = least left = strongest beam",[lnp.argmax(),left.argmin()],[Pb.argmax()]*2)
