# glowmoments.py -- exact moments of the complex glow.  For H with entries n-th roots of unity, and a,b uniform on T^N,
# we have E|Omega|^(2m) = sum_{alpha,beta} |C_m(alpha,beta)|^2, where C_m(alpha,beta) is the coefficient of x^alpha y^beta
# in (sum_ij H_ij x_i y_j)^m, by orthogonality of the characters of the torus, and these coefficients are computed by
# the recurrence C_{m+1}(alpha,beta) = sum_ij H_ij C_m(alpha-e_i,beta-e_j), from C_0(0,0)=1.  All the computations are
# done in the group ring Z[Z_n], the final sum being computed modulo 3 primes, lifted by the Chinese remainder theorem,
# with a bound check, and reduced modulo the cyclotomic polynomial Phi_n, the result being an integer when the moment is
# rational.  We find the universal parts of Theorem 8.4 by exact interpolation on the Fourier matrices F_N with N <= 9,
# check them at N = 10, 11 and on the other matrices below, and compute the moments up to order 16 for the Dita
# deformations H(q)_{ab,cd} = w^(ac) (-1)^(bd) q^(ad) of F_6 = H(1), with a,c in Z_3, b,d in Z_2, at q = 1 and q = i.
# Usage: python3 glowmoments.py
import numpy as np, itertools
from fractions import Fraction
PR=[2147483647,2147483629,2147483587]
def cyclotomic(n):
    # Phi_n as an integer coefficient list, lowest degree first
    P=[-1]+[0]*(n-1)+[1]
    for d in range(1,n):
        if n%d==0:
            Q=cyclotomic(d); q=[0]*(len(P)-len(Q)+1); r=P[:]
            for k in range(len(r)-len(Q),-1,-1):
                c=r[k+len(Q)-1]; q[k]=c
                for i,y in enumerate(Q): r[k+i]-=c*y
            assert not any(r[:len(Q)-1]); P=q
    return P
def reduce(g,n):
    P=cyclotomic(n); r=list(g)
    for k in range(len(r)-1,len(P)-2,-1):
        c=r[k]
        if c:
            for i,y in enumerate(P): r[k-len(P)+1+i]-=c*y
    return r[:len(P)-1]
def crt(res):
    x,M=0,1
    for r,p in zip(res,PR):
        t=((r-x)*pow(M,-1,p))%p; x+=M*t; M*=p
    return x if x<=M//2 else x-M
def moments(E,n,mmax):
    # E[i][j] = exponent of H_ij; returns the moments E|Omega|^(2m), m = 1..mmax, as reduced elements of Z[zeta_n]
    N=len(E); E=np.array(E)%n
    idx=[(0,)*N]; C=np.zeros((1,1,n),dtype=np.int64); C[0,0,0]=1; out=[]
    for m in range(1,mmax+1):
        new=sorted({tuple(s[k]+(k==i) for k in range(N)) for s in idx for i in range(N)})
        pos={s:k for k,s in enumerate(new)}
        nxt=[np.array([pos[tuple(s[k]+(k==i) for k in range(N))] for s in idx]) for i in range(N)]
        D=np.zeros((len(new),len(new),n),dtype=np.int64)
        for i in range(N):
            for j in range(N):
                D[np.ix_(nxt[i],nxt[j])]+=np.roll(C,int(E[i,j]),axis=2)
        idx,C=new,D
        big=int(np.abs(C).max()); assert big<2**31
        bound=n*big*big*C.shape[0]*C.shape[1]; assert 2*bound<PR[0]*PR[1]*PR[2]
        res=[[0]*len(PR) for _ in range(n)]
        for pi,p in enumerate(PR):
            Cp=C%p
            for k in range(n):
                s=0
                for l in range(n): s+=int(np.sum((Cp[:,:,l]*Cp[:,:,(l-k)%n])%p))
                res[k][pi]=s%p
            del Cp
        g=[crt(r) for r in res]
        out.append(reduce(g,n))
    return out
def value(r):
    return r[0] if not any(r[1:]) else "not rational: "+str(r)
def R2(E,n):
    # R_2 = sum_jl |sum_k H_jk^2 conj(H_lk)^2|^2, exactly, in Z[Z_n] reduced modulo Phi_n
    N=len(E); E=np.array(E)%n; g=[0]*n
    for j in range(N):
        for l in range(N):
            v=[0]*n
            for k in range(N): v[(2*E[j,k]-2*E[l,k])%n]+=1
            for a in range(n):
                for b in range(n): g[(a-b)%n]+=v[a]*v[b]
    return value(reduce(g,n))
def check(E,n):
    z=np.exp(2j*np.pi*np.array(E)/n); N=len(E); assert np.allclose(z@z.conj().T,N*np.eye(N))
U=[lambda N: N**2, lambda N: 2*N**4-2*N**3+N**2, lambda N: 6*N**6-18*N**5+33*N**4-36*N**3+16*N**2]
Vpaper=[0,0,1089,-2580,2434,-1368,528,-144,24]
# interpolation of V(N) = E|Omega|^8 - 18 R_2 on the Fourier matrices, and checks
pts=[]
for N in range(1,12):
    E=[[j*k for k in range(N)] for j in range(N)]; mo=moments(E,N,4); r2=R2(E,N)
    low=all(value(mo[m])==U[m](N) for m in range(3))
    pts.append((N,value(mo[3])-18*r2))
    print("F_%d: E|Omega|^2,4,6 universal: %s, E|Omega|^8 = %d, R_2 = %d"%(N,low,value(mo[3]),r2),flush=True)
def interpolate(pts):
    # coefficients of the polynomial through the points, by Lagrange, in exact arithmetic
    co=[Fraction(0)]*len(pts)
    for i,(x,y) in enumerate(pts):
        num=[Fraction(1)]; den=Fraction(1)
        for j,(xj,_) in enumerate(pts):
            if j!=i: num=[a-xj*b for a,b in zip([Fraction(0)]+num,num+[Fraction(0)])]; den*=(x-xj)
        co=[c+y*a/den for c,a in zip(co,num)]
    return co
V=interpolate(pts[:9])
print("V(N) from F_1,...,F_9:",[str(c) for c in V],"agrees with the paper:",V==[Fraction(c) for c in Vpaper])
Vf=lambda N: sum(c*N**k for k,c in enumerate(V))
print("checks at N = 10, 11:",all(Vf(N)==v for N,v in pts[9:]))
others={
 "Haagerup":([[0,0,0,0,0,0],[0,2,1,1,3,3],[0,1,2,3,1,3],[0,1,3,2,3,1],[0,3,1,3,2,1],[0,3,3,1,1,2]],4),
 "Tao":([[0,0,0,0,0,0],[0,0,1,1,2,2],[0,1,0,2,2,1],[0,1,2,0,1,2],[0,2,2,1,0,1],[0,2,1,2,1,0]],3),
 "Walsh W_8":([[bin(j&k).count('1')%2 for k in range(8)] for j in range(8)],2)}
for name,(E,n) in others.items():
    check(E,n); mo=moments(E,n,4); r2=R2(E,n); N=len(E)
    print("%s: E|Omega|^2,4,6 universal: %s, R_2 = %s, E|Omega|^8 = V(N)+18R_2: %s"%(
        name,all(value(mo[m])==U[m](N) for m in range(3)),r2,value(mo[3])==Vf(N)+18*r2),flush=True)
for t,qn in [(0,"1"),(1,"i")]:
    E=[[4*a*c+6*b*d+3*t*a*d for c in range(3) for d in range(2)] for a in range(3) for b in range(2)]
    check(E,12); mo=moments(E,12,8)
    print("H(q), q=%s: R_2 = %s, E|Omega|^(2m), m=1..8: %s"%(qn,R2(E,12),[value(r) for r in mo]),flush=True)
