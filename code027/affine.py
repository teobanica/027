# affine.py -- tests whether the profile of a Butson matrix is affine at a prime P above p, with p not dividing N.
# The matrix has entries w^E_ay, w = e^(2 pi i/q), and P is given by sending w to an element of order q' in F_(p^f), with
# q' the part of q prime to p.  The profile S(a,b,c,d) = sum_y H_ay conj(H_by) conj(H_cy) H_dy is affine when, for some
# row gauge g, we have g(a)g(d)/(g(b)g(c)) S = -N on the quadruples of distinct indices, and S/N = X-1, Y-1, X+Y-1 on the
# quadruples with a=d, b=c, and both, modulo P, as in Theorem 5.10 of the paper.  Then the subfactor is Temperley-Lieb.
import numpy as np, itertools, sys
def factor_order(p,m):
    f=1
    while pow(p,f,m)!=1%m: f+=1
    return f
class GF:
    # F_(p^f) as polynomials modulo a monic irreducible of degree f, elements stored as tuples
    def __init__(s,p,f):
        s.p,s.f=p,f
        if f==1: s.mod=None; return
        for c in itertools.product(range(p),repeat=f):
            poly=list(c)+[1]
            if s.irreducible(poly): s.mod=poly; break
    def irreducible(s,poly):
        p,f=s.p,len(poly)-1
        for d in range(1,f//2+1):
            for c in itertools.product(range(p),repeat=d):
                q=list(c)+[1]
                if s.pmod(poly,q)==[0]*(len(q)-1): return False
        return True
    def pmod(s,a,m):
        a=a[:]; p=s.p
        while len(a)>=len(m):
            c=a[-1]%p
            if c:
                sh=len(a)-len(m)
                for i in range(len(m)): a[sh+i]=(a[sh+i]-c*m[i])%p
            a.pop()
        return [x%p for x in a]+[0]*(len(m)-1-len(a))
    def mul(s,a,b):
        if s.f==1: return ((a[0]*b[0])%s.p,)
        r=[0]*(2*s.f-1)
        for i in range(s.f):
            for j in range(s.f): r[i+j]+=a[i]*b[j]
        return tuple(s.pmod(r,s.mod))
    def add(s,a,b): return tuple((x+y)%s.p for x,y in zip(a,b))
    def one(s): return tuple([1]+[0]*(s.f-1))
    def zero(s): return tuple([0]*s.f)
    def scal(s,n): return tuple([n%s.p]+[0]*(s.f-1))
    def power(s,a,n):
        r=s.one()
        while n:
            if n&1: r=s.mul(r,a)
            a=s.mul(a,a); n>>=1
        return r
    def inv(s,a): return s.power(a,s.p**s.f-2)
    def elements(s): return [tuple(c) for c in itertools.product(range(s.p),repeat=s.f)]
def primitive_roots(F,m):
    n=F.p**F.f-1; out=[]
    for e in F.elements():
        if e==F.zero(): continue
        if F.power(e,m)==F.one() and all(F.power(e,m//r)!=F.one() for r in range(2,m+1) if m%r==0 and all(r%t for t in range(2,r))):
            out.append(e)
    return out
def test(E,q,p,maxroots=None):
    E=np.asarray(E)%q; N=len(E)
    if N%p==0: return None
    qp=q
    while qp%p==0: qp//=p
    f=factor_order(p,qp) if qp>1 else 1
    F=GF(p,f)
    roots=primitive_roots(F,qp) if qp>1 else [F.one()]
    results=[]
    D=(E[:,None,None,None,:]-E[None,:,None,None,:]-E[None,None,:,None,:]+E[None,None,None,:,:])%q   # a,b,c,d,y
    cnt=np.stack([(D==j).sum(-1) for j in range(q)],-1)   # a,b,c,d,j
    for r in roots[:maxroots]:
        pw=[F.power(r,j) for j in range(q)]
        # reduce S: sum_j cnt_j * r^j, componentwise in F
        comp=np.zeros((N,N,N,N,f),dtype=np.int64)
        for j in range(q):
            comp+=cnt[...,j][...,None]*np.array(pw[j])[None,None,None,None,:]
        comp%=p
        def el(a,b,c,d): return tuple(int(t) for t in comp[a,b,c,d])
        mN=F.scal(-N); Ninv=F.inv(F.scal(N))
        def s(a,b,c,d): return F.mul(el(a,b,c,d),F.inv(mN)) if el(a,b,c,d)!=F.zero() else None
        ok=True; g={0:F.one()}
        others=[1,2,3]
        for d in range(1,N):
            abc=[t for t in range(N) if t not in (0,d)][:3]
            a,b,c=abc
            s1,s2=s(a,b,c,0),s(a,b,c,d)
            if s1 is None or s2 is None: ok=False; break
            g[d]=F.mul(s1,F.inv(s2))
        if not ok: results.append((r,False,'zero')); continue
        bad=0
        for a,b,c,d in itertools.permutations(range(N),4):
            v=s(a,b,c,d)
            if v is None or v!=F.mul(F.mul(g[b],g[c]),F.inv(F.mul(g[a],g[d]))): bad+=1; break
        if bad: results.append((r,False,'disjoint')); continue
        xs=set(); ys=set(); zs=set()
        for a,b,c in itertools.permutations(range(N),3):
            xs.add(F.mul(F.mul(F.mul(g[a],g[a]),F.inv(F.mul(g[b],g[c]))),el(a,b,c,a)))
            ys.add(F.mul(F.mul(F.mul(g[a],g[c]),F.inv(F.mul(g[b],g[b]))),el(a,b,b,c)))
        for a,c in itertools.permutations(range(N),2):
            zs.add(F.mul(F.mul(F.mul(g[a],g[a]),F.inv(F.mul(g[c],g[c]))),el(a,c,c,a)))
        if len(xs)!=1 or len(ys)!=1 or len(zs)!=1: results.append((r,False,'crossed %d %d %d'%(len(xs),len(ys),len(zs)))); continue
        X=F.add(F.mul(xs.pop(),Ninv),F.one()); Y=F.add(F.mul(ys.pop(),Ninv),F.one()); Z=F.add(F.mul(zs.pop(),Ninv),F.one())
        consistent=(Z==F.add(X,Y))
        results.append((r,consistent,(X,Y,N%p)))
    return results
if __name__=="__main__":
    def chi(x,q):
        x%=q
        return 0 if x==0 else (1 if pow(x,(q-1)//2,q)==1 else -1)
    def paley_E(q):
        S=np.zeros((q+1,q+1),int); S[0,1:]=1; S[1:,0]=-1
        for a in range(q):
            for b in range(q): S[1+a,1+b]=chi(b-a,q)
        return ((1-(np.eye(q+1,dtype=int)+S))//2).astype(int)
    Haag=[[0,0,0,0,0,0],[0,2,1,1,3,3],[0,1,2,3,1,3],[0,1,3,2,3,1],[0,3,1,3,2,1],[0,3,3,1,1,2]]
    Tao=[[0,0,0,0,0,0],[0,0,1,1,2,2],[0,1,0,2,2,1],[0,1,2,0,1,2],[0,2,2,1,0,1],[0,2,1,2,1,0]]
    c=[1,0,4,2,4,0]   # the Petrescu core, in powers of e^(i pi/3)
    Pet=np.zeros((7,7),int); Pet[0,0]=3
    for a in range(6):
        for b in range(6): Pet[1+a,1+b]=c[(b-a)%6]
    mats=[("Petrescu",Pet,6),("Haagerup",Haag,4),("Tao",Tao,3),("F_6",np.outer(range(6),range(6))%6,6),
          ("F_7",np.outer(range(7),range(7))%7,7),("Paley 12",paley_E(11),2),("Paley 20",paley_E(19),2)]
    print("affine profile test at the primes p not dividing N; a pass gives (X,Y,N mod p)")
    for name,E,q in mats:
        for p in [2,3,5,7,11,13]:
            r=test(E,q,p)
            if r is None: continue
            ok=[x[2] for x in r if x[1]]
            print(f"{name:9s} p={p:2d}  "+(f"affine, (X,Y,N mod p) = {ok[0]}" if ok else "not affine ("+sorted(set(str(x[2]) for x in r))[0]+")"))
