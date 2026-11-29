# screen.py -- screens a file of Butson matrices, from the catalogue of Lampio, Ostergard and Szollosi, to be downloaded
# from the Zenodo record 2585766 and extracted in the folder butson, for the affine profile condition of Theorem 5.10,
# at the primes P above the primes p dividing Nq.  We work in O_P/p^m = W_m[pi]/(E(pi)), with W_m the unramified ring
# of degree f over Z/p^m, pi = 1-zeta_{p^a} and E(pi) = Phi_{p^a}(1-pi), the image of zeta_q being (1-pi)^s1 times the
# Teichmuller lift of a primitive q'-th root of unity r, where q = p^a q' and q's1 + p^a s2 = 1 modulo q.  For N = p^v u,
# the numbers S/p^v are tested for integrality and reduced modulo P, the row gauge is computed from the quadruples of
# distinct indices, and the affine condition is checked on all the restricted quadruples, for H and for its transpose.
# Usage: python3 screen.py butson/matrices/BH-7-6.txt
import numpy as np, itertools, sys, time
def primes_upto(n): return [p for p in range(2,n+1) if all(p%d for d in range(2,int(p**.5)+1))]
def vp(n,p):
    v=0
    while n%p==0: n//=p; v+=1
    return v
def order_mod(p,m):
    if m==1: return 1
    f=1
    while pow(p,f,m)!=1: f+=1
    return f
def polymod(a,m,P):
    # a, m integer lists (low degree first), m monic; reduce a modulo m, coefficients mod P
    a=[x%P for x in a]
    while len(a)>=len(m):
        c=a[-1]
        if c:
            sh=len(a)-len(m)
            for i in range(len(m)): a[sh+i]=(a[sh+i]-c*m[i])%P
        a.pop()
    return a+[0]*(len(m)-1-len(a))
def find_irreducible(p,f):
    if f==1: return [0,1]
    for c in itertools.product(range(p),repeat=f):
        poly=list(c)+[1]
        if c[0]==0: continue
        ok=True
        for d in range(1,f//2+1):
            for cc in itertools.product(range(p),repeat=d):
                if polymod(poly,list(cc)+[1],p)==[0]*d: ok=False; break
            if not ok: break
        if ok: return poly
class Ring:
    # O_P/p^m, elements as integer arrays of shape (e,f)
    def __init__(s,p,a,f,m):
        s.p,s.a,s.f,s.m,s.P=p,a,f,m,p**m
        s.fpoly=find_irreducible(p,f)
        s.e=(p-1)*p**(a-1) if a>0 else 1
        if a>0:
            # E(pi) = Phi_{p^a}(1-pi), made monic
            phi=[0]*(p**a)
            for k in range(p): phi[k*p**(a-1)]=1
            # substitute x = 1 - pi
            E=[0]
            for c in reversed(phi):
                new=[0]*(len(E)+1)
                for i,x in enumerate(E): new[i]+=x; new[i+1]-=x
                new[0]+=c; E=new
            while E and E[-1]==0: E.pop()
            lead=E[-1]; assert lead in (1,-1)
            s.E=[(x*lead) for x in E]
        else: s.E=[0,1]
    def wmul(s,x,y):
        r=[0]*(2*s.f-1)
        for i in range(s.f):
            if x[i]:
                for j in range(s.f): r[i+j]+=x[i]*y[j]
        return polymod(r,s.fpoly,s.P) if s.f>1 else [r[0]%s.P]
    def mul(s,X,Y):
        e,f=s.e,s.f
        R=[[0]*f for _ in range(2*e-1)]
        for i in range(e):
            for j in range(e):
                t=s.wmul(X[i],Y[j])
                for k in range(f): R[i+j][k]=(R[i+j][k]+t[k])%s.P
        # reduce modulo E(pi), monic of degree e, integer coefficients
        for d in range(len(R)-1,e-1,-1):
            c=R[d]
            if any(c):
                for i in range(e+1):
                    co=s.E[i]
                    if co:
                        for k in range(f): R[d-e+i][k]=(R[d-e+i][k]-co*c[k])%s.P
        return [R[i] for i in range(e)]
    def one(s): X=[[0]*s.f for _ in range(s.e)]; X[0][0]=1; return X
    def power(s,X,n):
        R=s.one()
        while n:
            if n&1: R=s.mul(R,X)
            X=s.mul(X,X); n>>=1
        return R
class Field:
    def __init__(s,p,f,fpoly):
        s.p,s.f,s.fpoly=p,f,fpoly; s.size=p**f
        els=[tuple(c) for c in itertools.product(range(p),repeat=f)]
        s.idx={e:i for i,e in enumerate(els)}; s.els=els
        def mul(x,y): return tuple(polymod([sum(x[i]*y[k-i] for i in range(f) if 0<=k-i<f) for k in range(2*f-1)],fpoly,p)) if f>1 else ((x[0]*y[0])%p,)
        s.mulf=mul
        n=s.size-1
        for g in els:
            if g==tuple([0]*f): continue
            x=tuple([1]+[0]*(f-1)); seen=set()
            for k in range(n):
                seen.add(x); x=mul(x,g)
            if len(seen)==n: s.gen=g; break
        s.log=np.full(s.size,-1,dtype=np.int64); x=tuple([1]+[0]*(f-1))
        for k in range(n): s.log[s.idx[x]]=k; x=mul(x,g)
    def code(s,V):
        # V: array (...,f) of ints mod p -> integer codes
        c=np.zeros(V.shape[:-1],dtype=np.int64)
        for i in range(s.f): c=c*s.p+V[...,i]
        return c
def setup(q,p,r_index,v):
    a=vp(q,p); qp=q//p**a
    f=order_mod(p,qp)
    R=Ring(p,a,f,v+1)
    F=Field(p,f,R.fpoly)
    n=F.size-1
    # primitive qp-th roots of unity in F, up to Frobenius
    roots=[]
    if qp==1: roots=[tuple([1]+[0]*(f-1))]
    else:
        seen=set()
        for k in range(n):
            if np.gcd(k,n)==0: continue
            if (k*qp)%n==0 and np.gcd(k*qp//1,n)>=0:
                pass
        g=F.gen
        def fpow(x,e):
            y=tuple([1]+[0]*(f-1))
            for _ in range(e): y=F.mulf(y,x)
            return y
        base=fpow(g,n//qp)
        for k in range(1,qp):
            if np.gcd(k,qp)!=1: continue
            x=fpow(base,k)
            orb=set(); y=x
            for _ in range(f): orb.add(y); y=fpow(y,p)
            if not (orb & seen): roots.append(x); seen|=orb
    out=[]
    for r in roots:
        # Teichmuller lift of r in W_m: lift and raise to p^(f(m-1))
        x=[[0]*f for _ in range(R.e)]; x[0]=list(r)
        tau=R.power(x,p**(f*(R.m-1))) if R.m>1 else x
        # zeta_{p^a} -> 1-pi
        if a>0:
            zp=[[0]*f for _ in range(R.e)]; zp[0][0]=1
            if R.e>1: zp[1][0]=R.P-1
            else: zp[0][0]=R.P-1          # p=2, a=1: pi=2 and zeta_2=1-pi=-1
        else: zp=R.one()
        pa=p**a
        # zeta_q = zeta_{p^a}^s1 zeta_{q'}^s2 with q' s1 + p^a s2 = 1 mod q
        s1=s2=None
        for t1 in range(pa):
            for t2 in range(qp):
                if (qp*t1+pa*t2)%q==1%q: s1,s2=t1,t2
        z=R.mul(R.power(zp,s1),R.power(tau,s2))
        imgs=[R.one()]
        for j in range(1,q): imgs.append(R.mul(imgs[-1],z))
        out.append((r,np.array(imgs,dtype=np.int64)))
    return R,F,out
def parse(path):
    out=[]
    for line in open(path,'rb'):
        line=line.rstrip(b'\n')
        if len(line)<6: continue
        r,c,q=line[3]-48,line[4]-48,line[5]-48
        E=np.frombuffer(line[6:6+r*c],dtype=np.uint8).astype(np.int64).reshape(r,c)-48
        out.append((q,E))
    return out
def residues(E,q,R,F,imgs,v,quads):
    # S for the quadruples (array Q x 4), returns (ok_divisible mask, residue codes)
    a,b,c,d=quads.T
    D=(E[a]-E[b]-E[c]+E[d])%q          # Q x N
    cnt=np.zeros((len(D),q),dtype=np.int64)
    np.add.at(cnt,(np.repeat(np.arange(len(D)),D.shape[1]),D.ravel()),1)
    S=np.tensordot(cnt,imgs,axes=(1,0))%R.P   # Q x e x f
    pv=R.p**v
    div=(S%pv==0).all(axis=(1,2))
    res=((S[:,0,:]//pv)%R.p)
    return div,F.code(res)
QUADS={}; SAMPLE={}; GAUGEQ={}; CROSSED={}
def prepare(N):
    QUADS[N]=np.array(list(itertools.permutations(range(N),4)),dtype=np.int64)
    rng=np.random.default_rng(0); SAMPLE[N]=rng.choice(len(QUADS[N]),min(300,len(QUADS[N])),replace=False)
    gq=[]
    for dd in range(1,N):
        a,b,c=[t for t in range(N) if t not in (0,dd)][:3]
        gq+=[(a,b,c,0),(a,b,c,dd)]
    GAUGEQ[N]=np.array(gq,dtype=np.int64)
    T=np.array(list(itertools.permutations(range(N),3)),dtype=np.int64); x,y,z=T.T
    P2=np.array(list(itertools.permutations(range(N),2)),dtype=np.int64)
    CROSSED[N]=(np.stack([x,y,z,x],1),np.stack([x,y,y,z],1),np.stack([P2[:,0],P2[:,1],P2[:,1],P2[:,0]],1))
def screen_matrix(E,q,p,v,R,F,roots,N):
    out=[]
    n=F.size-1
    uN=N//(p**v)
    lu=F.log[F.code(np.array([[uN%p]+[0]*(F.f-1)]))][0]
    lm1=F.log[F.code(np.array([[(p-1)%p]+[0]*(F.f-1)]))][0] if p>2 else 0
    Q=QUADS[N]; sample=SAMPLE[N]; GQ=GAUGEQ[N]
    def logs(Qx,imgs):
        dv,cd=residues(E,q,R,F,imgs,v,Qx)
        if not dv.all() or (cd==0).any(): return None
        return (F.log[cd]-lu-lm1)%n
    for r,imgs in roots:
        if logs(Q[sample[:12]],imgs) is None: out.append(None); continue
        Lg=logs(GQ,imgs)
        if Lg is None: out.append(None); continue
        G=np.zeros(N,dtype=np.int64)
        G[1:]=(Lg[0::2]-Lg[1::2])%n
        ok=True
        for Qx in (Q[sample],Q):
            Ls=logs(Qx,imgs)
            if Ls is None: ok=False; break
            a,b,c,d=Qx.T
            if ((G[b]+G[c]-G[a]-G[d]-Ls)%n!=0).any(): ok=False; break
        if not ok: out.append(None); continue
        Qa,Qb,Qc=CROSSED[N]
        vals=[]; okc=True
        for Qx,gfun in [(Qa,lambda A,B,C,D: 2*G[A]-G[B]-G[C]),(Qb,lambda A,B,C,D: G[A]+G[D]-2*G[B]),(Qc,lambda A,B,C,D: 2*G[A]-2*G[B])]:
            dv,cd=residues(E,q,R,F,imgs,v,Qx)
            if not dv.all(): okc=False; break
            A,B,C,D=Qx.T
            zero=(cd==0)
            Lx=np.where(zero,-1,(F.log[cd]-lu+gfun(A,B,C,D))%n)
            u=set(Lx.tolist())
            if len(u)!=1: okc=False; break
            vals.append(u.pop())
        if not okc: out.append(None); continue
        out.append((r,vals))
    return out
def field_val(F,lg,p):
    # element with log lg (or -1 for zero) -> tuple, then X = value + 1
    if lg<0: return tuple([0]*F.f)
    x=tuple([1]+[0]*(F.f-1))
    for _ in range(lg): x=F.mulf(x,F.gen)
    return x
def addone(x,p): return tuple([(x[0]+1)%p]+list(x[1:]))
if __name__=="__main__":
    path=sys.argv[1]; maxp=int(sys.argv[2]) if len(sys.argv)>2 else 0
    mats=parse(path)
    if not mats: sys.exit()
    q,E0=mats[0]; N=len(E0)
    if N<6: sys.exit()
    ps=sorted(set([p for p in primes_upto(max(N,q)) if N%p==0 or q%p==0]+[p for p in primes_upto(maxp)]))
    t0=time.time(); hits={}; prepare(N)
    cache={}
    for p in ps:
        v=vp(N,p)
        R,F,roots=setup(q,p,None,v)
        cache[p]=(v,R,F,roots)
    for k,(q,E) in enumerate(mats):
        for which,M in (("H",E),("H^t",E.T.copy())):
            for p in ps:
                v,R,F,roots=cache[p]
                res=screen_matrix(M,q,p,v,R,F,roots,N)
                for x in res:
                    if x is None: continue
                    r,vals=x
                    X=addone(field_val(F,vals[0],p),p); Y=addone(field_val(F,vals[1],p),p)
                    hits.setdefault(k,[]).append((which,p,r,X,Y))
            if k in hits: break
    print(f"{path}: N={N} q={q}, {len(mats)} matrices, affine for {len(hits)} of them, primes tested {ps}, {time.time()-t0:.0f}s")
    for k,h in sorted(hits.items())[:5]: print("  #",k+1,h[:3])
