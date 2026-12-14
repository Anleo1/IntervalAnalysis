from dataclasses import dataclass
from pathlib import Path
import math
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float
    @staticmethod
    def cast(x):
        return x if isinstance(x, Interval) else Interval(float(x), float(x))
    @staticmethod
    def outward(a,b):
        return Interval(math.nextafter(a,-math.inf), math.nextafter(b,math.inf))
    def __add__(self,b):
        b=self.cast(b); return self.outward(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__
    def __neg__(self): return Interval(-self.hi,-self.lo)
    def __sub__(self,b): return self+-self.cast(b)
    def __rsub__(self,b): return self.cast(b)+-self
    def __mul__(self,b):
        b=self.cast(b); p=[a*c for a in (self.lo,self.hi) for c in (b.lo,b.hi)]
        return self.outward(min(p),max(p))
    __rmul__=__mul__
    @property
    def mid(self): return (self.lo+self.hi)/2
    @property
    def width(self): return self.hi-self.lo
    @property
    def mag(self): return max(abs(self.lo),abs(self.hi))
    def intersect(self,b):
        a,c=max(self.lo,b.lo),min(self.hi,b.hi)
        return Interval(a,c) if a<=c else None
    def __str__(self): return f'[{self.lo:.16g}, {self.hi:.16g}]'

def box(a,b,c,d): return (Interval(a,b),Interval(c,d))
def width(X): return max(t.width for t in X)
def roots(c):
    out=[]
    for t in ((2*c-1+math.sqrt(5-4*c))/2,(2*c-1-math.sqrt(5-4*c))/2):
        if t>=0:
            out.extend([(t,math.sqrt(t))] if t==0 else [(t,math.sqrt(t)),(t,-math.sqrt(t))])
    return out

def step(X,c,alternate=False):
    x,y=X; m=np.array([x.mid,y.mid]); u,v=map(Interval.cast,m)
    L=[[Interval.cast(1),-2*y],[2*(x-c),2*y]]
    J=np.array([[a.mid for a in row] for row in L])
    if alternate: # Для касания: несимметричная точка линеаризации матрицы
        J=np.array([[1,-2*y.hi],[2*(x.mid-c),2*y.hi]])
    if abs(np.linalg.det(J))<1e-14: raise ValueError('Вырожденная матрица')
    C=np.linalg.inv(J)
    F=[u-v*v,(u-c)*(u-c)+v*v-1]
    R=[[float(i==j)-sum(float(C[i,l])*L[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
    M=np.array([[a.mag for a in row] for row in R]); rho=max(abs(np.linalg.eigvals(M)))
    K=tuple(Interval.cast(m[i])-sum(float(C[i,j])*F[j] for j in range(2))+sum(R[i][j]*(X[j]-m[j]) for j in range(2)) for i in range(2))
    Y=tuple(a.intersect(b) for a,b in zip(X,K))
    inside=all(a.lo<b.lo and b.hi<a.hi for a,b in zip(X,K))
    return K,Y,float(rho),inside,R,C,L

def solve(X,c,alternate=False,limit=20):
    history=[X]; records=[]; status='Лимит'
    for k in range(limit):
        try: K,Y,rho,inside,R,C,L=step(X,c,alternate)
        except ValueError: status='Вырождение'; break
        records.append((X,K,Y,rho,inside,R,C,L))
        if None in Y: status='Нет корня'; break
        history.append(Y)
        if k>=2 and width(Y)<=1e-12: status='Точность'; break
        if k>=2 and Y==X: status='Застой'; break
        X=Y
    return history,records,status

CASES=[('0',0,box(.54,.70,.70,.86)),('05',.5,box(.79,.95,.85,1.01)),('1',1,box(.92,1.08,.92,1.08)),('12_outer',1.2,box(.84,1,.88,1.04)),('12_inner',1.2,box(.40,.56,.61,.77))]

def experiments():
    cases=[]
    for name,c,X in CASES:
        cases.extend([(name,c,X,False),(name+'_minus',c,(X[0],-X[1]),False)])
    cases.extend([('touch',1,box(-.08,.08,-.08,.08),True),('touch_singular',1,box(-.08,.08,-.08,.08),False),('wide',1.2,box(.25,1.15,.45,1.15),False),('narrow',1.2,box(.45,.51,.66,.72),False),('empty',0,box(.1,.2,.3,.4),False),('expand',1.2,box(.38,.57,.45,.93),False)])
    return [(n,c,X,*solve(X,c,a)) for n,c,X,a in cases]

def plot_case(name,c,H,out):
    fig,ax=plt.subplots(figsize=(6.6,4.4)); t=np.linspace(-1.5,1.5,1200); q=np.linspace(0,2*np.pi,1200)
    ax.plot(t*t,t,label='Парабола'); ax.plot(c+np.cos(q),np.sin(q),label='Окружность'); ax.axhline(0,color='gray',ls=':'); ax.axvline(c-.5,color='gray',ls=':')
    for k,X in enumerate(H):
        ax.add_patch(Rectangle((X[0].lo,X[1].lo),X[0].width,X[1].width,fill=False,lw=1.5,color=plt.cm.viridis(k/max(1,len(H)-1)),label=f'X({k})' if k<5 else None))
    for x,y in roots(c): ax.plot(x,y,'k.',ms=4)
    X=H[0]; ax.set_xlim(X[0].lo-.03,X[0].hi+.03); ax.set_ylim(X[1].lo-.03,X[1].hi+.03); ax.set_xlabel('x₁'); ax.set_ylabel('x₂'); ax.set_title(f'x_c = {c}: {name}'); ax.grid(alpha=.25); ax.legend(fontsize=8,loc='best'); fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=180); plt.close(fig)

def main():
    out=Path(__file__).resolve().parent/'lab5_results'; out.mkdir(exist_ok=True)
    E=experiments()
    with (out/'iterations.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['case','k','X1','X2','K1','K2','next1','next2','rho','inside','width1','width2'])
        for n,c,X,H,R,s in E:
            print(f'\n{n}: xc={c}, {s}, шагов {len(R)}')
            for k,(A,K,Y,rho,inside,*_) in enumerate(R):
                print(f'{k}: X={A[0]} × {A[1]}; K={K[0]} × {K[1]}; rho={rho:.6g}; внутри={inside}; следующий={Y}')
                w.writerow([n,k,*map(str,A),*map(str,K),*map(str,Y),rho,inside,*[a.width for a in A]])
            plot_case(n,c,H,out)
    fig,ax=plt.subplots(figsize=(7,4.5))
    for n,c,X,H,R,s in E:
        if n in [a[0] for a in CASES]+['touch','wide','narrow','expand']: ax.semilogy(range(len(H)),[max(width(a),1e-18) for a in H],marker='o',label=n)
    ax.set(xlabel='Итерация',ylabel='Максимальная ширина'); ax.grid(); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=180); plt.close(fig)

if __name__=='__main__': main()
