from pathlib import Path
import struct, argparse, time, csv
import numpy as np
import matplotlib.pyplot as plt

R=2**-14
NAMES=['B1','B2','B3','B4']

def read_bin(path, channel=0):
    b=Path(path).read_bytes()
    if len(b)<256: raise ValueError('Нет заголовка')
    side,mode,n=struct.unpack_from('<BBH',b)
    if not n or len(b)!=256+16400*n: raise ValueError('Неверный размер файла')
    c=np.ndarray((n,1024,8),dtype='<u2',buffer=b,offset=272,strides=(16400,16,2))
    if c.max()>16383: raise ValueError('Код вне диапазона АЦП')
    return c[:,:,channel].astype(float).ravel()/16384-0.5

def partition(v):
    u,w=np.unique(v,return_counts=True)
    e,idx=np.unique(np.r_[u-R,u+R],return_inverse=True)
    d=np.zeros(len(e),dtype=np.int64)
    np.add.at(d,idx[:len(u)],w); np.add.at(d,idx[len(u):],-w)
    f=np.cumsum(d)[:-1]; mask=f>0
    return e[:-1][mask],e[1:][mask],f[mask]

def stats(v):
    l,h,f=partition(v); c=np.cumsum(f); n=int(c[-1]); i,j=np.searchsorted(c,[(n+1)//2,n//2+1])
    mode=np.column_stack((l[f==f.max()],h[f==f.max()]))
    # Медиана по частотам элементарных интервалов.
    p=np.array([[l[i],h[j]]])
    k=np.array([[np.median(v-R),np.median(v+R)]])
    # Для Ji всей объединенной выборки достаточно четырех экстремумов.
    full=np.array([[v.min()-R,v.min()+R],[v.max()-R,v.max()+R]])
    return [full,mode,k,p]

def transform(x,s,kind):
    z=x+s if kind=='a' else x*s
    return np.sort(z,axis=1)

def ji(x,y):
    z=np.vstack((x,y)); lo=z[:,0]; hi=z[:,1]
    den=hi.max()-lo.min(); return (hi.min()-lo.max())/den if den else 1.

def solve(x,y,kind,eps):
    # На каждом участке между сменами активных границ Ji дробно-линеен.
    # Поэтому максимум достигается на границе участка или на плато.
    e=np.r_[x.min(axis=0),x.max(axis=0)]; q=np.r_[y.min(axis=0),y.max(axis=0)]
    if kind=='a':
        knots=(q[:,None]-e).ravel(); span=max(np.ptp(knots),R)*2; bounds=(knots.min()-span,knots.max()+span)
    else:
        knots=(q[:,None]/e[e!=0]).ravel(); span=max(1.,np.max(np.abs(knots))); bounds=(-2*span,2*span); knots=np.r_[knots,0]
    z=np.unique(np.r_[bounds,knots]); fun=lambda s:ji(transform(x,s,kind),y)
    f=np.array([fun(s) for s in z]); m=f.max(); best=z[np.argmax(f)]; threshold=0.0
    intervals=[]
    for a,b,fa,fb in zip(z[:-1],z[1:],f[:-1],f[1:]):
        if max(fa,fb)<threshold: continue
        if min(fa,fb)<threshold:
            from scipy.optimize import brentq
            root=brentq(lambda s:fun(s)-threshold,a,b,xtol=eps/100)
            if fa<threshold:a=root
            else:b=root
        if intervals and a<=intervals[-1][1]+1e-13: intervals[-1][1]=b
        else: intervals.append([a,b])
    # Внешние участки не содержат смен активных границ.
    maxima=[]
    for i,k in enumerate(z):
        if abs(f[i]-m)>1e-12: continue
        a=b=float(k)
        if i==0: a=-np.inf
        if i==len(z)-1: b=np.inf
        if i+1<len(z) and abs(f[i+1]-m)<1e-12: b=float(z[i+1])
        if maxima and a<=maxima[-1][1]: maxima[-1][1]=max(b,maxima[-1][1])
        else: maxima.append([a,b])
    # Продолжение плато за пределы области изображения проверяется отдельно.
    if maxima and np.isneginf(maxima[0][0]) and abs(fun(bounds[0]*2)-m)>1e-12: maxima[0][0]=bounds[0]
    if maxima and np.isposinf(maxima[-1][1]) and abs(fun(bounds[1]*2)-m)>1e-12: maxima[-1][1]=bounds[1]
    return best,m,intervals,bounds,fun,z,maxima

def main():
    p=argparse.ArgumentParser(); p.add_argument('--x',default='-0.205_lvl_side_a_fast_data.bin'); p.add_argument('--y',default='0.225_lvl_side_a_fast_data.bin'); p.add_argument('--eps',type=float,default=2**-20); p.add_argument('--channel',type=int,choices=range(8),default=0); p.add_argument('--out',default='results_final'); args=p.parse_args()
    if not 0<args.eps<1: p.error('eps must be in (0,1)')
    out=Path(args.out);out.mkdir(exist_ok=True)
    x,y=read_bin(args.x,args.channel),read_bin(args.y,args.channel); sx,sy=stats(x),stats(y)
    names=['B1','B2','B3','B4']; rows=[]
    for name,u,v in zip(names,sx,sy):
        print(name,u,v)
        for kind in ['a','t']:
            start=time.perf_counter(); best,m,iv,bounds,fun,z,maxima=solve(u,v,kind,args.eps); elapsed=time.perf_counter()-start
            plateaus=[(float(a),float(b)) for a,b in zip(z[:-1],z[1:]) if abs(fun(a)-m)<1e-12 and abs(fun(b)-m)<1e-12]
            if plateaus: print("Плато в области графика:",plateaus)
            rows.append([name,kind,best,m,str([[float(a),float(b)] for a,b in iv]),elapsed,str(maxima)]); print(rows[-1])
            grid=np.unique(np.r_[np.linspace(*bounds,1500),z,best,np.array(iv).ravel()]);
            if iv and name != "B1":
                left,right=iv[0][0],iv[-1][1]; margin=max((right-left)*20, R*4); grid=np.unique(np.r_[np.linspace(left-margin,right+margin,1500),best,left,right]);
            fig,ax=plt.subplots(figsize=(8,4)); ax.plot(grid,[fun(s) for s in grid]); ax.scatter([best],[m],label='Максимум');
            for left,right in zip(z[:-1],z[1:]):
                if abs(fun(left)-m)<1e-12 and abs(fun(right)-m)<1e-12: ax.plot([left,right],[m,m],color="red",lw=3)
            if name != 'B1': ax.axhline(0,ls='--',label='F = 0')
            else: ax.ticklabel_format(useOffset=False,axis='y')
            for a,b in iv: ax.axvspan(a,b,alpha=.2)
            ax.set(xlabel=kind,ylabel='Ji',title=f'{name}: функционал F({kind})');ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/f'{name}_{kind}.png',dpi=150);plt.close(fig)
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as f: w=csv.writer(f);w.writerow(['method','parameter','representative_maximizer','Fmax','compatibility_set','seconds','argmax']);w.writerows(rows)
    # Распределения и частоты покрытия для обеих выборок.
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for i,(v,st,label) in enumerate(zip((x,y),(sx,sy),('X','Y'))):
        axes[i,0].plot(v,lw=.35); axes[i,0].set(title=f'{label}: последовательность измерений',xlabel='Номер отсчёта',ylabel='В')
        l,h,f=partition(v); axes[i,1].plot((l+h)/2,f,lw=.8)
        for k,n in zip(st[1:],('Мода','medK','medP')):
            axes[i,1].axvline(k.mean(),label=n,ls='--')
        axes[i,1].set(title=f'{label}: частоты покрытия',xlabel='В',ylabel='Частота'); axes[i,1].legend()
        print(label,'n=',len(v),'mean=',v.mean(),'median=',np.median(v),'min=',v.min(),'max=',v.max(),'Ji=',ji(st[0],st[0]),'mu=',f.max())
    fig.tight_layout(); fig.savefig(out/'samples.png',dpi=170); plt.close(fig)
    for kind in ('a','t'):
        fig,ax=plt.subplots(figsize=(8,4)); solutions=[solve(u,v,kind,args.eps) for u,v in zip(sx[1:],sy[1:])]
        left=min(r[2][0][0] for r in solutions); right=max(r[2][-1][1] for r in solutions); margin=max((right-left)*.25,R)
        for name,r in zip(NAMES[1:],solutions):
            best,m,iv,bounds,fun,z,maxima=r; grid=np.unique(np.r_[np.linspace(left-margin,right+margin,2000),best]); ax.plot(grid,[fun(q) for q in grid],label=name); ax.scatter(best,m,s=18)
        ax.axhline(0,color='gray',ls='--'); ax.set(xlabel=kind,ylabel='F',title='Сравнение статистик'); ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/f'compare_{kind}.png',dpi=170); plt.close(fig)
    print('Вывод: B1 не даёт совместных параметров, если S пусто; B2–B4 оценивают согласование статистик, а не всех отсчётов.')
    return sx,sy,rows

if __name__=='__main__': main()
