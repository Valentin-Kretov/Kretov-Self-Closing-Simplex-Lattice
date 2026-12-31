from KSCSL_modes import *
from multiprocessing import Pool
m=15
n=3*m
sigma=np.sqrt(W)
y=blocks(U,W)[0]
E,H,J=spectrum()
om=E[33]
d,V=np.linalg.eigh(H+om*J-om**2*np.eye(60))
r,p=np.split(V[:,np.argmin(abs(d))],2)
if r[C]<0:r,p=-r,-p
coords=np.indices((m,)*3).reshape(3,-1).T-m//2
env=np.exp(-np.sum(coords**2,axis=1)/2)[:,None]
def sites(z):
    return z.reshape(m,m,m,3,3,3).transpose(0,3,1,4,2,5).reshape(n,n,n)
def cells(z):
    return z.reshape(m,3,m,3,m,3).transpose(0,2,4,1,3,5).reshape(-1,27)
def lap(z):
    return 6*z-sum(np.roll(z,i,j) for i in [-1,1] for j in range(3))
def run(params):
    A,dt,kind=params
    fac=A*env/np.max(abs(r[:27])) if kind=='packet' else 0*env
    a=y+fac*r
    v=1j*sigma*a-1j*om*fac*p
    if kind=='kick':v[len(v)//2]+=1j*A*y
    z,q=sites(a[:,:27]).astype(complex),a[:,27:].astype(complex)
    v,u=sites(v[:,:27]),v[:,27:]
    def force():
        return -lap(z)-f(abs(z)**2)*z-sites(q@U.T), -3*q-cells(z)@U
    def energy():
        e=np.sum(abs(v)**2+abs(z)**2*(abs(z)**2-1)**2+(z.conj()*lap(z)).real)
        e+=np.sum(abs(u)**2+3*abs(q)**2+2*(q.conj()*(cells(z)@U)).real)
        return e/2,(np.vdot(z,v)+np.vdot(q,u)).imag
    axis=np.count_nonzero(coords,axis=1)<=1
    mask=[axis&(np.abs(coords).sum(1)==i) for i in range(7)]
    records=[]
    def record(t):
        zz=cells(z)[:,C]
        phase=np.angle(zz*np.exp(-1j*sigma*t))
        freq=(cells(v)[:,C]/zz).imag-sigma
        assert np.max(abs(phase))<2
        records.append([t]+[x[ix].mean() for x in (phase,freq) for ix in mask])
    start=energy()
    record(0)
    F,G=force()
    for i in range(1,round(60/dt)+1):
        v+=dt/2*F
        u+=dt/2*G
        z+=dt*v
        q+=dt*u
        F,G=force()
        v+=dt/2*F
        u+=dt/2*G
        if i%round(.2/dt)==0:record(i*dt)
    np.savetxt(f'{kind}_{A}_{dt}.csv',records,delimiter=',',header='t,theta0..6,dot_theta0..6')
    print(params,start,energy(),flush=True)
if __name__=='__main__':
    with Pool(4) as pool:
        pool.map(run,[(A,h,'packet') for h in (.04,.02) for A in [0,.04,-.04,.02,-.02]]+[(.02,.04,'kick')])
