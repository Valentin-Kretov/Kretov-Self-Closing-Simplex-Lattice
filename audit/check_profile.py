"""Independent fixed-charge check / Независимая проверка профиля при заданном заряде."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
from itertools import product

U=.2*np.array(list(product((-1,0,1),repeat=3)))/np.sqrt(18)
U[13]=.3*np.array([1,3,9])/np.sqrt(91)
assert .09/(27*.003)+.13/1.003 < 2.003
with ZipFile(Path(__file__).with_name('KSCSL_core_tail.zip')) as archive:
 for m in [9,11,15,21]:
    data=np.load(BytesIO(archive.read(f'ball{m}.npz')),allow_pickle=False)
    z=data['a'].reshape((3*m,)*3)
    a=z.reshape(m,3,m,3,m,3).transpose(0,2,4,1,3,5).reshape(-1,27)
    q=data['b'].reshape(-1,3)
    w=float(data['w'])
    power=(a*a).sum(1)+(q*q).sum(1)
    Q=w*power.sum()
    bond=sum(np.sum((z-np.roll(z,1,j))**2) for j in range(3))
    E=(w*Q+bond+np.sum(a*a*(a*a-1)**2)+3*np.sum(q*q))/2+np.sum(q*(a@U))
    L=sum(2*z-np.roll(z,1,j)-np.roll(z,-1,j) for j in range(3))
    r=L.reshape(m,3,m,3,m,3).transpose(0,2,4,1,3,5).reshape(-1,27)
    err=max(np.max(abs(r+(3*a**4-4*a*a+1-w*w)*a+q@U.T)),np.max(abs((3-w*w)*q+a@U)))
    h=m//2
    frac=power.reshape((m,)*3)[(slice(h-1,h+2),)*3].sum()/power.sum()
    print(m,w,E,Q,err,frac)
    assert abs(Q-27*np.sqrt(11/16))<1e-9 and abs(E-float(data['e']))<1e-9
    assert err<1e-9 and E/Q<np.sqrt(.997)
    if m==21:
        assert abs(frac-.98672322)<1e-8 and abs(w-.809131409713)<1e-10
