from KSCSL_modes import *
y,P,R=blocks(U,W)
def green(m):
    # Unit amplitude force at centre. Eliminate the 3 coupled coordinates.
    H=R[:27,:27]-U@U.T/(3-W)
    ks=2*np.pi*np.fft.fftfreq(m)
    k=np.stack(np.meshgrid(ks,ks,ks,indexing='ij'),axis=-1).reshape(-1,3)
    vals=[]
    for a in np.array_split(k, max(1,len(k)//256)):
        L=np.tile(H.astype(complex),(len(a),1,1))
        for i,j,r,t in bonds:
            if t:
                L[:,i,j]+=1-np.exp(1j*a[:,r])
                L[:,j,i]=L[:,i,j].conj()
        vals.extend(np.linalg.solve(L,np.tile(np.eye(27)[:,C,None],(len(a),1,1)))[:,C,0])
    G=np.fft.ifftn(np.reshape(vals,(m,)*3)).real
    print(m,G[:5,0,0],G[:5,0,0]/G[0,0,0])
def main():
    for h in (1e-3,1e-4):
        cp,kp=response(U,W+h)
        cm,km=response(U,W-h)
        print("dK/dW", (kp-km)/(2*h))
        print("dchi/dW",(cp-cm)/(2*h))
        print("d phase speed/dW (axes)",(np.sqrt(kp.diagonal()/cp)-np.sqrt(km.diagonal()/cm))/(2*h))
    for alpha in [0,.25,.5,1,-1]:
        u=U.copy()
        u[C]*=alpha
        masses=1/np.linalg.eigvalsh(curvature(33,u))
        print(alpha,masses,np.ptp(masses)/np.mean(masses))
    t=1.25*.99**2
    print('radial floor',f(t)-W+2*t*(6*t-4)-(.09+.04)/(3-W))
    for m in (9,15,21):
        green(m)
if __name__=="__main__":
    main()
