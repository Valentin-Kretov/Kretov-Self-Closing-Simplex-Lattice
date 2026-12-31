from experiment import *
def driven(M):
    # Positive phase Hessian. Source +1 at a centre and -1/M^3 at every centre.
    a,P,R=blocks(U,W)
    L=P[:27,:27]-U@U.T/(3-W)
    ks=2*np.pi*np.fft.fftfreq(M)
    k=np.stack(np.meshgrid(ks,ks,ks,indexing='ij'),axis=-1).reshape(-1,3)
    vals=[0.]
    for xx in np.array_split(k[1:],max(1,len(k)//256)):
        B=np.tile(L.astype(complex),(len(xx),1,1))
        for i,j,r,t in bonds:
            if t:
                B[:,i,j]+=1-np.exp(1j*xx[:,r])
                B[:,j,i]=B[:,i,j].conj()
        col=np.linalg.solve(B,np.tile(np.eye(27)[:,C,None],(len(xx),1,1)))
        vals.extend(col[:,C,0]/a[C]**2)
    arr=np.fft.ifftn(np.reshape(vals,(M,)*3)).real
    profile=np.mean([arr[:7,0,0],arr[0,:7,0],arr[0,0,:7]],axis=0)
    print('forced',M,profile)
    print('A from consecutive radii',-np.diff(profile)[1:]*np.arange(1,6)*np.arange(2,7))
if __name__=='__main__':
    for M in [15,21,45]:driven(M)
    chi,K=response(U,W)
    print('continuum estimate for cell radii',1/(12*np.pi*K.trace()/3))
