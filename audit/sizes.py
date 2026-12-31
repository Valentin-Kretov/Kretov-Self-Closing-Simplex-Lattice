from solve import *
for m in [9,11,15,21]:
    a,b,w,e=solve(m,27*sig,stability=m in [9,11])
    np.savez(f'ball{m}.npz',a=a,b=b,w=w,e=e)
    h=m//2
    print('centers',grid(m)[0](a).reshape(m,m,m,27)[h:,h,h,13],flush=True)
