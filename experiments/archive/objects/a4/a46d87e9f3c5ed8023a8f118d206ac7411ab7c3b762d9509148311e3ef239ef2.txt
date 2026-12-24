from u_control import *
z,runs,u,don=inputs()
for k in ['gru','gpm']:
 m=model(k);s=states(k,z['anchors'])
 scan=np.load(dest/(k+'_scan.npz'))
 ids=scan['ids']
 # Estimate a global direction without the current recording.
 K=torch.tensor(scan['K']).double()
 B=(K.sum(0)-K)/(len(K)-1)
 I=torch.eye(20,dtype=torch.double)
 mat=B.transpose(1,2)
 pinv=mat@torch.linalg.solve(B@mat+.01*(B.square().sum((1,2))/20)[:,None,None]*I,I.expand(len(B),20,20))
 acts=[]
 for matrix in [mat,pinv]:
  D=matrix[:,:,[2,5,9,13,17]].transpose(1,2).float()
  D=.25*D/D.norm(dim=-1,keepdim=True).clamp_min(1e-8)
  acts.extend([-D,D])
 xx=u[ids,None].repeat(1,21,1,1)
 xx[:,1:,:10]+=torch.cat(acts,1)[:,:,None]
 yy=many(m,xx.clamp(0,1),[v[ids] for v in s])
 steer=(yy[:,1:,[10,20,50]]-yy[:,:1,[10,20,50]]).reshape(len(ids),2,2,5,3,20)
 # Symmetric positive and negative interventions along donor difference.
 delta=don-u
 safe=torch.minimum(u,1-u).clamp_min(0)
 d=delta.sign()*torch.minimum(safe,delta.abs())
 y=many(m,torch.stack([u,u+d,u-d],1),s)
 np.savez_compressed(dest/(k+'_transfer.npz'),steering=steer,y=y[:,:,[10,20,50]])
 print(k,flush=True)
