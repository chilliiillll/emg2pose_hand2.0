"""Exact-shape GPM inference graphs for the paired evaluation only."""
import torch

class Block:
    steps=32
    def __init__(self,decoder,x,q):
        n=len(q)
        self.decoder=decoder
        self.past=x.new_zeros(n,self.steps+decoder.history_steps-1,x.size(-1))
        self.pose=q.new_zeros(q.shape)
        self.delta=torch.zeros_like(self.pose)
        self.hidden=q.new_zeros(n,decoder.hidden_size)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2): self.compute()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.out=self.compute()

    def compute(self):
        model=self.decoder
        pose,displacement,hidden=self.pose,self.delta,self.hidden
        poses=[]
        for t in range(self.steps):
            histories = self.past[:, t:t + model.history_steps].transpose(1, 2)
            tokens = torch.nn.functional.gelu(model.history_projection(histories) + model.channel_embedding.weight)
            state = model.state_projection(torch.cat((pose, displacement, hidden), dim=-1))
            query = model.query(state).unsqueeze(1)
            context, _ = model.attention(query, tokens, tokens, need_weights=False)
            gate, proposal = model.update(torch.cat((state, context.squeeze(1)), dim=-1)).chunk(2, dim=-1)
            gate = gate.sigmoid()
            hidden = (1 - gate) * hidden + gate * proposal.tanh()
            next_pose = model.readout(hidden).to(self.pose.dtype)
            displacement = next_pose - pose
            pose = next_pose
            poses.append(pose)
        return torch.stack(poses,1),displacement,hidden

    def run(self,x,q):
        h=self.decoder.history_steps-1
        past=torch.nn.functional.pad(x[:,:-1],(0,0,h,self.steps))
        self.delta.zero_()
        self.hidden.zero_()
        self.pose.copy_(q)
        pred=[q[:,None]]
        for i in range(0,x.size(1)-1,self.steps):
            self.past.copy_(past[:,i:i+h+self.steps])
            self.graph.replay()
            poses,delta,hidden=self.out
            pred.append(poses.clone())
            self.pose.copy_(poses[:,-1])
            self.delta.copy_(delta)
            self.hidden.copy_(hidden)
        return torch.cat(pred,1)[:,:x.size(1)].contiguous()

class FastAngles:
    def __init__(self,decoder):
        self.decoder=decoder
        self.blocks={}
        self.checked=set()
    def __call__(self,x,q):
        assert torch.is_inference_mode_enabled() and not self.decoder.training
        key=(len(q),x.dtype,q.dtype,x.device)
        if x.size(1)<64 or key not in self.blocks and len(self.blocks)>=64:
            return self.decoder(x,q)['angles']
        if key not in self.blocks:
            self.blocks[key]=Block(self.decoder,x,q)
        block=self.blocks[key]
        if block is None: return self.decoder(x,q)['angles']
        pred=block.run(x,q)
        if key not in self.checked:
            ref=self.decoder(x,q)['angles']
            if not torch.equal(pred,ref):
                print('GPM evaluation falling back to eager',key,flush=True)
                self.blocks[key]=None
                return ref
            self.checked.add(key)
        return pred
