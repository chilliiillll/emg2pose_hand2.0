"""CUDA graph for fixed-size frozen GPM training batches only."""
import torch

class Rollout(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, drives, q0, v0):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.decoder(drives, q0, v0, dt=.01)["angles"]

class EventGraph:
    """Capture the fixed-shape loss and backward, leave AdamW and clipping eager."""
    def __init__(self, decoder, batch):
        from .training import event_loss
        self.inputs = [t.detach().clone() for t in batch]
        self.decoder = decoder
        def compute():
            decoder.zero_grad(set_to_none=True)
            x,q,v,y=self.inputs
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=decoder(x,q,v,dt=.01)['angles']
                loss=event_loss(p,y)
            loss.backward()
            return p.detach(),loss.detach()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                compute()
        torch.cuda.current_stream().wait_stream(stream)
        # The outer Lightning autocast context can retain warmup casts.
        torch.clear_autocast_cache()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.out=compute()
        self.grads=[p.grad for p in decoder.parameters()]

    def __call__(self,*batch):
        assert self.decoder.training and len(batch)==len(self.inputs)
        for dst,src in zip(self.inputs,batch):
            assert src.shape==dst.shape and src.dtype==dst.dtype and src.device==dst.device
            dst.copy_(src)
        self.graph.replay()
        for p,g in zip(self.decoder.parameters(),self.grads):
            p.grad=g
        return self.out

class _RecordedBackward(torch.autograd.Function):
    """Give Lightning the already computed, unscaled decoder gradients."""
    @staticmethod
    def forward(ctx, loss, grads, *params):
        ctx.grads = grads
        return loss.clone()

    @staticmethod
    def backward(ctx, scale):
        return (None, None, *(grad * scale for grad in ctx.grads))

def graph_step(module, batch):
    decoder = module.model.decoder
    args = tuple(batch[k] for k in ('drives','q0','v0','joint_angles'))
    if not hasattr(module, '_event_graph'):
        module._event_graph = EventGraph(decoder,args)
        print('GPM event graph captured',flush=True)
    graph = module._event_graph
    angles, loss = graph(*args)
    decoder.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite captured event loss')
    return angles, _RecordedBackward.apply(loss,tuple(graph.grads),*decoder.parameters())
