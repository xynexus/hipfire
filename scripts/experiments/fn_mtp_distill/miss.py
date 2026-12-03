import sys, torch, numpy as np
sys.argv=['x']
import train, head as hd
dev='cuda'
w=hd.load_src('head_src.safetensors',dev); emb=w['model.language_model.embed_tokens.weight']
T=train.Teacher(w); m=hd.Head(w).to(dev)
for name in ['dump_bench.bin','dump_pilot.bin']:
    seqs=train.read_dump(name)[:30]
    bins=np.zeros((5,2))  # teacher p_top1 buckets: <.3 .3-.5 .5-.7 .7-.9 >=.9 ; [count, miss]
    gap=[]
    for pos0,ids,wide in seqs:
        wt=train.to_t(wide,dev); it=torch.from_numpy(ids).to(dev)
        st,en=train.resp_span(ids)
        with torch.no_grad():
            tl=T.logits(wt); o=m.forward_chain(wt,it,emb,1,pos0)[0]
            n=o.shape[0]; tgt=torch.arange(n,device=dev)+2; keep=(tgt>=st)&(tgt<en)
            sl=(o.to(T.lm.dtype)@T.lm.t()).float()[keep]; t=tl[1:1+n][keep]
            tp=torch.softmax(t,-1); p1=tp.max(-1).values; miss=(sl.argmax(-1)!=t.argmax(-1))
            # teacher prob of student's pick, for misses
            sp=tp.gather(-1,sl.argmax(-1)[:,None])[:,0]
        b=torch.bucketize(p1,torch.tensor([.3,.5,.7,.9],device=dev))
        for i in range(5):
            bins[i,0]+=int((b==i).sum()); bins[i,1]+=int(((b==i)&miss).sum())
        gap+= (p1[miss]-sp[miss]).tolist()
    tot=bins[:,0].sum(); tm=bins[:,1].sum()
    print(name, f"rows {int(tot)} miss {tm/tot:.3f}")
    for i,l in enumerate(['<.3','.3-.5','.5-.7','.7-.9','>=.9']): print(f"  teacher p1 {l:6s}: {bins[i,0]/tot:.3f} of rows, miss rate {bins[i,1]/max(bins[i,0],1):.3f}, share of misses {bins[i,1]/tm:.3f}")
    print('  median teacher-prob gap (top1 - student pick) on misses', np.median(gap))
