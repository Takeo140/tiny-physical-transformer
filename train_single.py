"""Fine-tune TAKEO-ATTN separately for language or physics."""
import argparse, json
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from takeo_attn.model import TakeoAttention, resolve_device, ensure_fp32
p=argparse.ArgumentParser(); p.add_argument('--task',choices=['language','physics'],required=True)
p.add_argument('--corpus'); p.add_argument('--physics-data'); p.add_argument('--init',required=True)
p.add_argument('--steps',type=int,default=3000); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=2); p.add_argument('--lr',type=float,default=5e-4)
p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
args=p.parse_args(); torch.manual_seed(args.seed); torch.set_num_threads(2); device=resolve_device(args.device); print('device:',device)
if device.type=='cuda': torch.cuda.manual_seed_all(args.seed)
ck=torch.load(args.init,map_location='cpu',weights_only=False); chars=ck['itos']
model=ensure_fp32(TakeoAttention(**ck['config'])); model.load_state_dict(ck['model']); model.to(device)
opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.01)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps)
if args.task=='language':
    text=Path(args.corpus).read_text(encoding='utf-8'); stoi={c:i for i,c in enumerate(chars)}
    data=torch.tensor([stoi[c] for c in text],dtype=torch.long); split=int(len(data)*.95); tr,va=data[:split],data[split:]
    for step in range(1,args.steps+1):
        model.train(); starts=torch.randint(0,len(tr)-129,(32,))
        x=torch.stack([tr[s:s+128] for s in starts]).to(device); y=torch.stack([tr[s+1:s+129] for s in starts]).to(device)
        loss=F.cross_entropy(model(x,task='language').reshape(-1,len(chars)),y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); sched.step()
        if step%500==0: print(step,loss.item(),flush=True)
    model.eval(); losses=[]
    with torch.no_grad():
        for _ in range(20):
            starts=torch.randint(0,len(va)-129,(16,)); x=torch.stack([va[s:s+128] for s in starts]).to(device); y=torch.stack([va[s+1:s+129] for s in starts]).to(device)
            losses.append(F.cross_entropy(model(x,task='language').reshape(-1,len(chars)),y.reshape(-1)).item())
    metrics={'task':'language','parameters':sum(q.numel() for q in model.parameters()),'vocab_size':len(chars),'valid_loss':float(np.mean(losses)),'fine_tune_steps':args.steps,'device':str(device),'dtype':'float32'}
else:
    z=np.load(args.physics_data); tr=torch.tensor(z['train'],dtype=torch.float32); te=torch.tensor(z['test'],dtype=torch.float32)
    for step in range(1,args.steps+1):
        model.train(); ids=torch.randint(0,tr.shape[0],(32,)); starts=torch.randint(0,tr.shape[1]-64,(32,))
        x=torch.stack([tr[i,s:s+64] for i,s in zip(ids,starts)]).to(device); y=torch.stack([tr[i,s+1:s+65] for i,s in zip(ids,starts)]).to(device)
        loss=torch.mean((model(x,task='physics')-y)**2)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); sched.step()
        if step%500==0: print(step,loss.item(),flush=True)
    model.eval(); preds=[]; truths=[]; persists=[]
    with torch.no_grad():
        for i in range(0,1000,50):
            x=te[i:i+50,:-1].to(device); y=te[i:i+50,1:].to(device); preds.append(model(x,task='physics')[:,31:].cpu()); truths.append(y[:,31:].cpu()); persists.append(x[:,31:].cpu())
    pred=torch.cat(preds); truth=torch.cat(truths); persist=torch.cat(persists)
    metrics={'task':'physics','parameters':sum(q.numel() for q in model.parameters()),'test_one_step_rmse':float(torch.sqrt(torch.mean((pred-truth)**2))),'persistence_rmse':float(torch.sqrt(torch.mean((persist-truth)**2))),'fine_tune_steps':args.steps,'device':str(device),'dtype':'float32'}
print(json.dumps(metrics,indent=2))
torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'itos':chars,'config':ck['config'],'metrics':metrics},args.out)
Path(args.out.replace('.pt','-metrics.json')).write_text(json.dumps(metrics,indent=2)+'\n')
