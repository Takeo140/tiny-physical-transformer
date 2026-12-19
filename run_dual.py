"""Generate text or predict a physical next state from the dual checkpoint."""
import argparse, csv
import torch
from takeo_attn.model import TakeoAttention, resolve_device, ensure_fp32
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='takeo-attn-dual.pt')
p.add_argument('--prompt',default='The '); p.add_argument('--length',type=int,default=200)
p.add_argument('--temperature',type=float,default=0.8); p.add_argument('--seed',type=int,default=1)
p.add_argument('--physics-csv',help='CSV rows of 4 state values; predicts next state instead of text')
p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
args=p.parse_args(); torch.manual_seed(args.seed); device=resolve_device(args.device); print('device:',device)
ck=torch.load(args.checkpoint,map_location=device,weights_only=False)
model=ensure_fp32(TakeoAttention(**ck['config'])); model.load_state_dict(ck['model']); model.to(device); model.eval()
if args.physics_csv:
    rows=[[float(v) for v in r] for r in csv.reader(open(args.physics_csv)) if r]
    print(model.predict_next_state(torch.tensor([rows],dtype=torch.float32,device=device))[0].cpu().tolist())
else:
    itos=ck['itos']; stoi={c:i for i,c in enumerate(itos)}
    prompt=torch.tensor([[stoi.get(c,stoi.get(' ',0)) for c in args.prompt]],dtype=torch.long,device=device)
    out=model.generate(prompt,max_new_tokens=args.length,temperature=args.temperature)[0].cpu().tolist()
    print(''.join(itos[i] for i in out))
