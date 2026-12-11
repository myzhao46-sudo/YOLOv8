import ast,io,json,hashlib,zipfile
from pathlib import Path
import torch
from passive_checkpoint import load_passive
torch.set_num_threads(4)
out=Path(__file__).resolve().parent; root=out.parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()
inventory=json.loads((out/'inventory.json').read_text(encoding='utf-8'))
assert all(sha(r['path'])==r['sha256'] for r in inventory)
modelpath=root/'distill_backbone_224_v1/distill_backbone_224.pt'
normal=torch.load(modelpath,map_location='cpu',weights_only=True)
passive=load_passive(modelpath)
assert normal.keys()==passive.keys() and all(torch.equal(normal[k],passive[k]) for k in normal)
fixture=io.BytesIO()
with zipfile.ZipFile(fixture,'w') as z: z.writestr('test/data.pkl',b'cbuiltins\neval\n.')
fixture.seek(0)
try: load_passive(fixture)
except ValueError as exc: assert 'Unapproved pickle global' in str(exc)
else: raise AssertionError('Unapproved global accepted')
for p in out.glob('*.py'): ast.parse(p.read_text(encoding='utf-8'))
v={'source_file_sha256_unchanged':len(inventory),'B_passive_equals_weights_only_all_tensors':len(normal),
   'unknown_global_rejected_without_execution':True,'scripts_AST_valid':True,
   'training':False,'dataset_evaluation':False,'model_forward':False,'GPU_use':False,
   'report_exists':(out/'report.md').is_file()}
(out/'verification.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
print(json.dumps(v,indent=2))
