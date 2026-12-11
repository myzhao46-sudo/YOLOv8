import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',WANDB_MODE='disabled',PYTHONDONTWRITEBYTECODE='1')
import csv, hashlib, json, math, pickletools, re, sys, tarfile, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import torch
from passive_checkpoint import load_passive, state, modules, plain, Node

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
os.environ['YOLO_CONFIG_DIR']=str(OUT/'runtime_settings')
(OUT/'runtime_settings').mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'ultralytics'))
import ultralytics
import torchvision
torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p,alg='sha256'):
    h=hashlib.new(alg)
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def csvout(name,rows):
    if not rows: return
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def category(k):
    i=int(k.split('.')[1]); return 'backbone_0_8' if i<9 else 'SPPF_9' if i==9 else 'neck_10_21' if i<22 else 'head_22'
def isparam(k): return not k.endswith(('running_mean','running_var','num_batches_tracked'))
def channel(layer):
    m=layer._modules
    if 'conv' in m: return m['conv'].in_channels,m['conv'].out_channels
    if 'cv1' in m and 'cv2' in m: return m['cv1']._modules['conv'].in_channels,m['cv2']._modules['conv'].out_channels
    return None,None


files={'old':ROOT/'ultralytics/best.pt','A':ROOT/'best_1209.pt','B':ROOT/'distill_backbone_224_v1/distill_backbone_224.pt'}
inventory=[]
for p in [files['old'],files['A'],*sorted((ROOT/'distill_backbone_224_v1').rglob('*')),ROOT/'distill_backbone_224_v1.tar.gz']:
    if p.is_file(): inventory.append({'path':str(p),'bytes':p.stat().st_size,'MB':p.stat().st_size/1e6,'MiB':p.stat().st_size/2**20,'sha256':sha(p)})
dump(OUT/'inventory.json',inventory); csvout('inventory.csv',inventory)
with tarfile.open(ROOT/'distill_backbone_224_v1.tar.gz','r:gz') as tf:
    archive=[]
    for member in tf.getmembers():
        item={'name':member.name,'bytes':member.size,'is_file':member.isfile()}
        if member.isfile():
            h=hashlib.sha256()
            with tf.extractfile(member) as f:
                for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
            item['sha256']=h.hexdigest()
            local=ROOT/'distill_backbone_224_v1'/Path(member.name).name
            item['matches_extracted']=local.is_file() and item['sha256']==sha(local)
        archive.append(item)
dump(OUT/'archive_members.json',archive)
env={'python':sys.executable,'python_version':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,
     'torch_cuda_build':torch.version.cuda,'ultralytics':ultralytics.__version__,'ultralytics_import':ultralytics.__file__,
     'CPU_only':True,'y8distill':'not found in registered/default local locations; historical paths refer to old DOCTOR machine',
     'B_MD5':sha(files['B'],'md5'),'B_MD5_expected':(ROOT/'distill_backbone_224_v1/MD5SUMS.txt').read_text().split()[0]}
dump(OUT/'environment.json',env)
states={}; summaries={}; layer_rows=[]
for label,p in files.items():
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        pk=next(n for n in z.namelist() if n.endswith('data.pkl'))
        storage_bytes=sum(x.file_size for x in z.infolist() if '/data/' in x.filename)
        globals_=sorted({arg for op,arg,pos in pickletools.genops(z.read(pk)) if op.name=='GLOBAL'})
    info={'path':str(p),'file_bytes':p.stat().st_size,'sha256':sha(p),'zip_storage_bytes':storage_bytes,'zip_crc_passed':True,'pickle_globals':globals_}
    if label=='B':
        original=torch.load(p,map_location='cpu',weights_only=True)
        assert all(isinstance(v,torch.Tensor) for v in original.values())
        assert all(k.startswith('model.model.') for k in original)
        sd={k[len('model.'):]:v for k,v in original.items()}; params={k:v for k,v in sd.items() if isparam(k)}
        info.update(save_form='pure OrderedDict state_dict',state_prefix_mapping='remove exactly one leading model.',checkpoint_keys=None,
                    parameter_classification='inferred from standard weight/bias vs BatchNorm buffer suffixes',requires_grad_note='stored tensor flags do not establish distillation freeze policy')
    else:
        ck=load_passive(p); selected='ema' if ck.get('ema') is not None else 'model'; model=ck[selected]
        sd,params=state(model); head=model._modules['model']._modules['22']
        info.update(save_form='stripped training checkpoint containing complete model object',selected_weight=selected,
                    checkpoint_keys=list(ck),metadata=plain({k:v for k,v in ck.items() if k not in ['model','ema','train_results']}),
                    ema_present=ck.get('ema') is not None,model_class=model._passive_class,model_attributes=plain({k:v for k,v in model.__dict__.items() if not k.startswith('_')}),
                    head_class=head._passive_class,head_attributes=plain({k:v for k,v in head.__dict__.items() if not k.startswith('_')}),
                    head_children={k:type(v).__name__ for k,v in head._modules.items()},
                    train_results=plain(ck.get('train_results')),
                    direct_tensor_attributes={name:{k:plain(v) for k,v in mod.__dict__.items() if isinstance(v,torch.Tensor)} for name,mod in modules(model) if any(isinstance(v,torch.Tensor) for v in mod.__dict__.values())})
        outputs={}; strides={}
        for i,layer in enumerate(model._modules['model']._modules.values()):
            c_in,c_out=channel(layer); f=layer.f; sources=[f] if isinstance(f,int) else f
            input_list=[3 if i==0 and f==-1 else outputs[i-1 if j==-1 else j] for j in sources]
            if c_in is None: c_in=input_list[0] if len(input_list)==1 else input_list
            typ=type(layer).__name__
            if typ=='Concat': c_out=sum(input_list)
            elif typ=='Upsample': c_out=input_list[0]
            outputs[i]=c_out
            source_i=sources[0]
            s=(1 if i==0 else strides[i-1]) if source_i==-1 else strides[source_i]
            if typ=='Conv': s*=layer._modules['conv'].stride[0]
            elif typ=='Upsample': s/=layer.scale_factor
            strides[i]=s
            lsd,lparams=state(layer)
            layer_rows.append({'model':label,'layer':i,'type':typ,'from':str(f),'in_channels':str(c_in),'out_channels':c_out,
                               'spatial_stride_inferred':s if i<22 else '8,16,32','internal_repeats':len(layer._modules['m']._modules) if 'm' in layer._modules else 1,
                               'parameter_numel':sum(v.numel() for v in lparams.values()),'state_bytes':sum(v.numel()*v.element_size() for v in lsd.values())})
        module_rows=[]
        for name,mod in modules(model):
            module_rows.append({'path':name,'class':mod._passive_class,'attrs':json.dumps(plain({k:v for k,v in mod.__dict__.items() if not k.startswith('_')}),ensure_ascii=False)})
        csvout(label+'_modules.csv',module_rows)
    states[label]=sd
    info.update(state_keys=len(sd),parameter_tensors=len(params),parameters=sum(v.numel() for v in params.values()),
                trainable_saved_numel=sum(v.numel() for v in params.values() if v.requires_grad),dtype_numel=dict(Counter()),state_bytes=sum(v.numel()*v.element_size() for v in sd.values()))
    dtype=defaultdict(lambda:{'numel':0,'bytes':0,'tensors':0}); parts=defaultdict(lambda:{'keys':0,'numel':0,'parameters':0,'bytes':0})
    rows=[]
    for k,v in sd.items():
        dtype[str(v.dtype)]['numel']+=v.numel(); dtype[str(v.dtype)]['bytes']+=v.numel()*v.element_size(); dtype[str(v.dtype)]['tensors']+=1
        comp=category(k); parts[comp]['keys']+=1; parts[comp]['numel']+=v.numel(); parts[comp]['parameters']+=v.numel() if k in params else 0; parts[comp]['bytes']+=v.numel()*v.element_size()
        rows.append({'key':k,'shape':str(tuple(v.shape)),'dtype':str(v.dtype),'numel':v.numel(),'bytes':v.numel()*v.element_size(),'parameter':k in params,'requires_grad':v.requires_grad,'component':comp,'finite':bool(torch.isfinite(v).all())})
    info['dtypes']=dict(dtype); info['components']=dict(parts); info['all_finite']=all(r['finite'] for r in rows)
    csvout(label+'_tensors.csv',rows); dump(OUT/(label+'_inspection.json'),info); summaries[label]=info
csvout('layers.csv',layer_rows)
comparisons={}
for left,right in [('old','A'),('old','B'),('A','B')]:
    a,b=states[left],states[right]; rows=[]; aggregates=defaultdict(lambda:defaultdict(float))
    for k in sorted(set(a)|set(b)):
        status='left_only' if k not in b else 'right_only' if k not in a else 'shape_mismatch' if a[k].shape!=b[k].shape else 'matched'
        row={'key':k,'component':category(k),'status':status,'left_shape':str(tuple(a[k].shape)) if k in a else '', 'right_shape':str(tuple(b[k].shape)) if k in b else '',
             'numel':a[k].numel() if status=='matched' else 0,'parameter':isparam(k),'exact_tensor_fp32':'','exact_elements_fp32':'','cosine':'','relative_L2_left_denominator':'','equal_after_right_to_left_dtype':''}
        if status=='matched' and a[k].is_floating_point() and b[k].is_floating_point():
            x=a[k].detach().float().reshape(-1); y=b[k].detach().float().reshape(-1)
            exact=int((x==y).sum()); n=x.numel(); eq=exact==n
            x64=x.double(); y64=y.double(); xx=float(x64@x64); yy=float(y64@y64); xy=float(x64@y64); diff=float(((x64-y64)**2).sum())
            cosine=xy/math.sqrt(xx*yy) if xx and yy else (1. if not xx and not yy else 0.)
            rel=math.sqrt(diff/xx) if xx else (0. if not diff else None)
            row.update(exact_tensor_fp32=eq,exact_elements_fp32=exact,cosine=cosine,relative_L2_left_denominator=rel,equal_after_right_to_left_dtype=bool(torch.equal(a[k],b[k].to(a[k].dtype))))
            tags=['all_floating',category(k),'layer_'+k.split('.')[1]]
            if isparam(k): tags+=['parameters_only',category(k)+'_parameters']
            if x.ndim and a[k].ndim==4: tags+=['conv_weights_only']
            for tag in tags:
                d=aggregates[tag];d['tensors']+=1;d['numel']+=n;d['exact_tensors']+=eq;d['exact_elements']+=exact;d['xx']+=xx;d['yy']+=yy;d['xy']+=xy;d['diff2']+=diff
        rows.append(row)
    stats={}
    for tag,d in aggregates.items():
        stats[tag]={'matched_float_tensors':int(d['tensors']),'matched_numel':int(d['numel']),'exact_tensor_count':int(d['exact_tensors']),
                    'exact_tensor_fraction':d['exact_tensors']/d['tensors'],'exact_element_fraction':d['exact_elements']/d['numel'],
                    'cosine':d['xy']/math.sqrt(d['xx']*d['yy']) if d['xx']*d['yy'] else None,'relative_L2_left_denominator':math.sqrt(d['diff2']/d['xx']) if d['xx'] else None}
    key=left+'_vs_'+right
    summary={'left':left,'right':right,'mapping':'model.model.N -> model.N for B only; no arbitrary shape-based matching','counts':dict(Counter(r['status'] for r in rows)),
             'counts_by_component':{comp:dict(Counter(r['status'] for r in rows if r['component']==comp)) for comp in ['backbone_0_8','SPPF_9','neck_10_21','head_22']},
             'metrics':stats,'missing_on_right':[r['key'] for r in rows if r['status']=='left_only'],'extra_on_right':[r['key'] for r in rows if r['status']=='right_only'],
             'shape_mismatch':[r for r in rows if r['status']=='shape_mismatch']}
    comparisons[key]=summary; dump(OUT/(key+'.json'),summary);csvout(key+'.csv',rows)
dump(OUT/'weight_comparison_summary.json',comparisons)
assert all(sha(x['path'])==x['sha256'] for x in inventory)
dump(OUT/'inspection_summary.json',{'models':{k:{f:v[f] for f in ['file_bytes','sha256','parameters','parameter_tensors','state_keys','state_bytes','zip_storage_bytes','dtypes','components','trainable_saved_numel','all_finite']} for k,v in summaries.items()},'source_files_unchanged':True,'archive_extracted_matches':all(m.get('matches_extracted',True) for m in archive)})
print(json.dumps({'models':{k:{f:v[f] for f in ['parameters','state_keys','components']} for k,v in summaries.items()},'comparisons':{k:{'counts':v['counts'],'parameters':v['metrics'].get('parameters_only'),'backbone':v['metrics'].get('backbone_0_8_parameters')} for k,v in comparisons.items()}},ensure_ascii=False,indent=2))
