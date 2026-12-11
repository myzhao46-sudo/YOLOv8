"""Passive PyTorch ZIP reader: never import or execute serialized model classes.

Only fixed local implementations of tensor rebuilding and inert object records
are allowed. Unknown globals/reducers fail closed. No torch.load(False).
"""
import io
import pickle
import zipfile
from collections import OrderedDict
import torch


class Node:
    def __init__(self,*args,**kwargs): self._passive_args=(args,kwargs)
    def __setstate__(self,state):
        if not isinstance(state,dict): raise ValueError('Non-dict object state')
        self.__dict__.update(state)


def inert_getattr(obj,name):
    if not isinstance(obj,Node) or not isinstance(name,str):
        raise ValueError('Unexpected getattr reducer')
    ref=Node(); ref._passive_method=name
    return ref


def tensor_rebuild(storage,offset,size,stride,requires_grad=False,backward_hooks=None,metadata=None):
    if backward_hooks or metadata: raise ValueError('Tensor hooks/metadata unsupported')
    t=torch.as_strided(storage,tuple(size),tuple(stride),storage_offset=offset)
    t.requires_grad_(requires_grad)
    return t


def parameter_rebuild(data,requires_grad,backward_hooks):
    if backward_hooks: raise ValueError('Parameter hooks unsupported')
    return torch.nn.Parameter(data,requires_grad=requires_grad)


CLASSES={
 'ultralytics.nn.tasks':{'YOLOESegModel','YOLOEModel'},
 'ultralytics.nn.modules.head':{'YOLOESegment','YOLOEDetect'},
 'ultralytics.nn.modules.block':{'BNContrastiveHead','Bottleneck','C2f','DFL','Proto','SPPF'},
 'ultralytics.nn.modules.conv':{'Concat','Conv'},
 'torch.nn.modules.activation':{'SiLU'},
 'torch.nn.modules.batchnorm':{'BatchNorm2d'},
 'torch.nn.modules.container':{'ModuleList','Sequential'},
 'torch.nn.modules.conv':{'Conv2d','ConvTranspose2d'},
 'torch.nn.modules.linear':{'Identity'},
 'torch.nn.modules.pooling':{'MaxPool2d'},
 'torch.nn.modules.upsampling':{'Upsample'},
}


def load_passive(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None: raise ValueError('ZIP CRC failure')
        pk=next(n for n in z.namelist() if n.endswith('/data.pkl'))
        prefix=pk[:-len('data.pkl')]; storages={}; classes={}
        if prefix+'byteorder' in z.namelist() and z.read(prefix+'byteorder')!=b'little':
            raise ValueError('Non-little-endian checkpoint unsupported')
        class PassiveUnpickler(pickle.Unpickler):
            def find_class(self,module,name):
                key=(module,name)
                fixed={('collections','OrderedDict'):OrderedDict,
                       ('__builtin__','set'):set,('builtins','set'):set,
                       ('__builtin__','getattr'):inert_getattr,('builtins','getattr'):inert_getattr,
                       ('torch','Size'):torch.Size,
                       ('torch._utils','_rebuild_tensor_v2'):tensor_rebuild,
                       ('torch._utils','_rebuild_parameter'):parameter_rebuild}
                if key in fixed: return fixed[key]
                if module=='torch' and name in ['FloatStorage','HalfStorage','LongStorage']:
                    return {'FloatStorage':torch.float32,'HalfStorage':torch.float16,'LongStorage':torch.int64}[name]
                if name in CLASSES.get(module,set()):
                    if key not in classes: classes[key]=type(name,(Node,),{'_passive_class':module+'.'+name})
                    return classes[key]
                raise ValueError(f'Unapproved pickle global: {module}.{name}')
            def persistent_load(self,pid):
                kind,dtype,key,location,count=pid
                if kind!='storage' or dtype not in [torch.float32,torch.float16,torch.int64]:
                    raise ValueError(f'Unsupported storage {pid}')
                if key not in storages:
                    raw=bytearray(z.read(prefix+'data/'+key))
                    size=torch.empty((),dtype=dtype).element_size()
                    if len(raw)!=count*size: raise ValueError('Storage byte length mismatch')
                    storages[key]=torch.frombuffer(raw,dtype=dtype) if count else torch.empty(0,dtype=dtype)
                return storages[key]
        return PassiveUnpickler(io.BytesIO(z.read(pk))).load()


def modules(node,prefix=''):
    yield prefix,node
    for name,child in node.__dict__.get('_modules',{}).items():
        if child is not None: yield from modules(child,prefix+('.' if prefix else '')+name)


def state(node):
    sd={}; params={}
    for prefix,m in modules(node):
        for field in ['_parameters','_buffers']:
            for name,value in m.__dict__.get(field,{}).items():
                if value is not None:
                    k=prefix+('.' if prefix else '')+name; sd[k]=value
                    if field=='_parameters': params[k]=value
    return sd,params


def plain(v):
    if isinstance(v,torch.Tensor):
        return {'shape':list(v.shape),'dtype':str(v.dtype),'requires_grad':v.requires_grad,
                **({'value':v.detach().flatten().tolist()} if v.numel()<=16 else {})}
    if isinstance(v,Node): return {'class':getattr(type(v),'_passive_class','passive_method')}
    if isinstance(v,dict): return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,set)): return [plain(x) for x in v]
    if v is None or isinstance(v,(str,int,float,bool)): return v
    return {'type':type(v).__name__}
