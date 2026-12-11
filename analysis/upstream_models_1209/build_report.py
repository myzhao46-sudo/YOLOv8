import csv,json
from pathlib import Path

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def read(name): return json.loads((OUT/name).read_text(encoding='utf-8-sig'))
models={k:read(k+'_inspection.json') for k in ['old','A','B']}
summary=read('inspection_summary.json'); comparisons=read('weight_comparison_summary.json')
env=read('environment.json'); git=read('git_environment.json'); inv=read('inventory.json')
layers=list(csv.DictReader((OUT/'layers.csv').open(encoding='utf-8-sig')))
def fmt(n): return f'{n:,}'
def ref(path,line): return f'[{path}:{line}]({(ROOT/path).as_posix()}:{line})'
def bothparts(k,parts): return sum(models[k]['components'][c]['parameters'] for c in parts)

rows=[
('模型类型','YOLOESegModel＋YOLOESegment','YOLOEModel＋YOLOEDetect','纯state_dict；模型类未保存，结构对应YOLOE-v8-L未融合提示网络'),
('实际大小',*[f"{models[k]['file_bytes']/1e6:.3f} MB / {models[k]['file_bytes']/2**20:.3f} MiB" for k in models]),
('模型规模','【推断】YOLOE-v8-S结构：depth约0.33、width0.5；yaml.scale为空','【确认】yaml.scale=l，YOLOE-v8-L','【推断】0–21层与A键/shape完全一致，L型网络'),
('参数量',*[fmt(models[k]['parameters'])+('（按标准参数键归类）' if k=='B' else '') for k in models]),
('state_dict键数',*[str(models[k]['state_keys']) for k in models]),
('权重精度','FP16；BN计数INT64，少量非state属性FP32','FP16；BN计数INT64，少量非state属性FP32','FP32；BN计数INT64'),
('输入分辨率','train_args.imgsz=640；并非固定输入限制','train_args.imgsz=640；并非固定输入限制','权重未保存imgsz；README声明蒸馏224×224'),
('输入通道/stride','3；8/16/32','3；8/16/32','首层in=3；stride按A同构推断8/16/32，权重未保存stride属性'),
('类别数','model.nc=head.nc=yaml.nc=3','model.nc=head.nc=yaml.nc=5','未保存nc；head的512输出是特征维度，不是512个类别'),
('类别名称','0 ship；1 harbor；2 tank','0 ship；1 airplane；2 oil_tank；3 harbor；4 airport','未保存names/类别ID映射'),
('Backbone 0–9',*[fmt(bothparts(k,['backbone_0_8','SPPF_9']))+'参数' for k in models]),
('Neck 10–21',*[fmt(models[k]['components']['neck_10_21']['parameters'])+'参数' for k in models]),
('Head 22','YOLOESegment，含proto/cv5；2,771,705参数','YOLOEDetect，固定5类；5,586,655参数','检测/对比/文本投影/视觉提示头；13,118,390参数'),
('文本特征','无独立pe/txt_feats；文本类别已融合到3通道分类卷积','无独立pe/txt_feats；文本类别已融合到5通道分类卷积','有reprta投影参数；无类别embedding或文本编码器权重'),
('视觉提示','未保存savpe','未保存savpe','保存savpe.*（5,562,336参数）'),
('Checkpoint内容','model＋train_args/train_results等；ema/optimizer=None','model＋train_args/train_results等；ema/optimizer=None','688个张量；无model对象/epoch/train_args/optimizer'),
('训练状态','记录200行历史；epoch=-1；模型eval，参数requires_grad=False','记录160行历史；epoch=-1；模型eval，参数requires_grad=False','存储张量requires_grad=False；不能据此恢复蒸馏冻结策略'),
('精确恢复训练','不可恢复原optimizer/scaler等连续状态','不可恢复原optimizer/scaler等连续状态','无蒸馏optimizer/教师/queue/调度/RNG，不可精确恢复'),
('直接推理条件','3类融合头已有；当前代码缺pe时有80类回退风险，需兼容处理','5类融合头已有；当前旧3类加载入口不能直接替换，需兼容处理','不能仅用此文件直接预测；需模型结构、类别/提示及有证据的下游检测训练')]
lines=['# 上游1209模型检查报告','',
'检查日期：2026-12-10。只做CPU读取、结构/权重分析和本地代码审阅；未运行模型前向、训练、蒸馏、微调或数据集测试。未安装/升级依赖、下载模型、改动权重、改分支、提交或修改训练/推理核心代码。','',
'结论标记：**【实际读取确认】**指本地文件字段/张量/代码可复核；README等上游说明只确认“文件这样记载”，不等同训练事实独立验证。**【根据结构或权重合理推断】**是解释；**【当前无法确认】**保留缺口。','',
'## 第一部分：三个模型基础信息对照','',
'**关键结论：A是已完成5类检测训练、文本提示已融合的YOLOE-L，保存类别不含bridge；B不是“仅骨干张量”，而是包含骨干、neck及未融合提示检测头的完整网络state_dict。A更适合作为下一步保留已有检测知识的教师/起始模型候选，但不能直接塞进当前硬编码旧3类分割模型的入口。**','',
'|检查项目|原始best.pt|best_1209.pt（A）|distill_backbone_224_v1（B）|','|---|---|---|---|']
lines+=['|'+'|'.join(row)+'|' for row in rows]
lines+=['', '### 文件身份与读取安全','', '|权重|完整路径|字节数|SHA256|','|---|---|---:|---|']
for k,v in models.items(): lines.append(f'|{k}|{v["path"]}|{v["file_bytes"]}|{v["sha256"]}|')
lines += ['',f'【实际读取确认】Git分支 `{git["branch"]}`；提交 `{git["commit"]}`；初始/检查时无已跟踪修改。实际Python `{env["python"]}`，Python3.10.11、Torch{env["torch"]}、Torchvision{env["torchvision"]}；Torch CUDA构建{env["torch_cuda_build"]}，本轮CUDA_VISIBLE_DEVICES=-1，未占用GPU。',
f'Ultralytics导入路径 `{env["ultralytics_import"]}`，当前源码版本{env["ultralytics"]}；旧权重/A记录的保存版本均为8.3.39。未在注册环境/常见位置找到y8distill，仓库引用的是旧DOCTOR电脑的路径，故复用已有.venv；没有全盘搜索。',
'旧/A pickle含Ultralytics模型对象，未将它们加入执行型allowlist，也未用普通torch.load(weights_only=False)打开。passive_checkpoint.py只允许固定的CPU张量重建函数，将模型类替换为无行为记录；未知global立即拒绝。B使用torch.load(weights_only=True,map_location="cpu")。全部ZIP CRC通过、张量有限、源文件末次SHA256不变。',
'首次导入Ultralytics时配置目录尚未创建，库曾将settings.json写到其回退位置；已将本次新建文件移入分析目录并清理该回退文件，后续设置限定在本目录runtime_settings。没有改动已有核心代码。','',
'## 第二部分：B文件夹内部文件及关系','',
'用户输入的路径中缺少一个目录分隔符；实际采用已存在的 `distill_backbone_224_v1/distill_backbone_224.pt`。该文件夹递归检查只有以下5个文件，无额外子目录、last/best checkpoint、训练CSV或数据YAML。另有同级tar.gz压缩包。','',
'|文件|作用与核验|','|---|---|',
'|distill_backbone_224.pt|唯一实际权重，205,120,163字节，688键FP32/INT64；后续应从此文件加载初始化，不应将tar.gz当模型|',
'|load_backbone.py|构建yoloe-v8l-seg-det.pt后去一个model.前缀、strict=False加载；--check会跑224前向；本轮仅阅读未执行，避免自动下载|',
'|finetune_template.py|下游检测训练模板，160轮/640/AdamW；先载官方模型再载B。它不是本次蒸馏的训练日志。脚本读取names并打印，但没有显式调用set_classes；后续依赖YOLOE训练器如何设置语义，需要进一步审计|',
'|README.md|说明蒸馏来源、配方、适用范围及宣称指标；见下表，均是上游文档证据|',
f'|MD5SUMS.txt|预期/实测均为 `{env["B_MD5"]}`，一致|',
'|同级distill_backbone_224_v1.tar.gz|147,149,226字节；逐项读取归档、不解压执行；所有文件内容SHA256与现有解压文件一致，无第二套隐藏权重|','',
'### distill / backbone / 224 / v1能说明什么','',
'|问题|证据及可信边界|','|---|---|',
'|distill|【实际读取确认：README记载】DINOv3 ViT-H/16+域适应教师→YOLOE-L学生，38,326张无标签SAR/RGB/IR（34.4%/54.7%/10.9%），100轮、batch64、4×A100；无原始蒸馏日志或教师权重，本轮无法独立核验|',
'|蒸馏层/损失|README写只更新学生0–8层，全局队列KL＋局部token自相似KL，T=0.07、queue8192；实际.pt未保存teacher/student身份hash、loss超参、queue、梯度冻结标记|',
'|backbone|表示宣称蒸馏的更新范围，不是文件只含backbone：实际0–22层均有权重，0–8层只占19,151,680参数；未发现额外DINO教师或独立蒸馏投影网络。reprta/savpe属于YOLOE提示头，不能自动称为蒸馏loss模块|',
'|224|README明确指蒸馏输入224×224。state_dict无imgsz字段；0–21层是卷积/上采样/拼接/SPPF，没有固定224空间位置嵌入。按结构可处理更大、满足stride约束的输入；高分辨率效果/显存未验证|',
'|v1|目录版本标签，文件未保存进一步版本血缘，不能推断第几轮或数据集版本|',
'|未下游微调|README明确如此声明；B没有类别映射、融合5类卷积或下游训练历史，结构与未融合初始化一致，但仅凭权重不能证明从未接受任何检测预训练。neck/head可能继承官方初始化，不能称其全随机或绝对没有任何检测知识|',
'|README性能|0.9274/0.7129为其声称“蒸馏＋160轮微调”后的test指标，不是裸B的性能，也不是本轮实测。A内train_metrics为0.93365/0.71852，口径/划分不同，不能混用|']

lines += ['', '## 第三部分：网络结构、保存精度及训练证据','',
'### 实际层级与通道','',
'下面A的模块属性来自被动读取；B的0–21层类型/路由按与A完全一致的键形状及本地YOLOE-v8 YAML推断，未保存可执行网络类。空间stride通过已保存卷积stride、Upsample和路由计算，非前向实测。所有层的内部模块及参数详见layers.csv、A_modules.csv、old_modules.csv、*_tensors.csv。SPPF虽然在YAML backbone中，本报告另列第9层，以区分README的“只蒸馏0–8”。','',
'|层|A模块|from|输入通道|输出通道|空间stride|内部Bottleneck重复|A参数量|B参数量|','|---:|---|---|---|---|---|---:|---:|---:|']
brows=list(csv.DictReader((OUT/'B_tensors.csv').open(encoding='utf-8-sig')))
blayers=[]
for r in [r for r in layers if r['model']=='A']:
    i=int(r['layer']); bparam=sum(int(x['numel']) for x in brows if x['key'].startswith(f'model.{i}.') and x['parameter']=='True')
    repeat=r['internal_repeats'] if r['type']=='C2f' else '—'
    cout=r['out_channels'] if i<22 else '5类；框分支64'
    lines.append(f'|{i}|{r["type"]}|{r["from"]}|{r["in_channels"]}|{cout}|{r["spatial_stride_inferred"]}|{repeat}|{fmt(int(r["parameter_numel"]))}|{fmt(bparam)}|')
    blayers.append({**r,'model':'B','type':r['type']+' (structure inferred)','parameter_numel':bparam,
                   'state_bytes':sum(int(x['bytes']) for x in brows if x['key'].startswith(f'model.{i}.')),
                   'out_channels':r['out_channels'] if i<22 else '512 embedding; semantic nc not saved'})
with (OUT/'B_inferred_layers.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(blayers[0]));w.writeheader();w.writerows(blayers)
lines += ['', 'A/B骨干是Conv＋C2f而非ViT；教师DINOv3 ViT并没有作为第二个网络被打包。A的骨干C2f重复次数为3/6/6/3，neck为3；旧模型为1/2/2/1，neck为1，与S型缩放一致。A的保存yaml明确l；旧模型yaml.scale为空，S规模由实际通道/重复推断，不依据文件名。',
'A/B的neck为FPN/PAN式上采样、Concat、C2f及下采样路径；A head有3尺度框回归、DFL和固定5类分支，无proto/cv5分割支路。旧head还有32维mask系数及proto（npr=128），是分割模型。B没有proto/cv5，但保留文本reprta与视觉savpe。',
'A head.no=69=64个DFL分布logit＋5类；解码框预测是4个框坐标＋5类分数。旧head.no=67=64＋3，另有32个mask系数。B的cv3末层为512维，与文本提示做相似度后才得到N类；不能据512或文件名猜测nc=80/5。','',
'### 参数/存储空间拆解','', '|组成|旧模型参数|A参数|B参数|A state字节|B state字节|','|---|---:|---:|---:|---:|---:|']
for c in ['backbone_0_8','SPPF_9','neck_10_21','head_22']:
    lines.append('|'+c+'|'+ '|'.join(fmt(models[k]['components'][c]['parameters']) for k in models)+'|'+ '|'.join(fmt(models[k]['components'][c]['bytes']) for k in ['A','B'])+'|')
lines += ['', '【实际读取确认】A的FP16 state浮点元素为43,680,159个，另97个INT64计数；B为51,219,606个FP32元素及110个INT64计数。A浮点state约87.360 MB，B约204.878 MB。',
'将A同一state浮点权重从FP16改为FP32，理论增加87.360 MB；B比该FP32版A还多约30.158 MB张量（未融合512维分类投影、reprta、savpe及BN等）。因此文件差主要是**精度翻倍＋提示结构不同**，不是optimizer/EMA/教师导致。A额外保存的anchors/strides等直接张量约55.6 KB，pickle/头部也有小额开销。',
'B head各参数数：cv2=861,120，cv3=5,116,416，DFL=16，cv4=3,078，reprta=1,575,424，savpe=5,562,336；A head总5,586,655，B总13,118,390，差7,531,735参数。A的reprta已替换Identity、cv4为已融合空参数模块、无savpe。A的head.np仍记录构建时13,118,390，已过时；本报告采用实际保存参数之和，不采用这个旧计数字段。',
'**80MB与140MB最初并非同口径比较：A是87.668 MB（83.607 MiB）.pt；“约140MB”实际是147.149 MB（140.332 MiB）gzip包，解压权重205.120 MB（195.618 MiB）。** README的“43.6M全模型”更接近A融合后43.634M，而B本体实际约51.165M，不能照抄README数值作为B参数量。','',
'### 训练元数据','',
'【实际读取确认】旧/A都含date、version、epoch、best_fitness、model、ema、updates、optimizer、train_args、train_metrics、train_results等字段，但ema/optimizer/updates/best_fitness均None，epoch=-1。比较均选择model，不存在可选EMA副本；不代表训练过程中从未使用EMA。字段形态符合导出/strip后的训练产物。',
'旧模型：date=2026-04-11T00:45:48.394008，version=8.3.39，task=segment，epochs=200；train_results有epoch1–200的200条记录。data指向mix3_modals_ship315_real_3cls.yaml，model指向distilled_weights_fixed_final.pt。这些记录支持三类分割训练经历，但未提供原数据/初始化文件可核验。',
'A：date=2026-12-08T20:04:00.270986，version=8.3.39，task=detect，epochs=160，train_results有epoch1–160的160条记录；data=/home/cloud/tangting/data/mixedV3_final/data.yaml；model=/home/cloud/tangting/660/weights/yoloe-v8l-seg-det.pt；name=yoloe_ft_distill224_b32；train_pe_path=/home/cloud/tangting/660/out/pe_5cls.pt。',
'A保存的配方：freeze=None、imgsz640、batch32、device0,1,2,3、AdamW、lr0=.001、weight_decay=.025、seed0、AMP=True。当前所有参数requires_grad=False属于保存状态，不等于训练时全部冻结。实际最佳checkpoint来自哪一轮，epoch=-1无法直接确定；history存在不等于checkpoint一定是第160轮末态。',
'B只有张量字典，无data.yaml、train_args、epoch、teacher SHA、蒸馏训练代码或optimizer；交付模板的160轮是未来下游微调配方，不是B已完成的训练证据。README的100轮蒸馏历史、teacher类型与384对照不能由.pt独立证明。','',
'## 第四部分：实际参数相似性','',
'【实际读取确认】B键全以model.model.开头，只去除一个model.前缀映射为A/旧模型的model.N；不按shape乱配不同层。比较前将浮点张量统一为FP32，点积/平方和用FP64累计。relative L2=||右−左||₂/||左||₂；余弦是所有匹配元素拼接后的聚合量，不是逐张量余弦平均。参数统计与BN缓冲分开；主表只计同键同形的浮点参数，范围以CSV为准。','',
'|比较|同键同形（含buffer）|shape不匹配|左独有|右独有|匹配参数元素|完全相同参数张量|相同元素占比|参数余弦|相对L2|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,v in comparisons.items():
    c=v['counts'];m=v['metrics']['parameters_only']
    lines.append(f'|{key}|{c.get("matched",0)}|{c.get("shape_mismatch",0)}|{c.get("left_only",0)}|{c.get("right_only",0)}|{fmt(m["matched_numel"])}|{m["exact_tensor_count"]}/{m["matched_float_tensors"]}|{100*m["exact_element_fraction"]:.6f}%|{m["cosine"]:.6f}|{m["relative_L2_left_denominator"]:.6f}|')
lines += ['', '旧模型与新模型只匹配3,704,272个参数元素，约占旧模型31.4%、A8.49%；通道/深度差异很大，表中旧→新余弦不能当完整网络的整体相似性。唯一完全相同的参数张量为固定DFL投影，不是训练继承的有力证据。逐键缺失/额外/shape不符完整列表在三份*_vs_*.csv/JSON。','',
'|比较/分区|同形键数|shape不符|左独有|右独有|','|---|---:|---:|---:|---:|']
for pair,v in comparisons.items():
    for comp,c in v['counts_by_component'].items():
        lines.append(f'|{pair}/{comp}|{c.get("matched",0)}|{c.get("shape_mismatch",0)}|{c.get("left_only",0)}|{c.get("right_only",0)}|')
lines += ['', '### A与B的关键判断','',
'A/B的0–8层294键、SPPF第9层12键、neck10–21层204键，均100%键名/shape匹配。因此仅抽取对应backbone，可结构完整地加载到A，不需要随机补骨干层；**这指可加载性，不是权重相同，也不保证换完后保持A检测性能**。',
'head中79键同形，6键shape不同：三个尺度的model.22.cv3.{0,1,2}.2.weight从B的(512,256,1,1)变为A的(5,256,1,1)，bias从512变为5。B额外93键属于cv4、reprta.m、savpe；A整模型直接load B时即使strict=False，shape冲突仍会报错。','',
'|A/B匹配参数分区|参数元素数|完全相同张量|余弦|相对L2|','|---|---:|---:|---:|---:|']
for c in ['backbone_0_8','SPPF_9','neck_10_21','head_22']:
    m=comparisons['A_vs_B']['metrics'][c+'_parameters']
    lines.append(f'|{c}|{fmt(m["matched_numel"])}|{m["exact_tensor_count"]}/{m["matched_float_tensors"]}|{m["cosine"]:.6f}|{m["relative_L2_left_denominator"]:.6f}|')
lines += ['', '【根据结构或权重合理推断】A/B属于兼容的L型骨干/neck家族，但不能称为相同或高度接近的骨干：0–8层参数余弦仅0.538495、相对L2=0.855509，147个参数张量无一完全相同。只比较卷积权重的全局余弦约0.416796。差异远不止FP16舍入，CSV也记录B转为A dtype后是否相同。',
'A的run名ft_distill224_b32、160轮配方、5类融合结构，与B文档描述相容，支持“可能走过相似蒸馏→微调流程”。**【当前无法确认】A是否由本次交付的这一份B初始化**：没有B SHA写入A、原微调日志/加载报告或原初始化副本；当前相似度既不能证明直接继承，也不能排除长期全参微调后的差异。','',
'## 第五部分：与当前项目的兼容性','',
'### 类别、文本与直接推理','',
'【实际读取确认】A的model.names/yaml.nc/head.nc、三尺度实际5通道分类卷积彼此一致：0 ship、1 airplane、2 oil_tank、3 harbor、4 airport。含ship/harbor；没有字面类别tank，也没有bridge。oil_tank是否与旧tank同一标注口径必须询问上游，不能仅凭语言相似合并。保存的5类与训练配置/PE路径相互支持，但不能推断全部预训练中从未见过其他概念。',
'旧/A的is_fused=True表示**文本提示融合**，不是全部Conv/BN都已融合；骨干仍保存BN。独立pe/txt_feats/clip_model权重均未保存。通过“文本向量×图像embedding投影”形成的固定分类卷积已经承载各类语义，不能通过改names或set_classes任意变成bridge/6类头。',
'当前代码的融合逻辑见 '+ref('ultralytics/ultralytics/nn/modules/head.py',1033)+'、'+ref('ultralytics/ultralytics/nn/modules/head.py',1050)+'；BNContrastiveHead融合后forward_fuse直接返回分类logit，见 '+ref('ultralytics/ultralytics/nn/modules/block.py',799)+'。B保留reprta/savpe，但没有类别prompt张量；“有文本模块”不等于“已有ship等类别”。',
'**静态代码发现的直接推理障碍：** 当前8.4.32的 '+ref('ultralytics/ultralytics/nn/tasks.py',1139)+' 在没有pe/tpe/vpe时回退到[1,80,512]；'+ref('ultralytics/ultralytics/nn/modules/head.py',1148)+' 会用输入prompt长度重设nc，再reshape分类输出。旧/A没有pe，但融合输出只有3/5通道，80类回退与实际通道不一致，可能报错或错误解释输出。这是当前源码与旧8.3.39导出对象的兼容风险，本轮未前向，不能写“已直接推理通过”。',
'模型内层set_classes（'+ref('ultralytics/ultralytics/nn/tasks.py',1124)+'）设置pe/nc/names，却不把融合3/5类Conv重建为新类别；YOLOE外层set_classes（'+ref('ultralytics/ultralytics/models/yolo/model.py',306)+'）在名称集合相同时直接跳过内部设置，所以仅再传相同names也不保证补出缺失pe。get_text_pe会进入文本编码器构建（'+ref('ultralytics/ultralytics/nn/tasks.py',1020)+'），存在额外编码器/权重依赖。本轮未调用。',
'对于A固定5类推理，已融合分类器在语义上不需要重新生成CLIP文本，但当前代码仍需正确的5类上下文/兼容路径。若以后新增bridge，需要未融合检测头/原语义投影或明确扩展的新类别分支并训练；单纯把names追加bridge不会产生有效bridge检测器。B需要匹配结构、语义提示/类别定义，以及有证据的下游检测适配，不能直接承担已训练5类教师职责。','',
'### 旧入口的具体不兼容','',
'|入口|当前绑定|换A/B的影响|','|---|---|',
f'|{ref("tools/harbor_poc/core.py",29)}|断言YOLOESegModel、names=ship/harbor/tank、融合分类输出3|A是YOLOEModel/5类，B是dict，都会失败|',
f'|{ref("tools/harbor_poc/core.py",36)}|将旧seg头改为Detect，并复制classifier row1作为harbor|A的row1是airplane，harbor为row3；只绕过断言会引入严重类别错配|',
f'|{ref("tools/eval/eval_teacher_ship_external.py",95)}|要求segment、旧3类并计算原始PE|A是detect/5类；需另审类别/提示兼容，不可照旧调用|',
f'|{ref("tools/eval/eval_late_fusion_ship_bridge.py",229)}|prepare_ship_expert要求YOLOESegModel/YOLOESegment；ship取ID0|A的ship仍ID0，但结构/类别断言先失败；B没有语义映射|',
f'|{ref("tools/datasets/build_bridge_ship_distill_2cls_v2.py",162)}|ship教师同样绑定旧seg三类及set_original_classes|不能仅改权重路径；伪标签类别映射需重审|',
'|D:/YOLOv8_bridge_plugin_proto/tools/bridge_plugin_proto/step3_rgb/plugin.py:10|load_base断言DetectionModel＋Detect、bridge单类，并核对E_base SHA|A/B均不满足；本轮未改这一入口，也未替换bridge专家|']
lines += ['', '### 检索与可拆卸插件迁移需要重新核对','',
'【根据结构或权重合理推断】六个层号仍存在，但通道改变，已有E_base插件参数和特征缓存不能复用。B的层号/类型按与A的同构权重推断；尚未为B执行构图或高分辨率前向。','',
'|层|功能/stride|旧YOLOE-S输出|原bridge YOLOv8m输出（既有核验）|新A/B输出|','|---:|---|---:|---:|---:|',
'|4|C2f / 8|128|192|256|','|6|C2f / 16|256|384|512|','|9|SPPF / 32|512|576|512|',
'|15|P3 C2f / 8|128|192|256|','|18|P4 C2f / 16|256|384|512|','|21|P5 C2f / 32|512|576|512|',
'整图GAP由576维变为512维，三尺度实例拼接由1152维变为1280维；LetterBox/GT映射、RoIAlign stride及输出类型都需在后续新底模上重新验证。1024输入按拓扑推断P3/P4/P5为128/64/32空间尺寸；224输入第8层为7×7。不能把224当作强制输入限制。',
'六个P2位置仍可作为候选；若维持C//4、带bias的Down/Up卷积，通道配置对应理论可训练参数593,024（原为518,976），本轮未实际安装。必须重新构建适配器、核对YOLOE图路由/检测loss/类上下文，冻结底模及BN、关闭破坏逐元素不变的EMA/原位融合，再重新做alpha=0、卸载、新进程重载等验收。',
'现有缓存key还写死expected_channels=[576,192,384,576]（D:/YOLOv8_bridge_plugin_proto/tools/bridge_plugin_proto/step3_rgb/retrieval.py:23）；必须更换底模SHA与特征定义并重算，而非只让不同维度数组通过。A自身已文本融合，与旧方案所说“未融合底模”需区分：本轮P2的no_fuse仅阻止后续Conv/BN融合，不能恢复已删除的文本/视觉提示分支。',
'对于已有5类的新场景适配，A冻结后另训P2在结构上是候选；对于新增bridge类别，还须新类别输出与监督/蒸馏方案。没有bridge的A不能自动替代已有单类bridge专家的检测能力。','',
'## 第六部分：十个问题的明确回答','',
'1. **best_1209.pt是什么？**【实际读取确认】保存版本8.3.39的YOLOEModel＋YOLOEDetect，yaml.scale=l，43,633,695参数，FP16，5类固定融合分类头；带160行检测训练历史，非分割模型。',
'2. **B保存了什么？**【实际读取确认】688张量的FP32/INT64完整网络state_dict，含0–8骨干、9 SPPF、10–21 neck、22检测及提示模块；无可执行模型对象/类别/训练状态。按标准参数键归类51,165,430参数。文档称其蒸馏只更新骨干，文件却不只存骨干。',
'3. **大小为何不同？**【实际读取确认】140MiB指gzip包，解压.pt约195.618MiB；A为83.607MiB。FP32对FP16，以及B保留约7.53M额外提示/未融合分类参数解释主要差异；不是B有optimizer/EMA/教师。',
'4. **是否明确继承？**【当前无法确认】A/B骨干和neck形状完全一致、命名和文档训练线索相容，但骨干参数余弦0.5385、相对L2约0.8555，非相同/高度接近权重；没有初始化hash或日志证明本份B是A直接祖先。',
'5. **分别有哪些类？**【实际读取确认】旧：0 ship/1 harbor/2 tank；A：0 ship/1 airplane/2 oil_tank/3 harbor/4 airport；B没有names/nc/类别提示，不可赋予类别列表。',
'6. **A已有bridge吗？**【实际读取确认】保存的names无bridge，实际三尺度分类卷积均5通道且与上述5类一致，没有独立bridge输出。至于预训练是否曾见过bridge概念【当前无法确认】。',
'7. **谁更适合冻结教师？**【根据结构合理推断】A更合适：已有5类检测训练证据及固定分类器；B不具备这套已训练类别语义。A仍需处理当前版本类上下文兼容、旧入口seg/3类断言及类别ID映射，不能直接覆盖best.pt。',
'8. **谁更适合增量学习初始底模？**若目标是保留已有5类检测能力再增bridge，优先A作为起点/教师；若研究蒸馏初始化或需要未融合文本/视觉提示分支，B可做初始化对照，但须先建立下游类别能力。最有价值的补充是**与A同轮、同权重的未融合checkpoint及PE**，而非假设B就是未融合A。',
'9. **B能直接检测吗、缺什么？**【实际读取确认＋结构推断】单独.pt不能直接YOLOE.predict。它不是缺少所有neck/head张量，而是缺少模型构建定义/保存的类别信息/文本embedding及可确认的下游训练状态；需匹配版本结构、目标类别和prompt配置、训练/验证证据。现成模板可能自动下载官方权重，本轮未执行。',
'10. **还缺哪些信息？**见以下清单。','',
'### 建议向上游索取（本轮未发送任何消息）','',
'- A生成时的完整代码commit、精确Ultralytics修改、未融合A checkpoint与pe_5cls.pt；当前8.4.32与导出8.3.39之间的推荐加载/推理方法。',
'- A微调初始化文件的SHA256、load_state_dict缺失/额外键日志，是否直接使用这份B；融合/裁剪savpe前后的导出脚本。',
'- B真实蒸馏配置、teacher checkpoint及域适应过程、学生官方初始化版本/SHA、训练日志、层冻结记录、KL/global queue/local token的准确实现。',
'- mixedV3_final/data.yaml与实际训练/验证/测试清单、5类标注定义；oil_tank与旧tank关系；文档0.9274与A内0.93365分别属于哪一划分/哪一轮/哪一产物。',
'- 若需精确resume，索取未strip的optimizer/scaler/scheduler/RNG状态；当前三个文件均不足以精确恢复原训练。',
'- 后续获准后才做当前代码上的CPU小前向/加载兼容验收与独立性能基线。当前没有新增数据集分数，不依据上游宣称指标保证本地效果。','',
'## 可复核附件','',
'- inventory.json / inventory.csv：8个指定文件（3个权重、4个说明/脚本及tar.gz）的大小与SHA256。',
'- archive_members.json：归档内部清单及与解压内容逐文件比对；environment.json、git_environment.json：环境证据。',
'- old_inspection.json、A_inspection.json、B_inspection.json：实际checkpoint字段、属性、保存YAML、完整训练历史和dtype/参数统计。',
'- old_tensors.csv、A_tensors.csv、B_tensors.csv：每个权重/缓冲的名称、shape、dtype、字节、有限性。',
'- layers.csv、B_inferred_layers.csv、old_modules.csv、A_modules.csv：层级、模块、路由与通道；B的类/stride明确为结构推断。',
'- old_vs_A、old_vs_B、A_vs_B三套JSON/CSV：全量键映射、missing/extra/mismatch与逐张量、逐层权重差异；weight_comparison_summary.json汇总。',
'- passive_checkpoint.py、inspect_models.py、build_report.py：本轮检查脚本；inspection.log保留第一次统计脚本的stride索引异常，inspection_retry.log为修复检查脚本后的成功记录（模型源文件未改）。',
'- verification.json、validate_inspection.py：8个源文件SHA256未变；B的688个张量与weights_only安全读取逐一一致；未知pickle global拒绝测试通过；未运行前向、训练、数据集评估或GPU操作。']
(OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(OUT/'key_conclusions.json').write_text(json.dumps({
    'date':'2026-12-10','A_classes':models['A']['model_attributes']['names'],'A_has_bridge':False,
    'B_contains_neck_head':True,'B_semantic_classes_saved':False,'B_to_A_backbone_shape_compatible':True,
    'A_B_exact_lineage':'not_confirmed','A_backbone_B_cosine':comparisons['A_vs_B']['metrics']['backbone_0_8_parameters']['cosine'],
    'teacher_candidate':'A_after_loader_compatibility','incremental_candidate':'A_for_preserving_five_classes; B_for_initialization_control',
    'direct_inference_executed':False,'training_or_evaluation_executed':False,
    'critical_compatibility':'fused 3/5-channel heads have no pe; current get_cls_pe defaults to 80; legacy loaders hard-code seg/3 classes',
    'report':str(OUT/'report.md')},ensure_ascii=False,indent=2),encoding='utf-8')
print('REPORT',OUT/'report.md','lines',len(lines))
