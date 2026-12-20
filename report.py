"""Render the measured results with reportlab and a locally available Chinese font."""
from analyze import *
import os,re
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor as col
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
for key,suffix in [('regular',''),('heavy','bd')]:
    pm.registerFont(TTFont(key,os.getenv('PLAN_FONT_'+key.upper(),'C:/Windows/Fonts/msyh'+suffix+'.ttc'),subfontIndex=0))
W,H=A4
ink='#142D46'; gray='#465E71'; teal='#00796D'; blue='#28569A'; orange='#B55724'; pale='#ECF3F6'
C=canvas.Canvas('GRPO_report.pdf',pagesize=A4)
C.setTitle('具身任务规划中的 GRPO 奖励消融实验')
C.setAuthor('课程实验记录')
def box(x,y,w,h,c):
    C.setFillColor(col(c));C.rect(x,H-y-h,w,h,stroke=0,fill=1)
def t(x,y,s,size=10,c=ink,b=False,align='left'):
    face='heavy' if b else 'regular'
    C.setFont(face,size);C.setFillColor(col(c))
    width=pm.stringWidth(s,face,size)
    if align=='center':x-=width/2
    if align=='right':x-=width
    assert x+width<W-20,(s,x+width)
    C.drawString(x,H-y,s)
def line(x,y,x2,y2,c='#C9D9DE',width=.6):
    C.setStrokeColor(col(c));C.setLineWidth(width);C.line(x,H-y,x2,H-y2)
def para(y,msg,size=10.6,lead=18,x=44,w=507,c=ink):
    s=''
    for k in re.findall(r'[a-zA-Z0-9_]+(?:[.,][a-zA-Z0-9_]+)*%?|\[[0-9]+\]|.',msg):
        if pm.stringWidth(s+k,'regular',size)>w and k not in '，。；）、：！？':
            t(x,y,s,size,c)
            y+=lead;s=''
        s+=k
    if s:t(x,y,s,size,c)
    return y+lead
def title(y,s):
    t(44,y,s,13,teal,True)
def page(n,cap,head):
    if n>1:C.showPage()
    t(44,39,'深度学习    /    B2     •     具身任务规划',9,teal,True)
    t(551,39,cap,9,gray,True,'right')
    line(44,52,551,52)
    t(43,94,head,21,ink,True)
    line(44,793,551,793)
    t(44,813,'Qwen2.5-0.5B-Instruct     /     LoRA  +  GRPO                                         实验日期   2026.12.14',8.5,gray)
    t(551,813,'%02d   /   07'%n,9,teal,True,'right')
def table(y,rows,widths,h=26,fs=9.4):
    assert sum(widths)==507
    for i,row in enumerate(rows):
        if not i or i%2==0:box(44,y,507,h,ink if not i else pale)
        x=44
        for j,(s,w) in enumerate(zip(row,widths)):
            s=str(s)
            assert pm.stringWidth(s,'heavy' if not i else 'regular',fs)<w-5,(s,w)
            t(x+7 if not j else x+w/2,y+h/2+fs*.35,s,fs,'#FFFFFF' if not i else ink,not i,'left' if not j else 'center')
            x+=w
        y+=h
    line(44,y,551,y)
    return y
def note(y,msg,h=60):
    box(44,y,507,h,'#E6F4F1');box(44,y,3,h,teal)
    assert para(y+19,msg,10,16,56,480,ink)<=y+h+10,msg
def csvread(key):
    with open(OUT/(key+'.csv')) as f:return list(csv.DictReader(f))
def av(rr,k):return mean(float(a[k]) for a in rr)
def pick(rr,m):return [a for a in rr if a['method']==m]
def f(x):return f'{float(x):.2f}'
def pct(x):return f(x)+'%'
def us(x):return f'{x:.1f}'
labels=dict(base='原始模型',sft='SFT 24 步',continued='SFT 48 步',sparse='仅成功',process='过程奖励',guard='防重复')
def render():
    data={r['method']:r for r in csvread('summary')}
    seeds=csvread('per_seed')
    train=csvread('training')
    mm=csvread('matched_zero')
    curves=csvread('curves')
    long=[a for a in csvread('plan_lengths') if a['n']=='3']
    by=csvread('stratified')
    pairs=csvread('paired_id')
    def val(m,k):return float(data[m][k+'_success'])
    def names(m,k):return f(val(m,k))+(' ± '+f(data[m][k+'_success_sd']) if m in MODES else '')
    best=max(MODES,key=lambda m:val(m,'id'))
    page(1,'01    /    摘要','具身任务规划中的 GRPO 奖励消融实验')
    para(126,'在四个带盖箱子的文本环境中，模型需要移动指定物品、保持其他物品不变，并在结束时关好所有箱盖。我们比较三种奖励能否提高完整任务的成功率，以及这种能力能否迁移到更长的计划。')
    title(199,'相同起点下，哪一种奖励更有效？')
    para(224,f"从短任务成功率为 {pct(val('sft','id'))} 的监督微调模型出发，三组实验各运行三个随机种子。其中，{labels[best]}组的短任务均值最高，达到 {pct(val(best,'id'))}。过程奖励比仅成功奖励平均高 1.48 个百分点，但三个种子中有一次落后。继续监督微调的对照达到 99.87%。")
    t(44,298,'图 1    完整任务成功率，按目标物品数量划分',10,gray,True)
    for xx,txt,co in [(287,'单物体',blue),(386,'双物体',teal),(477,'三物体',orange)]:
        box(xx,315,8,8,co);t(xx+13,323,txt,9,gray)
    for i,m in enumerate(['sft']+MODES+['continued']):
        y=342+i*54
        t(44,y+20,labels[m],10.2,ink,True)
        for j,(k,co) in enumerate(zip(['one','two','long'],[blue,teal,orange])):
            v=val(m,k)
            box(143,y+13*j,335,8,pale)
            box(143,y+13*j,3.35*v,8,co)
            t(547,y+8+13*j,pct(v),8.9,co,True,'right')
    para(624,'各难度含 384 个留出的任务。GRPO 为三次训练的均值，监督微调为单次训练。所有模型使用同一动作词表，按概率最高的动作逐步解码。',9.5,16,c=gray)
    note(677,f"三物体任务的GRPO 各组中最高的平均成功率只有 {pct(max(val(m,'long') for m in MODES))}。在混合难度的训练中加入三物体示范，并分别比较固定步数与按状态终止，值得作为后续实验。",76)
    page(2,'02    /    环境与数据','怎样判断一条计划能否执行？')
    para(128,'每个场景含苹果、杯子、书、球和四个箱子。箱内不限容量，机械手只能拿一件物体，箱盖可独立操作。输入给出物品位置和目标，模型一次生成完整计划，模拟器按顺序执行，首次非法操作即停止。')
    title(201,'动作、目标与终止条件')
    table(216,[['动作符号','含义','前置条件'],['A / B / C / D','打开对应箱子','箱盖关闭'],['E / F / G / H','关闭对应箱子','箱盖打开'],['apple / cup / book / ball','拿取对应物品','空手且所在箱已打开'],['I / J / K / L','放入对应箱子','持物且目标箱已打开'],['END','请求结算','空手、全部关盖、位置全部正确']],[154,143,210],24)
    para(384,'例如苹果在 A 箱，目标为 B 箱。示范 A apple E B J F END 表示打开 A、取苹果、关闭 A、打开 B、放入、关闭 B、结束。等效顺序也可得分。评测只看状态和终止条件，无须逐字匹配示范。')
    title(459,'6,336 条任务如何划分')
    table(474,[['数据子集','单物体','双物体','三物体','用途'],['监督池','1,536','1,536','0','生成专家计划'],['强化学习池','960','960','0','每种子取 384 条'],['开发集','96','96','0','选择共同起点'],['短任务测试','384','384','0','同难度留出'],['长任务测试','0','0','384','组合外推']],[118,76,76,76,161],24)
    para(646,'固定随机种子 20261214。穷举物品位置和非原地目标，按目标数量打乱并无放回划分。目标按固定物品顺序列出。完整提示互不重复，箱子、物品、规则与语句模板在各划分间共享。')
    note(710,'“长任务”只增加目标数量。测试没有换物体词汇、感知方式或场景规则，无法据此评估开放世界机器人能力。',57)
    page(3,'03    /    训练方法','如何隔离奖励函数的影响？')
    para(126,'以 Qwen2.5-0.5B-Instruct [1] 为基础，冻结原始参数，在 24 层注意力的 Q、V 和输出投影上加入 LoRA [2]。低秩维度为 16，缩放系数为 2，共训练 1,769,472 个参数。在 17 个动作词元上重新归一化概率，不屏蔽当前状态下的非法动作。')
    title(216,'先用监督微调建立公共起点')
    para(242,'监督微调采用交叉熵、AdamW、批量 32、学习率 0.0004、种子 42。每 24 步在开发集上评估，达到 90% 后停止，并选择最接近 70% 的候选。第 24、48 步分别为 46.88% 和 99.48%，因此使用第 24 步作为共同起点，保留第 48 步作强对照。')
    title(332,'在线 GRPO 更新')
    para(357,'每轮取 8 个任务，每个任务采样 8 条计划，温度 1.35，最多 22 个词元。按同一任务的 8 个奖励计算组内标准化优势。生成过程中不接收环境反馈。第一个 END 后的输出不计入目标，未结束的计划按失败处理。')
    note(415,'优势 =（本条奖励 − 组均值）/（组总体标准差 + 0.000001）。同组奖励相同时，策略优势为零，参考模型的 KL 约束仍然可以产生梯度。',57)
    para(499,'参照 GRPO [3]，对每条计划取词元均值，再对批次取均值。对新旧动作概率比执行区间 [0.8, 1.2] 的裁剪，最大化两种优势乘积的较小值，减去 0.04 倍 KL 估计。令 z 为固定参考与当前策略的对数概率差，估计项为 exp(z) − z − 1。')
    table(577,[['控制项','统一设置'],['种子与训练量','11、22、33，每组 48 轮，每轮 2 次更新'],['学习率与裁剪','AdamW 0.00002，梯度范数上限 1'],['配对方式','相同种子共用任务顺序，单、双物体轮流采样'],['评测方式','固定末轮权重，贪心解码，完整执行成功计 1']],[144,363],26)
    para(734,'冻结参考策略与初始策略均来自 SFT 第 24 步。训练采用 BF16 主干和 FP32 适配器参数，按同一温度重算选中动作的对数概率。',9.6,16,c=gray)
    page(4,'04    /    奖励与学习信号','过程奖励能区分失败计划吗？')
    para(127,'终局成功记为 S，目标数记为 n。每次打开有用的箱子、拿起尚未归位的目标物品、将目标物品放到指定箱子，均可能计为一次过程事件。开箱是否有用，按待取物品的位置或手中物品的目标判断。')
    table(195,[['组别','训练奖励','设计意图'],['仅成功','S','只关心整个计划成功'],['过程奖励','S + 0.5 × U / (4n)','允许重复累计有用事件'],['防重复','S + 0.5 × D / (4n) − 0.1 × C','事件去重并惩罚状态重访']],[108,208,191],28)
    para(335,'U 为所有事件次数，D 按开箱编号、拿取或放置的物品编号分别去重。C 为有效动作后回到历史状态的次数。状态由物品位置与打开的箱盖集合定义，位置也记录手持状态。防重复组同时改动两项，不能把效果只归给其中一项。')
    title(412,'固定生成计划，替换评分规则')
    fail=[a for a in mm if a['failed']=='1']
    para(439,f"取仅成功组全部 {len(mm):,} 个采样组，每组包含同一任务的 8 条计划。其中 {len(fail):,} 组没有一条成功。对这些相同的计划重新评分，比较组内所有奖励都相同的比例。")
    table(491,[['评分规则','全部组零方差率','全失败组零方差率','全失败组有区分度']]+[[labels[m],pct(av(mm,m)*100),pct(av(fail,m)*100),f"{sum(a[m]=='0' for a in fail)} / {len(fail)}"] for m in MODES],[105,127,139,136],27)
    para(626,'这是一次固定样本的重评分。它将奖励函数的区分能力与策略改变后的采样差异分开，但无法单凭区分度推断哪个训练结果更好。')
    note(690,'手工压力测试中，先反复打开和关闭起点箱三次，再按正确示范搬运苹果。仅成功奖励仍为 1，过程奖励从 1.50 升至 1.875，防重复奖励从 1.50 降至 0.90。这个反例说明规则存在漏洞，不能据此断言模型已学会利用漏洞。',77)
    page(5,'05    /    结果','短任务表现改善，长任务仍然困难')
    para(126,'表中为完整任务成功率（%）。短任务合并单物体和双物体，各占一半。GRPO 报告三个配对种子的均值与样本标准差，其他三行来自同一条监督训练路径。')
    table(175,[['策略','单物体','双物体','短任务合并','三物体']]+[[labels[m]]+[names(m,k) for k in ['one','two','id','long']] for m in BASE+MODES],[95,103,103,103,103],26,9)
    title(394,'不同随机种子下的双物体成功率')
    table(410,[['训练种子','仅成功','过程奖励','防重复']]+[[str(s)]+[f"{d['wins']} / 384  ({float(d['success']):.1f}%)" for m in MODES for d in seeds if d['method']==m and d['seed']==str(s) and d['split']=='two'] for s in SEEDS],[93,138,138,138],26)
    delta=[float(d['pp']) for d in pairs if d['a']=='process' and d['b']=='sparse']
    para(542,'对同一个种子做配对比较，过程奖励相对仅成功组在短任务上的差异为 '+ '、'.join('%+.2f'%x for x in delta)+' 个百分点。三个种子共享同一个监督检查点，只能反映这批强化学习重跑的变化。')
    longrate=mean(float(a['early12']) for a in long if a['method'] in MODES)
    para(617,f"三物体示范包含 18 步动作。全部 GRPO 长任务输出中，{pct(longrate)} 恰好在 12 个动作后结束，长度和双物体示范相同。相同长度也可能来自共享箱子等合理简化，因此我们另用最短动作数检查是否确实过早停止。")
    shortrate=mean(float(a['short_legal']) for a in long if a['method'] in MODES)
    note(686,f"搬运 n 个物品涉及 b 个不同箱子，至少需要 2n + 2b 个动作（不计 END）。先开所有相关箱盖，依次取放，最后关盖即可达到该下界。GRPO 长任务中，{pct(shortrate)} 的输出短于该下界，必然失败。",76)
    page(6,'06    /    诊断','奖励区分度、训练稳定性与计算成本')
    t(44,125,'图 2    在线采样的完整成功率，每 8 轮合并后跨种子平均',10,gray,True)
    for j,(m,co) in enumerate(zip(MODES,[blue,teal,orange])):
        x=193+115*j;box(x,143,13,3,co);t(x+19,148,labels[m],9,gray)
    for p in range(0,101,25):
        y=304-p*1.37
        line(88,y,536,y);t(79,y+3,str(p)+'%',8.5,gray,False,'right')
    for i in range(6):t(94+87*i,322,str(8*i+1)+'–'+str(8*i+8),8.5,gray,False,'center')
    for m,co in zip(MODES,[blue,teal,orange]):
        prev=None
        for i in range(6):
            v=av([a for a in curves if a['method']==m and (int(a['step'])-1)//8==i],'success')
            point=(94+87*i,304-v*137)
            if prev:line(*prev,*point,co,1.6)
            C.setFillColor(col(co));C.circle(point[0],H-point[1],2.6,stroke=0,fill=1)
            prev=point
    table(349,[['训练组','耗时 / 秒','峰值 GiB','零方差组','平均 KL 估计','裁剪比例']]+[[labels[m],us(av(pick(train,m),'sec')),f(max(float(r['gib']) for r in pick(train,m))),pct(av(pick(train,m),'zero')),f"{av(pick(train,m),'kl'):.3f}",pct(av(pick(train,m),'clip')*100)] for m in MODES],[85,81,80,85,96,80],25,9.1)
    para(472,'单卡 RTX 4090（48 GiB），每组耗时取三次训练均值，含采样、评分、更新，不含加载、保存与评测。显存为 PyTorch 峰值已分配量的组内最大值。KL 与裁剪比例记录每轮第二次更新前的值，裁剪比例按越出区间的词元计算。',9.6,16,c=gray)
    title(553,'探索性分析  /  重复开盖与正确示范')
    para(579,'384 条双物体示范中，85 条在关闭前一个物体的目标箱后又重新打开它。此时计划能正确完成，防重复规则仍会扣分。下表按示范是否重访状态分组，展示对应模型的执行成功率。')
    table(640,[['示范分层','仅成功','过程奖励','防重复']]+[[label]+[pct(av([a for a in by if a['method']==m and int(a['expert_cycle'])==b],'success')) for m in MODES] for b,label in enumerate(['无重访（299）','有重访（85）'])],[147,120,120,120],24)
    para(738,'在重访组，防重复比过程奖励低约 14.9 个百分点。分层同时涉及物品布局差异，这一关联不能单独证明扣分造成了成功率下降。',9.6,16,c=gray)
    page(7,'07    /    复现与讨论','结论边界与复现说明')
    title(134,'怎样理解这次实验')
    para(160,'三组奖励共享训练任务、采样次数和监督起点，适合比较奖励设计。额外监督对照依赖正确示范，后续增加 24 步监督训练，共 768 条示范。每次 GRPO 使用 384 个任务生成 3,072 条计划。两种路线使用的监督信息与算力不同，不能当作等预算比较。')
    para(242,'这套实验只研究离散文本规划。模型看不到图像，不控制机械臂，也不能在生成时读取执行反馈。原始模型的零分受专用动作编码影响。数据模板固定，三次重跑无法涵盖监督初始化、数据划分和其他模型尺寸的影响。')
    title(324,'复核步骤')
    para(349,'项目内的 world.py 定义环境与数据生成，policy.py 实现动作词表和监督微调，grpo.py 执行在线采样与优化。使用 Python 3.10.22、PyTorch 2.5.1、CUDA 12.1、Transformers 4.45.2。初始化、训练、评测和恢复命令见 README.md。')
    para(428,'运行 analyze.py 可以重放 13,824 条贪心评测计划和 27,648 条在线采样，检查任务、执行结果、奖励值、组内零方差率与种子间配对。diagnose.py 重建长度下界与分层结果。原始输出保存在 runs，汇总表保存在 results。')
    title(508,'参考文献')
    for i,(a,b,url) in enumerate([('Qwen Team. Qwen2.5 Technical Report. 2024.','arXiv:2412.15115','https://arxiv.org/abs/2412.15115'),('Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.','arXiv:2106.09685','https://arxiv.org/abs/2106.09685'),('Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open','Language Models. 2024.   arXiv:2402.03300','https://arxiv.org/abs/2402.03300')]):
        y=536+i*44
        t(44,y,'[%d] '%(i+1)+a,9.5)
        t(60,y+16,b,9.3,blue)
        C.linkURL(url,(44,H-y-21,540,H-y+10),relative=0,thickness=0)
    title(681,'AI 辅助说明')
    para(705,'本实验由 OpenAI Codex 协助设计任务和奖励、编写代码、运行服务器实验、重放日志、分析结果并生成报告初稿。报告中的数字由运行记录计算。完整代码与评测记录见下方仓库。',10,17)
    url='https://github.com/QIXINGCY/Deep-Learning-Major-Project'
    t(44,764,url,9.5,blue)
    C.linkURL(url,(44,H-769,400,H-752),relative=0,thickness=0)
    C.save()
if __name__=='__main__':render()
