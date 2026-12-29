"""Chinese course paper. All tables and plots use audited CSV data."""
from pathlib import Path
import re,os,sys,csv,json
from statistics import mean,stdev
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from extension.audit import ROOT, DEST, MODES, ALL, SINGLE, SEEDS, SEGMENT
from extension.evidence import read_csv

for k,name in [('CN','simsun.ttc'),('B','msyhbd.ttc'),('M','msyh.ttc'),
               ('T','times.ttf'),('TB','timesbd.ttf')]:
    pm.registerFont(TTFont(k,os.getenv('PAPER_FONT_'+k,'C:/Windows/Fonts/'+name),subfontIndex=0))
W,H=A4
L=41
width=W-2*L
gap=19
col=(width-gap)/2
R=L+col+gap
ink='#142733'; gray='#485E6E'; accent='#006E67'; orange='#A1451F'; faint='#EDF4F5'; blue='#2C5E99'
c=canvas.Canvas(str(ROOT/'planning.pdf'),pagesize=A4)
c.setTitle('小型语言模型的长程搬运规划：GRPO 奖励、错误截断与目标分解')
c.setAuthor('深度学习课程设计 · B2')
body=[]
names={'process':'过程计数','cut':'计数＋截断','goal':'子目标','both':'子目标＋截断','course':'递进课程','supervised':'同题监督','sft24':'SFT-24','sft48':'SFT-48'}
def text(x,y,s,sz=10,face='CN',color=ink,align='l'):
    s=str(s)
    w=pm.stringWidth(s,face,sz)
    x-=w*(.5 if align=='m' else 1 if align=='r' else 0)
    assert x>16 and x+w<W-15 and 12<y<H-12,(x,y,s)
    c.setFillColor(HexColor(color));c.setFont(face,sz);c.drawString(x,H-y,s)
def line(x,y,X,Y,clr=gray,lw=.55):
    c.setLineWidth(lw);c.setStrokeColor(HexColor(clr));c.line(x,H-y,X,H-Y)
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def dot(x,y,r,color):
    c.setFillColor(HexColor(color));c.circle(x,H-y,r,fill=1,stroke=0)
def page(i,name):
    if i!=1:c.showPage()
    body.append('\n# '+name)
    text(L,29,'深度学习课程设计   /   B2　大语言模型后训练与对齐',8.4,'M',gray)
    text(W-L,29,name,8.4,'B',accent,'r')
    line(L,39,W-L,39,ink,.9)
    line(L,802,W-L,802,'#B3C3C9')
    text(L,819,'GRPO    /    具身任务规划                                             Qwen2.5-0.5B-Instruct    ·    LoRA',8,'M',gray)
    text(W-L,819,f'{i}   /   8',9,'TB',accent,'r')
def head(x,y,s,fs=12):
    body.append('\n## '+s)
    text(x,y,s,fs,'B',accent)
    return y+22
def para(x,y,s,w=col,fs=10.6,lh=16.7,face='CN',color=ink,after=9):
    body.append(s)
    pieces=re.findall(r'[a-zA-Z0-9]+(?:[./,+-][a-zA-Z0-9]+)*%?|\[[0-9,–]+\]|.',s)
    ln=''
    for p in pieces:
        if ln and pm.stringWidth(ln+p,face,fs)>w and p not in '，。、《》）”！？％':
            if ln[-1] in '（“《':
                p=ln[-1]+p;ln=ln[:-1]
            text(x,y,ln.rstrip(),fs,face,color)
            y+=lh;ln=''
        ln=(ln+p).lstrip()
    if ln:text(x,y,ln,fs,face,color)
    return y+lh+after
def cap(y,s,x=L,w=width):
    return para(x,y,s,w,8.7,13.1,'M',gray,6)
def check(y,limit=801):
    if y>limit+3:raise RuntimeError(('overflow',y,limit))
    print('bottom',round(y,1),limit)
def table(x,y,w,rows,ratios,h=21,fs=9,highlight=()):
    line(x,y,x+w,y,ink,1.05)
    for i,row in enumerate(rows):
        assert len(row)==len(ratios)
        if i in highlight:box(x,y+.5,w,h-1,faint)
        start=x
        for j,(s,ratio) in enumerate(zip(row,ratios)):
            size=w*ratio/sum(ratios)
            face='B' if i==0 else 'M' if j==0 else 'T'
            font=fs if face!='T' else fs+1.2
            assert pm.stringWidth(str(s),face,font)<=size-3,(s,size)
            text(start+4 if not j else start+size/2,y+h/2+font*.33,s,font,face,
                 accent if i in highlight else ink,'l' if not j else 'm')
            start+=size
        y+=h
        if i==0:line(x,y,x+w,y,ink,.55)
    line(x,y,x+w,y,ink,1)
    return y
def eq(x,y,s):
    text(x+col/2,y,s,11.2,'TB',ink,'m')
    return y+22
def f(v):return '%.2f'%float(v)
def pct(v):return f(v)+'%'
def avg(rows,key):return mean(float(r[key]) for r in rows)
def pick(rows,**kw):return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def one(rows,**kw):
    got=pick(rows,**kw)
    assert len(got)==1
    return got[0]
def original():
    with open('results/summary.csv',encoding='utf8') as fp:
        return {r['method']:r for r in csv.DictReader(fp)}

def intro(abstract):
    page(1,'摘要与研究问题')
    text(W/2,81,'小型语言模型的长程搬运规划',22,'B',ink,'m')
    text(W/2,111,'GRPO 奖励、错误截断与目标分解的对照研究',15.5,'B',ink,'m')
    text(W/2,136,os.getenv('PAPER_AUTHOR','神经网络与深度学习     ·     具身智能与强化学习'),9.5,'M',gray,'m')
    text(L,171,'摘　要',11.3,'B',accent)
    y=para(L+50,171,abstract,width-52,10.1,15.7)
    text(L,y+3,'关键词',9.5,'B',accent)
    text(L+50,y+3,'任务规划　 组相对策略优化　 奖励设计　 长度泛化　 子目标分解',9.3,'M',gray)
    y+=21
    line(L,y,W-L,y,'#91AAAC')
    start=y+27
    y=head(L,start,'1　问题从何而来')
    for s in [
        '一个机械手要把杯子从 C 箱搬到 B 箱，再把球从 A 箱搬到 C 箱。动作序列可以分成两段，每段都要打开源箱、取物、关盖，再打开目标箱、放物、关盖。如果再加一本书，模型能否自行多执行一段？',
        '这个小问题能区分两种能力。模型既要根据不同的物品和位置选出正确动作，也要在完成部分目标后判断何时继续、何时停止。前者可以在相同长度的示范内检验，后者需要跨目标数量测试。',
        '第一轮实验只用一至两个目标训练。三种 GRPO 奖励都提高了短任务成功率，三目标成功率均值却都低于 1%。即便最终只检查状态，所有成功计划也逐步复现了示范顺序。这促使我们把训练信号与推理方式分开检验。']:
        y=para(L,y,s)
    y=head(L,y+3,'1.1　可检验的假设',10.9)
    y=para(L,y,'若失败计划得分都相同，组内标准化无法区分它们。若非法动作后仍训练全部尾部，损失会覆盖环境从未执行的词元。若主要瓶颈是维持多个待办目标，按目标分解推理应能复用短计划技能。')
    check(y)
    y=head(R,start,'2　相关工作')
    for s in [
        'ALFWorld 将文本策略与视觉环境中的执行联系起来 [1]。SayCan 结合语言模型与低层技能的可行性估计 [2]。本研究保留动作前提与目标验证，直接给定物体位置，因而无法评价视觉感知或真实抓取。',
        'PlanBench 用具有明确状态变化的规划问题考察语言模型 [3]。这里采用可枚举的四箱任务，逐个检查动作，并以终态是否满足约束判分。同一任务允许多种顺序，便于比较模型是否总在重复固定解。',
        'DeepSeekMath 提出的 GRPO 以同组输出的奖励构造相对优势 [4]。DAPO 讨论了同分样本组与词元损失权重 [5]。我们保留同分组，观察不同奖励能否区分失败程度。',
        '过程监督可以给中间步骤单独提供反馈 [6]。本文将过程事件汇总为一条计划的标量奖励，整条有效序列共享优势。训练顺序借鉴课程学习 [7]。推理时把复杂问题分为简单问题的思路与逐步分解提示相关 [8]，这里的分解由程序完成。']:
        y=para(R,y,s)
    check(y)

def original_stage():
    page(2,'任务定义与初始观察')
    y=head(L,71,'3　离散搬运环境')
    y=para(L,y,'场景含四个独立带盖箱 A 至 D 及苹果、杯子、书、球。所有箱子初始关闭，容量不限。机械手一次只拿一件物品，持物时也可操作箱盖。每个目标指定一件物品及其新位置。不同目标对应不同物品。')
    y=para(L,y,'模型读取完整初始状态和目标，输出一条计划。环境在首个非法动作处停止，未输出 END 也算失败。只有全部目标满足、无关物品位置不变、机械手为空且全部箱盖关闭时，计划才成功。')
    y=table(L,y,col,[['符号','动作','必要条件'],['A–D','Open','lid closed'],['E–H','Close','lid open'],['item','Pick','open, hand free'],['I–L','Place','open, holding'],['END','Stop','all goals met']],[65,65,110],18.5,8.6)
    y=cap(y+15,'表 1　四个物品名各占一个词元。共 17 个可选符号，模型自行判断动作是否合法。',L,col)
    check(y,437)
    y=head(R,71,'3.1　如何区分长度与错误')
    y=para(R,y,'设 n 为物品目标数，b 为涉及的不同源箱和目标箱总数。每件物品至少取放各一次，每个相关箱子必须开关各一次。先全部开盖，依次取放，最后关盖即可达到下界。动作数不含 END。')
    y=eq(R,y+1,'Lmin = 2n + 2b                   Ldemo = 6n')
    y=para(R,y,'逐件关盖的示范可能比最短解长。输出比示范短并不必然失败，低于上述下界时则一定失败。以四件物品共用三个箱子为例，最少只需 14 步，逐件示范需要 24 步。')
    y=head(R,y,'3.2　初始数据与公共检查点',10.9)
    y=para(R,y,'第一轮共 6,336 条任务，监督池 3,072 条，强化学习池 1,920 条，开发集 192 条，测试集 1,152 条。按完整提示去重。开发集每 24 步评估一次，选取成功率最接近 70% 的检查点，保留较晚检查点作为对照。')
    y=para(R,y,'监督训练批量 32，学习率 0.0004。第 24 与第 48 步开发集成功率分别为 46.88% 和 99.48%。',fs=10.1,lh=15)
    check(y,437)
    y=head(L,455,'4　同长度组合与跨长度泛化')
    old=original()
    keys0=['sft','sparse','process','guard','continued']
    labels0=['SFT-24','仅成功','过程计数','防重复','SFT-48']
    y=table(L,y,width,[['初始实验','单物体','双物体','短任务合并','三物体']]+
        [[label]+[f(old[m][k+'_success']) for k in ['one','two','id','long']] for m,label in zip(keys0,labels0)],
        [115,89,89,115,92],19.5,9,(3,))
    y=cap(y+15,'表 2　第一轮完整成功率（%）。每个目标数 384 题。三组强化学习分别对 11、22、33 三个种子取平均。短任务合并单物体与双物体。SFT-24 与 SFT-48 分别为同一次监督训练的第 24 和第 48 步。')
    z=y+4
    y=para(L,z,'在第一轮 GRPO 的九次评测中，6,145 条成功计划均与示范逐步相同。以过程计数组的双物体测试为例，按完整示范动作是否在训练任务中出现分组，已见组合成功 446/554 次，未见组合成功 477/598 次。模型可以复用同长度的动作结构。')
    check(y)
    y=para(R,z,'跨长度的表现明显不同。第一轮九次评测的三物体输出中，76.30% 在 12 个动作后终止，恰好对应双物体示范长度。按每题的箱子集合计算，48.00% 的输出甚至短于最短合法解。两个比例来自同一批输出，不能将它们相加。')
    check(y)

def method():
    page(3,'方法与对照条件')
    y=head(L,71,'5　组相对策略优化')
    y=para(L,y,'使用 Qwen2.5-0.5B-Instruct [9]，将输出限制在动作词表内并重新归一化。冻结主干，在 24 层注意力的查询、值和输出投影中加入 LoRA [10]，秩为 16，缩放为 2，共更新 1,769,472 个参数。')
    y=para(L,y,'对任务 x 采样 G 条计划。计划 i 的总奖励为 r(i)，μ 和 σ 是组内奖励均值与总体标准差。每个有效词元使用同一个相对优势。')
    y=eq(L,y,'A(i) = [r(i) − μ] / [σ + 0.000001]')
    y=para(L,y,'相同奖励使优势为零，KL 约束仍可产生梯度。令 ρ 为当前策略与采样策略的动作概率比，q 为将 ρ 裁剪至 [0.8, 1.2] 的结果。每个保留词元的最大化目标为')
    y=eq(L,y,'min(ρA, qA) − 0.04 [exp(z) − z − 1]')
    y=para(L,y,'z 为冻结参考策略与当前策略的对数概率差。先在计划内按保留的词元数取平均，再在 64 条计划间取平均。每批更新两次，第二次仍相对该批更新前的旧策略。')
    y=head(L,y,'5.1　事件计数与子目标净进度',10.8)
    y=para(L,y,'S 表示成功，U 累加有用的开盖、拿取和放置事件。开盖有用指箱内有未完成的目标物品，或箱子是手中目标物品的目的地。重复开关同一源箱可能增加 U，即使物品位置没有改变。')
    y=eq(L,y,'R(count) = S + 0.5 U / (4n)')
    y=para(L,y,'改用停止时已在指定位置的目标比例 Φ，得到子目标奖励。每个目标的起点都不同于终点，故初始值为零。逐步进度差相加等于终态进度，这里直接取终值。')
    y=eq(L,y,'R(goal) = S + 0.5 Φ')
    y=para(L,y,'单纯开关箱子不增加 Φ。已经归位的物品被拿走后，进度会回落。代价是模型即便正确完成了取物，只要还没有放到目标位置，就得不到该子目标的奖励。')
    y=head(L,y,'一次反例',10.8)
    y=para(L,y,'单目标示范前加三次源箱开盖、关盖，最终位置不变，计数奖励从 1.50 升到 1.875，子目标奖励仍为 1.50。这个反例刻画了计分漏洞，不能据此认定模型已学会主动利用它。')
    check(y)
    y=head(R,71,'5.2　保留首个非法动作')
    y=para(R,y,'对动作序列 a(1), …, a(T)，原目标一直计算到 END 或长度上限。若第 j 步违反前置条件，环境只执行到该步。截断组保留 j，屏蔽其后的策略项和 KL 项，分母同步变为 j。合法计划、主动结束和超时样本的处理不变。')
    y=para(R,y,'例如杯子在 C 箱，模型依次输出打开 C、拿杯子、关闭 D、打开 B、放入 B。第三步试图关闭已关闭的箱子。前两步得到的过程分不变，第三步仍参与训练，最后两步不再计入。截断同时改变计划内部的词元权重。')
    y=head(R,y,'5.3　同题、同预算的训练对照',10.8)
    y=table(R,y,col,[['组别','计分','截断','顺序'],['过程计数','U','No','Shuffle'],['计数＋截断','U','Yes','Shuffle'],['子目标','Phi','No','Shuffle'],['子目标＋截断','Phi','Yes','Shuffle'],['递进课程','Phi','Yes','1 / 2 / 3']],[104,44,40,65],19.5,8.6)
    y=cap(y+16,'表 3　前四组构成双因素设计。最后两组只调整训练批次的先后顺序。',R,col)
    y=para(R,y,'每个随机种子选取 192 道训练题，单、双、三目标各 64 道，每批 8 道同难度题。混合组打乱批次，递进组按目标数从小到大训练，每种难度各 8 轮。两组按难度内的相同顺序取题。')
    y=para(R,y,'五组均从 SFT-24 出发，种子为 11、22、33、44、55。每题采样 8 条，温度 1.35。优化器为 AdamW，学习率 0.00002，梯度范数上限为 1。每组固定最后一轮评测，共 24 轮，48 次参数更新。')
    y=head(R,y,'5.4　同题监督对照',10.8)
    y=para(R,y,'为分离额外专家示范的作用，同题监督组按混合组顺序训练，每题使用一条正确计划，以交叉熵更新 24 次，学习率 0.0004。两类训练匹配了题目与初始权重，监督信号和计算量仍有差异。')
    check(y)

def points(x,y,w,pairs,labels,limit,legend):
    # A paired dot plot: each pair is drawn on the same axis and shares its original key.
    left=x+67;right=x+w-18
    scale=lambda v:left+(right-left)*v/limit
    for u,(label,color) in enumerate(zip(legend,[blue,orange])):
        dot(x+84+u*105,y,3.1,color)
        text(x+92+u*105,y+3,label,8.6,'M',color)
    y+=21
    for j in range(5):
        val=j*limit/4
        xx=scale(val)
        line(xx,y-6,xx,y+len(pairs)*20-6,'#CDDBDE')
        text(xx,y+len(pairs)*20+7,('%g'%val)+'%',8.7,'T',gray,'m')
    for i,(a,b) in enumerate(pairs):
        yy=y+4+i*20
        text(x+54,yy+3,labels[i],8.6,'M',ink,'r')
        line(scale(a),yy,scale(b),yy,'#78909E',1.4)
        dot(scale(a),yy,3.7,blue)
        dot(scale(b),yy,3.1,orange)
        if abs(a-b)<.001:dot(scale(b),yy,1.6,blue)
    return y+len(pairs)*20+25


def values():
    global summary,training,details,pair,segments,overlap,by_level,fac
    summary=read_csv('summary')
    training=read_csv('training')
    details=read_csv('per_seed')
    pair=read_csv('paired')
    segments=read_csv('segments')
    overlap=read_csv('subtask_overlap')
    by_level=read_csv('train_levels')
    fac=read_csv('factorial')

def val(m,n):
    return float(one(summary,method=m,level=n)['mean'])
def pmval(m,n):
    u=one(summary,method=m,level=n)
    return f(u['mean'])+(' ± '+f(u['sd']) if u['sd'] else '')
def single(m,n,seed):
    return float(one(details,method=m,level=n,seed=seed)['success'])
def split(m):
    return avg(pick(segments,method=m),'success')

def results_page():
    page(4,'补充实验 · 同题对照')
    y=head(L,71,'6　独立测试与评测指标')
    y=para(L,y,'补充实验保留第一轮的监督起点。为减少看过测试结果再调整方法带来的偏差，从枚举空间另取双、三、四物体任务各 192 道，排除旧数据全部提示和本轮训练题。四物体从未用于训练。')
    y=para(L,y,'从每个检查点贪心生成一条完整计划，不做重试或最佳样本选择。主指标是每个难度的执行成功率。辅助指标为终止时的目标归位率、首个错误类型、生成长度、奖励零方差率及训练成本。')
    check(y,276)
    y=head(R,71,'6.1　比较边界')
    y=para(R,y,'四物体示范需 24 个动作和 1 个 END。原实验最多生成 22 个词元，本轮所有方法统一上限 28。旧实验全程只有一、二物体训练任务，每次 GRPO 为 48 轮，本轮含三物体，训练轮数减半。')
    y=para(R,y,'两轮还使用不同硬件和软件版本。原结果用作提出问题的依据，新增方法的差异只在新测试集内计算。每个种子的重复试验共用相同题目，因此不把它们合并当作独立的新题。')
    check(y,276)
    y=head(L,289,'7　一次输出完整计划的结果')
    y=table(L,y,width,[['训练条件','双物体','三物体','四物体','四物体归位率']]+[
        [names[m]]+[pmval(m,n) for n in [2,3,4]]+[f(one(summary,method=m,level=4)['progress'])]
        for m in (*SINGLE,*ALL)],[115,102,96,96,102],21,9.1,(3,6,8))
    y=cap(y+16,'表 4　测试成功率与归位率（%）。前两行固定检查点各评测一次，其他行列出五个种子的均值与样本标准差。归位率只看物品位置，成功率还要求全部关盖、空手且正确终止。')
    z=y+6
    y=head(L,z,'7.1　哪些改动在多次训练中一致？',10.7)
    delta=[float(r['pp']) for r in pick(pair,candidate='course',control='both',level=2)]
    y=para(L,y,f"按种子配对，递进课程相对相同奖励与截断设置的混合顺序，双物体成功率平均变化 {mean(delta):+.2f} 个百分点。五次中 {sum(d>0 for d in delta)} 次上升，{sum(d<0 for d in delta)} 次下降，差值范围为 {min(delta):+.2f} 到 {max(delta):+.2f} 个百分点。")
    y=para(L,y,'五组四物体测试共 4,800 次，其中 2,375 次首先尝试从关闭的箱子取物，1,311 次重复关盖。大部分错误在发出结束符前就已发生，仅延长生成上限难以补救。')
    check(y)
    y=head(R,z,'7.2　同样的题目带来多少监督信息？',10.7)
    y=para(R,y,f"同题监督在三物体上达到 {pct(val('supervised',3))}，过程计数为 {pct(val('process',3))}。在从未训练的四物体上，同题监督仍能完成 {pct(val('supervised',4))} 的任务，五组 GRPO 则全部失败。")
    sup=pick(details,method='supervised',level=4)
    nw=sum(int(r['wins']) for r in sup)
    exact=sum(int(r['template_wins']) for r in sup)
    y=para(R,y,f'同题监督组的 {nw} 条四物体成功计划中，{exact} 条与该题示范逐步相同。每个种子用 192 条示范就见到了每个位置的正确词元。相同题目下，强化学习组虽采样 1,536 条计划，却很少看见一个完整的三物体解。')
    check(y)

def diagnosis_page():
    page(5,'训练诊断与消融')
    y=head(L,70,'8　训练信号与信用分配')
    y=table(L,y,width,[['训练条件','零方差组 %','三物体成功数','移除词元 %','平均秒数','峰值 GiB']]+[
        [names[m],f(avg(pick(training,method=m),'zero_pct')) if m in MODES else '—',
          str(sum(int(r['three_ok']) for r in pick(training,method=m)))+' / 2560' if m in MODES else '—',
          f(100*sum(int(r['skipped']) for r in pick(training,method=m))/sum(int(r['tokens']) for r in pick(training,method=m))) if m in MODES else '—',
          f(avg(pick(training,method=m),'train_sec')),f(max(float(r['peak_gib']) for r in pick(training,method=m)))]
        for m in ALL],[111,81,90,83,68,70],20.5,8.8,(1,4))
    y=cap(y+16,'表 5　每组汇总五个种子。三物体成功数统计在线采样，移除比例以截至首个 END（含）或长度上限的词元总数为分母。计时含正向采样、重评分与更新，不含测评和文件写入。显存为框架已分配峰值。')
    z=y+6
    y=head(L,z,'8.1　组内同分与完整成功',10.8)
    cnt=sum(int(r['three_ok']) for r in training)
    y=para(L,y,f"共 12,800 条三物体训练计划，成功 {cnt} 条。即使在全失败组，打开正确箱盖也能使过程计数不同。子目标奖励要求至少有物品到位，因而在一批只完成了拿取的计划上缺少区分度。")
    same=pick(read_csv('matched_rewards'),level=3,wins=0)
    count=lambda k:sum(int(e[k]) for e in same)
    y=para(L,y,f"将过程计数组的 {len(same)} 组三物体全失败样本原样重评。仅成功奖励全部同分，事件计数能区分 {count('process')} 组，子目标能区分 {count('goal')} 组。能区分失败的程度，仍不保证采到一条完整解。")
    check(y,510)
    y=head(R,z,'8.2　非法动作后的尾部',10.8)
    n=sum(int(r['suffix']) for r in pick(training,method='process'))
    fail=sum(int(r['fail']) for r in pick(training,method='process'))
    y=para(R,y,f"过程计数组有 {fail:,} 条失败计划，其中 {n:,} 条在非法动作后仍输出其他词元。截断会屏蔽这些位置，同时放大错误发生前词元在计划均值中的权重。")
    y=para(R,y,'训练耗时没有按屏蔽比例缩短。模型仍然执行固定长度的采样，也仍对同批各条计划进行前向计算。首个训练进程包含冷启动耗时，组间几秒差异不足以判断算法效率。')
    check(y,510)
    y=head(L,531,'8.3　双因素配对分析',11.2)
    y=table(L,y,width,[['双物体成功率差','种子 11','种子 22','种子 33','种子 44','种子 55','平均']]+[
        [lab]+[f"{float(one(fac,level=2,seed=seed)[k]):+.2f}" for seed in SEEDS]+[f"{avg(pick(fac,level=2),k):+.2f}"]
        for lab,k in [('截断主效应','cut'),('子目标主效应','goal'),('交互作用','interaction')]],
        [125,63,63,63,63,63,67],21,8.9,(1,))
    y=cap(y+15,'表 6　单位为百分点。截断主效应取两种计分方式下“截断减保留”的平均。子目标主效应同理。交互作用取子目标组的截断效应减去计数组的截断效应。')
    y=para(L,y+5,'子目标主效应在五个种子中有四个为正，截断主效应则有正有负。种子 33 的截断效应接近负十个百分点，对均值影响很大。五个种子共用同一监督起点，无法据此断定换一个起点还有同样趋势。',width)
    check(y)


def split_page():
    page(6,'四物体外推与推理分解')
    y=head(L,71,'9　能否直接复用短计划？')
    y=para(L,y,'保持模型权重不变，按输入列出的顺序逐件提问。每次给出最新物品位置和一个目标，要求完成后关好箱盖并放下物品。若某一段失败，整题立即判负，不重试。')
    y=para(L,y,'四段都成功时，去掉各段结束符，合并动作并在原场景重放，统一用完整任务的成功条件结算。不向模型提供取放动作，也不根据示范修补输出。')
    check(y,258)
    y=head(R,71,'9.1　分解提供了哪些额外信息？')
    y=para(R,y,'每件物品最多生成 7 个词元，刚好容纳一次标准搬运和 END。四段最多 28 个词元，与一次生成上限相同。分解由程序指定目标边界，每次只保留一个待办目标，且由模拟器确认前一段是否成功。')
    y=para(R,y,'分解要重新编码多次输入，调用次数和总计算量都发生了变化。这个比较估计部署时加入任务分解的效果，不能将增益全部归给模型参数或强化学习。')
    check(y,258)
    ordered=['sft24','sft48',*SEGMENT]
    pairs=[(val(m,4),split(m)) for m in ordered]
    y=points(L,272,width,pairs,[names[m] for m in ordered],100,['一次生成','逐件分解'])
    y=cap(y,'图 1　四物体成功率（%），连线两端使用同一组检查点和相同的 192 道题。两行 SFT 为固定检查点，其他行对五个种子等权平均。')
    table_data=[['训练条件','一次生成 %','逐件分解 %','平均调用数','子题全新 %','全新子题成功 %']]
    for m in ordered:
        seg=pick(segments,method=m)
        rows=pick(overlap,method=m)
        unknown=sum(int(v['unseen']) for v in rows)
        wins=sum(int(v['unseen_ok']) for v in rows)
        table_data.append([names[m],f(val(m,4)),f(split(m)),f(avg(seg,'calls')/192),
                           f(100*unknown/(192*len(rows))),f(100*wins/unknown) if unknown else '—'])
    y=table(L,y+1,width,table_data,[99,81,81,75,78,100],19,8.6,(1,3))
    y=cap(y+15,'表 7　“子题全新”指沿成功路径构造的四个单目标提示均未原样用于相应监督或在线训练。最后一列将这部分完整任务合并计算，包含中途失败的任务。动作模板与物品词汇仍可能相同。')
    y=para(L,y+6,f"过程计数组一次生成成功率为 {pct(val('process',4))}，逐件分解为 {pct(split('process'))}。对第 48 步的监督检查点，同样的比较为 {pct(val('sft48',4))} 与 {pct(split('sft48'))}。即使四个子提示全部未见，过程计数组仍能完成 467/476 次。所有实际调用对应的单件示范模板都曾在该组的训练任务中出现过。分解有效，但这里检验的主要是已有技能在新场景中的组合。",width)
    y=para(L,y,'以种子 11 的第一题为例。一次规划先把苹果搬进 A 箱，接着拿起杯子，打开 A 箱又关上，却漏掉放置动作。第 13 步尝试拿球时，手中仍有杯子。分解后第二段正确放下杯子，四段合并重放也成功。',width,10.1,15)
    check(y)

def profile(x,y,title,metric,scale,rows):
    text(x,y,title,10.2,'B',ink)
    left=x+28
    top=y+18
    bot=top+112
    right=x+col-6
    for i in range(4):
        level=i*scale/3
        yy=bot-(bot-top)*i/3
        text(left-5,yy+3,'%g'%level,9,'T',gray,'r')
        line(left,yy,right,yy,'#CFDADC',.6)
    for step in (1,6,12,18,24):
        text(left+(step-1)*(right-left)/23,bot+14,str(step),9,'T',gray,'m')
    for key,color in [('process',blue),('cut',orange)]:
        pts=[]
        for step in range(1,25):
            z=avg(pick(rows,method=key,step=step),metric)
            assert 0<=z<=scale
            xx=left+(step-1)*(right-left)/23
            yy=bot-z/scale*(bot-top)
            if pts:line(*pts[-1],xx,yy,color,1.3)
            pts.append((xx,yy))
            dot(xx,yy,1.65,color)
    return bot+32

def checks_page():
    page(7,'稳定性与分解机制')
    start=head(L,70,'10　首错截断如何影响更新？')
    rows=read_csv('stability')
    for i,(name,color) in enumerate([('过程计数',blue),('计数＋截断',orange)]):
        dot(L+314+i*93,66,3.4,color)
        text(L+322+i*93,69,name,9,'M',color)
    y=profile(L,start+4,'相对参考策略的 KL 估计','kl',.30,rows)
    profile(R,start+4,'裁剪前的梯度范数','grad',3.6,rows)
    y=cap(y,'图 2　横轴为更新批次。每个点取五个种子的平均值，记录每批第二次参数更新时的统计量。KL 使用第 5 节的样本估计。两条曲线使用完全相同的题目和顺序，组内采样随训练而变化。')
    z=y+6
    a,b=[pick(rows,method=m) for m in ('process','cut')]
    y=para(L,z,f"过程计数组的平均 KL 估计为 {avg(a,'kl'):.3f}，首错后截断组为 {avg(b,'kl'):.3f}。动作概率比越出裁剪区间的平均比例分别为 {pct(100*avg(a,'clipped'))} 与 {pct(100*avg(b,'clipped'))}。两种损失统计的词元范围不同，KL 数值也受此影响。",fs=10.3,lh=15.7)
    check(y,410)
    y=para(R,z,f"两组各有 120 个批次，其中梯度范数超过 1 的批次分别有 {sum(float(r['grad'])>1 for r in a)} 个和 {sum(float(r['grad'])>1 for r in b)} 个。全部 600 个批次的损失、梯度和 KL 记录均为有限值。训练能持续完成，但截断后没有观察到更小的策略偏移。",fs=10.3,lh=15.7)
    check(y,410)
    y=head(L,419,'11　分解后的增益是否依赖状态刷新？')
    y=para(L,y,'追加一组探索性对照。将同一初始场景分别配上四个目标，每次只问一件物品，四次均使用初始状态。先独立生成四段计划，再按真实演化的状态逐段检验，最后合并重放。这样可以固定子目标边界，考察更新其他物品的位置对结果有多大影响。',width,10.4,15.8)
    fixed=read_csv('static_control')
    data=[['训练条件','固定状态 %','刷新状态 %','差值（百分点）','刷新胜','固定胜','总数']]
    for m in ['sft24','sft48',*SEGMENT]:
        sub=pick(fixed,method=m)
        total=lambda k:sum(int(r[k]) for r in sub)
        data.append([names[m],f(100*total('static_wins')/total('total')),f(split(m)),
                     f"{avg(sub,'updated_minus_static_pp'):+.2f}",total('better'),total('worse'),total('total')])
    y=table(L,y+3,width,data,[99,82,83,98,53,53,47],19.5,8.6,(3,))
    y=cap(y+15,'表 8　固定状态始终调用四次，刷新状态在段落失败后停止。胜负指同一任务仅有一方成功。总数按检查点累计，五种子组覆盖的仍是 192 道题。两种推理在后续批次中可能使用不同的批量大小。')
    sub=pick(fixed,method='process')
    y=para(L,y+6,f"以过程计数组为例，固定状态分解的成功率为 {pct(100*avg(sub,'static_wins')/192)}，刷新状态后的变化为 {avg(sub,'updated_minus_static_pp'):+.2f} 个百分点。每件物品只被要求搬一次，其他物品的移动不影响当前物品的源箱和目的地。这让固定初始状态仍可提供必要信息，也限制了本实验对动态场景的解释力。",width,10.4,16)
    check(y)

def end_page():
    page(8,'讨论、复现与参考文献')
    y=head(L,71,'12　结论与局限')
    y=para(L,y,f"五组 GRPO 在四物体整题上均未成功。同题监督能一次完成 {pct(val('supervised',4))} 的任务，过程计数组在外部分解后能完成 {pct(split('process'))}。固定状态的结果接近刷新状态，说明在目标独立时，提供单件任务边界已经足以复用短计划。")
    y=para(L,y,'所有策略只在 17 个词元间选择，输入结构与物品顺序固定。任务划分保证了完整提示不重复，未排除全部局部状态或短动作组合的重合。下一步可随机排列目标顺序，并加入需要先腾空箱子的相互依赖任务。')
    y=para(L,y,'每次三物体训练只有八个批次，每个种子只见 64 道此类任务。我们没有比较更长训练、更大模型或多个独立监督起点。本实验的负面结果限定于本任务和预算。')
    check(y,383)
    y=head(R,71,'12.1　实现与复核')
    y=para(R,y,'初始实验使用 RTX 4090、PyTorch 2.5.1 与 Transformers 4.45.2。补充实验使用 RTX 5070、PyTorch 2.9.1 与 Transformers 5.20.2，复用相同主干和适配器文件。主干为 BF16，LoRA 参数为 FP32。')
    y=para(R,y,'补充实验在同题的八条样本间复用可微前缀缓存。用两层小模型做 FP32 等价测试，对数概率和梯度最大绝对差分别为 4.77e-7 和 5.96e-8。该检查不保证跨设备逐位一致。')
    y=para(R,y,'实验包保留提示生成规则、逐条输出和奖励。复核脚本重新执行 38,400 条在线采样和 18,432 条一次规划记录，并分别复核两种分解方法各 4,224 条记录。详细重跑方式见项目说明。')
    check(y,383)
    y=head(L,395,'参考文献')
    refs=[
        ('Shridhar M et al.','ALFWorld: Aligning Text and Embodied Environments for Interactive Learning.','2010.03768'),
        ('Ahn M et al.','Do As I Can, Not As I Say: Grounding Language in Robotic Affordances.','2204.01691'),
        ('Valmeekam K et al.','PlanBench: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change.','2206.10498'),
        ('Shao Z et al.','DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.','2402.03300'),
        ('Yu Q et al.','DAPO: An Open-Source LLM Reinforcement Learning System at Scale.','2503.14476'),
        ('Lightman H et al.',"Let's Verify Step by Step.",'2305.20050'),
        ('Wang X, Chen Y, Zhu W.','A Survey on Curriculum Learning.','2010.13166'),
        ('Zhou D et al.','Least-to-Most Prompting Enables Complex Reasoning in Large Language Models.','2205.10625'),
        ('Qwen Team.','Qwen2.5 Technical Report.','2412.15115'),
        ('Hu E J et al.','LoRA: Low-Rank Adaptation of Large Language Models.','2106.09685')]
    for i,(authors,title,id_) in enumerate(refs,1):
        text(L,y,'[%d]'%i,9,'TB',accent)
        top=y
        y=para(L+23,y,authors+' '+title+' arXiv:'+id_+'.',width-24,9.5,11.6,'T',ink,5.8)
        c.linkURL('https://arxiv.org/abs/'+id_,(L,H-y+6,W-L,H-top+11),relative=0,thickness=0)
    check(y,696)
    if os.getenv('PAPER_ROLES'):
        check(para(L,658,'作者分工　'+os.environ['PAPER_ROLES'],width,9.1,14,'M',gray),704)
    line(L,704,W-L,704)
    y=para(L,726,'AI 辅助说明　OpenAI Codex 协助设计实验、编写程序、执行训练和验证、整理数据及起草报告。评测结果由程序逐条重放模型输出得到。所有实验均基于离散文本环境，未使用真实机械臂。',width,9.1,14,'M',gray)
    url='https://github.com/QIXINGCY/Deep-Learning-Major-Project'
    text(L,776,url,9.5,'M',accent)
    c.linkURL(url,(L,H-781,W-L,H-762),relative=0,thickness=0)

def render():
    values()
    a=(f"当模型能够搬运两件物品时，增加一件物品会带来多大的困难？我们构建四箱搬运环境，研究 Qwen2.5-0.5B-Instruct 在离散动作规划中的长度泛化。第一轮实验里，三组 GRPO 共 6,145 条成功计划全部复现了示范动作顺序。补充实验采用五个配对种子，分别改变过程计分、首错后损失截断和训练顺序，并比较同题监督与推理分解。五组 GRPO 在四物体任务上一次生成的成功率均为 0%，使用相同训练题并获得专家动作的监督组达到 {pct(val('supervised',4))}。保持过程计数组权重不变，拆成逐件搬运后成功率达到 {pct(split('process'))}。分解依赖外部指定目标边界与分段验证，结果衡量的是可复用的短计划能力。")
    intro(a)
    original_stage()
    method()
    results_page()
    diagnosis_page()
    split_page()
    checks_page()
    end_page()
    if '--text' in sys.argv:
        print('\n\n'.join(body))
    else:c.save()
if __name__=='__main__':render()
