"""Build the anonymous report, or a separate local copy with PDF form fields."""
from __future__ import annotations
import argparse
import os
from decimal import Decimal, ROUND_HALF_UP
import csv
import json
from pathlib import Path
from statistics import stdev,mean
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
import extension.paper as p
from extension.paper import (text,line,dot,box,para,cap,head,check,table,avg,one,pick,
                             L,R,W,H,col,width,gap,ink,gray,accent,orange,faint,blue,pct,f)
from transfer.protocol import ROOT,RES,RUNS,SEEDS,ARMS,VIEWS
from transfer.audit import validate
from world import expert,play

REPO='https://github.com/QIXINGCY/Deep-Learning-Major-Project'
NAMES=dict(start='监督起点',binary='仅成功',progress='子目标',shuffle_rl='重排 GRPO',
           ce='继续监督',shuffle_ce='重排监督')
DARK='#112E41'
MUTED='#D6E2E3'
PAPER_TITLE='目标顺序对小模型搬运规划的影响'
TOTAL=10

def rows(name):
    with (RES/(name+'.csv')).open(encoding='utf-8',newline='') as h:
        return list(csv.DictReader(h))

def row(m,v):
    return one(summ,method=m,view=v)

def rate(m,v):
    r=row(m,v)
    return 100*int(r['wins'])/int(r['total'])

def number(a):
    return str(Decimal(str(a)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))

def pct(a):
    return number(a)+'%'

def diff(m,b,v):
    return one(contrasts,candidate=m,control=b,view=v)

def page(i,name):
    if i!=1: c.showPage()
    p.body.append('\n# '+name)
    c.bookmarkPage('p%d'%i)
    c.addOutlineEntry(name,'p%d'%i,level=0)
    text(L,28,'神经网络与深度学习     /     B2    大语言模型后训练与对齐',8.4,'M',gray)
    text(W-L,28,name,8.4,'B',accent,'r')
    line(L,38,W-L,38,ink,.9)
    line(L,801,W-L,801,'#B3C3C9')
    text(L,819,'GRPO    /    具身任务规划                                      Qwen2.5-0.5B-Instruct    ·    LoRA',8,'M',gray)
    text(W-L,819,f'{i}   /   {TOTAL}',9,'TB',accent,'r')

def field(name,x,y,w,h,maxlen,multi=False):
    c.acroForm.textfield(name=name,tooltip=name, x=x,y=H-y-h,width=w,height=h,
        borderColor=HexColor('#A1B9BD'),fillColor=HexColor('#F4F8F8'),textColor=HexColor(DARK),
        borderWidth=.55,borderStyle='underlined',fontName='Helvetica',fontSize=10,
        maxlen=maxlen,fieldFlags='multiline' if multi else '',forceBorder=True)

def opener():
    page(1,'研究问题与核心发现')
    text(W/2,81,PAPER_TITLE,21.5,'B',DARK,'m')
    text(W/2,110,'从 GRPO 奖励消融到同一任务的三种表达',14.4,'B',accent,'m')
    if form:
        text(L+44,140,'姓名',9.5,'B',gray)
        field('Name',L+71,124,137,21,22)
        text(R+13,140,'学号',9.5,'B',gray)
        field('StudentID',R+40,124,155,21,28)
    else:
        text(W/2,138,'深度学习课程设计     ·     具身智能与强化学习',9.6,'M',gray,'m')
    text(L,173,'摘　要',11,'B',accent)
    abstract=(f"把四件物品的目标倒过来写，会影响一条搬运计划的成败吗？我们在四箱模拟器中训练 Qwen2.5-0.5B-Instruct，用相同的环境和任务比较 GRPO 奖励、损失截断与训练顺序。从只见过一至两件物品示范的模型出发，五组 GRPO 都未能一次完成四物体任务。加入三物体示范后，再用成功奖励训练，模型在新题原序上的成功率从 {pct(rate('start','four'))} 变为 {pct(rate('binary','four'))}。只把目标倒序，成功率为 {pct(rate('binary','reverse'))}。用相同数量的三物体示范继续训练时，随机排列目标使逆序成功率从 {pct(rate('ce','reverse'))} 变为 {pct(rate('shuffle_ce','reverse'))}。这些差异揭示了固定顺序评测遗漏的失败。")
    y=para(L+48,173,abstract,width-48,10.35,15.9)
    check(y,312)
    text(L,y+2,'关键词',9.5,'B',accent)
    text(L+48,y+2,'组相对策略优化　 动作规划　 奖励设计　 长度泛化　 顺序敏感性',9.3,'M',gray)
    line(L,y+18,W-L,y+18,MUTED)
    z=y+45
    y=head(L,z,'1　把任务和表达分开')
    y=para(L,y,'“苹果放进 C 箱，球放进 A 箱”和“球放进 A 箱，苹果放进 C 箱”描述同一个终态。模型可以先搬球，也可以先搬苹果。若调换文字顺序就让成功率大幅变化，仅测第一种写法会高估模型在新指令上的可靠性。')
    y=para(L,y,'我们先从短任务出发，检验细化奖励能否让模型多完成一次搬运。随后把问题拆成两部分。单件技能能否复用？在没有程序分解时，模型能否自行组合这些技能，并适应目标重排？')
    y=head(L,y,'1.1　三阶段实验',10.7)
    y=para(L,y,'第一阶段比较三种奖励，发现短任务成绩与长任务成功率脱节。第二阶段固定五个种子，检验首错截断、终态进度和课程顺序，再用子任务分解定位失败。第三阶段更换测试集，用每题的三种排列检验继续训练的收益。')
    check(y,786)
    y=head(R,z,'2　相关工作')
    y=para(R,y,'ALFWorld [1] 和 SayCan [2] 分别研究文本策略向具身环境迁移、语言指令与可行技能的结合。这里直接提供物品位置，像 PlanBench [3] 那样用明确的状态变化检验计划，排除视觉误差。')
    y=para(R,y,'GRPO [4] 用同题组内的奖励差异估计优势。DAPO [5] 讨论同分组与词元权重。与逐步过程监督 [6] 有别，本文把过程事件加总后给整条序列一个分数。课程学习 [7] 和逐步分解 [8] 分别启发了训练顺序与推理对照。')
    y=para(R,y,'模型和适配器基于 Qwen2.5 [9] 与 LoRA [10]。Yue 等 [11] 区分单次成功和多次采样的能力边界。本文测量单次贪心执行。Chen 等 [12] 发现推理题的前提顺序会影响表现。我们交换位置目标，保持所有可行解不变。')
    check(y,786)

    text(L,642,'四物体整题成功率',10.7,'B',DARK)
    text(W-L,642,'同样的 192 道题，五个种子等权平均',8.6,'M',gray,'r')
    line(L,652,W-L,652,MUTED)
    for i,(v,label) in enumerate([('four','原序'),('reverse','逆序'),('random','乱序')]):
        x=L+88+i*145
        text(x,670,label,9,'B',ink)
    for j,m in enumerate(['start','binary','shuffle_ce']):
        yy=691+23*j
        text(L,yy,NAMES[m],9.2,'M',ink)
        for i,(v,color) in enumerate([('four',blue),('reverse',orange),('random',accent)]):
            x=L+88+i*145
            amount=rate(m,v)
            box(x,yy-7,89,7,'#E1EBEC')
            box(x,yy-7,.89*amount,7,color)
            text(x+130,yy,pct(amount),9.7,'TB',color,'r')
    cap(761,'图 1　同一行共用一组权重。原序保持训练中的物品编号顺序，逆序完全翻转，乱序对每题固定另一种排列。柱长从 0% 到 100%。三组都只用一次模型调用。')

def diagnostics():
    page(5,'优化信号与稳定性')
    y=head(L,69,'8　采样、训练成本与梯度')
    tr=p.training
    data=[['组别','同分组 %','三物体成功数','屏蔽 %','秒 / 次','峰值 GiB']]
    for m in p.ALL:
        sub=pick(tr,method=m)
        n=lambda k:sum(int(r[k]) for r in sub)
        data.append([p.names[m],f(avg(sub,'zero_pct')) if m in p.MODES else '—',
                     f"{n('three_ok')} / 2560" if m in p.MODES else '—',
                     f(100*n('skipped')/n('tokens')) if m in p.MODES else '—',
                     f(avg(sub,'train_sec')),f(max(float(r['peak_gib']) for r in sub))])
    y=table(L,y,width,data,[107,81,96,71,67,78],18.6,8.9,(1,2))
    y=cap(y+15,'表 5　第二阶段五种子汇总。同分组指同题八条计划的奖励完全相同。屏蔽比例按首次 END（含）或长度上限以内的词元统计。时间为每次训练的均值，含采样和更新，不含评测。显存取已分配峰值的最大值。')
    z=y+4
    y=para(L,z,'五组共采样 12,800 条三物体计划，只有 6 条完整成功。把过程计数组的 318 组全失败样本固定下来重新打分。仅成功奖励全部同分，事件计数能区分 307 组，子目标奖励能区分 266 组。失败有了高低之分，完整解仍然难得。',fs=10.25,lh=15.6)
    check(y,414)
    y=para(R,z,'过程计数组的 5,206 条失败样本中，4,767 条在非法动作之后仍有生成内容。屏蔽后缀时，计划内的分母也会缩小，错误之前各词元的权重随之增加。固定步数采样仍然运行，且首次训练含冷启动，耗时差异仅供参考。',fs=10.25,lh=15.6)
    check(y,414)
    logs=p.read_csv('stability')
    y=head(L,424,'8.1　截断后策略更稳定吗？',11.4)
    for i,(lab,color) in enumerate([('过程计数',blue),('计数＋截断',orange)]):
        dot(L+317+i*92,420,3.3,color)
        text(L+324+i*92,423,lab,9,'M',color)
    y=p.profile(L,y+3,'相对参考策略的 KL 估计','kl',.30,logs)
    p.profile(R,449,'裁剪前的梯度范数','grad',3.6,logs)
    y=cap(y,'图 2　横轴为两组使用相同题目与顺序的 24 个批次。记录每批第二次更新时的统计量，每个点对五个种子取平均。两组的平均 KL 估计分别为 0.064 和 0.117，梯度范数超过 1 的批次分别有 108/120 和 114/120。')
    fac=pick(p.fac,level=2)
    y=para(L,y+4,f"双物体上，把两种奖励下“截断减保留”的差取平均，得到截断主效应 {avg(fac,'cut'):+.2f} 个百分点。五个种子的差值分别为 "+'、'.join(f"{float(r['cut']):+.2f}" for r in fac)+"。剔除种子 33 后，均值变成 +0.65 个百分点。截断没有显示出稳定的成功率收益，两种损失的 KL 估计还受到所选词元范围的影响。",width,10.25,15.7)
    check(y)


def composition():
    page(6,'技能诊断与非神经基线')
    y=head(L,69,'9　从第几次搬运开始出错？')
    y=para(L,y,'在第二阶段每条四物体计划的合法前缀后假设立即停止。若恰有 k 件物品归位、其他物品仍在原处、箱盖全关且机械手为空，就记为到达一次完整的中间状态。每题对同一个 k 至多计一次。',fs=10.35,lh=16)
    check(y,213)
    y=para(R,91,'不规定先搬哪一件。模型可能一直开着盖子，跳过某个中间状态，也可能把已归位的物品拿走。图中每一列都是独立事件。程序只检查首次非法动作之前的合法前缀，原始整题判分保持不变。',fs=10.35,lh=16)
    check(y,213)
    ms=rows('milestones')
    for j in range(4):
        x=L+j*width/4
        text(x+6,221,'完成 '+str(j+1)+' 件',9,'B',ink)
        for n,(m,color,label) in enumerate([('process',blue,'计数'),('supervised',accent,'监督')]):
            y=239+n*20
            num=sum(int(t['k'+str(j+1)]) for t in pick(ms,method=m))
            text(x+6,y+3,label,8.1,'M',color)
            box(x+29,y-5,62,7,'#E5EDEF')
            box(x+29,y-5,62*num/960,7,color)
            text(x+113,y+3,str(num),9.5,'TB',color,'r')
    y=cap(284,'图 3　每组 960 次整题生成。两组都在 959 次生成中到达过一件归位的完整状态，到达两件时只剩 227 次与 925 次。仅比较最后是否成功会遗漏这种差异。')
    y=head(L,y+7,'9.1　把目标分给四次调用',11.2)
    y=para(L,y,'保持权重不变。每次只问一个目标，要求模型自行生成至多 7 个词元。验证通过后更新状态，遇到失败不重试。四段通过后去掉各段 END，合并动作并补一个 END，在初始场景重放。另做固定状态对照，每段都看初始位置，最后按实际演化的状态依次验证。',width,10.35,15.7)
    data=[['训练条件','一次生成 %','刷新状态 %','固定状态 %','刷新胜','固定胜']]
    for m in ('sft24','sft48','process','both','course','supervised'):
        sub=pick(p.read_csv('static_control'),method=m)
        num=lambda k:sum(int(r[k]) for r in sub)
        data.append([p.names[m],f(p.val(m,4)),f(p.split(m)),f(100*num('static_wins')/num('total')),
                     num('better'),num('worse')])
    y=table(L,y+1,width,data,[113,88,94,94,63,63],18.5,8.9,(3,))
    y=cap(y+15,'表 6　胜负指两种分解方式仅一方做对的次数。两行固定检查点各有 192 题，其余各 960 次。分解与整题的输出上限均为 28 个词元，分解增加了输入编码次数和外部提供的子目标边界。')
    y=head(L,y+7,'9.2　只查表能做到什么程度？',11.2)
    z=y
    y=para(L,z,'过程计数组在四个子提示都未原样参与训练的 476 次测试中，刷新状态后成功 467 次。但每个子任务的单件动作模板都已出现。物品互不阻挡，每件只移动一次，所以固定初始位置也保留了必要信息。',fs=10.2,lh=15.3)
    check(y)
    y=para(R,z,'SFT-24 的 416 条单件示范覆盖 4 种物品、4 个源箱和 3 个可选目标箱的全部 48 种组合。以三者为键查询并拼接，第三阶段的 768 个提示全部成功。直接查询 768 条完整训练提示则零命中。拼接依赖已知的独立结构。',fs=10.2,lh=15.3)
    check(y)
    y=para(L,735,'查表的优势来自人工指定的分解和检索键。它说明本任务有非常简单的组合解。若额外要求箱子之间有容量约束，或规定必须先腾出特定位置，按单件拼接就可能失效。',width,10.1,15.3)
    check(y)

def design():
    page(7,'新测试集与目标排列')
    y=head(L,69,'10　让同一道题出现三次')
    y=para(L,y,'第二阶段结果留下了一个疑问。加入三物体示范后，模型能在固定顺序下多搬一件物品。如果模型只适应了苹果、杯子、书、球依次出现的写法，固定顺序会高估这种迁移。因此第三阶段只改变目标在输入中的位置，检验继续训练是否能抵抗这种变化。',width)
    y=head(L,y+1,'10.1　配对构造',10.9)
    z=y
    y=para(L,y,'排除前两阶段用过的任务，按初始状态和无序目标集合去重。从剩余候选中留出三物体测试题 192 道和训练池 482 道。四物体从剩余的 20,544 道题抽 192 道，全部用于测试。',fs=10.35,lh=16)
    y=para(L,y,'原序依物品编号排列。逆序完全翻转。乱序从其余 22 种排列中为每道题均匀抽取一种，并对所有方法和种子固定。初始状态描述不变，目标只是终态约束，执行顺序不限。',fs=10.35,lh=16)
    check(y,390)
    y=para(R,z,'五个种子各自使用第二阶段的同题监督权重。每个种子抽 96 道三物体训练题，分 12 批，每批 8 题。六组都从各自对应的起点单独出发。GRPO 的参考策略也固定为这个起点。',fs=10.35,lh=16)
    y=para(R,y,'所有测试均由模型一次贪心生成，最多 28 个词元。每次只输入一个版本。三种写法全对才计为“三序全对”。它比三次的平均分更严格，但只检验了 24 种排列中的三种。',fs=10.35,lh=16)
    check(y,390)
    y=para(L,345,'例如同样是把苹果送进 C、杯子送进 B、球送进 A，重排组可能先列出球。三目标训练时从全部六种排列中等概率抽取，允许抽到原序，五个种子各有 12 至 20 道训练题仍为原序。',width,10.2,15.4)
    check(y,397)
    y=head(L,414,'10.2　统一起点后的六组对照',11.2)
    data=[['组别','目标顺序','每题反馈','学习率','更新次数'],
          ['监督起点','Fixed','—','—','0'],['仅成功','Fixed','8 × S','0.00002','24'],
          ['子目标','Fixed','8 × (S + 0.5 Φ)','0.00002','24'],
          ['重排 GRPO','Random','8 × (S + 0.5 Φ)','0.00002','24'],
          ['继续监督','Fixed','1 × expert','0.0001','12'],
          ['重排监督','Random','1 × expert','0.0001','12']]
    y=table(L,y,width,data,[110,92,136,91,78],20.5,9.1,(2,4,6))
    y=cap(y+16,'表 7　重排组共享每题抽到的排列，训练题量不变。专家按新顺序演示，GRPO 只按执行结果打分。GRPO 使用第 5 节的超参数，计至首个 END 或生成上限。监督组与 GRPO 组的反馈和计算预算不同。')
    z=y+7
    y=head(L,z,'10.3　怎样比较训练收益？',10.9)
    y=para(L,y,'先在原序上比较两种奖励，再分别比较同一训练方法重排前后的成绩。固定起点与任务可以避免把初始差距当成新方法的效果。五个起点共用更早的 SFT-24，不能视作五个独立的预训练模型。',fs=10.3,lh=15.8)
    check(y)
    y=head(R,z,'10.4　怎样比较输入顺序？',10.9)
    y=para(R,y,'原序、逆序和乱序的目标集合相同。若 a 是一条动作序列，改变目标列举次序不影响任何一步的合法性，也不改变最终所需的物品位置。因此 a 在一种写法下成功，就必然在另两种写法下成功。',fs=10.3,lh=15.8)
    check(y)


def outcomes():
    page(8,'继续训练与长度泛化')
    y=head(L,70,'11　原序成绩提高多少，换序后保留多少？')
    data=[['训练条件','三物体原序','四物体原序','四物体逆序','四物体乱序','三序全对']]
    for m in ARMS:
        data.append([NAMES[m]]+[number(rate(m,v))+' ± '+f(row(m,v)['sd']) for v in (*VIEWS,'all3')])
    y=table(L,y,width,data,[95,86,86,86,86,86],21.6,8.75,(2,6))
    y=cap(y+16,'表 8　第三阶段一次生成成功率（%），列出五个种子的均值和样本标准差。每列每个种子有 192 道题。后三种四物体排列和三序全对共用相同的物理任务，不能把这几列相加作为样本量。')
    z=y+5
    y=head(L,z,'11.1　继续训练能改善原序表现吗？',10.6)
    d=diff('binary','start','four')
    y=para(L,y,f"仅成功奖励相对起点的原序四物体成功率平均变化 {float(d['pp']):+.2f} 个百分点，五个种子中 {d['positive']} 个上升。继续监督达到 {pct(rate('ce','four'))}。这说明强起点下，训练三物体也能改变四物体整题表现。",fs=10.3,lh=15.7)
    e=diff('progress','binary','four')
    y=para(L,y,f"把奖励换成子目标后，原序差值为 {float(e['pp']):+.2f} 个百分点，五次中 {e['positive']} 次上升、{e['negative']} 次下降。另 1 次相同。表 10 给出配对差的抽样范围。",fs=10.3,lh=15.7)
    check(y,498)
    y=head(R,z,'11.2　哪些能力没有迁移？',10.6)
    y=para(R,y,f"仅成功奖励在四物体原序上达到 {pct(rate('binary','four'))}，逆序为 {pct(rate('binary','reverse'))}。三种写法同时成功的比例仅为 {pct(rate('binary','all3'))}。三种输入需要同一个终态，增加的困难来自目标的表达顺序。",fs=10.3,lh=15.7)
    y=para(R,y,'原序测试把物品顺序固定为训练时的习惯。高分说明模型能生成更长的动作串，还无法说明它能稳定处理其他等价指令。',fs=10.3,lh=15.7)
    check(y,498)
    y=para(L,466,'仅成功组在原序上有 895 次成功，其中 894 次逐词匹配专家计划。唯一例外是种子 44 的第 6 题，模型取球前多开关了一次 D 箱。这些成功计划仍高度依赖逐件搬运的固定结构。',width,9.85,14.7)
    check(y,509)
    y=head(L,519,'11.3　稳定性与训练开销',11.3)
    data=[['继续训练','采样成功 %','同分组 %','平均 KL','最大梯度','秒 / 次','峰值 GiB']]
    for m in ARMS[1:]:
        values=pick(training,method=m)
        rl=m in ('binary','progress','shuffle_rl')
        data.append([NAMES[m],f(100*avg(values,'wins')/768) if rl else '—',f(avg(values,'zero_pct')) if rl else '—',
                     f"{avg(values,'kl'):.4f}" if rl else '—',f(max(float(r['grad_max']) for r in values)),
                     f(avg(values,'seconds')),f(max(float(r['peak_gib']) for r in values))])
    y=table(L,y,width,data,[100,80,72,63,63,65,76],19,8.65,(1,4))
    y=cap(y+15,'表 9　每个 GRPO 组有 3,840 条三物体训练样本。监督组每个种子获得 96 条专家标注。时间含训练、不含测试。最大梯度为每批末次更新裁剪前的范数最大值。不同反馈、学习率和更新次数限制了跨方法的效率比较。')
    y=para(L,y+4,'第二阶段过程计数的三物体在线采样仅 4/2,560 条成功。第三阶段强起点能采到更多成功解。不过起点、抽题方式与训练长度同时变化，无法从跨阶段差值中单独估计起点的因果作用。',width,10.3,15.6)
    y=para(L,y,'仅成功组的梯度峰值来自种子 55 的首批，裁剪前达到 123.25，随后按上限 1 裁剪。该组 60 批的梯度范数中位数为 0.60。保留全部批次的平均 KL 为 0.0574，排除这一个批次后为 0.0268。',width,10,15)
    check(y)

def effects():
    page(9,'顺序敏感性与干预')
    y=head(L,69,'12　同一题只改变目标顺序')
    case=validate(RUNS/'binary_11')
    a,b,d=(case[v][2] for v in VIEWS[1:])
    assert a['ok'] and not b['ok'] and not d['ok'] and a['s']==[3,0,3,2]
    assert b['err']=='wrong_goal' and b['steps']==18 and d['err']=='pick_closed' and d['steps']==7
    assert a['g']==[[0,2],[1,1],[2,1],[3,0]] and d['g']==[[1,1],[0,2],[2,1],[3,0]]
    text(L,y+1,'种子 11    /    仅成功奖励    /    测试题 3',9.6,'B',gray)
    text(W-L,y+1,'苹果 D → C     杯子 A → B     书 D → B     球 C → A',9.4,'M',ink,'r')
    names=['苹果','杯子','书','球']
    for j,(title,r,description,color) in enumerate([
        ('原序',a,'24 步后结束，四件全部归位',accent),
        ('逆序',b,'18 步后结束，苹果仍在 D 箱',orange),
        ('乱序',d,'第 7 步取苹果，D 箱尚未打开',orange)]):
        yy=y+24+32*j
        text(L,yy+5,title,9.6,'B',color)
        for k,(item,goal) in enumerate(r['g']):
            xx=L+40+59*k
            box(xx,yy-10,54,22,'#E9F2F3' if item!=0 else '#D3EBE6')
            text(xx+27,yy+4,names[item]+' → '+'ABCD'[goal],9.3,'M',ink,'m')
        text(L+293,yy+5,description,9.5,'M',color)
    y=cap(y+128,'图 4　左侧为给模型的目标顺序，右侧为执行结果。三个输入共享所有合法解。案例取自实际评测，可在离线演示中逐步核对。')
    y=head(L,y+7,'12.1　改变训练顺序能否修复这类错误？',11.4)
    specs=[('仅成功减起点','binary','start','four'),('子目标减仅成功','progress','binary','four'),
           ('GRPO 重排效应','shuffle_rl','progress','four'),('GRPO 重排效应','shuffle_rl','progress','random'),
           ('监督重排效应','shuffle_ce','ce','four'),('监督重排效应','shuffle_ce','ce','random'),
           ('监督重排效应','shuffle_ce','ce','reverse')]
    data=[['比较','测试','平均差','提高种子','抽样区间','剔除一种子范围']]
    for label,m,b,v in specs:
        e=diff(m,b,v)
        fmt=lambda k:f"{float(e[k]):+.2f}"
        data.append([label,{'four':'Orig.','reverse':'Rev.','random':'Rand.'}[v],fmt('pp'),e['positive']+' / 5',
                     fmt('low95')+' , '+fmt('high95'),fmt('loo_min')+' , '+fmt('loo_max')])
    y=table(L,y,width,data,[113,54,61,66,105,118],18.6,8.8,(1,6))
    y=cap(y+15,'表 10　四物体配对差值，单位为百分点。Orig.、Rev.、Rand. 指原序、逆序、乱序。重排效应是重排训练减对应固定顺序训练。剔除每个种子各算一次四种子均值，最后一列列出这五个数的最小值与最大值。')
    z=y+6
    y=para(L,z,'按种子和题号分别有放回抽取 5 个与 192 个索引。每次所有种子共用抽取的题号，两种方法共用同一组索引。重复 4,000 次，取配对差的 2.5% 和 97.5% 分位点。只有五个种子，区间用于描述抽样敏感性。',fs=10.15,lh=15.2)
    check(y,657)
    y=para(R,z,f"在乱序上，训练时重排目标使子目标 GRPO 平均变化 {float(diff('shuffle_rl','progress','random')['pp']):+.2f} 个百分点，使继续监督变化 {float(diff('shuffle_ce','ce','random')['pp']):+.2f} 个百分点。后者在训练中直接拿到了对应新排列的完整示范。",fs=10.15,lh=15.2)
    check(y,657)
    ex=one(summ,method='shuffle_ce',view='reverse')
    y=para(L,558,'重排监督的逆序成功率按种子依次为 '+'、'.join(pct(ex['seed'+str(k)]) for k in SEEDS)+'。即使同样增加排列多样性，不同运行的改善幅度也有差异。相比之下，GRPO 训练时的重排使乱序平均上升 6.98 个百分点，同时原序平均下降 6.98 个百分点。两项幅度相同，但改变结果的任务未必相同。',width,10.2,15.5)
    check(y,652)
    y=head(L,659,'12.2　已知目标互相独立时，可先按物品编号排序',11.1)
    canonical=pick(rows('canonicalized'),method='binary',view='reverse')
    add=sum(int(r['rescued']) for r in canonical)
    lost=sum(int(r['lost']) for r in canonical)
    y=para(L,y,f"把逆序目标按编号排序会得到逐字相同的原序提示。我们复用原序贪心输出，在逆序要求下重新执行。仅成功组有 {add} 次由失败转成功，{lost} 次由成功转失败。这是输入规范化的离线重放，未新增模型推理。若指令规定先后顺序，这个变换可能改变任务。",width,10.3,15.7)
    check(y)


def closing():
    page(10,'结论、复现与参考文献')
    y=head(L,69,'13　结论与适用范围')
    y=para(L,y,f"以同一组强监督起点继续做仅成功 GRPO，原序的四物体成功率为 {pct(rate('binary','four'))}，三种排列都答对的比例为 {pct(rate('binary','all3'))}。提高固定写法下的成绩和适应新的表达是两个不同的目标。",fs=10.25,lh=15.4)
    y=para(L,y,'外部分解、查表和排序都利用了目标独立、每件只动一次的设定。箱子容量有限、存在遮挡，或用户指定先后时，这些假设可能不成立。后续可把腾空箱子设为前置条件，重新检验组合能力。',fs=10.25,lh=15.4)
    y=para(L,y,'本实验只测结构化文本状态下的一次贪心规划。尚未验证自由语言、不同基座、视觉感知或真实机械臂执行。',fs=10.25,lh=15.4)
    check(y,348)
    y=head(R,69,'13.1　复现范围')
    y=para(R,y,'第一阶段使用 RTX 4090、PyTorch 2.5.1 与 Transformers 4.45.2。后两阶段使用 RTX 5070、PyTorch 2.9.1 与 Transformers 5.20.2。主干 BF16，LoRA 参数 FP32。显存为框架已分配峰值。',fs=10.25,lh=15.4)
    y=para(R,y,'后两阶段共享同题八条样本的可微前缀缓存。两层小模型 FP32 检查中，对数概率与梯度最大绝对差为 4.77e-7 和 5.96e-8，不能据此保证跨设备逐位一致。',fs=10.25,lh=15.4)
    y=para(R,y,'公开仓库保留生成规则、逐条动作、配置及统计脚本。第三阶段含 11,520 条在线样本和 23,040 条评测记录。脚本可在 CPU 上重放，模型权重保存在本地实验包中。',fs=10.25,lh=15.4)
    check(y,348)
    line(L,291,W-L,291,MUTED)
    y=para(L,312,'复核提示　阶段二的 98.44% 使用四次分解。阶段三的主表只使用一次整题生成，起点和题集也已更换。两者描述不同系统设置，不能直接相减。',width,9.2,14,'M',gray)
    check(y,353)
    y=head(L,362,'参考文献')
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
        ('Hu E J et al.','LoRA: Low-Rank Adaptation of Large Language Models.','2106.09685'),
        ('Yue Y et al.','Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?','2504.13837'),
        ('Chen X et al.','Premise Order Matters in Reasoning with Large Language Models.','2402.08939')]
    for i,(authors,title,code) in enumerate(refs,1):
        text(L,y,'[%d]'%i,9,'TB',accent)
        top=y
        y=para(L+23,y,authors+' '+title+' arXiv:'+code+'.',width-24,9.35,11.4,'T',ink,5.1)
        c.linkURL('https://arxiv.org/abs/'+code,(L,H-y+5,W-L,H-top+10),relative=0,thickness=0)
    check(y,647)
    if form:
        text(L,668,'真实分工',9.3,'B',gray)
        field('Contributions',L+54,649,width-54,44,150,True)
    else:
        y=para(L,669,'复现入口　仓库根目录说明给出逐阶段的实验环境与执行命令。交互演示可切换训练条件、种子和题号。图 4 对应仅成功奖励组，种子 11，题号 3。',width,9.1,14,'M',gray)
    line(L,706,W-L,706)
    y=para(L,728,'AI 辅助说明　OpenAI Codex 参与实验设计、代码编写、训练执行、结果分析、交互演示与报告起草。统计来自模型生成的动作和模拟器逐条重放。查表对照与输入规范化结果分别标注。',width,9.1,14,'M',gray)
    text(L,779,REPO,9.5,'M',accent)
    c.linkURL(REPO,(L,H-784,W-L,H-766),relative=0,thickness=0)

def render():
    global c,form,summ,training,contrasts
    parser=argparse.ArgumentParser()
    parser.add_argument('--form',type=Path,help='Local fillable version, outside the repository')
    parser.add_argument('--text',action='store_true')
    args=parser.parse_args()
    form=bool(args.form)
    output=Path(os.path.abspath(args.form)) if form else ROOT/'report.pdf'
    if form and output.resolve().is_relative_to(ROOT.parent.resolve()):
        raise ValueError('Keep the fillable version outside the public repository')
    p.values()
    summ=rows('summary')
    training=rows('training')
    contrasts=rows('contrasts')
    c=p.c=canvas.Canvas(str(output),pagesize=p.A4,invariant=1)
    p.page=page
    c.setTitle(PAPER_TITLE)
    c.setAuthor('深度学习课程设计 · B2')
    c.setSubject('GRPO、目标顺序和一次规划的长度泛化')
    c.showOutline()
    opener()
    p.original_stage()
    p.method()
    p.results_page()
    diagnostics()
    composition()
    design()
    outcomes()
    effects()
    closing()
    if args.text:print('\n\n'.join(p.body))
    else:
        c.save()
        if form:
            from transfer.form_fonts import enable_chinese
            enable_chinese(output)

if __name__=='__main__':render()
