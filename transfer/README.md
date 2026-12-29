# 目标排列与四物体规划

[整合报告](report.pdf) · [下载离线演示](order.html) · [实验设计](DESIGN.md) · [结果](results/summary.csv) · [训练记录](runs/)

报告中的“第一阶段”对应仓库根目录，“第二阶段”对应 extension，“第三阶段”对应 transfer。三个阶段使用不同测试集，阶段内比较方法。所有相对命令均从仓库根目录执行。

## 浏览与复核

浏览器直接打开下载的 order.html 即可离线操作。默认显示图 4 的案例。点击模型行可对比各训练方式，拖动滑块或点击动作可检查具体状态。三栏的输入使用同一组目标，仅列举顺序变化。成功判定允许任意可行搬运顺序。无需下载模型或运行服务。

用 Python 3.10 或更新版从记录复算，无需第三方包。先核验第一、二阶段，再核验第三阶段。请使用普通 Python 模式，保留断言。

```bash
python -m unittest -v
python analyze.py
python diagnose.py
python -m extension.audit
python -m extension.evidence
python -m extension.viewer
python -m transfer.milestones
python -m transfer.audit
python -m transfer.demo
```

审计会重建训练题顺序、检验测试任务与历史数据分离、逐条核对动作合法性、终态、奖励、组内同分比例和配对身份。第三阶段记录包含 25 次继续训练、5 次起点评测、11,520 条强化学习采样与 23,040 条评测输出。另有 960 条专家训练任务。CPU 审计检查轨迹和统计，无法仅靠输出确定权重来源。本地完整包带适配器，可另做推理复核。

| 文件 | 读法 |
| --- | --- |
| results/summary.csv | three 为三物体，four、reverse、random 是相同四物体任务的三种顺序，all3 必须三种全对。百分数按种子等权平均，sd 为样本标准差。 |
| results/per_seed.csv | 输入顺序模板和编号顺序模板的成功数按完整动作逐词比较。same_actions 仅比较与原序的输出是否完全相同。 |
| results/contrasts.csv | 同一任务、同一种子的配对成功率差，单位为百分点。low95 与 high95 为两维重抽的百分位点，loo_min 与 loo_max 为轮流剔除一个种子后四种子均值的范围。 |
| results/paired.csv | 候选单独成功、对照单独成功和结果相同的计数。方法相同的行比较两个输入顺序。 |
| results/canonicalized.csv | 把目标按编号排序会逐字恢复原序提示。复用该提示已有的输出，按乱序或逆序原题重放。此处没有新增网络调用。 |
| results/controls.csv | 完整训练提示查询和单件动作片段拼接。片段来自 SFT-24 已见单件示范。表内每视图 192 题，无随机种子。 |
| results/training.csv | 时间、显存、梯度和组内同分比例。监督分支没有在线采样，sampled、wins 填 0，专家样本数见 expert_labels。 |
| results/milestones.csv | 第二阶段合法前缀达到恰好 k 件归位、其余全在原处、手空且盖闭的任务数。每列独立计数。 |

## GPU 复现与报告排版

参照 [第二阶段说明](../extension/README.md) 创建独立重跑目录并得到五份 supervised 适配器。拷入 transfer 下的 Python 文件和 demo.template.html，不复制已有的 transfer/runs 目录。沿用第二阶段依赖、模型目录与数据。训练会校验环境、初始权重以及训练和协议脚本的 SHA-256，和已存在记录不符会中止。每组的 done 记录训练后适配器文件指纹。不要在已有结果目录试验新配置。

```bash
python -m transfer.train
python -m transfer.milestones
python -m transfer.audit
python -m transfer.demo
python -m transfer.paper
```

本地完整包可跳过训练。准备好主干后执行 `python -m transfer.recheck --arm binary --seed 11`，重新生成 768 条输出，对照报告案例所在的整个检查点。默认主干目录为 model，也可用 PLAN_MODEL 指定。设备、批量与软件版本会影响 BF16 舍入。

生成可填写版本还需安装 pypdf 6.21.4。匿名版由 ReportLab 生成，字体要求见 [第二阶段说明](../extension/README.md)。在本地执行 `python -m transfer.paper --form ../B2_submission.pdf` 可在仓库外生成带姓名、学号和分工栏的版本。不要把个人信息提交到公开仓库。报告使用本次运行的数据和具体案例，重跑后须重新审阅文字。
