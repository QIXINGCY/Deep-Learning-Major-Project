# 补充实验｜多物体规划与长度泛化

[中文双栏报告](planning.pdf) · [一次规划结果](results/summary.csv) · [分解结果](results/segments.csv) · [配对差值](results/contrasts.csv) · [训练记录](runs/)

所有命令均从项目根目录执行。使用 Python 3.10 或更新版本即可重放已保存的结果。直接打开 `extension/compare.html` 可以离线查看两种推理方式的执行过程。GitHub 只显示 HTML 源码，下载文件后用浏览器打开即可。

## 先复核，再看详情

```bash
python -m unittest -v
python -m extension.audit
python -m extension.evidence
python -m extension.viewer
```

以上命令使用标准库。审计脚本从配置固定的生成规则重建每一批题目，检查初始状态、目标、动作、奖励、截断位置、组内零方差率和配对关系，从原始动作重新计算结果。它不会验证每个动作来自哪个权重文件，也不会重新运行 GPU 训练。

使用含权重的本地完整包时，安装下文列出的 GPU 依赖，并用 `python download.py` 下载主干，或设置 `PLAN_MODEL` 指向已有主干。执行 `python -m extension.recheck --run process_11` 可以直接从适配器重做默认演示组的全部推理，逐条比较 576 个整题输出和两种分解方式各 192 个输出。程序使用临时目录，保留原始记录。其他检查点可通过 `--run` 指定。公开源码不含适配器，需先训练。

- `results/per_seed.csv` 逐检查点、逐难度记录成功率、归位率、动作合法率、生成长度与模板匹配。长度不计 END，合法率只看执行器尝试过的动作。
- `results/training.csv` 给出更新耗时、峰值已分配显存、最大梯度范数、平均 KL 估计、失败后无效词元及实际被屏蔽的词元计数。零方差率用百分数，train_levels 中 zero 为 0 至 1 的比例。
- `results/factorial.csv` 保存 2×2 因子效应。截断效应为两种奖励下截断前后的平均差，交互效应为两种截断效应之差。均用百分点表示。
- `results/stability.csv` 保存 600 个训练批次的记录。梯度指每批第二次更新时、裁剪前的梯度范数。clipped 为概率比越界比例，按训练时的词元范围先在序列内平均，再在序列间平均。
- `results/matched_rewards.csv` 将过程计数组的同一批轨迹交给四种奖励重新评分。每行对应同题八次采样，1 代表组内至少两条轨迹分数不同。wins 表示成功计划条数。
- `results/static_control.csv` 比较逐件分解时刷新状态与固定初始状态的同题胜负。固定状态组独立生成四次，依次在真实状态上验证，再重放合并计划。first_disagreements 统计首段输入相同时两种方式输出不同的任务数。
- `results/paired.csv` 按同一个检查点或种子的同题记录比较成功与失败。better 表示候选成功、对照失败，worse 相反，ties 包括共同成功和共同失败。不同种子使用同一批测试任务。
- `results/subtask_overlap.csv` 将四目标拆分后，逐一比对沿理想成功路径的四个子题是否在该模型训练时出现过。即使实际执行提前失败，也检查全部四个提示，避免只统计能走到最后的任务。这里只检查完整提示重合，不能排除共享模板。
- `results/original_templates.csv` 用原 SFT 随机顺序和原在线记录重建训练任务中的专家序列，再与第一轮测试题的专家序列比较。标签“已见”表示训练任务对应同一种专家计划，在线采样不保证真的生成过该计划。

## 研究设计

| 实验组 | 评分 | 保留首错，屏蔽后缀 | 任务顺序 |
| --- | --- | --- | --- |
| process | 过程事件计数 | 否 | 混合 |
| cut | 过程事件计数 | 是 | 混合 |
| goal | 终止时子目标达成比例 | 否 | 混合 |
| both | 终止时子目标达成比例 | 是 | 混合 |
| course | 终止时子目标达成比例 | 是 | 由少到多 |
| supervised | 专家序列交叉熵 | 不适用 | 混合 |

过程奖励为成功指示值加 0.5 倍的有用事件次数除以 4n，n 是目标数量。子目标奖励为成功指示值加 0.5 倍的终止时正确归位比例。各目标初始位置均与目标位置不同，逐步进度增量的和等于终态进度。两者都是序列级反馈，截断只改变损失中参与平均的词元范围。首错词元保留，之后的词元既不进入策略目标也不进入 KL 项。新标签不依赖旧报告中的三种组名。

每个种子有 192 条训练指令，按一、二、三目标均分。每个批次 8 题且难度相同，每题 8 个采样，每批更新 2 次。课程组对已经抽出的批次稳定排序。评测三种难度各 192 个固定任务，四物体仅测试。训练不会根据测试成绩选择检查点。对照 SFT-24 和 SFT-48 是原始检查点在新测试集上的重新评测。同题监督组从 SFT-24 出发，每题额外使用一条专家示范，题目和顺序一致，训练算力和反馈信息不同。

分解实验固定同一模型参数，仅改变调用方式。一次规划最多生成 28 个词元，逐件分解每次最多 7 个词元。程序从结构化目标直接取得既定顺序，子任务执行成功才推进状态。失败不重试。四段都通过时还需合并并重放全部动作。日志中保留真实生成的每段序列和第一处非法动作后的后缀。分解每次会重新编码提示，计算开销与整段生成不同。分解只覆盖过程计数、子目标加截断、递进课程、同题监督和两个固定 SFT 对照。

## 从原检查点重新训练

初始实验与补充实验使用不同的软件环境。补充实验使用 Python 3.12.3、RTX 5070 和 `extension/requirements.txt` 所列版本。避免已有的 done 标记导致跳过训练，创建独立工作目录，并拷入源码和基础数据。以下命令适用于 Bash。

```bash
mkdir -p rerun/extension rerun/runs
cp *.py manifest.json rerun/
cp extension/*.py extension/viewer.template.html extension/requirements.txt rerun/extension/
cp -r runs/. rerun/runs/
cp -r data results rerun/
cd rerun
python -m venv .venv
source .venv/bin/activate
python -m pip install -r extension/requirements.txt
python download.py
python -m extension.check_cache
```

GPU 重跑需要两个基础适配器 `runs/sft.pt` 和 `runs/warm48.pt`。本地完整训练包内已附这两个文件。若从公开源码开始，应先按根目录说明在原环境重现监督微调，再拷贝两个检查点及原始 runs 记录到新工作目录。在新目录中同时保留第一轮的基础数据与日志，供 evidence 统计。可以用 PLAN_MODEL 指向已下载的 Qwen 权重目录，用 PLAN_SFT 指向原第 24 步文件，warm48.pt 应位于同级。

```bash
python -m extension.train
python -m extension.controls
python -m extension.static_control
python -m extension.audit
python -m extension.evidence
python -m extension.viewer
python -m extension.paper
```

`extension/runs/config.json` 记录主干、初始适配器的 SHA-256 和软件版本。LoRA 文件通过根目录 policy.Policy 加载，不能直接用 PEFT 读取。重新训练可能产生浮点和硬件差异。使用已有结果目录时请勿切换基础权重或更改协议。报告脚本默认使用 Windows 宋体、微软雅黑和 Times New Roman，可通过 PAPER_FONT_CN、PAPER_FONT_B、PAPER_FONT_M、PAPER_FONT_T 和 PAPER_FONT_TB 指定兼容字体。报告正文有本次实验的解释，使用新数据时须复核文字与排版。

## 文件说明

默认 PDF 保留匿名版本。若在本地生成署名版本，可设置环境变量 `PAPER_AUTHOR`（首页的姓名和学号）与 `PAPER_ROLES`（末页的真实分工），然后执行 `python -m extension.paper`。生成前请另存公开版本，避免把个人信息一并推送。手动修改实验后，也请核对摘要与案例是否仍适用。

`protocol.py` 固定划分、奖励和截断规则。`train.py` 实现带共享前缀缓存的 GRPO，`controls.py` 运行对照和分解评测。`check_cache.py` 在 CPU 小模型上比较共享缓存与逐条重算，检查对数概率和梯度。这项数值检查不涉及模型效果。

本工作由 OpenAI Codex 辅助编写并执行。所有成功率来自模型输出的模拟器验证。没有通过真实相机、物理引擎或机械臂进行验证。
