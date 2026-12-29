# B2｜同样四件物品，换个顺序还能搬对吗？

[最终研究报告（10 页）](transfer/report.pdf) · [目标顺序交互演示](transfer/order.html) · [答辩与代码导读](transfer/defense.md) · [全部复核命令](transfer/README.md)

采用 Qwen2.5-0.5B-Instruct 和自写的 LoRA、GRPO 训练循环。模型从文本读取四个箱子里各有什么，生成离散动作。模拟器按动作是否合法、目标是否全部满足、手和箱盖的最终状态判分。研究范围限于文本模拟器。

## 核心发现

在第三阶段，每个种子从已学过三物体示范的同一份监督起点分出不同训练组。继续训练只使用 96 道新三物体题。评测四物体时，原序、逆序和乱序只是同一任务的三种写法，所有合法解都相同。下面均为一次贪心生成的完整成功率。

| 训练条件 | 原序 | 逆序 | 乱序 | 三序全对 |
| --- | ---: | ---: | ---: | ---: |
| 监督起点 | 65.31% | 0.21% | 4.79% | 0.00% |
| GRPO 仅成功 | 93.23% | 0.63% | 9.79% | 0.10% |
| GRPO 子目标 | 92.81% | 0.42% | 9.06% | 0.10% |
| 重排 GRPO | 85.83% | 1.25% | 16.04% | 0.42% |
| 继续监督 | 92.92% | 0.73% | 11.77% | 0.31% |
| 重排监督 | 94.17% | 32.60% | 48.65% | 18.33% |

每个条件评测相同的 192 道四物体题，重复五个训练种子。仅成功组原序成功 895/960 次，逆序 6/960 次，三种排列都成功的只有 1/960 次。重排监督有 176/960 次三序全对。这里只覆盖每题 24 种排列中的三种。

**复现论文图 4。** 下载并打开 [order.html](transfer/order.html)，默认显示仅成功组、种子 11、第 3 题。检查逆序计划遗漏的苹果，再点“乱序监督”比较同一题。演示完全离线，包含 17,280 条四物体计划。GitHub 页面可用 Download raw file 下载单个 HTML 文件。

- [第三阶段实验设计](transfer/DESIGN.md) 固定起点与训练题，比较奖励、重排和额外监督。数据见 [逐种子结果](transfer/results/summary.csv)、[配对差值](transfer/results/contrasts.csv)、[训练成本](transfer/results/training.csv)。
- [简单查表基线](transfer/baseline.py) 只从早期单件示范提取 48 种动作片段，拼接就能完成这些独立目标。这限制了对模型规划能力的解读。
- [复核说明](transfer/README.md) 包括标准库审计、权重重跑以及报告生成。仓库仅发布匿名版与原始记录，不包含模型权重。各阶段使用不同的测试集，不跨阶段计算训练收益。

## 第二阶段｜从哪里开始失败


[第二阶段报告（8 页 PDF）](extension/planning.pdf) · [离线对照回放](extension/compare.html) · [补充实验与复现](extension/README.md) · [案例与答辩提纲](extension/defense.md)

结果来自真实模型训练，任务是自建的文本状态机。模型一次输出一条动作计划，模拟器在生成后验证，过程中没有相机、力反馈或真实机器人。模型没有得到合法动作掩码。

## 五个种子的补充实验

第一轮实验里，三种奖励在三物体测试上的平均成功率均低于 1%。补充实验加入三物体训练，另取双、三、四物体各 192 道未见题。四物体仅用于评测。下表均为完整成功率。最后一列由程序按给定顺序分解目标，每段执行成功后刷新状态，并对合并计划重新验证。

| 训练条件 | 双物体 | 三物体 | 四物体 | 四物体逐件分解 |
| --- | ---: | ---: | ---: | ---: |
| 初始 SFT-24 | 35.94% | 0.00% | 0.00% | 17.19% |
| 原 SFT-48 | 98.44% | 14.06% | 0.00% | 100.00% |
| GRPO 过程计数 | 48.54% | 0.21% | 0.00% | 98.44% |
| GRPO 计数＋截断 | 45.94% | 0.10% | 0.00% | 未评测 |
| GRPO 子目标 | 50.52% | 0.00% | 0.00% | 未评测 |
| GRPO 子目标＋截断 | 50.21% | 0.00% | 0.00% | 98.65% |
| GRPO 递进课程 | 48.12% | 0.10% | 0.00% | 95.21% |
| 同题监督 | 94.69% | 83.75% | 63.96% | 100.00% |

前两行各为一个固定检查点，其余行取五个训练种子的均值。同题监督有额外专家答案。在过程计数组中，模型一次输出整条计划时四物体成功 0/960 次，改为逐件求解后成功 945/960 次。两者输出上限同为 28 个词元，分解需要多次输入和程序提供的目标边界。该收益不能全部归于 GRPO。每个种子重复使用相同的 192 道题。

下载后直接打开 `extension/compare.html`，默认任务可以对照第 13 步的取球失败。按下面的命令在 CPU 上复核补充实验。

```bash
python -m unittest -v
python -m extension.audit
python -m extension.evidence
python -m extension.viewer
```

## 第一轮实验

[初始报告](GRPO_report.pdf) · [汇总结果](results/summary.csv) · [分种子结果](results/per_seed.csv)

以下说明对应第一轮实验。补充实验使用独立测试集、不同的训练轮数和生成上限，两个阶段的成功率不直接相减。

每个难度使用 384 条留出任务，GRPO 报告三个随机种子的平均完整成功率。三种奖励从同一份第 24 步的监督微调权重出发。

| 训练方式 | 单物体 | 双物体 | 三物体 |
| --- | ---: | ---: | ---: |
| 初始 SFT（24 步） | 68.49% | 35.68% | 0.00% |
| GRPO 仅成功奖励 | 100.00% | 77.08% | 0.61% |
| GRPO 过程奖励 | 99.91% | 80.12% | 0.87% |
| GRPO 防重复奖励 | 99.91% | 74.39% | 0.52% |
| 继续 SFT（48 步） | 100.00% | 99.74% | 14.58% |

过程奖励组在短任务上平均成功率为 90.02%，比仅成功奖励高 1.48 个百分点。三个种子中有一次落后。三物体任务在训练时没有出现，三组 GRPO 的平均成功率均低于 1%。继续监督微调使用了额外示范，计算预算与 GRPO 也不同。

## 在 CPU 上复核实验

在本目录内使用 Python 3.10 或更高版本。以下命令只用标准库，重新统计会更新 results 内的派生文件，保留 runs 原始输出。

```bash
python -m unittest -v
python analyze.py
python diagnose.py
python replay.py --level 2 --index 0 --seed 11
python replay.py --level 3 --index 27 --seed 22
```

replay 从已经保存的测试计划里读取同一个任务并解码为中文，编号 0 至 383，level 为 1、2、3，seed 为 11、22、33。展示到首次非法操作为止。错误代码 pick_closed 表示尝试从关闭的箱子取物，already_closed 表示重复关盖，wrong_goal 表示结束时位置不符，timeout 表示达到长度上限且未遇到 END。原始生成序列完整保存在 JSONL 内。

## 数据与表格

- world.py 负责状态转换、示范生成、奖励计算与数据划分。data 下的 s 为四个物品的起始位置，g 为物品编号与目标箱位置的配对。编号从 0 开始，物品依次是苹果、杯子、书、球。箱子依次为 A、B、C、D。
- runs/base_* 是未微调的指令模型，runs/sft_* 为第 24 步，runs/continued_* 为第 48 步。runs/奖励名_种子 下的 config、curve、rollouts、test、long 分别记录超参、逐轮统计、在线动作与奖励、短任务和长任务测试。完成标记叫 done。
- results/summary.csv 汇总各难度成功率。per_seed.csv 保留逐次成功数，paired_id.csv 与 paired_long.csv 给出同一测试任务的胜、负、平和差值。success、legal、progress、cycle 为百分数，length 为首次 END 前的生成动作数。legal 分母为模拟器实际尝试动作，包含首个非法动作，停止后不再计数。progress 为停止时已归位目标的比例。cycle 为涉及状态重访的计划比例。
- results/training.csv 总结训练时间、峰值显存、零方差组百分比、KL 等。curves.csv 中 success、zero、clip 为 0 到 1 的比例。每次训练 48 轮，每轮 8 个不同任务，各采样 8 条计划，做 2 次更新。不同奖励下的 reward 数值量纲不同，不能直接拿均值排名。
- matched_zero.csv 把仅成功策略采样的相同计划重新评分，1 代表整组奖励相同。loops.csv 是手工构造的压力测试。demo_audit.csv、stratified.csv 和 plan_lengths.csv 用于诊断重访、最短动作数和终止长度。examples.json 提供配对案例，errors.csv 汇总首次失败原因。

## 从头复现

从仓库根目录执行以下命令，在新的 rerun 目录中复现，避免覆盖原始结果或触发跳过已完成实验的逻辑。使用带 CUDA 的 Linux 和 Python 3.10，模型来自 ModelScope 的 Qwen/Qwen2.5-0.5B-Instruct，下载脚本验证原始 SHA-256，约需 1 GB。仓库提供完整评测和在线采样记录。基础模型与 LoRA 权重可通过以下命令下载和训练。依赖清单见 requirements.txt 和 env.txt。

```bash
mkdir rerun
cp *.py requirements.txt manifest.json rerun/
cd rerun
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py
python world.py
python -m unittest -v
python -u policy.py > sft.log 2>&1
python -u grpo.py > grpo.log 2>&1
python analyze.py
python diagnose.py
```

先确认监督训练产生 warm24.pt 和 warm48.pt，chosen.json 记录选定步数。grpo.py 默认执行所有种子和奖励，跳过已有 done 的组合，未完成的组合会从共同起点重跑。固定种子有助于比较，GPU 浮点计算不保证跨环境逐位一致。另起实验若更换超参，务必用独立输出目录。report.py 为本次实测报告排版脚本，使用 ReportLab 4.4.9 和 Windows 微软雅黑，其他系统可通过 PLAN_FONT_REGULAR 和 PLAN_FONT_HEAVY 指向中文 TrueType 字体。部分叙述对应本次实测，更改实验后需要同步审阅文稿。

## 使用重训的适配器

下列示例在完成上述训练后从 rerun 目录执行。批量大小可能影响 BF16 舍入，复核整套结果可用 --all。

~~~bash
python demo.py --adapter runs/warm48.pt --split long --index 0
python demo.py --adapter runs/process_11/adapter.pt --split test --all
~~~

## 资料与责任说明

- [Qwen2.5 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [LoRA 原论文](https://arxiv.org/abs/2106.09685)
- [DeepSeekMath 中的 GRPO](https://arxiv.org/abs/2402.03300)

本实验自写了精简版 PyTorch LoRA 和 GRPO 训练循环，未使用 TRL。仅在 17 个动作词元上重新归一化，24 层 Q/V/O 投影 rank 16、alpha 32。每次在线采样后采用 teacher forcing 重算旧策略的对数概率。只计至第一个 END，非法动作之后、END 之前的已生成部分仍参与训练。优化器采用 AdamW 默认权重衰减 0.01。GRPO 仅重跑强化学习阶段，未跨监督种子验证。

项目使用 OpenAI Codex 辅助完成实验设计、代码编写、训练、验证及报告撰写。详见报告末页。
