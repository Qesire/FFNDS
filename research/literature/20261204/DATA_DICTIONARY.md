# 数据结构与使用方法

## 结果表的连接键

`RESULT_ROWS.csv`每行对应一条原表结果或一个明确关联的baseline/method臂。`config_id`连接`CONFIGURATIONS.json`的`configs[].id`，`paper_id`为不带版本的arXiv ID，`source_version`、`table`与`source_url`定位本次阅读版本。`literature_id`连接仓库总索引的稳定LID。

`values`、`std`与`row_context`是合法JSON对象；`row_context`保留逐行的exact_plus_sampled、warmup、CI、推导指标标记、baseline和额外硬件条件，必须与config_id一起解释；保留原始指标标签和不同单位，未自动把含义不同的VBench、CLIP或MSE合并。`MEASUREMENTS_LONG.csv`把这些对象展开为每个字段一行，包含数值、文本和未报告状态，便于筛选；同一`result_id`的字段必须作为整体解释。两份表都不是逐视频原始数据，不能用于虚构置信区间或独立样本量。

`pairing_evidence`区分同表配置、同方法跨图表、仅同模型、跨硬件、改变步数、不同质量参照等情形。`same_generation_run_verified=false`表示本次没有证明质量与计时来自同一次生成调用，不否认论文自己的同prompt/seed保真配对；后者另在原配置/quality_reference中说明。

## 缺项与数值类型

- `NR`：原文未报告、未在已读范围找到，或不能可靠绑定到该配置；不解释为零或失败。
- `null`：原表留空、没有对应比较或不适用；结合该表注释区分，通常如Dense-vs-itself保真列没有数值。
- `NA`：明确不适用。
- 布尔标记、标签、采样预算和质量值分别保留；不要对全部数值列直接求均值。
- 由报告耗时计算的speedup应保留`derived_metrics`标记；来源细节在相应逐篇JSON中。舍入后的绝对时间之比可与作者报告倍数略有不同。

## 原表与逐篇记录

`trainable_papers.json`包含11篇的机制、claims、30组质量/速度关联和指标定义；`raw_tables/trainable/*.json`保存完整抽取的数值表容器。每个单元格保留`rowspan/colspan`，父表可能包含子表，不能将容器数当实验数。

`systems_papers.json`包含5篇的协议、21张结构化表、141行数据。某论文的总协议可能含多种模型和设备；`Table6-4step`等附表必须使用自己的条件，不能把全局50步主配置套过去。

`compensation_papers.json`包含9篇的身份、88项指标定义与标准，`data_files`指向每篇的配置/结果/claim分片。DecoupAttn分片另含作者固定提交的原始Table1/2数据和官方配置文本。共351条整理结果，包含baseline与消融；综述没有自有性能结果。

`METRIC_REGISTRY.csv`按论文保存指标名、方向、单位、定义与阈值；`STANDARDS.json`保存比较与统计规则；VBench的固定代码实现和聚合常数在`metric_definitions.json`。同名列的别名尚不构成跨论文可比性的证明。

## 来源与书目

`SOURCE_MANIFEST.json`记录来源、版本、阅读范围及可取得的源文本SHA256。DecoupAttn、InstaGen、Token2Tile部分全文通过原PDF镜像读取，身份另核官方元数据；镜像不算第二份独立证据。其他作者代码仅在明确记录的文件/固定提交范围内审阅，未运行的代码不升级为复现。

`references.bib`共有31条，包含25项重点文献与6项支持文献；均用arXiv对象避免混合预印本作者名单与正式会议版本。`year`是首发年份，`note`记录会议年份或已知作者接收声明的证据级别。SageAttention支持表固定在v6，未冒称v9；少数只核摘要的支持文献不计入25项全文/方法核读范围。

`ATTACHMENT_SOURCE.md`保存用户输入原字节；`INPUT_MANIFEST.json`保存其哈希。`ATTACHMENT_NUMERIC_CLAIMS.csv`保留106个含数字原文行，不是106个独立实验主张。`INDEX_RECORDS_BEFORE_AUDIT.json`保存升级前的6个既有索引记录，其他历史审计保留原样。
