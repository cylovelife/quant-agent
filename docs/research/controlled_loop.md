# 构造数据受控研究入口

`run.py --research-loop REQUEST_JSON` 接通长期权重研究的验证选型、候选锁定、一次隔离测试和账户评估。首版仅支持 `synthetic_long_weights_v1`；不读取行情缓存，不调用前瞻试验登记、推进或参数更新。

## 四轮审核与 RSI 的关系

这四轮实现了 [RSI 设计](../design_selfloop_v1.md) 中可用构造数据验证的研究流程。反馈由验证阶段生成，供研究者决定是否提出下一份独立假设。系统不会根据测试结果回头选型。

| 环节 | 已验证的行为 | 证据边界 |
|---|---|---|
| 输入与时点 | 登记时冻结验证文件、测试文件摘要与日期。验证和测试分别校验实际读取的字节。逐日全池检查主板标的、原始价格、前收因子、开盘事实的来源及可见时间 | 只接收构造的 `raw` 数据和预先给出的五项因子。快照中成交量、成交额为占位值，不能证明真实流动性或财务披露时间 |
| 因子与行为 | 第一、二轮沿评分、排名、目标、委托、成交、持仓、净资产定位首个差异。缺失因子在评分前拒绝 | 候选间可能同仓同收益。没有新估计的 IC、ICIR、显著性或因子准入结论 |
| 指标与归因 | 第三轮对照固定百股与同入场预算。第四轮只降低一次卖出容量，分别核算偏离日、首次恢复、再次偏离、现金及净资产差 | 同预算不保证同风险。恢复持仓后仍可能有资金差，费用已计入净资产，不能再扣一次 |
| 反馈与停止 | `scientific_decision` 先检查覆盖，再检查固定百股账户的扣费后净利和相对 default 的差额。没有合格候选就停止。有合格候选仍须显式锁定，再从空仓开始一次测试 | 四份摘要只解释验证结果。测试不能改变赢家，重放不增加样本，不更新生产权重、因子池或前瞻账户 |

因此可以检查受控选型与执行敏感性。真实历史研究仍需另行冻结时点数据、存续标的池、日历、公司行动、成本与标签边界，做跨窗口和样本外检验。此处不据构造收益启动自动调参。

## 运行与证据

在项目根目录使用项目 Python 环境：

```bash
python tests/offline_research_loop.py --output reports/research-loop-demo
python tests/offline_research_loop.py --output reports/research-sizing-demo --target-notional 5000.00
python -m pytest -q tests/test_research_sizing.py tests/test_research_sizing_execution.py
python -m pytest -q tests/test_research_input_contract.py tests/test_research_command_isolation.py tests/test_research_reservations.py tests/test_research_perturbation.py
python -m pytest -q tests/test_research_trace.py tests/test_research_insufficient_data.py tests/test_research_behavior.py tests/test_research_decision.py tests/test_research_loop.py tests/test_research_loop_gates.py tests/test_research_experiments.py tests/test_temporal_validation.py
```

输出目录必须不存在。示例生成两份构造阶段文件、manifest、独立实验库、五个阶段请求和回执、summary.json。它走真正 CLI 和子进程账户评估；临时账户账本自动清理，逐笔订单、每日现金/持仓/估值及费用保留在实验结果中。

请求格式：

```json
{"operation":"register","registry":"registry.db","manifest":"fixture/manifest.json"}
```

后续将 `manifest` 换成 `experiment_id`，依次执行 `validate`、`lock`、`test`；`status` 只读。路径相对请求文件，manifest 内路径相对 manifest 文件。CLI 执行失败退出码为 2，包括回读已失败测试；科学判定停止为正常完成（退出码 0），调用方必须检查 `research_state`，不能仅凭退出码推进。`status` 返回结果中的 JSON 字段供审计，不触发执行。

## 一次卖出失败后的持仓与资金（第四轮，2026-12-29）

**一次卖单未成交后，持仓可以恢复，资金差也可能保留下来。** 构造验证只把 `quality_first` 在 08-05 卖出 600001 时的开盘容量从 10000 股降到 0 股。两本账在 08-04 收盘已有相同持仓与换仓计划。正常组卖出并买入 600002，扰动组卖单因 `opening_capacity_insufficient` 未成交，仍持有 600001，买单因 `position_not_closed` 未提交。后续每次开盘仍由前一收盘信号和各自的实际持仓决定，不补成交、不自动延续旧单。

### 复现

在项目根目录用独立的新输出目录运行。示例脚本只用新建的构造数据，在登记前移走构造测试文件，依次调用公开 CLI 的 `register → validate → validate → status`，每个实验共 3 次候选验证、0 次测试、无锁定。查看 `summary.json` 和 `validate-receipt.json`。

~~~bash
python tests/offline_research_perturbation.py --output reports/sell-reversal
python tests/offline_research_perturbation.py --output reports/sell-multi --scenario multi --target-notional 5000.00
python tests/offline_research_perturbation.py --output reports/sell-truncated --scenario truncated
python -m pytest -q tests/test_research_perturbation.py
~~~

不传 `--target-notional` 时扰动固定 100 股方案。传入金额时扰动第三轮预算组，和同金额、同信号的正常预算账户比较。各场景把共同的因子、价格、日历和本金预先写入构造输入，同一对账户间只有一次容量变化。下表的差额均为**扰动组减正常组**，单位为元。除 `relapse` 的本金为 1100 元外，均为 10000 元。偏离日数只计算首次连续偏离。

| 场景 | 方案 | 偏离日数 | 首次恢复 | 期末现金差 | 期末净资产差 | 解释 |
|---|---|---:|---|---:|---:|---|
| `reversal` | 100 股 | 1 | 08-06 | 45.03 | 45.03 | 信号转回原股，扰动组继续持有，正常组换回原股。 |
| `persistent` | 100 股 | 1 | 08-06 | 20.00 | 20.00 | 换仓信号持续，扰动组下一开盘才完成换仓。 |
| `adverse` | 100 股 | 1 | 08-06 | -59.96 | -59.96 | 换仓信号持续，延迟卖出时原股开盘价更低。 |
| `multi` | 5000 元 | 2 | 08-07 | 92.48 | 92.48 | 08-06 都持有 600002，正常组 500 股，扰动组 400 股，次日才同时持有 600001 各 400 股。 |
| `truncated` | 100 股 | 1 | 未恢复 | -27.47 | 12.53 | 观察止于卖出失败当日，期末仍持有不同的股票。 |
| `relapse` | 100 股 | 1 | 08-06 | -1035.98 | 39.02 | 08-07 正常组现金不足，扰动组能买入，累计偏离 2 日。 |

### 冻结一个执行条件

沿用 `synthetic_long_weights_v1` 和 `run.py --research-loop REQUEST_JSON`。下例为 manifest 的新增可选字段，其余字段保持原协议。

~~~json
{
  "execution_perturbation": {
    "version": "sell_capacity_v1",
    "scheme": "quality_first",
    "arm": "fixed_100",
    "execution_date": "2026-08-05",
    "code": "600001",
    "opening_capacity": 0
  }
}
~~~

- 必须预先指定一个候选、一个方案、一个验证交易日和一个代码。`arm` 可选 `fixed_100` 或已登记 `sizing_comparison` 的 `entry_budget`。`opening_capacity` 是替换后的整股数，必须是非负整数，且小于原值。未知原容量或来源类别不明按数据不足拒绝，不能用零补齐。
- 正常组在指定位置须确实有一笔成交的卖单，新容量须小于卖出量。指定买单、原卖单本就失败或新容量仍足以成交，均无法构成该实验，候选尝试失败，不自动改选另一笔。只有实际触发容量不足的未成交单才进入对照。其他交易继续执行完整撮合规则。
- 扰动账户与正常账户共用本次受控验证的阶段文件、排名和时间预算，使用独立临时账本。只有指定候选的验证 worker 多运行一个账户。任一分支缺少必需的成交事实会保留失败尝试，重放不重试。测试 worker 不接收扰动参数。科学判定和锁定仍只依据原固定账户。

### 核对回执

`validate` 的 `perturbation_summary.version=1` 提供以下字段。原始扰动账户位于对应的 `validation[].details.perturbed_account`，与 `accounts[0]` 或 `budget_accounts[0]` 配对。`status / lock / test` 不附加扰动摘要。

- `policy` 和 `event` 给出候选、方案、日期、代码、原容量、变更后容量、卖出股数、失败原因及跳过的买入代码。`trajectory[]` 对齐全部声明交易日，列明日终标的、股数、现金、净资产和持仓是否一致。仅支持境内主板、单持仓，双方均空仓也算持仓一致。相同股数与代码不保证批次、现金或净资产相同。
- `first_deviation_date` 是首次持仓不同的交易日。`deviation_sessions` 含首个偏离日，不含首次恢复日，按交易日历计数。`first_recovery_date` 是之后首次持仓一致的日期。若到 `observed_through` 都没有恢复，`recovery_status=not_recovered`，恢复日为 `null`，日数仅覆盖已观察区间。首次恢复后仍可能再次偏离，另查 `total_deviation_sessions` 和 `end_positions_equal`。
- `reference` 和 `perturbed` 分别给出期末现金、按 raw 收盘估值的净资产与累计费用。`perturbed_minus_reference` 为同名金额之差。期末不强制卖出，不重复扣除费用或滑点。上述差额描述具体构造路径，不外推策略收益或失败概率。
- 比较前核对冻结身份、信号和下单计划，校验事件前请求与成交、实际股数、现金及价格。`original_facts_id` 来自原阶段文件中两组已提交订单对应的开盘事实。将唯一被改动的容量复原后，事实摘要须一致。身份不符拒绝受控结果，仅诊断明细缺失或矛盾时返回 `not_comparable` 和原因，不推断恢复时间。

## 固定 100 股与同资金预算对照（第三轮，2026-12-29）

**验证时可以同时观察两种下单量，筛选、锁定和一次性测试始终使用固定 100 股。** 第一条演示命令保留原行为，第二条为所有验证候选设置相同的开仓名义预算。5000 元仅用于示例，协议没有默认金额。要启用对照，在新登记的 manifest 中显式加入以下字段。

~~~json
"sizing_comparison": {"version": "entry_notional_v1", "target_notional": "5000.00"}
~~~

`target_notional` 是以元为单位、两位小数的正数字符串，不能超过 `initial_cash`，不接受前导零、指数表示、额外字段或未知版本。这个金额随 manifest 冻结。原 `budget` 继续限制候选数、尝试次数和时间。两组在同一次候选验证中运行，使用相同的标的池、交易日、初始现金、raw 价格、开盘事实与成交政策，各用独立临时账本。登记后更改本地 manifest 不会改变已冻结的金额。

### 下单量与成交

每个候选在一个信号日只打一次分。两组使用同一份收盘排名和第一名，各自依据上一日实际持仓制定计划。固定组新建仓买 100 股。预算组新建仓或换股时，按 `floor(目标金额 / (信号日 raw 收盘价 × 每手股数)) × 每手股数` 取整。每手股数来自冻结的主板执行政策。已有同一标的时继续持有，不随价格涨跌补仓或减仓。

- 预算不足一手保留第一名，目标量为 0，不发零股订单，不改买第二名。空仓时记 `unable_to_trade`，原因 `budget_below_lot`。若需换股，仍计划卖出旧仓，仅卖出成功记 `partially_executed`。旧仓卖不掉时保留实际失败原因，不能再买第二只。
- 下一声明交易日开盘，沿用现有撮合检查价格限制、滑点、整单容量、费用和实际现金。不能用开盘信息提前缩量。名义预算决定前收目标数量，成交时的硬约束是账户可用现金。跳空后含费支出可以超过名义预算，现金不足则整单拒绝。未持有时，下一收盘按新信号重新制定计划。
- 例如前收 10.05 元，5000 元只能计划 400 股，目标市值 4020 元。若次日开盘 12.50 元，模拟成交价 12.51 元，成交额 5004 元，费用 5.05 元，含费超预算 9.05 元。同日另一个候选前收 10.00 元可计划 500 股。相同预算无法保证实际投入或风险相同。

### 如何核对回执

验证回执 `validation[].details.accounts[0]` 保留固定组 `result_version=2`。开启对照后，同一尝试另存 `budget_accounts[0]`，版本为 3，含 `sizing_comparison` 和执行 `policy_id`。预算组 `decision_trace.sessions[].decision.sizing` 记录前收 `reference_close`、每手股数 `buy_lot`、目标市值 `target_value` 与 `entry / keep_position / budget_below_lot` 原因。首日无前一信号，仍只观察。

仅开启对照的 `validate` 增加 `sizing_summary.version=1`。按 `candidates[]` 的候选身份查找 `fixed_100` 与 `entry_budget`。下表取自构造演示，8 月 3 日至 6 日，本金 10000 元，名义预算 5000 元，金额均为元。

| 候选 | 固定组期末 | 固定组减现金 | 固定组减同组 default | 预算组期末 | 预算组减现金 | 预算组减同组 default | 预算组减固定组 |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 9978.99 | -21.01 | 0.00 | 9930.96 | -69.04 | 0.00 | -48.03 |
| quality_first | 10018.99 | 18.99 | 40.00 | 10090.96 | 90.96 | 160.00 | 71.97 |
| valuation_first | 9978.99 | -21.01 | 0.00 | 9930.96 | -69.04 | 0.00 | -48.03 |

1. 两组均按日终 raw 市值加现金估值，期末不卖出。`excess_net_assets_vs_cash` 减去零利息现金基准，本例无中途资金流。`excess_net_assets_vs_default` 减去相同数量规则下的 `default` 期末净资产。`budget_minus_fixed` 给出同候选两组的净资产差及费用差。净资产已反映成交价格与费用，不再扣滑点或费用。
2. 每个 `signals[]` 对齐信号日、执行日、目标代码与前收。`target_quantity / target_value` 记录收盘计划，`actual_code / actual_quantity` 记录实际日终持仓，可核对卖出失败后保留的旧仓。另列收盘市值、仓位比例、现金、当日总费用、净资产、开盘动作和原因。`buy_notional` 为买入成交额，`buy_cost` 只含买入成交额和买入费用。`buy_cost_minus_budget` 仅在预算组有买入成交时有值。日级 `budget_minus_fixed` 比较当日收盘净资产和当日费用。
3. 本例 `quality_first` 两组日均收盘仓位约为 7.68% 与 30.59%，费用为 5.01 与 5.04 元。日终仓位仅描述当时持仓，不能替代隔夜或开盘后敞口。净差只供构造数据核算。宽基和风险预算基准留待具备同日历、资金流和分红证据后接入。

### 失败与重放

每个候选只占用一次验证尝试。任一账户所需的开盘事实缺失或整次尝试超时，沿用现有失败门禁，不能退回单组或自动重试。登记身份、账户配对、候选、预算版本或费用政策标识不符时拒绝受控结果。旧登记不自动升级，代码指纹变化需另建登记。

摘要复用已校验的验证快照与回执，核对交易日、排名、前收、计划、提交索引、开盘价、成交容量、逐笔现金与持仓估值，不重新打分或撮合。仅诊断字段缺失或冲突时返回 `status=not_comparable` 和原因，不返回部分候选指标，保留固定组科学判定。`status / lock / test` 不增加对照摘要，测试阶段不执行预算组。无合格候选时仍可查看验证对照，重复回读不增加独立样本。

## 从收盘决策追到次日成交（第二轮，2026-12-29）

先看 `validate-receipt.json` 的 `decision_summary.layers`，再看 `behavior_summary.layers`。两者都与冻结的 `default` 对照。前者按**信号日**定位收盘决策差异，后者按**执行日和估值日**定位实际结果差异。两组日期沿用声明的交易日历，不能自行加一个自然日。

在四日构造示例中，`valuation_first` 改变了分数，排名和交易却始终与 default 相同。下表列出各层 `first_difference_vs_default` 的实际结果。

| 比较层 | 路径数 | quality_first | valuation_first |
|---|---:|---|---|
| 评分 `scores` | 3 | 08-03 | 08-03 |
| 完整排名 `rankings` | 2 | 08-03 | 无差异 |
| 目标 `targets` | 2 | 08-03 | 无差异 |
| 计划订单 `planned_orders` | 2 | 08-03 | 无差异 |
| 实际提交 `submitted_orders` | 2 | 08-04 | 无差异 |
| 执行结果 `execution_results` | 2 | 08-04 | 无差异 |
| 日终持仓 `positions` | 2 | 08-04 | 无差异 |
| 日终净资产 `net_assets` | 2 | 08-05 | 无差异 |

### 逐日记录

固定 100 股账户回执标识为 `result_version=2`。验证账户位于 `validation[].details.accounts[0]`，一次性构造测试的账户位于 `details.selected` 和 `details.default_baseline`。各账户独立保留 `decision_trace`，不跨阶段继承。输入协议仍为 `synthetic_long_weights_v1`。

- `factor_version=synthetic_long_factors_v1` 标识构造五维因子的字段及可见时间约定。`scoring_version=long_weight_score_v1` 标识原有评分规则。`weights` 保留冻结候选的完整权重，实际只使用质量、成长、现金流、资产负债和估值的正权重并归一化，排除 macro。版本名描述计算口径，具体输入和代码身份由原登记与阶段摘要固定。
- `sessions[]` 每个执行日一项。`execution_date` 是开盘处理日，`decision.signal_date` 是前一交易日，`decision.cutoff` 是该日收盘。首日开盘仅观察，`decision=null`。首日收盘的信号在第二项中，末日收盘后没有下一开盘，不追加虚构决策。
- `decision.ranking[]` 保留全池 `market`、`code`、`known_at`、`factors`、实际浮点评分 `score` 和从 1 开始的 `rank`。分数降序，浮点值完全相等时按代码升序。评分路径按证券对齐，保留浮点末位差异。排名路径只比较证券次序。即便排名变化，第一名也可能不变。
- `decision.target` 为第一名和目标 100 股。`decision.planned_orders` 按前一日实际持仓先卖后买，不提前使用次日开盘价、停牌、容量或成交结果。目标已持有时仍保留评分、排名和目标，计划为空。
- `submissions[]` 逐项对应当日计划。`plan_index` 指向当日计划，`order_index` 指向账户全期 `orders`，均从 0 开始。已提交的拒单和未成交单有实际索引，原因查对应订单。跳过的计划使用 `order_index=null` 并填写 `not_submitted_reason`。

下例摘自换仓反例的开盘处理结果。08-04 收盘已计划卖 600001 再买 600002。08-05 原持仓停牌，卖单提交后未成交，实际仍有持仓，因此买单未提交。

```json
{
  "execution_date": "2026-08-05",
  "submissions": [
    {"plan_index": 0, "order_index": 1, "not_submitted_reason": null},
    {"plan_index": 1, "order_index": null, "not_submitted_reason": "position_not_closed"}
  ],
  "action": "unable_to_trade",
  "reason": "suspended"
}
```

| 当日处理结果 | 含义 |
|---|---|
| `observe` | 阶段首日，没有上一个可用信号日。 |
| `hold` | 目标已持有，无需提交订单。 |
| `traded` | 计划订单全部成交。 |
| `unable_to_trade` | 有计划，未成交任何一笔，保留拒单或未成交原因。 |
| `partially_executed` | 多笔计划中仅部分订单成交，例如已卖出但买入容量为零。单张订单仍遵守全部成交或不成交规则。 |

### 数据不足与旧回执

缺少必要因子、因子在截止时点不可见或订单所需开盘容量未知，按 `InsufficientDataError` 拒绝，CLI 退出 2。登记前发现缺项不创建试验。运行中发现缺项则保留失败尝试，回读不重试，测试机会依原规则消耗。已知容量为零会产生已提交的未成交单。数据不足不会被记录为观察、持有或主动空仓，也与科学筛查的 `insufficient_evidence` 分开。

仅 `validate` 生成 `decision_summary.version=1`，不重跑评分或撮合，且不参与科学判定和锁定。旧账户缺少记录、版本不支持或缺必要字段时，新摘要标记 `unknown`。已记录内容与日历、候选权重、共同因子、目标或提交索引冲突时标记 `not_comparable`。两种情况均给出原因，不生成虚假的一致分组。旧记录不补写，原有代码漂移门禁仍生效。只有完整可比的路径才用 `null` 表示全期无差异。

## 验证期交易路径对照（2026-12-29）

查看 `validate-receipt.json` 顶层的 `behavior_summary`，可以定位各候选相对冻结 `default` 首次出现差异的交易日。示例中三个权重方案只产生两条日终持仓路径。8 月 4 日，`quality_first` 买入 100 股 600001，另两组买入 100 股 600002。当天三组净资产均为 9998.99 元，8 月 5 日净资产才首次分歧。

下面摘录构造回执中的两个层次和一个候选。完整回执包含四层以及全部候选，保留经济筛查未通过的方案。

```json
{
  "version": 1,
  "phase": "validation",
  "evidence_kind": "synthetic",
  "status": "comparable",
  "baseline": {
    "scheme": "default",
    "candidate_id": "63cc944d5e0947f72742dcc6d50ce5b5929ef38bd9a3297215b780856328571d"
  },
  "candidate_count": 3,
  "layers": {
    "positions": {
      "distinct_paths": 2,
      "groups": [["default", "valuation_first"], ["quality_first"]],
      "first_difference_vs_default": {"default": null, "quality_first": "2026-08-04", "valuation_first": null}
    },
    "net_assets": {
      "distinct_paths": 2,
      "groups": [["default", "valuation_first"], ["quality_first"]],
      "first_difference_vs_default": {"default": null, "quality_first": "2026-08-05", "valuation_first": null}
    }
  },
  "candidates": [{
    "scheme": "quality_first",
    "candidate_id": "e692e49d0e1d9b380af200a8984bc0d3df02a0c78b7946fbfb7e13538b734870",
    "end_net_assets": "10018.99",
    "excess_net_assets_vs_default": "40.00",
    "mean_close_exposure": "0.07680550",
    "peak_close_exposure": "0.10330383",
    "flat_days": 1,
    "order_counts": {"filled": 1, "unfilled": 0, "rejected": 0},
    "fees": "5.01",
    "slippage_cost": "1.00",
    "turnover_over_initial_cash": "0.1011"
  }]
}
```

每层的 `distinct_paths` 统计全期不同路径数，`groups` 按声明顺序分组，包含单独成组的候选。`first_difference_vs_default` 按候选列出首次差异日，`null` 表示该层全期一致。原始逐笔记录与逐日曲线仍在 `validation[].details.accounts[0]`。

| 层 | 比较口径 |
|---|---|
| `submitted_orders` | 按执行日和同日实际提交顺序比较信号日、市场、证券、方向、请求数量和限价。保留拒单、未成交和无单日，忽略流水号、耗时及重放标志。 |
| `execution_results` | 按相同顺序比较市场、证券、方向、状态、原因、成交数量、价格、成交额、分项费用与滑点。不同限价的请求可能产生相同的拒单结果。 |
| `positions` | 逐日按市场、证券排序后比较总股数，保留空仓日。相同数量不保证现金或可卖批次相同。 |
| `net_assets` | 逐日比较现金加 raw 收盘市值。期末不假设平仓，同终值也可能有不同路径。 |

金额用 `Decimal` 核算，输出以元为单位、保留两位小数。`end_net_assets` 是期末净资产，`excess_net_assets_vs_default` 是该值减去 default 期末净资产。`fees` 与 `slippage_cost` 已通过费用与成交价反映在净资产中，不再扣减。`turnover_over_initial_cash` 为买卖双边成交额之和除以冻结本金。

仓位按每日收盘市值除以当日净资产计算。`mean_close_exposure` 为含首天空仓的全期等权均值，`peak_close_exposure` 为峰值，均为比例，保留八位小数。`flat_days` 统计日终空仓天数。`order_counts` 分开统计成交、未成交和拒单。

### 证据与失败边界

- 仅 `validate` 在全体验证通过受控校验并完成原科学判定后附加摘要。`stopped_no_eligible_candidate` 也可查看。两份对照摘要不写入 worker 结果，不参与排序、平分处理、锁定或测试，不增加尝试。`status`、`lock`、`test` 不附加对照摘要。
- 复用登记快照校验时已读到的验证交易日，逐一核对完整曲线。策略协议与代码由原登记校验，账户须与冻结候选一一对应。来源、身份、计算、代码、数据或预算门禁失败仍按原逻辑拒绝。新源码改变指纹，复现实验需新建登记，不改写旧记录。
- 仅诊断证据缺失或不一致时返回 `status=not_comparable` 和 `reason`，能定位候选时附 `scheme`，不输出部分分组或填零的指标。例如日期缺失或重复为 `calendar_mismatch`，净资产为零为 `nonpositive_net_assets`，缺持仓明细为 `missing_field:positions`。本金、核对状态、执行版本和政策、raw 口径及费用也须一致。原科学裁决保留。
- `behavior_summary` 只描述已提交的请求、执行和账户结果。无订单不能推断主动空仓，需核对该日的 `decision_trace`。重放不增加独立样本，`promotion_allowed=false`、`independent_new_samples=0`、账户 `total_return=null` 继续生效。

## 构造实验科学判定（2026-11-13）

本步在**验证候选准入**处区分计算成功与研究结论，不新增真实数据协议或统计显著性检验。manifest 必须显式携带以下策略；示例的四日仅用于构造场景覆盖，不是独立样本数或真实策略的最低研究长度：

```json
"scientific_policy": {
  "version": "synthetic_economic_v1",
  "min_sessions": 4,
  "min_filled_orders": 1
}
```

策略与候选、数据、代码一起冻结。版本 1 的经济条件固定为扣费后净利润严格大于零，且期末净资产不低于同阶段 default；相同正收益允许通过，平分仍按候选预声明顺序。`min_sessions` 必须为至少 2 的整数，`min_filled_orders` 必须为至少 1 的整数；禁止布尔值、未知字段和未知版本。旧 manifest 缺少策略时直接拒绝，不补默认值、不升级旧登记。

- `insufficient_evidence`：验证日期或实际成交订单数量未满足冻结的覆盖要求。成交次数不等于独立统计样本。
- `rejected`：覆盖充分，但净利润非正或期末净资产低于 default。
- `eligible_for_locked_test`：满足以上构造场景条件，可参与锁定排序；不代表统计确认、真实盈利或生产晋级。

全部验证计算及运行预算必须先通过，再从受控结果逐候选判定。仅合格候选参与排序。若无人合格，`research_state=stopped_no_eligible_candidate`；有证据不足候选时整体结论为 `insufficient_evidence`，否则为 `rejected`。三种判定均输出原因与覆盖、净利润、相对 default 净资产差，`statistical_significance=not_assessed`。

无合格候选时不写候选锁、不调用测试 worker、不创建测试 attempt。重复调用、进程重启以及继续请求 `lock`／`test` 均返回同一停止结论；验证计算记录仍为 `succeeded`，不会为科学拒绝伪造执行故障。`status` 从冻结策略和不可修改的受控验证记录推导结论；不新增可独立编辑的裁决副本，也不重新运行计算。代码／数据漂移或手工结果仍不能取得受控判定。

有合格候选时仍须显式锁定，之后沿用一次性测试机制。此步不改变测试期账户结果的含义，不把最终测试计算成功解释为科学通过；所有结果继续禁止晋级。失败候选、费用、订单与净资产曲线全部保留。

### 本步验证与路由

2026-11-13，实现阶段位于隔离分支 `codex/quant-scientific-decision`，基线 `4cc1b7c`；当时主工程未修改。本次没有使用真实封存数据、行情缓存或前瞻账本。

- TDD 反例：全部候选亏损且验证计算成功时，旧代码因缺少 `scientific_decision` 失败；随后增加正常停止行为。回归同时覆盖平价但扣费后亏损、覆盖不足、阈值边界、登记后修改输入策略无效、无效策略在读阶段文件前被拒、对象重建及 CLI 回读。
- `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_research_decision.py tests/test_research_loop.py tests/test_research_loop_gates.py tests/test_research_experiments.py tests/test_temporal_validation.py tests/test_package_architecture.py`：**68 passed，49.66 秒**。
- `offline_store.py`、`offline_datasources.py`、`offline_long.py`、`offline_ml.py`：四项均通过；运行时将 `QUANT_AGENT_HOME`、`TMPDIR` 指向临时目录。数据源使用既有桩，不采集真实行情。
- 完整成功 CLI 回执：`reports/scientific-decision-20261113/`。选中 `quality_first`，3 次验证和 1 次测试；账户、默认基准与现金净资产分别为 10018.99、9978.99、10000.00，仅构造情景。
- 独立进程停止 CLI 回执：`reports/scientific-stop-20261113/`。平价行情、扣费后全部拒绝；登记前删除构造测试文件，此后 `validate / lock / test / status` 均正常完成，**3 次验证、0 次测试、无候选锁**，测试文件仍不存在。
- 改动 Python 文件 Ruff lint、format check 与 `git diff --check` 通过。回执属于忽略的本地产物，不随源码提交；不代表真实收益、显著性或生产准入。

初始 Anaconda 环境未安装项目包、`akshare` 与 `polars`，曾导致数据源和两个包级检查失败；随后在本 worktree 的 `.venv`（继承现有科学计算依赖）中安装项目及缺项，以上检查复验通过。验证版本：Python 3.11、pytest 8.4.2、numpy 1.26.4、pandas 2.3.3、scikit-learn 1.7.2、akshare 1.19.3、polars 2.1.0；未改全局环境或项目依赖声明。

实现阶段实际采用 Skill：`test-driven-development`、`using-git-worktrees`、`verification-before-completion`；科学判定边界复用已读取的 `statistical-analysis`。规则：项目 `AGENTS.md`、全局 `skills-index.md`、`engineering-workflow.md`、`python/code-style.md`、`python/data-runtime.md`、`agent/llm-app-design.md`、`shared-code-change-safety.md`。已核对受控循环、通用实验登记、CLI、示例与测试调用方；本次不修改通用登记权限、真实研究入口、交易或前瞻策略。实现阶段未执行远程 Git 交付。

### 合并前复验（2026-11-13）

用户授权本地复验通过后合入 `main` 并提交远程。交付阶段新增加载 `git-workflow`、`finishing-a-development-branch`，复核 `verification-before-completion` 及上述 Python、运行时、Agent、共享代码和工程工作流规则。远端为个人 GitHub `cylovelife/quant-agent`，拉取后的 `origin/main` 仍为 `4cc1b7c`，日常主工程干净。

- 上述六个 pytest 文件复跑：**68 passed，50.65 秒**；四项基础离线脚本复跑均退出 0，仍使用临时工作目录。
- 新完整 CLI 回执：`reports/scientific-delivery-pass-20261113/`；选择 `quality_first`，净资产 10018.99，default 为 9978.99，现金基准为 10000.00；3 次验证、1 次测试，禁止晋级。
- 新独立进程停止回执：`reports/scientific-delivery-stop-20261113/`；构造测试文件在登记前删除，全部候选扣费后拒绝；**3 次验证、0 次测试、无候选锁**，后续 `lock/test/status` 正常返回停止，测试文件始终不存在。
- 五个改动 Python 文件 Ruff lint、format check 通过，`git diff --check` 通过。仅使用构造数据，未运行真实行情、封存数据或前瞻账本验证。

回执仅保留在本地隔离工作区，不随源码推送；冻结回执对应登记时的代码身份，提交后不得回写原登记或把重复运行计为新样本。

## 冻结和隔离

- 本金须为正的整分十进制字符串，`open` 与 `close` 也可给整分 JSON 数值。数值型开收盘价按十进制原文校验，超出整分不四舍五入。主板成交政策对两种仓位方案均必需。所有证券的开盘事实均要求非空文本来源及同日 `@preopen` 或 `@open` 时点。
- 登记库及 SQLite 辅助文件与阶段文件分开。读验证文件前、登记写事务中分别核对同库封存。各试验不得重复登记同一测试文件，验证与未消费的测试不得共用路径、现存文件、摘要或交叠时窗。已用于验证的数据不能再作新测试。受控测试完成后可用于后续滚动验证，原登记保持可回读，独立样本数仍为零。
- 通用 `--research-experiment` 可查登记原始记录，禁止向受控登记增补候选、启动或结束尝试、锁定候选，也不能通过另一登记占用其预定尝试 ID。受控 `status` 核对候选锁、尝试身份和受控结果来源。测试尝试开始就占用唯一机会，`test_consumed` 包括未完成、失败和成功三种情况，须结合 `attempts[].outcome` 阅读。
- manifest 固定候选全集及顺序（必须包含 `default`）、验证与测试 SHA-256、日期边界、初始现金、成交政策、科学判定策略及预算。代码与环境继续由现有实验登记冻结。
- 受控协议只允许通过专用登记入口创建；同事务写入不可修改的登记来源标记。通用 `--research-experiment register` 在打开快照前拒绝冒用该协议。执行入口先验证来源，再核对内外协议完整一致；旧版本没有来源标记的记录不会被自动升级为受控证据。
- 候选来自既有 `LONG_SCHEMES`，复用同一个五维评分函数；不纳入 macro，不训练模型、不接受自定义代码。验证先进行上述判定，仅对合格候选按扣费后期末净资产排序，平分按预声明顺序。不能把 IC 排名当账户收益。
- 登记仅校验验证文件，测试文件可以尚不存在；验证快照不含测试行。验证日期必须早于 `test_start`。测试日期必须在冻结测试窗口内。每个阶段至少两日、每天完整同一标的池。
- 每个候选验证经 `run_attempt` 执行。全部受控验证成功且在预算内，并存在合格候选，才允许锁定；手工 `finish` 的结果不能通过。候选和尝试预算分别为候选数、候选数加一，候选锁定后关闭搜索。
- 锁定前拒绝测试，锁定后测试尝试先记入库再读取测试文件。所选候选和预声明 default 共享一次测试预算；没有按测试结果重新选择候选的路径。
- 重复 attempt 回读原结果；测试摘要不符、执行异常或超时均消耗该测试机会。进程中断留下未完成尝试，禁止静默重跑。更换独立数据库不能被宣称为新增独立样本：跨库全局去重尚未实现。
- 验证与测试均检查完整尝试耗时，首调和回读一视同仁。计算完成但整体超预算时保留原始记录，成功门禁拒绝，不通过修改或重新执行旧记录恢复。
- 子进程仅收到当前阶段文件路径/摘要、阶段边界、标的池、候选、资金与政策。阶段读取、摘要核验、解析、校验和计算全部位于同一个限时 worker；临时账户目录位于父进程负责清理的 worker 目录内。它不是操作系统级文件访问沙箱，内部登记能力也不防任意 Python 执行或直接数据库篡改。构造标记是契约，不是外部文件真实性鉴定。

## 账户含义

前一收盘的完整五维分数决定下一声明交易日开盘的目标。每组最多持有一只股票，原方案固定 100 股，验证期可选的预算组按上述规则确定股数。先卖后买，卖出未成交时不增加第二持仓，保留现有 T+1、整手、涨跌停、容量、可用现金、佣金、印花税和滑点规则。未知成交事实导致该尝试失败，拒单和未成交保留在订单证据中。

验证与测试各自从相同本金和空仓开始，阶段首日只观察；不从验证段继承资金、持仓或信号。期末按 raw 收盘价估值，不强制平仓，因此不含假设清仓费用。现金基准净资产等于初始本金。

输出净资产曲线、费用、滑点金额、最大回撤和双边成交额/初始本金。`simulated_account_return` 只是构造情景下的账户变化；既有 `total_return=null`、公司行动覆盖未核实语义不变。所有结果始终 `promotion_allowed=false`、`independent_new_samples=0`。

没有使用未来收益标签选因子，也没有学习训练段，故本入口不新增标签 purge 算法；原带标签研究入口的时点/标签结束日门禁保持原样。本轮不能据此宣称真实收益改善、历史 PIT 完整或已具备前瞻账户准入资格。

## 2026-11-06 首轮本地验证与规则清单

首轮实现位于隔离分支 `codex/quant-research-loop`，基础提交 `1b87ccd4c0a86685219e4944d39c33a25aba7d4c`，当时尚未提交或推送。随后授权的复核与 Git 交付记录见 [controlled_loop_review.md](controlled_loop_review.md)。下面保留首轮检查证据，不代替复核后的最终验证。

- 研究闭环、实验登记与时序回归：`pytest -q tests/test_research_loop.py tests/test_research_experiments.py tests/test_temporal_validation.py`，**34 passed**。包含测试文件不可得时验证正常、失败消费一次测试、手工证据拒绝、数据漂移、超时、全尝试预算、时点隔离、停牌退出及费用对账。
- 前瞻门禁兼容回归：`pytest -q tests/test_paper_experiment.py tests/test_paper_runtime.py`，**28 passed**；全部是临时账本测试，不是前瞻账户推进。
- 四项规定基础检查 `offline_store.py`、`offline_datasources.py`、`offline_long.py`、`offline_ml.py` 均通过。数据源测试首次因新 worktree 缺少空 `state/cache` 目录退出，补建该测试前置目录后通过，未修改数据源业务逻辑。
- `offline_e2e.py --synthetic` 通过，内含 **161 passed** 及构造行情端到端断言。成交与账本回归也已通过。
- 修改文件的 Ruff lint、format check、`git diff --check` 通过。四个新增模块在禁止 socket 连接、全新工作目录下可导入，不创建运行 workspace。
- 首轮扩展的全包导入检查因当时环境缺少 Hull 可选依赖 `polars` 未通过；保留该历史结果。2026-11-06 已按锁定版本补齐并单独复验通过，见 [依赖补齐后的全包导入复验](controlled_loop_review.md#依赖补齐后的全包导入复验)。
- 最终完整 CLI 回执位于 `reports/research-loop-verified/`，回执代码指纹与当前源码一致；3 次验证和 1 次测试均成功且在 30 秒预算内。构造情景选中 `quality_first`，本金 10000.00，期末净资产 10018.99，default 为 9978.99，现金为 10000.00。全部仅为构造数据对账证据。

实际加载的流程 Skill：`writing-plans`、`test-driven-development`（含 testing-anti-patterns）、`using-git-worktrees`、`verification-before-completion`。规则：项目 `AGENTS.md`、全局 `skills-index.md` 路由、`engineering-workflow.md`、`python/code-style.md`、`python/data-runtime.md`、`shared-code-change-safety.md`。本轮不涉及 Git 远程交付、真实行情采集或生产准入，未启动这些流程。
