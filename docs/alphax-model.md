# alphax-model

领域模型。alphax-core 回答“数怎么存、怎么比”，这个 crate 回答“撮合用到的这些数**是什么**”：一笔订单可以怎样描述、一次撮合可能有哪些结果、向量化引擎读的行情面板长什么样。它没有任何算法，只有类型；但枚举的**判别值**被写进记录数组，是磁盘格式的一部分。品种标识、K 线规格和价格的存储格式归数据提供方 Jarvis，这里一个都不定义。

> **核心特性与指标：**
> - **28 个 repr(i8) 枚举**：判别值由测试固定：它们以整数写进订单记录和日志，被 Python 层和差分测试读回
> - **8 个 crate 直接依赖**：exec、sim、records、analysis、data、expr、py 和门面 alphax；向量化热路径只用到枚举和 OhlcvPanel
> - **两类类型**：撮合枚举（订单选项与结果）；行情面板（OhlcvPanel）

<a id="concept"></a>

## 从第一性原理看：领域模型该放什么

先不看代码。一个回测引擎的结果要在各层之间、在 Rust 和 Python 之间、在内存和磁盘之间读回，哪些概念必须有唯一、稳定的定义？

### 1. 订单的“语法”必须是有限集合

“买多少”可以是单位数、金额、可用现金的百分比，或者是目标仓位；同一根 K 线上进场和出场同时触发怎么办；止损按哪个价格挂、触发后按哪个价格成交…… 这些都不是数值，而是**选项**。把它们写成字符串，每根 K 线每一列都要比较一次字符串；写成布尔组合，非法组合无处不在。正确的形状是**枚举**， 而且因为结果要写进数组、跨语言读回，枚举必须有**固定的整数判别值**。

### 2. “没成交”要说清楚为什么

一次扫描跑了 5,000 列，其中 300 列一笔都没交易——用户第一个问题就是“为什么”。所以结果不能只有“成交 / 没成交”，还要有**原因码**： 价格是 NaN、钱不够、数量低于最小值、手续费都付不起……每一种原因单独一个值，才能按原因统计。

### 3. 标识和价格不归引擎

品种叫什么、K 线按什么规格聚合、价格用什么精度存，是数据的事实，不是撮合的选项。这些定义放在数据提供方 Jarvis（`jarvis.models.InstrumentId`、`BarSpecification`、decimal 价格的 `BAR_SCHEMA`），回测引擎只接收它读出的数组：如果两边各定义一套，就得不停地互相转换，还会悄悄出现不一致。模拟为了速度全用 `f64`，靠 alphax-core 的容差层兜住误差。

### 4. 行情只要一种形状

向量化引擎一次扫完一列：需要**结构体数组**，open、high、low、close 各自一块列主序缓冲区。一次只处理一根 K 线的代码属于数据层和实盘层，不在这个 crate 里。

#### 示意 / 说明：两组概念都在模拟路径上被用到

```mermaid
flowchart TD
    subgraph VectorizedPath["在模拟路径上被使用"]
        E["enums.rs: 28 个 repr(i8) 撮合枚举<br/>SizeType · Direction · OrderStatus · StatusInfo · ConflictMode 等"]
        Panel["bar.rs: OhlcvPanel (SoA，向量化层用)"]
    end
    Jarvis["Jarvis: InstrumentId · BarSpecification · K 线表"] -.Python 读成面板.-> Panel
```

*说明：*

Python 层的 `alphax.data.load_bars` 把 Jarvis 的 K 线表读成 F 序的 `[T × S]` 数组，见 [架构 · 数据](architecture.md#data)。

### 如果从零实现，按这个顺序

1.  **先列出撮合的全部选项，写成固定判别值的枚举。**`#[repr(i8)]` + 显式 `= n`，再写一个测试断言判别值——改一个数就是改磁盘格式。
2.  **结果与原因分开。**`OrderStatus` 只有三种（成交 / 忽略 / 拒绝），原因另放在 `StatusInfo`；记录里存整数，再提供“整数 → 枚举 → 文字”的回路。
3.  **标识和钱交给数据提供方。**引擎只认数组；品种与 K 线规格用数据层的类型，不在引擎里再定义一套。
4.  **行情只给结构体数组。**向量化层用 `OhlcvPanel`，五个字段各一块列主序缓冲区。

<a id="graph"></a>

## 依赖图

左边的上游是 alphax-core——但只是 Cargo.toml 里的声明：`src/` 里一行 `use alphax_core` 都没有（虚线）。中间是两个模块，右边是直接 `use alphax_model::…` 的 crate（只统计 `src/`）。点任一节点，只保留相关的线。

#### 示意 / 说明：线的颜色 = 被用到的模块

```mermaid
flowchart TD
    subgraph Current["当前 crate"]
        THIS["<b>alphax-model</b> (L1)<br/>撮合枚举、OhlcvPanel"]:::current
    end
    end
    subgraph Upstream["直接依赖的底层 crate"]
        alphax_core["alphax-core (L0)"]:::up
        THIS --> alphax_core
    end
    subgraph Downstream["被以下上层 crate 依赖"]
        alphax_exec["alphax-exec (L2)"]:::down
        alphax_exec --> THIS
        alphax_expr["alphax-expr (L2)"]:::down
        alphax_expr --> THIS
        alphax_records["alphax-records (L3)"]:::down
        alphax_records --> THIS
        alphax_sim["alphax-sim (L4)"]:::down
        alphax_sim --> THIS
        alphax_analysis["alphax-analysis (L5)"]:::down
        alphax_analysis --> THIS
        alphax["alphax (L6)"]:::down
        alphax --> THIS
        alphax_py["alphax-py (L6)"]:::down
        alphax_py --> THIS
    end
    classDef current fill:#2b3a4a,stroke:#5ea0ff,stroke-width:2px,color:#fff;
    classDef up fill:#222,stroke:#3a7afe,stroke-width:1px,color:#ddd;
    classDef down fill:#222,stroke:#e07a3d,stroke-width:1px,color:#ddd;
```

*说明：*

来源：各 crate 的 Cargo.toml 与 `src/` 中的 `use alphax_model::…`。alphax-signals、alphax-generic、alphax-indicators 不依赖它。

<a id="enums"></a>

## 28 个枚举，按它们在流水线里的位置

所有枚举都是 `#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)] #[repr(i8)]`，判别值从 0 起显式写出。 选一组，再点一个枚举，看它的变体、判别值和谁在读它。

#### 示意 / 说明：enums.rs 浏览器

*说明：*

### SizeType 是一条级联

alphax-exec 按固定顺序把 Percent、TargetPercent、TargetValue、Value、TargetAmount 逐级改写，直到只剩 `Amount`。ValuePercent 和三种 \*100 写法（6–9）在级联之前由一个冷函数改写成前面的类型。枚举本身只定义“数量怎么读”，换算在内核里。

### Rejected 不是 Err

`OrderStatus::Rejected` 是返回值里的普通结果，原因在 `StatusInfo`。`Err` 留给 alphax-core 的不变量错误。

### 三种交易视图共用一个 schema

`TradesType` 的三个值只改变成交如何归属到交易：按进场 FIFO、按出场平均、或按仓位聚合。这是实现交易记录时最容易弄错的地方。

<a id="status"></a>

## 拒单原因：从记录里的整数读回来

日志记录里 `res_status_info` 是一列 `i64`：成交的订单没什么要解释，写 `-1`；被忽略或被拒的订单写原因的判别值。 `StatusInfo::from_discriminant` 是回路，`describe` 给出人话。粘一列整数进来试试，再看按原因统计。

#### 示意 / 说明：StatusInfo::from_discriminant + describe，JS 移植

res_status_info（逗号分隔的整数）

| \#  | 值  | from_discriminant | describe() |
|-----|-----|-------------------|------------|

按原因计数（“这次扫描为什么不交易”）

*说明：*

alphax-records 的 `logs.rs` 就是这样把日志里的整数还原成原因的；超出 0..=13 的值（包括 -1）返回 `None`，不会被误读成某个原因。

<a id="bar"></a>

## K 线面板：一列一块

行情只有 K 线一种粒度。向量化层读 `OhlcvPanel`：五个字段各一块 `n_rows × n_cols` 的列主序 `Vec<f64>`（空 Vec 表示没提供）。原因是止损引擎分几趟分别读 open、high、low；数组结构体（AoS）每读一个字段都会把整行拉进缓存。行的时间轴不在这里：Python 层的 `BarPanel.time` 是 Jarvis K 线的收盘时间，只有它不会泄露未来。

<a id="class"></a>

## 类图

#### 示意 / 说明：alphax-model 的行情类型；枚举见上面的浏览器

```mermaid
classDiagram
    class OhlcvPanel {
        +open: Vec~f64~
        +high: Vec~f64~
        +low: Vec~f64~
        +close: Vec~f64~
        +volume: Vec~f64~
        +n_rows: usize
        +n_cols: usize
    }
```

<a id="table"></a>

## 谁依赖它，用来做什么

| crate | 用到的模块 | 用来做什么 |
|-------|------------|------------|

<a id="rules"></a>

## 不能绕开的规则

### 判别值是磁盘格式

枚举以整数写进 `OrderRecords`、日志和 `CashRecords`，被 Python 层和差分测试读回。测试 `discriminants_are_pinned` 固定了其中几个；新增变体只能追加在末尾，不能重排。

### 撮合枚举的语义由黄金输出钉住

每个撮合枚举的变体和含义都被 `tests/fixtures/*.tsv` 里的预期输出覆盖。想“改进”某个模式的语义，等于让这些黄金输出对不上——它们不能为了让改动通过而重新生成。新语义要加新变体（`StatusInfo` 只在末尾追加，例如 `NoCashLeverage`）。

### 不在这里定义标识

`InstrumentId`、`Symbol`、`Venue`、`BarType`、`Bar` 和定点数 `Price` / `Quantity` 已经删除：它们只被 Python 绑定用来读本地文件，现在读数据改由 Jarvis 负责。需要品种或 K 线规格时用 `jarvis.models` 的类型，不要在引擎里再加一套。

## 源文件

<table>
<thead>
<tr>
<th>文件</th>
<th>内容</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="2" class="small">枚举的行号对应 <a href="https://github.com/nivalume/alphax/tree/1d573df0430fa5cd3a2416300603c7147f3c6a13">1d573df</a>；改用 Jarvis 之后的 lib.rs、bar.rs 尚未钉到新 commit。</td>
</tr>
<tr>
<td class="mono">crates/alphax-model/src/lib.rs</td>
<td>crate 说明（标识与价格归 Jarvis）；把 OhlcvPanel 和全部枚举再导出到 crate 根。</td>
</tr>
<tr>
<td class="mono"><a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs">src/enums.rs</a></td>
<td>28 个枚举：SizeType（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L14">:14</a>）、Direction（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L41">:41</a>）、LeverageMode（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L59">:59</a>）、AccountType（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L73">:73</a>）、MarginBasis（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L87">:87</a>）、MarginMode（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L103">:103</a>）… StatusInfo（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L147">:147</a>，from_discriminant <a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L189">:189</a>，describe <a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L212">:212</a>）… OrderType（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L352">:352</a>）、LimitOrderPrice（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L363">:363</a>）、DeltaFormat（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L375">:375</a>）、PendingConflictMode（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L391">:391</a>）、PriceType（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L405">:405</a>）、PriceAreaVioMode（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L417">:417</a>）、StopLadderMode（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L429">:429</a>）、TradeDirection（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L447">:447</a>）… TradesType（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L471">:471</a>）、CashFlowKind（<a href="https://github.com/nivalume/alphax/blob/1d573df0430fa5cd3a2416300603c7147f3c6a13/crates/alphax-model/src/enums.rs#L488">:488</a>）；判别值测试。</td>
</tr>
<tr>
<td class="mono">src/bar.rs</td>
<td>OhlcvPanel（列主序的五个 f64 字段）。</td>
</tr>
</tbody>
</table>
