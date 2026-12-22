# cleaning-core

独立可安装的数据清洗核心库与 `cleaning` 命令。CLI 发行版要求 Python 3.11+；库级原语尽量保持 3.9 兼容。基础依赖：`numpy`、`pandas`、`pyarrow`（流式执行按 chunk 落 Parquet spool，CSV 路径同样需要）、`pyyaml`；`llm` extra 提供 `requests`（真实 openai_compatible 传输）。

## 能力

- `common/`：原子写入与不覆盖发布、SHA-256 身份、显式输入校验、文本组合。
- `data_io/`：严格 CSV/Parquet 读取（精确字符串 ID，无类型推断，数字 Parquet ID 列拒绝）、schema 校验、profiling、有界批次、精确引用解析、交付版本身份校验、标签计数与总体绑定校验（原始计数与身份验证结果分开）。
- `pipeline/`：规则表达式与预过滤、精确 ID 去重（`(id, category)` 归属无损保留并发布 `<result>-memberships.csv`）、多源合并（来源与品类归属向前携带、冲突报告）、文本质检传输层与持久逐行 checkpoint（抽样按显式 seed 与稳定全局行身份一次选定，与 chunk 大小无关；自定义标签类不必映射 T/F/U）、评估计数。
- `sampling.py`：确定性分层抽样，总体/筛选/选中 ID 绑定进计划。
- `workspace.py`：单一业务根路径校验器（异根、越权、穿越、symlink 逃逸、硬链外来输入、输出别名），并支持进程级可信绑定（`bind_trusted_context`，root + owner 成对绑定，任务提供的值只能断言、不能替换）。
- **中间结果接续**：已完成 run 的登记输出（`workbench/runs/<run_id>/` 下、记录在 `.state/manifest.json` 的 artifact）可直接作为后续任务的 `--input`、`--pool`、merge `--source`、dedup `--reference`，无需复制回 `data/`。接续时自动校验：文件属于本工作区、manifest 的 owner 存在且等于可信 owner（同业务归属）、所属 run 状态为 completed、文件 sha256 与 run 记录一致；被改动、未完成、未登记或属主不符的文件一律拒绝。接续 run 的 manifest 在 input 身份中记录 `source_run`（来源 run_id 与其 manifest 摘要），来源可追溯。
- **归属传播**：dedup 声明 `--category-column` 且输入是带登记归属表（manifest 中注册的 memberships artifact）的中间结果时，上游归属按保留 ID 传播，去重永不静默丢失归属；登记归属表缺失或被改在 plan 阶段即报不可执行，写入前拒绝。merge 对中间结果源自动绑定其登记归属表（以 manifest 登记为准，绝不猜兄弟文件），登记表不可用时明确报错。
- **merge 输出身份**：merge 的输出组（主文件、可选归属表、`<stem>.identity.json` 身份记录）一起发布；身份记录含 owner、输出摘要、归属摘要与来源身份。已登记 merge 输出可被 `sample`、`label-check` 与后续 run 直接复用，未登记 workbench 文件仍被拒。
- **可信启动上下文**：安装版 CLI 在进程启动时从环境变量 `CLEANING_TRUSTED_ROOT` 与 `CLEANING_TRUSTED_OWNER` 读取唯一的受信 root/owner 对（由可信启动器设置）；`--workspace-root` 与 `--owner` 任务参数只是对该对的断言，缺失或冲突的上下文在任何读写前被拒绝。库级 `Workspace` 在存在受信绑定时同样强制该对。
- `cli.py`：`cleaning run --plan/--validate/--resume`、`plan`、`status`、`profile`、`merge`、`sample`、`label-check`。所有命令启动即绑定 `--workspace-root` 为可信根；`run`/`plan`/`profile` 必须显式 `--stages`（无隐式 copy）；`sample` 的 `--confidence/--margin/--seed` 必填；被拒绝的命令不改动工作区。

## 业务工作区布局（磁盘组织约定）

业务数据不进入本仓库；每个业务一个独立工作区，推荐组织为 `business/<业务名称>/`，区内四个区域：

```text
business/<业务名称>/
├── data/        原始入库（不可覆盖，保留来源与文件身份）
├── assets/      规则、提示词、方法
├── workbench/   清洗过程、run 输出、样本、标注
└── delivery/    冻结交付
```

`--workspace-root` 指向该业务工作区根；`Workspace` 只强制四个区域与单一可信绑定，不强制 `business/` 父目录。merge 的结果 JSON 记录每个来源文件的路径、sha256 与行数（入库身份）；抽样计划记录池与样本的 sha256。

## 快速启动（全新进程）

安装版 CLI 的信任来自进程环境，不来自任务参数：由可信启动器在启动前设置 `CLEANING_TRUSTED_ROOT` 与 `CLEANING_TRUSTED_OWNER`（指向该业务工作区根与归属），随后 `--workspace-root` / `--owner` 只是对该对的断言。本机唯一正式执行入口为 `/Users/muse/code/cleaning-core-env/bin/cleaning`（wheel 非 editable 安装到专用环境）；`data-cleaning-infra` 仓库内嵌的 `tools/cleaning_core` 只用于兼容，不作为新业务入口。命令一律用 wheel 安装产物的绝对路径可执行文件，不回落 PATH 或源码导入；`profile` 与 `run`/`plan` 一样必须显式 `--stages`。例如：

```bash
CLEANING_TRUSTED_ROOT=/abs/business/<业务名称> CLEANING_TRUSTED_OWNER=<业务名称> \
  /Users/muse/code/cleaning-core-env/bin/cleaning profile --workspace-root /abs/business/<业务名称> \
  --owner <业务名称> --run-id p1 --input data/pool.csv --id-column video_id \
  --stages copy
```

每个成功 JSON 输出含生效的 `"owner"`；上下文缺失或与断言冲突、以及解析后的任务拒绝（保留的 `workbench/runs/` 目标、无效 ledger 等）都以同一 JSON envelope 报错（区分 `trusted_owner` 与 `requested_owner`）并退出 1，不改动工作区。

## 多品类批量清洗（`batch`，一个业务）

一条已安装命令处理同一业务的显式多品类绑定清单：`--items -` 从 stdin 逐行读 JSON（每品类一个对象），路由在可能破坏归属上下文的去重之前完成，聚合输出按品类与业务全局去重的精确计数。

```bash
CLEANING_TRUSTED_ROOT=/abs/business/<业务名称> CLEANING_TRUSTED_OWNER=<业务名称> \
  /Users/muse/code/cleaning-core-env/bin/cleaning batch --workspace-root /abs/business/<业务名称> \
  --owner <业务名称> --batch-id b1 --id-column video_id \
  --stages prefilter dedup --dedup-keep first --jobs 2 --chunk-size 10000 \
  --on-error stop --items - <<'JSON'
{"category":"A","sources":[{"path":"data/a.csv","version":"v1","select":"all"}],"references":[],"rule_file":"assets/a.yaml"}
{"category":"B","sources":[{"path":"data/shared.csv","version":"v1","select":{"field":"cat","value":"B"}}],"references":[]}
JSON
```

- select：`"all"`（整文件）、`{"field","value"}`（显式字段/值）、`{"ledger_column","ledger_category"}`（从该源已验证的注册归属 ledger 恢复，绝不用获胜行的品类当作唯一归属）。品类内同一源重复声明、同一引用重复声明均被拒绝。`--plan` 与执行对路由歧义的判定一致：未命中任何声明的行，计划即报 blocker 拒绝执行；显式 `--unrouted exclude` 才排除并计数。
- 共享文件一次扫描按声明分发到各品类（每品类与声明源顺序各成临时分区，按声明序拼接，first-winner 与声明顺序无关）；品类内跨文件/跨块去重；同一 ID 在每个存活品类各计一次，业务全局去重单列。`_batch_category` 列是随行记录的路由品类（技术列，出现在输出中）。ledger 选出的品类上，规则文件对 ledger 品类字段的谓词按所选成员关系求值，不按获胜元数据行；原始元数据另行保留。每个源身份每遍只验证/读取一次（校验、头部、哈希、ledger 索引在品类间共享），Parquet 按行组流式读取，去重聚合用 scratch 内 sqlite 磁盘计数；成员归属查找同样用共享磁盘索引（sqlite）而不是整群体的内存集合。Parquet 源以 Parquet 分区暂存，null 与空串保持区分、原生字段类型在路由与规则求值中保留（最终导出仍为文档约定的 CSV）。同时打开的分区写入器数量与品类数无关（有上限，超出即关闭最久未用者，顺序不变，空分区仍合法）。
- 状态：`--plan`/`--status` 只读，不创建任何目录或文件；结构非法的声明零启动，被拒计划不留任何任务状态。计划验证通过后、派发第一个子任务前，原子发布 `workbench/batches/<safe-batch-id>/batch.json`（不可变身份 + 各子任务处置 + 输出引用），并随每个子任务落定原子更新；硬退出后 `--status` 可见部分状态，`--resume` 以验证过的子任务 manifest 对账：复用已完成子任务（字节与 mtime 不变）、仅续跑兼容的中断子任务、未启动的正常启动；损坏状态从不像不存在。排他锁锚定在受信工作区的批次状态目录（`workbench/batches/<safe-batch-id>/.batch.lock`）：每个受信工作区与批次一把锁，不随 HOME、TMPDIR 或 `CLEANING_BATCH_SCRATCH_ROOT` 变化，绝不在一次性 scratch 之内，也不在持锁期间被删除；贯穿状态读取、重复拒绝、恢复、路由、调度、再验证、发布与清理（清理也在锁内，只删除本批次创建的文件，未知文件保持字节不变）。临时 scratch 仍在树外且与 TMPDIR 无关（`$CLEANING_BATCH_SCRATCH_ROOT` 或 `~/.cache/cleaning-batch-<键>`，键随 batch-id 与工作区稳定）；两个不同临时目录的并发启动与同一临时目录行为一致，先到者胜。发布成功前（以及子任务落定后）在锁内以与缓存无关的全新证据再验证原始输入、引用、规则、producer/ledger 身份与布局授权：任何漂移都以非零结束，不发布完成态、不覆盖已完成工作、不把旧输出重绑到新字节。身份覆盖 owner、布局授权、代码身份、有序输入、源版本与哈希、选择器、生效规则、引用与 ledger 身份及显式选项：引用或规则被就地修改后 resume 拒绝且零写入；完成态 resume 为已验证 no-op，原样返回记录的计数与排除；未验证的产物从不计数。blocked/failed/partial 使 `cleaning batch` 以 ok=false JSON 与非零退出码结束。
- 嵌套布局（`<子类目>/data|assets/`）只接受受信启动上下文 `CLEANING_TRUSTED_BATCH_CHILDREN` 列出、且 `--allow-nested-child` 逐项声明的子目录（flag 只能收窄授权，不能放宽）；拒绝未列出子目录、混合归属、父级逃逸与链接。scratch 输入访问只由 batch 启动器授予该批次自身验证过的分区，任务参数或用户配置不能授予嵌套或 scratch 读取。batch 写入只在受信业务 workbench 内。
- 限制：V1 仅支持 copy/prefilter/dedup（无隐式文本质检/抽样/交付）；规则文件按品类逐项声明（未声明的品类不做预过滤）；不产生永久合并池；Parquet 按行组流式路由（不整文件入内存），非字符串或空 ID 在写盘前拒绝。该命令禁用时，既有单任务命令与产物无需迁移即可继续使用。

## 暂缓（deferred）

模型适配器、历史业务 prompt/config 资产、交付发布（`publish_versioned_delivery`）、SQL 字符串 where 过滤、嵌入向选样（`farthest_points`）、duckdb 交付 ID 物化、财务预算控制（按设计移除）。

## 开发

```bash
python -B -m pytest -q -p no:cacheprovider
```

构建 wheel 用 `uv build --wheel --out-dir <私有目录> .`，在源码 checkout 内不保留构建产物；安装测试见 `tests/test_installed_cli.py`（干净 venv 只装 wheel 及其声明依赖，不降级为 no-deps 冒烟）。
