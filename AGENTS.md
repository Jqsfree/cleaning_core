# Agent 指引

- 跨业务/批次切换时先输出 scope header：`[Business=<ID 或 SHARED> | Subcategory=<> | Batch=<> | Mode=<engineering, records-only 或 read-only verification>]`。
- 本包可独立安装为绝对路径专用可执行文件 `cleaning`，仅作用于显式 `--workspace-root` 指定的独立业务工作区；信任只来自启动环境 `CLEANING_TRUSTED_ROOT`/`CLEANING_TRUSTED_OWNER`，任务参数只能断言。
- 本机唯一正式执行入口为 `/Users/muse/code/cleaning-core-env/bin/cleaning`（wheel 非 editable 安装）；`data-cleaning-infra` 仓库内嵌的 `tools/cleaning_core` 只用于兼容，不作为新业务入口。
- 详见 [README.md](README.md)；业务数据与业务专属要求不进本仓库。
