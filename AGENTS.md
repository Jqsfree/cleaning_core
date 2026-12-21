# Agent 指引

- 跨业务/批次切换时先输出 scope header：`[Business=<ID 或 SHARED> | Subcategory=<> | Batch=<> | Mode=<engineering, records-only 或 read-only verification>]`。
- 本包可独立安装为绝对路径专用可执行文件 `cleaning`，仅作用于显式 `--workspace-root` 指定的独立业务工作区；信任只来自启动环境 `CLEANING_TRUSTED_ROOT`/`CLEANING_TRUSTED_OWNER`，任务参数只能断言。
- 详见 [README.md](README.md)；业务数据与业务专属要求不进本仓库。
