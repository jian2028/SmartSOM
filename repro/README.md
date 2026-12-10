# 跨机复现检查（repro-k2d6w10s）

目的：在另外两台 Mac 上用与参考批次完全相同的代码和配置重跑一组实验，检查结果是否逐位一致；不一致时，看差异从哪一步开始，以及差异有多大。

实验与参考批次 p5dk2d6w10s 的科学内容相同：小图 `k2-agv6-default`，+SL 臂（`sl`），奖励 tardiness_weight 10，种子 101/102/103，每个种子 2000 回合，每 200 回合验证一次。启动方式和参数与平时的实验相同，都用原生 `smartsom` 命令。

| 目录 | 内容 |
| --- | --- |
| `experiments/v4/repro-k2d6w10s-fixture` | 第 1 层：用随包的参考检查点 `repro/fixture/last.pt`（参考机 seed 101 的 last.pt）评估 30 个设计世界 |
| `experiments/v4/repro-k2d6w10s` | 训练，3 个种子 |
| `experiments/v4/repro-k2d6w10s-tests` | 用你自己训练出的 last.pt 测试 30 个设计世界 |
| `experiments/v4/repro-k2d6w10sx` | 用你自己训练出的 last.pt 在中图 agv8/10/12 上零样本迁移 |
| `repro/collect.py` | 只读：汇总结果，写入 `runs/repro/results/<标签>.json`，并与 `repro/reference/` 中的参考结果对比 |
| `repro/reference/` | 参考结果：`mac-m5.json`（Apple M5 Pro）和 `server.json`（Linux x86 服务器；没有 fixture 一项） |

## 前提

- macOS、Apple silicon，约 10 个以上 CPU 核、16 GB 以上内存，剩余磁盘 10 GB 以上。
- 已安装 `uv`（`curl -LsSf https://astral.sh/uv/install.sh | sh`）和 git。
- 全程接电源，并保持机器不睡眠。下面的长命令都用 `caffeinate -is` 包着，所以合盖或锁屏之外不需要再做设置；但不要合盖。
- 训练期间不要在这个目录里切换分支、提交或修改受版本控制的文件，否则运行会因为源码身份变化而失败。

## 步骤（在仓库根目录依次执行）

```sh
git clone <仓库地址> SmartSOM && cd SmartSOM
git switch experiment/repro-check
uv sync --frozen --extra learning --extra cpu --extra wandb --extra dashboard --extra tuning --extra tensorboard --extra reports --extra gym
```

1. 第 1 层：参考检查点评估（约 5 分钟）

```sh
uv run --no-sync smartsom check experiments/v4/repro-k2d6w10s-fixture
caffeinate -is uv run --no-sync smartsom run experiments/v4/repro-k2d6w10s-fixture --foreground --wandb disabled --evaluation-processes 2 --evaluation-cpus 2 --progress off --max-concurrent 3 --cpus 9 --memory-gib 12 --output-root runs/repro/repro-k2d6w10s-fixture
uv run --no-sync python repro/collect.py <标签>
```

`<标签>` 写机器型号，例如 `m4-mini`、`m2-air`。在 `(a) fixture` 一行里，与 `mac-m5.json` 比，应为 30/30。如果不是 30/30，先把结果文件发回来再继续。

2. 训练（3 个种子并行，约 4–5 小时）

```sh
uv run --no-sync smartsom check experiments/v4/repro-k2d6w10s
caffeinate -is uv run --no-sync smartsom run experiments/v4/repro-k2d6w10s --foreground --wandb disabled --evaluation-processes 2 --evaluation-cpus 2 --progress off --max-concurrent 3 --cpus 9 --memory-gib 16 --output-root runs/repro/repro-k2d6w10s
```

开始几分钟后可以另开一个终端运行 `uv run --no-sync python repro/collect.py <标签>`。seed 101 的 scientific_sha256 必须以 `a61cab6afe31f075` 开头，否则说明输入和参考不同，应停下来联系。机器只有 8 核左右时，可以把 `--max-concurrent 3 --cpus 9` 改成 `--max-concurrent 1 --cpus 3`，三个种子会依次跑，时间约为 3 倍。这个改动不影响科学内容。

3. 测试和迁移（各约 30–40 分钟；必须等训练结束后再跑）

```sh
uv run --no-sync smartsom check experiments/v4/repro-k2d6w10s-tests
caffeinate -is uv run --no-sync smartsom run experiments/v4/repro-k2d6w10s-tests --foreground --wandb disabled --evaluation-processes 2 --evaluation-cpus 2 --progress off --max-concurrent 3 --cpus 9 --memory-gib 12 --output-root runs/repro/repro-k2d6w10s-tests
uv run --no-sync smartsom check experiments/v4/repro-k2d6w10sx
caffeinate -is uv run --no-sync smartsom run experiments/v4/repro-k2d6w10sx --foreground --wandb disabled --evaluation-processes 2 --evaluation-cpus 2 --progress off --max-concurrent 3 --cpus 9 --memory-gib 12 --output-root runs/repro/repro-k2d6w10sx
```

4. 汇总

```sh
uv run --no-sync python repro/collect.py <标签>
```

把 `runs/repro/results/<标签>.json` 和屏幕上打印的对比结果发回来就可以了。这个 JSON 里没有主机名和用户名。

## 查看进度与安全停止

```sh
uv run --no-sync smartsom runs --root runs/repro/repro-k2d6w10s
uv run --no-sync smartsom status <RUN_ID> --root runs/repro/repro-k2d6w10s
uv run --no-sync smartsom stop <RUN_ID> --root runs/repro/repro-k2d6w10s
```

`RUN_ID` 从 `smartsom runs` 的输出里取；它也接受运行目录本身或唯一前缀。在前台运行的终端里按 `q` 或 `Ctrl+C` 会弹出退出菜单，选 `1`（默认）会安全停止并保留结果。不要选 `2`，也不要直接关终端或用 `kill`。停止后，用同一条 `smartsom run ... --output-root ...` 命令加 `--resume-missing` 可以接着跑没完成的种子；已完成的种子不会重跑。

## 怎么读对比结果

- (a) 参考检查点在 30 个世界上的延误是否逐位相同，用来单独检验评估路径。
- (b) 每个种子从第几回合开始训练记录（mean_tardiness、observed_return、decisions、tick）和参考不同；如果全部相同，显示 “identical through N”。
- (c) 各种子以及三种子平均的测试、迁移延误，括号里是没有排空的世界数（`u`）。参考机和服务器本身在第 5–9 回合就已出现差异，所以这一部分只用来比较量级，不要求逐位相同。
