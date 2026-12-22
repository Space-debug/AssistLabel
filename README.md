# AssistLabel

基于 **Depth Anything V3 + SAM3** 的批量自动标注（预标注）流水线工具。

- **深度真值**：Depth Anything V3（默认）/ V2 批量刷 16-bit 深度图（毫米，KITTI 约定）
- **检测 + 实例分割**：SAM3 文本概念提示批量生成框 + polygon/RLE 实例掩码
- **语义分割**：实例掩码写入 COCO（polygon/RLE），`assistlabel viz` 可按类别上色生成 `semantic_viz/`
- **断点续跑**：manifest.jsonl 驱动，中断后重跑自动跳过已完成图像

---

## 1. 安装

```bash
conda create -n assistlabel python=3.12 -y
conda activate assistlabel

# 1) torch 必须走 cu128 专用源（Blackwell 显卡硬要求，PyPI 上的是 CPU 版）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) 其余依赖 + 本工具
pip install -r requirements.txt -e .
# 3) DA3 官方包（不在 PyPI，源码安装）
pip install --no-deps "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3"
# 3b) 可选 PNG 加速后端（imagecodecs：libpng/libspng；不装则自动用 OpenCV）
pip install imagecodecs   # 或 pip install -e ".[png]"

# 4) 环境体检 + 预下载权重（ModelScope 直连）
assistlabel models check
assistlabel models download sam3           # SAM3 ~3.4GB（默认检测引擎）
assistlabel models download da3-metric-L   # DA3 米制深度 ~1.3GB（默认深度引擎）
assistlabel models download da3-mono-L     # 可选：深度融合用 DA3 相对深度 ~1.3GB
```

> 依赖约束以 `pyproject.toml` 为单一事实源：`depth` / `detect` / `da3` / `ms` / `dev`
> extras 与 `requirements.txt` 保持同一组分组。也可以按需安装
> `pip install -e ".[depth,detect,da3]"`（torch 仍需先用上面的 cu128 源安装）。
> 可选 PNG 快速后端：安装 `imagecodecs`（`pip install imagecodecs` 或
> `pip install -e ".[png]"`）并保持 `png_backend: auto` 即可自动启用；未安装时自动
> 回退 OpenCV。`png_backend: opencv` 可强制关闭，环境变量
> `ASSISTLABEL_PNG_BACKEND=opencv|imagecodecs|auto` 可覆盖默认 auto。
>
> numpy 约束已放宽为 `>=1.26,<3`：numpy 1.26 与 2.x 均支持（全量测试及真实
> DA3/SAM3 推理已在 numpy 2.4.6 验证；`depth-anything-3` 元数据仍声明 `numpy<2`，
> 它按上面的 `--no-deps` 方式安装即可正常工作）。

### 1.1 权重下载

权重默认从 **ModelScope**（国内直连）自动下载，HuggingFace 兜底，无需手动干预。
缓存位置：`%USERPROFILE%\.cache\modelscope`（可用 `MODELSCOPE_CACHE` 改）。
文件下载优先走内置直连 Range 下载器：大文件（默认 ≥8MB）最多 4 路并发分块下载并
支持每块重试（`ASSISTLABEL_DOWNLOAD_CONNECTIONS=1..16` 可调，`0` 关闭直连回退官方
SDK）；分块按固定 chunk（默认 16MB）切分并用 `.part.meta` 记录已完成块，失败保留
`.part`+metadata，下次只续传缺失块；中断的单流下载保留 `.part` 并在下次调用用
`Range: bytes=<offset>-` 续传；分块下载校验 Content-Range 总大小与 ETag 一致性，
并从响应头 `X-Checksum-Sha256`/`X-Linked-Etag`/64 位 ETag 自动提取 SHA-256 校验
（也可显式传 `expected_sha256`）；`models download` 显示文件名与已下载字节/MB/百分比
进度；任意网络/鉴权/镜像异常自动回退官方 SDK 下载。缓存查找优先匹配请求的 revision 快照，缺少部分文件的
新快照会从同一仓库其他缓存快照硬链接/复制复用完整文件，避免重复下载。

| 命令 | 说明 |
|---|---|
| `assistlabel models list` | 浏览所有可用模型（含中文说明） |
| `assistlabel models info KEY` | 查看单个模型规格 |
| `assistlabel models download KEY` | 预下载权重（字节进度、单文件多连接 Range 下载） |
| `assistlabel models check` | 环境体检（含已注册权重缓存状态、默认模型离线可用性与缓存路径） |
| `assistlabel models prune [--keep N] [--delete]` | 预览/删除旧缓存快照（默认 dry-run，每仓库保留最新 N 个） |

已收录模型：

| key | 说明 | 许可 |
|---|---|---|
| `sam3` | SAM3 检测+实例分割（默认检测引擎） | Meta 自定义 |
| `da3-metric-L` | DA3 米制深度 0.35B（**推荐默认**） | Apache-2.0 |
| `da3-mono-L` | DA3 相对深度 0.35B | Apache-2.0 |
| `da2-metric-indoor-L/B` | DA2 室内米制深度 | Apache-2.0 |
| `da2-metric-outdoor-L/B` | DA2 室外米制深度 | Apache-2.0 |
| `da2-relative-L` | DA2 相对深度 | Apache-2.0 |

---

## 2. 快速上手

### 2.1 完整标注工作流

```bash
# 1) 生成配置（默认 da3-metric-L 深度 + sam3 检测）
assistlabel init --dir mydata

# 2) 编辑 mydata/run.yaml 的 detect.classes：数据集类别 -> SAM3 提示词
#    classes:
#      car: "car"
#      pedestrian: "pedestrian walking on the road"

# 3) 试跑 20 张：先确认检出/深度合理，再放量（廉价试错）
assistlabel run -c mydata/run.yaml --limit 20
#    生成预览后打开 mydata/labeled/ 下 detect_viz/ 与 depth_viz/ 人工核对
assistlabel viz -c mydata/run.yaml --limit 20

# 4) 全量：Ctrl+C 随时中断，重跑自动跳过已完成图像
assistlabel run -c mydata/run.yaml

# 5) 生成可视化（detect_viz/semantic_viz/depth_viz，人工核对用）
assistlabel viz -c mydata/run.yaml

# 6) 校验 + 质检
assistlabel verify -c mydata/run.yaml --repair    # 完整性校验（--repair 重置坏条目）
assistlabel validate -c mydata/run.yaml --sample 50   # QA 报告 + 低置信度复核清单

# 7) 导出训练格式
assistlabel export -c mydata/run.yaml --format yolo --split 0.8  # ultralytics 布局
```

### 2.2 配置文件说明（run.yaml）

```yaml
dataset:
  image_dir: "data/raw"                       # 源图像目录（递归扫描）
  out_dir: "data/labeled"                     # 输出根目录
  patterns: ["*.jpg", "*.jpeg", "*.png", "*.bmp"]  # 图像文件匹配模式

# storage: sqlite             # v2 默认：WAL state.sqlite3 唯一默认存储（按需导出 COCO 等）；jsonl 为 v1 旧存储
# compat_exports: false       # true = 运行后额外写 manifest.jsonl/annotations.jsonl/annotations.json（旧工具兼容）
tasks: [depth, detect]          # 要执行的任务（任意子集: depth / detect）
# parallel_tasks: auto         # depth/detect 并发（需 fuse_depth=false；auto=显存足够时自动开启，也可 true/false）
# png_backend: auto            # PNG 后端：auto（已装 imagecodecs 则用，否则 opencv）/ opencv / imagecodecs

download:
  source: auto                   # auto = ModelScope 优先, HF 兜底; 或 modelscope / huggingface

depth:
  model: "da3-metric-L"          # 深度引擎（见 models list）
  device: cuda
  half: true                     # 仅 SAM3 的 bf16 权重；DA3 固定 fp32 权重，默认全 fp32 计算
  # autocast: false              # 可选 DA3 backbone bf16 autocast（更快，但误差 cm 级；默认关闭）
  # tf32: true                   # 默认 true：DA3 fp32 层 TF32（约 4× 提速，深度误差 mm 级）；false = 严格全 fp32
  # fusion: false                # 可选 ImageNet-Pseudo 式双模型融合：da3-mono-L 细节 + da3-metric-L 尺度
  # mono_model: da3-mono-L       # fusion: true 时使用的单目相对深度模型（注册表 key）
  # batch_size: 4                # GPU 批量；省略时按显存自动（≥70GB→64，≥40GB→16，≥20GB→8，≥8GB→4，否则 2）
  # process_res: 504             # DA3 处理分辨率（最长边；提高更精细但更慢/更占显存）
  # prefetch: 4                  # 预取队列深度；省略时高核数自动用 8-32
  # prefetch_workers: 2          # 并行解码/预处理线程；省略时按 CPU/内存自动（cap 16；≥64 核 32；可用 ASSISTLABEL_MAX_WORKERS 覆盖）
  # write_workers: 4             # PNG 写盘线程（省略时自动 min(cap, max(2, cpu//2))；≥64 核 cap 32）
  png_compression: 1             # PNG 压缩级别：0 最快/最大，1 平衡默认，9 最小/最慢
  # png_strategy: auto           # auto/default/filtered/rle/huffman/fixed（auto 按深度图平滑度自适应）
  # jpeg_decode_scale: 1         # 仅 depth JPEG 降分辨率解码：1(默认全分辨率)/2/4/8/auto（实测加速但深度约 1% 误差；输出尺寸仍为原图）
  # compile: false               # false(default)/true/auto（DA3 实测无稳态加速且首次编译 +16~18s，默认关闭；auto ≥5000 图）
  # compile_mode: default      # torch.compile 模式（ASSISTLABEL_COMPILE_MODE；如 reduce-overhead）

detect:
  model: "sam3"                  # 检测引擎
  device: cuda
  half: false                    # bf16 权重（计算已是 bf16 autocast；开启可省 ~1.7GB 显存）
  conf_thres: 0.5                # 置信度阈值
  max_objects_per_prompt: 50     # 每个提示词最多保留的检测数
  nms_iou: 0.7                   # 类内 NMS
  # prompt_batch: 8              # 每次 forward 解码的提示词数（默认按显存自动：≥40GB 最多 22，≥24GB 最多 16，否则 8）
  # image_batch: 8               # 每批视觉编码的图像数（默认按显存自动：≥40GB→8, ≥20GB→4, ≥12GB→2）
  # decode_batch: 16             # 解码器合批；省略时按空闲显存自动（≥45GB→64，≥25GB→32，否则 16）
  # stream_overlap: true         # 省略=auto（空闲显存≥20GB 且存在多个 decoder group 时自动开启）；双 CUDA stream 重叠 decoder 与后处理/mask D2H
  seg_format: polygon            # polygon(默认, ultralytics 兼容) | rle(压缩, 体积小)
  # polygon_simplify: 0.002      # 大标注量/大目标场景推荐 0.002，可显著减小 JSON/fragment 体积（默认 0 保持精确）
  # fuse_depth: false            # 若已有 depth PNG，将掩码内深度统计写入 COCO 标注
  # fast_preprocess: false       # 可选 cv2 快速预处理（4K 约 7x 提速；启用前先核对检测 IoU）
  # input_size: 1008             # 可选 SAM3 方形输入分辨率（须为 patch=14 的倍数；896/784 更快但会改变检测结果，默认保持原生 1008 全精度）
  # compile: auto                # false/true/auto（默认 auto：缓存热 ≥650 / 冷缓存 ≥2800 图自动启用；false=逐位严格复现；缓存持久化）
  # compile_mode: default      # torch.compile 模式（ASSISTLABEL_COMPILE_MODE；如 reduce-overhead）
  prefetch: 2                    # 解码预取队列深度
  # prefetch_workers: 2          # 并行解码线程数；省略时按 CPU/内存自动（cap 16；≥64 核 32；ASSISTLABEL_MAX_WORKERS 覆盖）
  # write_workers: 2             # COCO 片段编码/RLE 线程（默认 2；线程过多会与推理争用 CPU）
  classes:                       # 类别名 -> SAM3 提示词（按此顺序分配 category_id）
    car: "car"                   # 字符串写法：用全局 conf_thres
    pedestrian:                  # 对象写法：可对该类单独设 conf_thres
      prompt: "pedestrian walking on the road"
      conf_thres: 0.65
```

### 2.3 输出说明

```
out_dir/
├── state.sqlite3       # v2 唯一默认存储：SQLite WAL（task 状态 + zlib 压缩的每图 COCO fragment +
│                       #   图像元数据 + 阶段统计 + 类别；崩溃安全事务）
├── classes.txt         # 类别索引 -> 类别名（0=background）
├── report.html / review_list.txt   # validate 产物
│
│   # 以下旧格式文件默认不再生成，按需导出/显式开启 compat_exports: true 时才出现：
├── annotations.json    # assistlabel export --format coco（标准 COCO，polygon/RLE + bbox + score）
├── annotations.jsonl   # 显式 journal 导出（旧工具/旧验证流程）
├── manifest.jsonl      # 显式兼容导出（每图一行任务状态/耗时）
├── run_stats.json      # 仅 storage: jsonl 旧模式产物；SQLite 模式阶段统计存于 state.sqlite3
├── depth/
│   └── xxx.png         # 16-bit PNG，uint16 毫米，depth_m = pixel/1000，无效=0
├── detect_viz/         # 检测叠加图（实例掩码半透明 + 框 + 类别/分数）
├── semantic_viz/       # 语义掩码彩色预览
├── depth_viz/          # 深度 turbo 伪彩
├── report.html         # validate 产物：类别分布、置信度直方图、深度有效率
└── review_list.txt     # 按置信度分层的待人工复核清单

（按需导出：`assistlabel export --format yolo` 生成 ultralytics 训练布局）
```

`state.sqlite3` 是默认唯一存储；需要标准 COCO 时执行
`assistlabel export -c run.yaml --format coco`（可加 `--output path.json`）按需生成，
ultralytics/pycocotools 可直接读取；`depth/` 为像素级对齐的深度真值随 run 直接产出。
`viz`/`validate`/`verify`/`status`/`yolo`/`labelme` 导出均直接读取 SQLite，无需先生成
`annotations.json` 或 `manifest.jsonl`。

---

## 3. CLI 命令手册

> **所有命令与子命令都支持查询用法**：`assistlabel --help`、
> `assistlabel run --help`、`assistlabel models download --help`……
> 也可以用 `assistlabel help <命令>`（支持多级，如 `assistlabel help models download`）。

### 3.1 init — 生成项目配置

```
assistlabel init [--dir DIR] [--engine auto|mock]
```

| 选项 | 说明 |
|---|---|
| `--dir DIR` | 项目目录（默认当前目录），自动创建 `run.yaml`（含类别定义）、`data/raw/` |
| `--engine auto\|mock` | auto=注册表里的真实模型；mock=测试假引擎（无需 GPU，秒级验证流程） |

### 3.2 run — 批量标注流水线

```
assistlabel run -c run.yaml [选项]
```

| 选项 | 说明 |
|---|---|
| `-c/--config PATH` | run.yaml 路径（默认 `run.yaml`） |
| `--tasks depth,detect` | 覆盖配置里的任务列表（逗号分隔） |
| `--resume/--no-resume` | 断点续跑开关（默认开；跳过 manifest 中已完成的图） |
| `--limit N` | 只处理前 N 张（小批量试跑） |
| `--parallel-tasks` | 同时含 depth/detect 且 `fuse_depth=false` 时两阶段并发（depth 的 CPU/写盘与 detect GPU 重叠） |
| `--redo-detect` | 清除全部 detect 状态后重跑（类别定义变更后使用） |
| `--redo-depth` | 清除全部 depth 状态后重跑（分桶/精度策略修复后使用） |
| `--force` | 跳过磁盘剩余空间预检 |
| `--wait-lock SEC` | 等待其他进程释放 manifest 锁的最长秒数（默认 0 立即失败） |
| `--gpus N` | v3 动态多 GPU 池：拉起 N 个 GPU worker 共享根目录 `state.sqlite3` 动态任务队列（原子 claim + 心跳租约 + 故障接管），直接写根目录输出、无需 merge；空闲显存足够时运行 image-centric 融合流水线（每图只解码一次，depth/detect 同批处理，`fuse_depth` 直接传内存深度图），否则自动回退为逐阶段动态调度；日志写入 `out_dir/workers/logs/worker_i.log`；`--gpus 1` 即单卡 image-centric 融合流水线；按 N 分摊 CPU 线程预算（`ASSISTLABEL_CPU_SHARDS`） |
| `--shard-index I --shard-count N` | 手动分片（兼容/大批量离线）：按像素数/格式代价估算贪心均衡处理第 I/N 份图像，写入 `out_dir/shards/shard_I`，完成后用 `merge-shards` 合并；`--gpus` 已不再使用静态分片 |

执行中可随时 Ctrl+C 中断：进度已保存，重跑自动续。
单进程 `pipeline: auto`（默认）：真实 CUDA 且 depth/detect 双模型可同时驻留时自动走
v3 image-centric 融合流水线（每图只解码/哈希一次、后台预取下一批、`fuse_depth` 内存深度
直接融合，按 `uint16` 毫米量化语义对齐；进度与 `phase_stats` 与阶段式一致）；显存不足、
单任务或显式 `parallel_tasks: true/false` 时仍走原阶段/并行桥路径。可设 `pipeline: fused`
强制融合（要求 `storage: sqlite` 且非手动分片），或 `phased` 固定原阶段式。
`parallel_tasks: auto`（默认）在 CUDA 显存充足时自动并发（同卡需总显存 ≥24GB
且空闲 ≥16GB；分卡需每卡 ≥12GB 且空闲 ≥8GB；CPU/mock 配置不启用），
也可显式写 `true/false` 或用 `--parallel-tasks` 强制开启。
`--parallel-tasks`（或 run.yaml `parallel_tasks: true`）在 `tasks` 同时包含
depth/detect 且 `fuse_depth=false` 时并发执行两阶段：depth 的 CPU 解码/预处理/写盘
与 detect 的 GPU 推理重叠；两个模型会同时驻留显存（建议显存 ≥16GB，或分别配置在
不同 CUDA 设备上）。两阶段待处理图像列表相同时共享一次解码与内容哈希（每张源图
只读/解码一次，depth 预处理仍在解码线程完成并 fanout 给 detect 原始 RGB）；
并发时两阶段自动各使用一半 CPU 线程预算（预取/写盘 worker 自动值减半，显式配置不受影响）；
任一阶段异常或 Ctrl+C 会触发另一阶段优雅停止。
关键元数据（manifest / COCO / journal）默认执行 fsync 落盘；journal 按写入批次合并
为一次 append+fsync，避免单图同步开销。若使用慢速网络盘等可设环境变量
`ASSISTLABEL_FSYNC=0` 关闭以获得更高吞吐（进程崩溃仍可续跑/`verify` 修复，但不保证掉电瞬间的持久性）。
启动前的磁盘空间预检会读取图像头尺寸（PNG/JPEG/BMP，无需完整解码；大图集抽样估算），
按任务/像素数/压缩级别/标注格式与分片合并峰值分项估算输出体积（报错时给出
`depth xGB + detect yGB` 明细），不支持的格式回退保守的输入体积系数；`--force` 可跳过。

### 3.2.1 run-batch — 多配置顺序批处理（复用模型）

```bash
assistlabel run-batch cfg1.yaml cfg2.yaml [...] [--limit N] [--wait-lock SEC] [--unload-between]
```

在同一进程内顺序处理多个 `run.yaml`，模型、设备、精度相同的配置会直接复用
已加载权重（省去每个目录 ~15-40s 的加载时间）；选项与 `run` 基本一致。
小显存机器可加 `--unload-between`，每个配置结束后释放模型（不复用）。

### 3.2.2 多 GPU：动态调度（v3 `--gpus`）与手动分片

```bash
# v3 推荐：一条命令拉起 8 个 GPU worker，共享根目录 SQLite 动态队列，无 merge 阶段
assistlabel run -c run.yaml --gpus 8
# 单卡也使用 image-centric 融合流水线（每图只解码一次）
assistlabel run -c run.yaml --gpus 1

# 手动分片（兼容/需要固定 shard 输出时）
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i assistlabel run -c run.yaml \
    --shard-index $i --shard-count 8 &
done
wait
assistlabel merge-shards -c run.yaml
```

**v3 动态池**（`--gpus N`，要求 `storage: sqlite`）：
- 父进程先做统一预检（扫描/`--limit`/输出冲突/`resume` 参数一致性/磁盘空间），把待处理的
  `(image, task)` 写入根 `state.sqlite3` 的 `work_items` 表，再拉起 N 个单卡子进程。
- worker 通过 `BEGIN IMMEDIATE` 原子 claim：`task=None` 一次领取整张图的待办任务
  （image-centric 融合模式，保持批次大小）；低显存/单任务时按任务阶段领取（phased
  dynamic fallback），同一队列在 GPU 间动态均衡，慢卡/快卡自动多劳。
- 每个 worker 定期续租（`ASSISTLABEL_DYNAMIC_LEASE` 默认 300s）；worker 异常退出时父进程
  立即 `requeue` 它的未完成任务，由存活 worker 接管；进程崩溃后下轮 `--resume` 直接从
  SQLite 重建未完成任务（之前失败的 task 也会重试），不需要处理半成品 shard。
  worker 会监控父进程 PID，coordinator 异常消失后自动退出，避免孤儿进程继续写输出；
  父进程超过 `ASSISTLABEL_DYNAMIC_STALL_TIMEOUT`（默认 1800s，0 禁用）无进度会终止卡死
  worker 并上报失败。
- worker 数自动按 pending 图像数裁剪（例如 1 张图配 `--gpus 2` 只启动 1 个 worker）；
  未设置 `CUDA_VISIBLE_DEVICES` 时显式 `depth.device/detect.device: cuda:N` 会用于选择设备。
- 空闲显存满足双模型驻留策略（同卡 ≥24GB 且空闲 ≥16GB；mock/CPU 直接启用）时，worker 使用
  **image-centric 融合流水线**：同批图像只解码+哈希一次；DA3 预处理与 SAM3 CPU 预处理在
  后台解码/prefetch 线程并行执行，depth PNG 异步写盘与 detect GPU 推理重叠；`fuse_depth`
  直接使用内存中的深度图（先按 PNG 的 uint16 毫米量化语义对齐，再计算统计，不再回读
  16-bit PNG）；否则自动回退为逐任务阶段动态调度，每卡一次只驻留一个模型。
- 融合流水线遵守显式 `prefetch_workers` 配置并按 CPU 预算自动扩展解码线程；claim 批大小
  根据首批图片平均像素数在 512MB RGB 总预算内自适应（默认上限 32，可用
  `ASSISTLABEL_DYNAMIC_BATCH` 覆盖），避免 4K/8K 数据集主机内存膨胀同时充分发挥大 batch。
- 输出直接写到根目录（`depth/`、`state.sqlite3`、按需兼容导出），每个 worker 日志在
  `out_dir/workers/logs/worker_<i>.log`；`--limit`/`--redo-*` 由父进程统一作用于队列。

**手动分片/`merge-shards`**（兼容模式）：每个 shard 写
`<out_dir>/shards/shard_<i>/`，`merge-shards` 幂等合并（depth PNG 优先硬链接；detect
journal 惰性索引后流式合并；拒绝仍在运行/持锁的 shard；默认预检合并空间，可加 `--force`；
`--cleanup` 删除 `shards/`）。`--shard-*` 下配置里的 `cuda:N` 自动归一化为该 shard 可见的
`cuda`；手动并行时可设 `ASSISTLABEL_CPU_SHARDS=N` 分摊线程预算。

### 3.3 status — 查看进度（只读，不执行处理）

```
assistlabel status -c run.yaml [--tasks depth,detect] [--json]
```

按任务显示 done / failed / pending、平均耗时、实测 wall 耗时与 ETA（wall 速率
来自 SQLite `phase_stats` / `run_stats.json`，包含解码/写盘等真实阶段耗时，v3 动态池也已
写入；旧项目没有该文件时回退到 manifest 平均推理耗时）；SQLite 模式通过
`(image_key, task)` keyset 分块流式读取 `tasks` 表（不再加载完整记录 dict），参数一致性
检查也复用同一流式扫描，百万级记录内存保持常数级。存在未合并 shard 时显示各 shard 进度、
剩余待处理量与 ETA；若类别定义、detect 参数或 depth 模型/`process_res`/`half` 在标注后
变更，会提示用 `--redo-detect` / `--redo-depth` 重刷。`--json` 输出机器可读进度
（含警告与失败原因摘要）。
`verify` 同样支持 `--json`。

### 3.4 export — 导出训练格式

```
assistlabel export -c run.yaml --format coco [--output PATH]              # 按需生成标准 COCO JSON
assistlabel export -c run.yaml --format yolo [--split 0.75] [--seed 0] [--workers N]      # 检测框
assistlabel export -c run.yaml --format yolo-seg [--split 0.75] [--simplify 0.002] [--workers N]
assistlabel export -c run.yaml --format labelme [--workers N]               # X-AnyLabeling 互操作
```

`--workers N` 按图并行写出（省略或传 `0` 时按 CPU 核数自动）。v2 默认直接从
`state.sqlite3` 读取标注（yolo/yolo-seg/labelme 使用临时 COCO 中转，不在 out_dir 留下
`annotations.json`）；只有 `--format coco` 才会把标准 COCO 写到指定路径（默认
`<out_dir>/annotations.json`）。

从 SQLite 标注派生 ultralytics 训练布局
（`images/ labels/ train/val + data.yaml`）。`yolo` 写检测框，
`yolo-seg` 写 YOLO 分割多边形（同时支持 COCO polygon 与 RLE 掩码，缺失掩码时
回退为 bbox 矩形；`--simplify` 可选 Douglas-Peucker 简化，减少顶点数）。
每次导出会先清理旧的 `images/` 与 `labels/`，避免更改 split/seed/类别后残留旧文件。
`labelme` 导出每图一个 labelme JSON（polygon/rectangle shapes + score）到 `labelme/`。
`train/val` 划分按类别做分层：每个类别都会尽量同时出现在 train/val，再按比例补足配额（确定性与 seed 绑定，不受 `--workers` 影响）。

### 3.5 viz — 生成可视化

```
assistlabel viz -c run.yaml [--kind depth,detect,semantic] [--limit N] [--workers N] [--skip-empty] [--max-side N]
```

从已有标注产物生成/刷新三个可视化目录（不重新推理，可重复执行）：
`depth_viz/`（深度伪彩）、`detect_viz/`（检测叠加）、`semantic_viz/`（语义彩色）。
适合在 `run` 之后按需生成，也可随时重刷；`--workers N` 可用多线程并行渲染，
省略或传 `0` 时按可用 CPU 自动（`min(cap, max(2, cpu//2))`，cap 默认 16、≥64 核 32，
可用 `ASSISTLABEL_MAX_WORKERS` 覆盖）；`--skip-empty`
在 semantic/detect 渲染中跳过零标注图像；`--max-side N` 把预览图等比缩小到最长边 ≤N
（只影响 viz 预览，不改变 COCO/深度真值；polygon 标注在 semantic/detect 中直接按目标
分辨率缩放坐标并渲染，不再先生成全分辨率大图再缩小；JPEG 源图会按目标尺寸使用
OpenCV reduced decode（1/2~1/8）再缩放到预览尺寸，减少无用全分辨率解码）。

### 3.6 validate — QA 质检

```
assistlabel validate -c run.yaml [--sample 50] [--report PATH] [--seed 0]
```

生成 `report.html`（类别分布、置信度直方图、深度有效率）与
`review_list.txt`（按置信度分层抽样：零检出单列、按各类置信度桶比例分配名额，
`--sample` 控制条数，`--seed` 控制层内抽样的可复现随机种子）。
`validate` 在同一次 COCO 流式遍历中同时完成统计与复核清单，不再重复解析大文件。
`verify` / `validate` / `export` / `viz` 通过流式 JSON 读取 `annotations.json`（新写出的 COCO 将 `categories`/`images` 置于 `annotations` 之前），不会把大文件整体载入内存；旧格式文件自动回退全量加载。

### 3.7 verify — 产物完整性校验

```
assistlabel verify -c run.yaml [--repair] [--json] [--deep] [--quick] [--workers N]
```

逐项检查 "done" 产物的完整性：深度 PNG 可读/uint16/有效率（>95% 无效像素标
suspicious）/尺寸一致、COCO 可解析与逐图标注数量、标注结构/几何（category_id
是否属于当前类别、bbox 是否越界/尺寸非正、segmentation RLE/polygon 形状、
RLE 尺寸与图像一致/counts 合法、polygon 坐标数值有限、score/area 类型）、
源图内容是否变更（stale）。`--deep` 额外做全量交叉校验：`annotations.jsonl` 与
manifest 的 fragment 存在性/标注数量一致、journal 与 COCO 逐图标注计数及内容签名
（忽略 `id`/`image_id`，无序多重集摘要）一致、journal 图像宽高与 COCO 一致，以及
COCO 图像宽高与源图实际文件头尺寸一致（`--workers N` 并行读取源图头/哈希）；
`--quick` 跳过逐条标注结构/几何校验以加速大 COCO；`--json` 输出机器可读结果。
`--repair` 把损坏条目重置为待处理，随后 `run --resume` 只重做坏图。

### 3.8 models — 模型注册表

```
assistlabel models list [--kind depth|detect_segment]   # 浏览模型（含中文说明）
assistlabel models info KEY                             # 单个模型完整规格
assistlabel models download KEY [--source auto]         # 预下载权重
assistlabel models verify [KEY] [--hash]                # 校验本地缓存完整性（可算 SHA-256）
assistlabel models check                                # 环境体检
assistlabel models prune [KEY] [--keep 2] [--delete]    # 清理旧缓存快照（默认 dry-run）
```

### 3.9 bench — 性能回归基准

```
assistlabel bench [--quick] [--json PATH] [--baseline PATH] [--update-baseline] [--tolerance 0.25]
# 等价入口：python -m assistlabel.bench ...
```

运行可重复的微基准（JPEG/深度 PNG 编解码、RLE ROI 编码、viz 预览渲染、
ROI 掩码裁剪、manifest 全量保存；有 torch 时另含 ROI 掩码插值对照，并校验输出一致）。
`--baseline PATH` 与同硬件基线比较（默认回归容忍 +25%，超阈值退出码 1），
`--update-baseline` 将当前结果写入基线（仓库提供 `benchmarks/baseline.json` 示例，
跨机器/跨 CPU 对比建议重新采样）。CI 的无 GPU 单元测试会跑 `--quick` 冒烟。

### 3.10 help — 查询命令用法

```
assistlabel help                  # 顶层命令列表
assistlabel help run              # run 的用法与选项
assistlabel help models download  # 多级子命令
```

### 2.x v2 架构：SQLite/WAL + 统一调度

- **主状态/标注存储**：`out_dir/state.sqlite3`（SQLite WAL）是默认唯一持久化存储，不再自动复制
  `annotations.json`/`annotations.jsonl`/`manifest.jsonl` 三份文件。
  - 表：`images`（图像元数据/`total_objects`）、`tasks`（逐图逐任务状态、耗时、错误与扩展 JSON）、
    `annotations`（每图 COCO fragment，按 `file_name` 唯一；`payload` 使用 zlib level 1 压缩并带
    `encoding` 标记，压缩率不高时保留原始字节，读取兼容旧未压缩行；同时维护
    `n_annotations`/`min_score`/`category_counts`/`score_hist` 轻量统计列）、`phase_stats`、
    `work_items`（v3 动态调度队列：`(image_key, task)` 主键、权重、状态、owner、心跳租约/
    attempts，供多进程原子 claim/requeue）、`work_counters`（按 task/status 物化计数，使进度
    查询与队列剩余判断 O(1)）、`meta`（schema/类别/stamp）。v5 增加按
    `(status, weight DESC, image_key)`、`(task, status, weight DESC, image_key)`、
    `(image_key, status, task)` 的索引，消除大队列 claim 的 `GROUP BY + MAX` 临时排序。
  - 每个 detect 结果与 `detect=done` 状态在同一事务提交；depth 写盘批次通过
    `mark_many` 合并为单事务（legacy manifest 仍逐条 mark）；崩溃后由 SQLite 恢复，
    `--resume` 不再扫描/压缩 JSONL 日志。WAL 配置 `journal_size_limit`、`wal_autocheckpoint`，
    `save()` 执行 `wal_checkpoint(TRUNCATE)` 回收 WAL。多 GPU 动态 worker 各自持连接写入
    同一 WAL 数据库（`busy_timeout=30s`），不再需要 shard 独立 DB 与合并。
  - 大库扩展性：`records` 迭代按 256 图像分块读取（不再 `fetchall()` 全表），
    `merge_shards` 流式分块合并并直接复制已压缩 payload（无需解压/重压）；
    `verify --deep` 单遍流式遍历 annotations 而非逐图点查；detect payload 的
    JSON 编码与 zlib 压缩都在写线程池并行完成，ingest 线程只做事务提交。
  - `validate` QA 直接读取 `n_annotations`/`min_score`/`category_counts`/`score_hist`
    统计列聚合类别分布、置信度直方图和复核清单，不再解压/解析标注 payload；
    schema v2 旧库首次打开自动一次性回填统计列（当前 schema_version=5）。
  - 磁盘占用：128 图真实 SAM3 标注（raw journal 19.3MB）zlib 压缩后约 6.1MB（3.15×）；8 图真实
    v2.0 三文件共 4.5MB → v2.1 单 `state.sqlite3` 约 524KB（约 8.6× 减少）。
  - 按需导出：`status`/`verify`/`validate`/`viz`/`export --format yolo|yolo-seg|labelme` 直接读 SQLite；
    需要标准 COCO 时执行 `assistlabel export --format coco`；需要旧三文件时设 `compat_exports: true`
    或在代码里调用 `RunStore.export_manifest/export_journal/export_coco`。
  - 旧输出目录首次用 v2 打开且无 `state.sqlite3` 时自动从 legacy `manifest.jsonl`/`annotations.jsonl`
    （或 `annotations.json`）迁移；也可显式配置 `storage: jsonl` 继续使用 v1 三文件存储；
    旧兼容文件存在且被外部修改时仍会在打开时按 mtime/size 同步回 SQLite。
- **统一调度器**：`core/scheduler.py`
  - `build_work_plan(cfg, state, tasks, images, resume, can_parallel=...)` 统一计算各任务 pending、
    skipped、活动任务和 depth/detect 并行策略（基于 SQLite/legacy 状态，不再各处重复实现）。
  - `UnifiedScheduler` 统一管理并发 CPU 预算（并行时各半）、共享解码/阶段执行、
    sibling 取消（任一阶段异常/Ctrl+C 立即通知另一阶段优雅退出）和失败计数汇总；
    `run_pipeline` 的并行分支与单任务分支均消费同一 `WorkPlan`。
- **兼容性与分片**：`storage: sqlite` 为 v2 默认；`storage: jsonl` 保留 v1 行为。分片 shard 写各自
  `state.sqlite3`，`merge-shards` 直接合并 SQLite（`merge_from_store`，过滤过期 ontology 并保留压缩
  payload），不再依赖 legacy 文件中转；`compat_exports: true` 时才额外导出旧文件。SQLite busy timeout +
  独立连接锁（`manifest.jsonl.lock`）继续防止并发 run 互相覆盖。

---

## 4. 性能调优（run.yaml `depth:` 段）

深度阶段是三级流水线：**预取解码线程 → GPU 批量推理 → 写盘线程池**，
三段与下一批次重叠执行。调优顺序：

| 参数 | 默认 | 建议 |
|---|---|---|
| `batch_size` | 4 | 显存允许尽量调大（8~64）；OOM 则减半。配置省略时按显存自动：≥70GB→64、≥40GB→16、≥20GB→8、≥8GB→4、否则 2 |
| `half` | true | 仅 SAM3 的 bf16 权重；DA3 权重固定 fp32、不受该字段影响 |
| `autocast` | false | DA3 backbone 是否用 bf16 autocast；默认 false，`true` 更快但深度误差 MAE ~1.8cm |
| `tf32` | **true** | 默认开启：DA3 fp32 层 TF32，约 4× 提速；深度误差 MAE ~1.6mm / P99 ~1.4cm / abs_rel 0.017%；`false` 严格全 fp32（慢 4×） |
| `prefetch` | 4 | 磁盘慢（机械盘/网络盘）时调大，解码彻底不挡 GPU |
| `prefetch_workers` | 2 | 并行解码/预处理线程；省略时按 CPU/内存自动（cap 16，≥64 核 32，`ASSISTLABEL_MAX_WORKERS` 覆盖，4K PNG 解码可达 ~200ms/张） |
| `write_workers` | 4 | PNG 压缩/写盘是 CPU 侧主要开销；省略时高核自动：≤2.5MP（1080p 及以下）取 `min(8, cpu//2)` 避免与推理线程争用，>2.5MP（4K）按 `min(cap, max(2, cpu//2))`（≥64 核 cap 32）；多线程时 OpenCV 内部线程自动降为 1 |
| `png_compression` | 1 | 0 最快但文件大 6-7 倍；1 平衡（推荐）；9 很慢 |

自动 worker 数基于 `available_cpu_count()`：Linux 下优先 `os.sched_getaffinity(0)`，
再取 cgroup v2/v1 CPU quota 较小值，避免容器/taskset 下按宿主机核数过度开线程；
`ASSISTLABEL_MAX_WORKERS` 可覆盖自动上限（2~128）。本机 128 核实测 1080p 解码
16→24/32 worker 吞吐 1205→1372 img/s（+14%），PNG 写盘 16→32 worker 303→552 img/s
（+82%），64 worker 反而回落；因此 ≥64 核默认上限设为 32。

**深度精度说明（默认 fp32 + TF32 均衡）**：DA3 权重始终 fp32；默认
`depth.autocast: false` + `depth.tf32: true`（`depth.half` 对 DA3 不生效）。
A100 128 张 1080p（1806 万像素，参考均值 8.29m，504 处理分辨率）相对严格全 fp32
（`tf32: false`）实测：
- 默认 fp32+TF32：**MAE 1.61mm、中位 0.42mm、P95 6.74mm、P99 14.29mm、abs_rel
  0.017%、δ1 99.9994%**（RMSE 0.051m 受极少数远景离群像素影响）；整条 depth 流水线
  2048 图 47.30→**11.86ms/img（4.0×，84.3 img/s）**；
- `autocast: true`（bf16 backbone，含 TF32）：MAE **18.1mm、P95 78.7mm、P99
  158.7mm、abs_rel 0.210%、δ1 99.9974%**；流水线 **7.73ms/img（129.4 img/s，
  6.1×）**；仅开 bf16 autocast 不开 TF32 时引擎 22.94ms/img、误差与 bf16+TF32 基本同级；
- 需要严格全 fp32 时设 `depth.tf32: false`（2048 图 47.30ms/img，21.1 img/s）。
这些开关已纳入 `depth_params_hash`，切换后旧 depth 记录会被判为 stale。输出仍为
项目约定的 16-bit PNG 毫米深度：`uint16 mm` 舍入量化误差 ≤0.5mm、最大 65.535m
（超出截断）；计算分辨率为 `process_res=504` 后双线性上采样回原图，这是输出格式/
模型原生处理分辨率，不是隐藏的精度降级开关。

**depth 路径 CPU/IO 优化（3.6.1）**：推荐安装 `imagecodecs`（`pip install
imagecodecs` 或 `pip install -e ".[png]"`，`png_backend: auto` 自动启用）：1080p
16-bit 深度 PNG 写盘约 cv2 59.9ms → imagecodecs 41.8ms/张（文件大小相近，写盘 CPU
约 -30%）；1080p 及以下默认 write_workers 自适应为 8（2048×1080p 实测默认 32 workers
8.42→8.00ms/img），4K 保持高并发；SQLite `mark_many` 移到 manifest 后台线程并限制
积压（避免每批阻塞主线程/GPU 空窗）；DA3 `depth.compile` 默认改为 `false`（实测
无稳态加速且首次编译增加 16~18s）。A100 80GB 2048 张 1080p 实测整条 depth 流水线：
全 fp32 **47.30ms/img（21.1 img/s）**、fp32+TF32 **11.86ms/img（84.3 img/s）**、
bf16+TF32 **7.73ms/img（129.4 img/s）**；bf16+TF32 较优化前 8.42ms/img（118.8 img/s）
约 **+9%**，`verify --deep` 通过。此后 ≥70GB 显存卡自动 depth batch 32→64（2048 张
1080p 全链路 11.89→11.65ms/img，约 +2%，峰值显存 ~4.5GB）；depth 异步双缓冲经实测
因 PyTorch CUDA 命令队列在 eager 前向 enqueue 阶段就会阻塞主线程（start 耗时≈GPU
前向时间），无法与下一批形成有效重叠且略慢，故未启用。

**可选双模型融合（ImageNet-Pseudo 方式）**：`depth.fusion: true`（默认
`mono_model: da3-mono-L`）同时加载 `da3-metric-L` 与 `da3-mono-L`。每张图用 metric
深度作为米制尺度参考，对 mono 深度做逐图鲁棒仿射拟合 `label = a * mono + b`
（确定性 Tukey biweight IRLS，最多 16384 个像素/图采样，metric/mono 同像素无效则输出
0），再把 `a,b` 应用到全分辨率 mono 深度得到最终米制深度：细节来自 mono，尺度/平移
来自 metric，无需相机内参。拟合/融合为**整批向量化 GPU** 实现（旧逐图循环约
2.45ms/img → batch=32 向量化约 0.09ms/img）；两个模型共享一次 CPU 预处理、一次
H2D/归一化、一次 pinned D2H；`autocast`/`tf32`/`compile` 精度与加速开关对两个模型
一致生效。A100 80GB 默认 TF32、512 张 1080p 实测整条 fusion 流水线
**23.37ms/img（42.8 img/s）**（全 fp32 约 100ms/img；融合前两模型前向仍占主导）。
启用融合时需额外下载 `da3-mono-L` 权重；`fusion` 与 `mono_model` 已纳入
`depth_params_hash`。

其他已在引擎内启用的优化：DA3 预处理改用 cv2/torch 直接实现（跳过 PIL/ToTensor
往返，实测快约 3-5 倍）、预分配 fp32 batch 并原地归一化（减少 3 份全量临时数组）、
预处理（resize/归一化）移到解码线程与 GPU 推理重叠（`preprocess_image` /
`infer_batch_preprocessed`，prefetch 队列改为保存 504 分辨率小张量），
写盘阶段允许多个批次在途（按任务数与 512MB 字节预算背压，不再让 batch_size=4
只能并发 4 个 PNG 编码线程、每批等待上一批写盘）；A100/64 张 1080p 实测深度阶段
45→69 img/s（约 +50%），4K 13→18 img/s（约 +39%；主要受 PNG 写盘限制，
`png_compression: 0` 可再快约 25%，但文件显著变大）、
绕过 `_add_processed_images` 无用反归一化拷贝、
深度哨兵中位数改用均匀子采样、`quantize_m_to_uint16` 原地复用输出数组
（不再额外拷贝整张 float32）、DA3 以处理分辨率返回深度并在写盘线程完成
全分辨率上采样（去掉主线程上串行于 GPU 的 resize 段）、manifest 增量落盘
（append+fsync）移到后台线程不阻塞推理主循环；A100 80GB 实测 DA3 自动批
B=8/16/32 为 8.6/7.8/7.4 ms/img（显存峰值约 3.4→4.0GB），大显存卡自动放宽（TF32 实测 B=32→64 11.03→10.82ms/img，≥70GB 自动 64）；
轮廓/RLE 转换前先裁剪到掩码紧致 bbox（2~4× 加速，输出逐字节一致）；
默认 TF32（`depth.tf32: true`，mm 级误差换约 4× 提速；严格全 fp32 用 `false`）、按处理分辨率精确分桶批处理（横竖图/不同长宽比交替出现时
也按 bucket 暂存凑满 batch，缓冲上限 `2*batch_size`）、批量推理 OOM 自动降级
（OOM 时清理 CUDA 缓存后降批）。cuDNN benchmark 默认关闭（实测首个 shape
autotune 约需 4.5~5s 且瞬时占 ~37GB，24/40GB 卡会 OOM；稳态仅快约 7%），
需要时可设 `ASSISTLABEL_CUDNN_BENCHMARK=1` 开启。权重解析先检查所有下载源的本地缓存再联网，
跳过每次 ~10s 的网络校验。

解码阶段由 `prefetch_workers` 个线程并行按序解码；同一份文件字节同时用于
内容哈希，后续写盘/ingest 不再重复读源文件。

SAM3 检测阶段（可选 `detect.fast_preprocess: true`：cv2 直接 resize+归一化，
4K 实测预处理 14.6→2ms/img、避免全分辨率 torch 连续拷贝；与 torchvision
antialias 重采样存在轻微像素差异，启用前请在真实数据上核对检测 IoU）；
视觉编码器每张图只跑一次，文本编码按提示词缓存并复用
（阶段开始、预取线程启动前一次性预编码全部 prompt，避免首批推理持锁阻塞预取）；
在 CUDA 下预处理线程会提前把 `pixel_values` 转成 bf16（与 autocast 数值一致，
H2D 约 10ms→5ms/8 图、CPU 缓冲 97→49MB）；
多个提示词在 decoder 侧合批（`detect.prompt_batch`，默认 8；<16GB 卡可降到 4，
OOM 会自动减半重试）；
可用 `detect.image_batch`（默认按显存自动：≥40GB→8, ≥20GB→4, ≥12GB→2, 否则 1）把多张图的视觉+解码合批，
内部 decoder decode_batch 默认 16，并在加载后空闲显存充足时自动放宽到
32/64（≥25GB→32、≥45GB→64；实测 8 图×5 提示 decode40/64 约快 4% 但显存峰值
8.8→16.3GB；也可用 `detect.decode_batch` 显式指定）；解码失败会先减半
`prompt_batch` 重试，再降级逐提示词。显存侧：只重复不同 prompt 共享视图中
DETR 消费的 FPN 层，其余层零拷贝切片；vision 编码后立即释放 `pixel_values`；
mask 批量 D2H 按 64MB 字节预算分块，并复制为独立数组（避免行视图长期持有整块
缓冲区）；`unload` 会清理 transformers SAM3 的全局位置编码 LRU 缓存并 GC，
释放引擎卸载后残留的数百 MB 显存。
后处理批量拷贝 scores/boxes、按目标尺寸分组只对幸存实例上采样掩码；预处理完成
后预取队列只保留 `(h, w)` 与预处理张量，立即释放整张 RGB 解码缓冲；SAM3 后处理支持直接返回紧致 ROI 掩码（`crop_masks`，流水线默认开启；CUDA 下由
低分辨率阈值框推导全分辨率 ROI 余量范围，仅 D2H 传输目标区域像素，再在 pinned
缓冲中裁剪，避免复制整张全分辨率 bool 图；直接调用引擎默认仍返回全图掩码契约）；写盘队列只持有目标像素（`Detection.mask_bbox`，4K 单实例由
8.3MB 降到通常几十~几百 KB），写盘/RLE/深度融合按偏移还原到全图坐标，输出与
全图掩码完全一致；`viz` 的 detect 渲染对 polygon 直接栅格化到 ROI 画布（不再为
每个对象分配整图 mask），深度伪彩用 `pseudocolor_u16` 直接读 uint16，不再转整张
float32；`validate` 抽样深度有效率并行读取 PNG；
写盘阶段检测 future 按 `write_workers*2` 背压并整批交给 ingest（慢盘时也保持
一次 append+fsync），只传递 `(h, w)` 而不持有完整 RGB 解码图；
journal append+fsync 与 manifest 发布由独立 ingest 线程完成，与下一批 GPU 推理重叠；
bbox 用行列投影（替代 `np.nonzero`）、RLE 直接编码 bool Fortran 数组、面积从
RLE 计算，单图写盘 CPU 开销约降 8 倍。write 线程按批合并 journal append+fsync
（阶段内复用持久句柄），journal 通过惰性偏移索引（`LazyFragmentStore`）流式生成/
合并 COCO（resume 合并旧 COCO 也按行流式处理，不整文件载入），
detect 阶段不再把所有 fragment 常驻内存；仅在存在重复/过期/损坏行时才压缩重写
journal（全新运行唯一行时跳过末尾重写）。`detect.conf_thres` 调高可进一步减少
候选与写盘量。`viz` 的 semantic 渲染对 polygon 直接栅格化到类别画布，不再为每个
对象分配整图 mask（`--max-side` 时 semantic/detect 直接按预览分辨率缩放坐标并渲染，
避免先生成全分辨率大图再缩小）；QA manifest 错误汇总也改为流式只保留失败记录；
`validate` 统计与复核清单合并为单次 COCO 流式解析。
JSON 落盘（annotations.json / annotations.jsonl / manifest.jsonl）使用紧凑分隔符，
polygon 密集文件约小 13%；流式解析复用 `JSONDecoder` 并对超长单条 token 自动扩大
读块；合并旧 COCO 时 header-first 文件直接读取 categories/images（不先解码
annotations），旧布局回退兼容；journal 每行将 annotations 置于最后，惰性索引只解析
元数据前缀（2000 图/18MB 实测索引 264→22ms），压缩重写直接按字节复制原始行
（约 4× 加速）；ontology hash 字符串 intern 减少大索引的内存占用；
`run-batch` 切换配置时会重置上一配置的自动
`prompt_batch` / `decode_batch` / `stream_overlap` 参数，避免缓存引擎参数串用；
POSIX 下惰性 journal 读取使用持久 fd + `os.pread` 避免逐 fragment open（Windows
保持安全 open/read 回退）；manifest 加载/mark 对重复的任务名、状态、哈希/模型字符串
做 intern，降低十万~百万图级 manifest 常驻内存。

> 注：`detect.half: true`（bf16 权重）可省约 1.7GB 显存，速度与 fp32 权重接近，
> 但会带来轻微分数差异（约 0.01~0.03），需要严格复现时保持 `false`。
> 实测 22 类场景：`prompt_batch` 由 8 调到 12 可再快约 10%（峰值约 10.5GB 显存），
> `image_batch` 由 1 提到多图合批可再提升约 10~20%（A100 80GB 实测 2 类提示 128 图：
> 默认 1→20.6s，自动 8→17.1s；显存峰值随提示数/图片数增长，可显式设小避免 OOM）。
> 80GB 上 image_batch 16 vs 8 实测仅 2 提示快 ~2%（64.7 vs 66.2 ms/img）、
> 8 提示无收益，峰值显存 +4~6GB，因此 ≥40GB 自动默认保持 8（可显式调大）。
> 高显存卡还会自动放宽内部 prompt batch（decode batch 保持 16 的显存安全上限；
> A100 80GB 再快约 5~6%），显式配置的 `prompt_batch` / `image_batch` 始终优先。
> depth 与 detect 同时启用、显存 ≥20GB 且当前空闲显存 ≥8GB 时，depth 阶段会在
> 后台预加载 detect 模型，隐藏约 1~2s 的模型加载时间。detect 阶段的图像预处理
> （processor）在后台预取线程中与上一批 GPU 推理重叠执行（双缓冲流水线），
> mask 后处理按字节预算批量 D2H 传输（4K 按 96MB 临时显存预算动态缩小上采样
> chunk；裁剪模式对当前 chunk 的有效 ROI 做批量 `F.interpolate` 后立即裁剪
> （仍受 96MB chunk 预算约束，不再逐像素 gather；极端 OOM/8K 回退分块 ROI 插值），
> 阈值 0.5 的掩码与全图插值逐像素一致；A100 22 类 128 图单卡全流程实测
> 38.9s → 37.9s）。
> PNG 可选后端 `png_backend: auto/opencv/imagecodecs`（额外 `pip install imagecodecs`）：
> 实测 A100 主机 1080p 16-bit 深度 PNG 解码 cv2 21.3ms→imagecodecs 19.8ms（约 -7%；
> spng 不支持 G16）；8-bit RGB 源 PNG 9.67ms→8.86ms（imagecodecs 直接返回 RGB，
> 省去 cv2 BGR→RGB 转换；spng 8.47ms 但格式覆盖窄）；深度 PNG 写盘在真实 1080p
> 深度图上 cv2 51.1ms/547KB → imagecodecs UP 滤波 25.0ms/530KB（约 2× 加速、体积
> 更小），高熵噪声图 RLE+SUB 配置 85.9→41.8ms（约 2×，体积相同）；在 64 图真实
> depth-only 流水线含模型加载 7.58s→7.09s（约 -6.5%，主要受推理/加载占比影响）。
> 所有模式解码像素与 OpenCV 逐像素一致，写入仍走原子替换。
> `depth.jpeg_decode_scale: 1|2|4|8|auto`（仅 depth-only/独立 depth 阶段，DA3 预处理
> 路径；并行共享解码自动禁用）：`auto` 对 1080p 选 2（1080 长边 /2=960≥504），
> JPEG 解码 6.28→3.91ms/张，但 DA3 深度平均相对误差约 0.96%（max ~3.3m）；4K 可
> 选 4；默认仍 1 全分辨率。实现通过 `_ReducedJPEGImage` 携带源图原始宽高，写盘
> 仍输出全分辨率 PNG（已验证 1920×1080 输出与 verify 通过）。
> 可选 `ASSISTLABEL_GPU_JPEG=1`：使用 torchvision/nvJPEG 在 GPU 上解码 JPEG
> （A100 4K JPEG 解码+D2H 约 25ms vs CPU 约 70ms；首张有 CUDA 初始化开销，
> nvJPEG 与 libjpeg-turbo 像素可能有少量差异，失败自动回退 CPU）。
> depth PNG 编码 `png_strategy: auto` 按深度图平滑度自适应（平滑图 default/filtered
> 比 RLE 更快且文件更小，高熵噪声图 RLE 更快）；并行任务共享解码现在也支持
> 两阶段待处理列表部分重叠（resume 场景），并通过独立 mailbox 解耦队列背压；
> 多 GPU 分片按像素数与 JPEG/PNG 格式代价加权，shard 写入 `shard_meta.json`
> 记录实际 assigned 数量（`--limit` 下 status 的 shard ETA 仍准确）；detect 解码
> 按预计代价大图优先调度；标注 journal 的 JSON 序列化已下沉到写线程池
> （ingest 线程只做顺序 append+fsync），manifest 增量保存序列化移到锁外，
> 可选 orjson 进一步加速；RLE 标注直接由 ROI 生成 COCO 压缩 RLE
> （`rle_encode_roi`），不再为每个对象重建整张全分辨率 bool 掩码，输出与全图
> 编码逐字节一致。
> SAM3 默认走无精度降级路径（跨 prompt 共享第 0 层 encoder self-attention、仅对幸存
> query 计算 mask、fp32 权重、原生 1008 输入、非降采样预处理）；`depth.compile` /
> `detect.compile` 默认均为 `auto`，自动选择实际总耗时最快的路径。SAM3 detect 的
> auto 阈值按编译缓存状态自适应：缓存已热（存在成功编译标记）时待处理 ≥650 图启用，
> 冷缓存 ≥2800 图启用（A100 80GB 实测缓存热编译启动 ~14s、冷编译 ~70s，稳态
> 82→56ms/img）；DA3 默认阈值 5000 图。可用 `ASSISTLABEL_COMPILE_AUTO_MIN_DETECT` /
> `ASSISTLABEL_COMPILE_AUTO_MIN_DEPTH` 覆盖阈值，或用 `ASSISTLABEL_COMPILE=1/0`
> 全局强制开关；`compile: false` 可关闭编译用于逐位严格复现。`compile_mode` /
> `ASSISTLABEL_COMPILE_MODE` 指定 `default` / `reduce-overhead` / `max-autotune` 等模式
> （建议优先 `default`），编译缓存默认持久化到 `~/.cache/assistlabel/torchinductor`
> （可用 `TORCHINDUCTOR_CACHE_DIR` 覆盖）；SAM3 视觉编码器与 decoder、DA3 内部网络均
> 只对首个完整 batch shape 做静态编译，末尾不足一批或提示分块变化自动走 eager，编译或
> 运行期异常自动回退 eager，避免反复重编译。DA3 编译目标是内部 `model` 网络（绕开
> 上游 API forward 中 `is_bf16_supported()` 触发的 Dynamo graph-break 导致此前
> compile 静默失效）；SAM3 `reduce-overhead`/`max-autotune` 会在视觉输出后克隆小
> FPN 张量并禁用 stream overlap，避免 CUDA Graph 输出缓冲被下一次图调用覆盖
> （此前会触发 overwritten 错误）。A100 80GB 1080p 真实数据实测：
> DA3 eager 8.28ms/img、峰值 3.65GB → default 5.88ms/img（吞吐 +41%）/2.86GB、
> reduce-overhead 5.69ms/img/1.39GB；SAM3（8 提示，crop_masks）eager 114.1ms/img、
> 峰值 11.7GB → default 79.5ms/img（吞吐 +43%）/7.9GB、reduce-overhead
> 82.0ms/img/5.16GB；首次编译约 10~85s（按 batch shape 编译，缓存命中后重跑约
> 10~20s；小数据集经 auto 自动回退 eager）。`torch.compile` 不改变权重/输入分辨率/
> 预处理等精度设置，但浮点融合可能使极少数边界检出分数/数量略有差异（实测 DA3 平均
> 相对误差 0.26%、p99 1.8cm；SAM3 匹配框平均 IoU 0.992、mask 像素差均值 0.047%、
> 128 图 5 类 443→441 个边界实例），如需与 eager 逐位一致请设 `compile: false`。
> detect decoder 分组计算与 postprocess/mask D2H 的双 CUDA stream 重叠
> （实测多提示词场景约快 2~4%，会额外保留一组 decoder 输出显存约 1~2GB；
> 小提示词数场景收益接近 0）。`detect.stream_overlap` 省略时在空闲显存 ≥20GB 且
> 当前 batch 存在多个 decoder group 时自动开启（单 group 自动关闭），`true/false` 显式强制；也可用环境变量 `ASSISTLABEL_STREAM_OVERLAP=1/0`
> 覆盖自动策略（显式配置优先于环境变量）。CUDA stream 对象按设备缓存在引擎内，
> 卸载时释放。
> mask D2H 改用引擎内复用 pinned host buffer（8×4K 掩码实测 36ms→~3ms，pageable
> `.cpu()` 约 2GB/s、pinned 约 20GB/s）；DA3 深度推理在无外参场景跳过上游
> OutputProcessor 对未使用 sky/conf 的转换并用 pinned 传输 depth（B=32 实测省约
> 15ms/批），pinned 缓冲均在引擎卸载时释放。
> **全精度优先默认链路与可选推理加速（A100 80GB、1080p 实图、5 类）**：默认配置
> （`half: false`、`fast_preprocess: false`、无 `input_size` 即 1008×1008、compile
> 默认 `auto` 按实测盈亏阈值选择）保持原始精度设置不变（fp32 权重、bf16 autocast、
> 原生 1008 输入、原预处理），512 图 eager 实测 SAM3 detect 阶段 **41.9s（81.8ms/img，
> 12.2 img/s）**，其中视觉编码器约 49ms（62%）、DETR+mask decoder 约 29ms（36%）、
> 后处理约 1ms；稳态 GPU 活跃期采样利用率 **100%**（GPU 计算受限）。单卡 detect 阶段
> 使用批次级异步流水线：下一批视觉+decoder 先在 compute stream 入队，上一批 NMS/掩码
> 后处理在 post_stream 与下一批 GPU 计算重叠，且 SAM3 输入使用 pinned host 缓冲异步
> H2D；512 图 1080P detect 阶段由 42.7s 降至 41.9s，稳态 GPU 利用率由 97.6% 升至
> 100%，输出标注与同步路径逐项完全一致。所有会改变数值/精度的选项
> 均显式可选，且启用后会自动进入 `detect_params_hash`，切换时旧标注会被判为 stale：
> - `detect.compile` 默认 `auto`（建议 `compile_mode: default`）：稳态 82→56ms/img
>   （吞吐约 +45%，峰值显存 18.6→10.4GB），缓存热 ≥650 图 / 冷缓存 ≥2800 图自动启用，
>   小数据集自动回退 eager 以保证总墙钟最快；缓存热时每个新进程仍有约 14s 编译加载
>   开销，首次冷编译约 70s。浮点融合不改变精度设置，但可能改变极少数边界分数/检出，
>   要求与 eager 逐位一致时显式设 `compile: false`（约 81.8ms/img）。
> - `detect.input_size`（可选，须为 patch=14 的倍数，如 896/784）：896 实测 128 图
>   detect 阶段 11.35→9.59s（约 -16%），与原生 1008 相比框匹配 IoU≥0.5 占 93.2%、
>   匹配框平均 IoU 0.872、平均分数差 0.030；属于降精度加速项，默认不启用。
> - `detect.half: true`（bf16 权重）：实测速度基本不变（约 81.7 vs 80–81ms/img），
>   显存约省 2.5GB，分数有约 0.01~0.03 差异；仅在显存受限时使用。
> - `detect.fast_preprocess: true`：仅提速 CPU 预处理（本机 1080p 约 4ms/img 已被预取
>   线程隐藏，对当前吞吐无收益；4K/CPU 紧张场景才明显），cv2 重采样与 torchvision
>   存在轻微像素差异。
> - 多卡 `--gpus N`：动态队列 worker 在后台 claim/decode 线程中提前完成下一批 SAM3
>   预处理（与上一批 GPU 推理重叠），并按 worker 数分摊 OMP/MKL/OpenBLAS 线程预算
>   避免 8 进程线程超订。A100 8 卡 1024 图实测稳态任务窗口 10.2~10.4s（约 100 img/s，
>   接近 8× 单卡线性），含 8 worker 并行加载启动的总耗时 23.3s（启动约 13s，大图集
>   摊薄）；单卡 `--gpus 1` 128 图稳态窗口 10.32→9.89s（约 -4%）。
> `stream_overlap` 自动策略仅在有多个 decoder group（如 5 类×8 图=40≤decode_batch 64
> 为单 group）时开启，5 类场景自动关闭无性能损失。
> **多分辨率基准（每类 512 图，A100 80GB，5 类，全精度默认链路）**：
> 1080P(1920×1080) detect 41.88s / 81.8ms/img / 12.23 img/s；720P(1280×720) 41.83s /
> 81.7ms/img / 12.24 img/s；640P(960×640) 41.85s / 81.7ms/img / 12.24 img/s
> （640×480 VGA 同样 41.82s / 81.7ms/img / 12.24 img/s）；
> 三种分辨率稳态 GPU 采样利用率均 100%，吞吐一致——SAM3 预处理会统一 resize 到
> 1008×1008，源图分辨率只影响 CPU 解码/后处理（已被预取与异步流水线隐藏）。
> 因源图缩放后像素内容不同，检出数为 1080P 1675 vs 720P/640P 1699（如需最高检出
> 一致性请使用原始分辨率图像）。
> **版本吞吐对比（512 图 1080P，5 类，默认全精度 eager，输出均为 1675 条标注）**：
> v1.34.0 detect 45.58s（11.2 img/s，总墙钟 54.6s）、v2.5.0 45.65s（11.2 img/s，54.7s）、
> v3.3.0 43.14s（11.9 img/s，52.2s）、当前版本 41.96s（**12.2 img/s，51.1s**）；
> 当前较 1.x/2.x 最新版 detect 吞吐约 **+8.7%**，较 v3.3.0 +2.8%。

> 本机真机基准补充（A100 80GB，`/data/datasets/grand_tour_dataset` 1920×1080 实图，
> 只读源数据复制到临时目录，未改动原始数据）：
> - ROI 掩码裁剪（SAM3 8 提示，crop_masks）：v1.30 的 50% 阈值分块 120.8ms/img、
>   v1.31 全 ROI 分块 124.8ms/img、本版批量插值+裁剪 113.7ms/img，输出逐像素一致
>   （全 ROI 分块在 1080p/4K 大目标上因逐像素 gather 变慢，已替换为 chunk 批量插值）。
> - viz 预览（128 图真实 SAM3 标注，单线程）：`--max-side 640` 12.46→3.26s（3.8×），
>   `--max-side 1280` 12.87→7.18s（1.8×）。
> - 并行 CPU 半预算（模拟 32 核：old workers 8/16 vs new 4/8）：64 图 depth+detect
>   19.6s vs 19.7s（无明显回退）；≥64 核自动上限提升到 32（见性能调优节高核 worker 实测）。
> - 高核 worker 扩展（128 核，1080p 实图）：JPEG 解码 16→24/32 worker 1205→1372 img/s
>   （+14%，64 worker 回落 1131）；深度 PNG 写盘 16→32 worker 303→552 img/s（+82%，
>   64 worker 回落 431）；因此默认自动上限设为 32 并支持 `ASSISTLABEL_MAX_WORKERS` 覆盖。
> - CPU 资源识别：`available_cpu_count()` 以 `sched_getaffinity` 与 cgroup v2/v1 quota
>   取较小值，容器/taskset 下不再按宿主机总核数起线程。
> - `verify --deep`（128 图真实标注、19MB COCO/journal）：摘要从 canonical JSON
>   （sort_keys）改为排序键后的 pickle protocol 5 + SHA-256 前 16 字节，全流程
>   1.81s→1.10s（约 -39%，JSON 解析成为主耗时）。
> - 本轮 PNG 后端与 depth-only 降分辨率 JPEG：见上方性能段实测（PNG 写盘约 2×；
>   深度 PNG 读约 -7%；depth-only 64 图含加载 -6.5%；降分辨率 JPEG 深度误差 ~1%）。
> - 下载与 viz：分块 Range 下载支持 `.part.meta` 跨进程断点续传（只请求缺失 chunk），
>   并支持响应头 SHA-256 自动校验；viz `--max-side 640` 128 图真实标注 3.26s→3.13s
>   （JPEG reduced decode，约 -4%，预览像素尺寸/叠加内容不变）。
> - v2 SQLite/WAL 存储：2000 次 `mark` 顺序写入 0.63s（约 0.32ms/次，含 fsync/WAL 事务），
>   4 线程并发 1000 次 0.32s；detect 批量结果走单事务 `record_detect_batch`。压缩与去掉自动
>   兼容副本后，8 图真实标注三文件 4.5MB → 单 `state.sqlite3` 524KB（约 8.6×）；128 图真实
>   journal 19.3MB zlib level1 压缩到 6.1MB（3.15×）。默认不写 `annotations.json` 等副本，
>   需要时 `assistlabel export --format coco` 生成。
> - `manifest.save()`（50k 记录）：序列化移出锁后并发 `mark()` 最大阻塞 186ms→约 50ms，
>   顺序保存因浅拷贝 228ms→284ms（每阶段一次，换写线程不卡顿）。
> - SAM3 隐式 CUDA 同步消除（v2.5）：transformers `create_bidirectional_mask`
>   在 2D padding mask 上执行 `padding_mask.all()` 判断能否跳过掩码，每次调用都会
>   强制同步（DETR encoder / decoder / mask decoder 每批各 4 次，共 12 次）；现改为
>   直接构造等价的广播 4D key mask 视图（非 SDPA/4D mask 等自动回退原函数）。
>   DETR encoder 原来的 `torch.tensor(spatial_shapes, device="cuda")` 是 pageable
>   H2D 同步复制（每批 4 次），改为按 shape 缓存设备张量；DETR decoder 的
>   `_get_coords` lru_cache 因每次索引生成新的 0-d view 永远 miss（每批 24 次重算），
>   改为按 data_ptr 缓存坐标。8 张 1080p 真实图片 × 8 提示 A/B：输出 131 个检测
>   逐位一致（score/box/mask 最大差异 0）；共享 GPU 环境多轮中位延迟约
>   1230→1105ms（约 -10%，最佳 1096→1073ms），profile 中每批同步阻塞约 0.39s
>   降至 0；`torch.compile` 路径已验证正常编译运行。
> - v3.3 延时与一致性修复：
>   - DA3 mono-sky 后处理改为逐图独立且确定性：上游对整个 `(B,N,H,W)` 计算同一个
>     `sky<0.3` 掩码并用随机 100k 采样求 0.99 分位数，导致独立图像被打包进 batch 时
>     天空区域深度互相影响、重复/换序运行结果不稳定；现按图像独立计算并采用确定性等距
>     采样。真实 4 图 batch vs 单图最大差 4.078m→0.002m（>0.01m 像素 7/4/24/30→0），
>     重复与逆序运行逐位一致；32 图天空填充 GPU 耗时约 5.6ms（约 0.17ms/图）。
>   - CLI/`status` 冷启动链路轻量化：`quiet_progress`、参数 hash/mismatch、分相统计、
>     shard 权重拆到轻量模块，store 延迟导入 annotations（不再为 status 拉起
>     cv2/numpy/runner）；参数一致性检查改为 SQLite `json_extract` 的 C 侧计数，
>     `iter_task_rows(include_extras=False)` 跳过 extras JSON 解码。20k 图合成库
>     `status` 0.77s→0.37s（约 2.1×），CLI import 0.19s→0.09s。
>   - 扫描与启动：`scan_images` 改用 `os.scandir`（复用 DirEntry 类型缓存，20k 文件
>     233ms→80ms）；`output_stem` 碰撞检查走词法前缀快路径（20k 图 ~40ms）；
>     resume 预检/调度用 `done_image_keys` 单次索引查询替代逐图 `is_done`（20k done
>     约 6×20k 次 SQL 查询消失），动态初始化只对仍有 pending 工作的图像计算 shard
>     weight，20k done 库初始化 629ms→239ms。
>   - 真机复验（A100 80GB，128 张 1080p 实图）：单进程 `pipeline: auto` 融合
>     depth+detect 全量 24.7s（含 5.7s 模型加载，10.4 img/s），`verify` 通过、
>     1413 条标注；`--gpus 2 --limit 16` 动态共享队列 32/32 tasks 完成、`verify` 通过。
> - v3.2 SAM3 eager 推理精确优化（逐位一致）：DETR decoder 直接构造包含 presence-token
>   零行的 `[B, heads, Q+1, H*W]` RPB，避免每层两次全尺寸中间 tensor/重排（8 行 decode group
>   下 RPB 3.37→1.80ms/call）；每层只做一次 `output_layer_norm`，且只物化最后一层 box/presence/
>   hidden（下游 head 只用最后一层），真实 4 图×8 提示 63/63 检测 score/box/mask 逐位一致。
>   ViT RoPE 利用相邻频率重复布局改为 `addcmul` 实现（保持 fp32 运算与输出完全一致，减少
>   elementwise kernel）；postprocess 按 target-size 组批量上传 query 并批量提取 low-res bbox
>   （32MB 预算下每组合并一次 host sync，裁剪掩码与全图重建逐像素一致）。真实 A100 共享 GPU
>   多次采样最低延迟约 575→540ms（约 -6%），`torch.compile` 路径验证正常编译运行。
> - v3.1 单进程融合与 status 流式聚合：普通单进程 `run`（无 `--gpus`）在 CUDA 显存满足
>   双模型驻留时默认 `pipeline: auto` 进入 image-centric 融合流水线；真实 A100 4 图 × 8 提示
>   单进程融合验证 `verify` 通过、`phase_stats` wall 0.57s/img（4 图实测，不含模型加载）；
>   `iter_task_rows` keyset 流式扫描 100k task 行约 135ms，status/参数一致性检查不再反复
>   构造完整 record dict。
> - v3.0.1 动态队列/融合流水线修复：v3 200k `work_items` 行下 `claim_work_items` 约
>   201ms→0.6~1.2ms，`work_status(task)` 约 13.7ms→0.04ms（物化计数器）；
>   resume 会重试上次 failed 任务；DA3 预处理移入并行解码 worker（真实 1080p 约
>   3.96ms/张，16 张一批由主线程串行 63ms 改为后台并行）；动态 run 补写 phase_stats，
>   `status` 的 wall s/img 列恢复；`fuse_depth` 内存深度按 PNG uint16 毫米量化语义对齐；
>   worker 孤儿看门狗、stall watchdog、pending 图像数裁剪和设备 pin 解析已覆盖测试。
> - v3 动态调度/image-centric 融合流水线（真实 A100 验证）：4 张 1080p 实图 × 8 提示，
>   单卡 `--gpus 1` 融合模式与单进程阶段式输出一致（63 个标注的类别/score/bbox/depth 中位数
>   逐项相同；depth PNG 最大差 ≤26mm，仅浮点批处理微小差异），且每张源图只解码/哈希一次
>   （阶段式为两次）；`fuse_depth` 直接复用内存深度图。2 卡 `--gpus 2` 共享根
>   `state.sqlite3` 动态队列实测（4 图）同样产出 63 标注/4 深度图，无 shard 目录与 merge 步骤；
>   40 图 mock 4-worker 动态并发压力测试通过，`verify`/`verify --deep` 无问题。
> - depth-only JPEG 降分辨率解码评估：1080p JPEG full 6.28ms → half 3.91ms
>   （quarter 3.08ms）/张，但 DA3 深度平均相对误差 0.96%（quarter 1.63%，max ~3.3m），
>   对深度真值影响不够小，默认保持全分辨率解码，可通过 `depth.jpeg_decode_scale`
>   显式选用（见上方说明）。
> - `numpy 2.4.6`：全量测试通过，真实 DA3/SAM3 流水线已实跑验证（见安装节说明）。

---

## 5. 架构

```
assistlabel/
├── cli.py            # typer CLI（本文件第 3 节的全部命令）
├── runner.py         # 编排器：分相流水线（预取解码/批推理/异步写盘）
├── hub.py            # 模型权重下载源（ModelScope 优先，HF 兜底）
├── qa.py             # 统计报告 + 分层抽样
├── verify.py         # 产物完整性校验（撕裂写/源图变更检测）
├── core/
│   ├── geometry.py   # IoU / NMS / mask<->polygon / COCO polygon segmentation
│   ├── registry.py   # 模型注册表（X-AnyLabeling model zoo 式 YAML）
│   ├── engine.py     # BaseEngine：懒加载 / unload 显存共享；Detection 数据类
│   ├── ontology.py   # 类别名 <-> SAM3 提示词（兼容层，已合并到 run.yaml）
│   ├── config.py     # pydantic 运行配置
│   ├── store.py      # v2/v3 SQLite/WAL 状态+标注+work_items 动态队列（迁移/导出兼容 JSON/COCO）
│   ├── scheduler.py  # v2 统一调度：pending 计划、并行判定、共享预算、取消传播
│   │                 # v3 动态池 worker/claim/fused pipeline 在 runner.py 中复用阶段组件
│   ├── params.py     # 配置参数 hash / 陈旧记录一致性检查（SQLite JSON1 快速路径）
│   ├── phase_stats.py# 分相 wall-time 统计读写（SQLite/JSON 兼容）
│   ├── sharding.py   # 多卡 shard 权重与均衡划分
│   ├── runtime.py    # CLI 进程级环境初始化（quiet_progress）
│   └── pipeline.py   # 旧版 manifest.jsonl 断点续跑 + 单图任务执行（兼容保留）
├── engines/
│   ├── depth_anything.py   # DA2（transformers AutoModelForDepthEstimation）
│   ├── depth_anything3.py  # DA3（官方包，批推理 + 原尺寸回采样）
│   ├── sam3.py             # SAM3（transformers 集成，(图,提示) 对批推理）
│   └── mock.py             # 确定性 mock（无 GPU 全链路测试用）
├── io/
│   ├── dataset.py    # 图像发现 / 内容哈希 / 输出路径约定
│   ├── depth_io.py   # 16-bit PNG(mm) 读写（Windows 中文路径安全）/ 伪彩
│   └── annotations.py# COCO store + RLE 编解码（pycocotools 压缩）+ ultralytics 导出
├── fusion/box_depth.py    # 掩码内深度统计（剔除无效像素）
└── viz/overlay.py         # 检测叠加 / 深度对比图
```

新增引擎只需：继承 `BaseEngine`（load/infer/unload）+ 注册表加一条 YAML。

---

## 6. 开发与测试（无需 GPU）

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]"
pytest tests/ -q   # 367 passed, 9 skipped (GPU/可选依赖测试自动跳过)
```

测试覆盖：几何（IoU/NMS/掩码转换 roundtrip）、标注格式（COCO store、RLE、
ultralytics 导出）、ontology 解析与错误、深度量化 roundtrip、manifest 断点续跑、
注册表、配置校验、CLI 帮助查询，以及 **mock 引擎端到端**
（图像→深度+检测→COCO+语义→导出→QA 全链路）。

---

## 7. 许可说明

- 本工具代码：MIT
- SAM3 权重：Meta 自定义 SAM License（商用前请核对 LICENSE）
- Depth Anything V2 权重：Apache-2.0
- Depth Anything 3 代码：Apache-2.0；权重分许可——本工具收录的
  DA3METRIC-LARGE / DA3MONO-LARGE 为 Apache-2.0（GIANT/LARGE 系列为
  CC BY-NC 非商业，未收录）
