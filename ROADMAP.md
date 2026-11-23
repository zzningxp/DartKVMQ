# DartKVMQ Roadmap

目标：一个代码库 + 一套统一 benchmark，复现三个 KV-cache 压缩方法（RDKV / KVarN / RAQ-MLA→MHA），面向**标准 MHA(GQA) 模型**，然后迭代我们自己的方法。

**验收原则（用户要求）**：每个方法开发完成后，必须至少对齐原论文的**一个具体实验**（"对齐实验"）——同模型、同任务、同预算口径下，复现数字应落在论文数字附近（容忍采样噪声）。MLA 原生实验放二期，一期用 MHA 等价设置对齐方法学结论。

## 方法清单（原 README 信息迁入，2026-11-10；README 保持空白——仓库已公开，细节不外写）

| # | 方法 | arXiv | 类型 | 官方代码 / 复现位置 |
|---|------|-------|------|----------|
| 1 | RDKV | [2605.08317](https://arxiv.org/abs/2605.08317) | 联合逐出+量化的率失真比特分配（prefill 后反注水） | 论文无代码 → 原生实现 `src/dartkv/methods/rdkv.py` + `alloc/` |
| 2 | RAQ-MLA | [2610.33625](https://arxiv.org/abs/2610.33625) | 角色感知量化（K→score 误差，V→value 误差）+拟合可逆变换；MLA→MHA 适配 | 论文无代码 → P3 待做 |
| 3 | KVarN | [2606.03458](https://arxiv.org/abs/2606.03458) | 免校准 Hadamard 旋转+双轴方差归一化，2-bit，修 decode 累积误差 | `external/KVarN/`（快照，**未跟踪**）；port 在 `src/dartkv/quant/kvarn.py` |
| 4 | SKVQ | [2405.06219](https://arxiv.org/abs/2405.06219) | 离线通道重排（KMeans 校准）+截断动态分组量化+精确滑窗 W=128 | `external/SKVQ/`（快照，**未跟踪**，原在根目录 2026-11-10 移入）；port 在 `src/dartkv/quant|methods/skvq.py` |
| 5 | TQ (TurboQuant) | — | 合作者代码，未集成 | `bt-kvcatch/`（git 跟踪） |
| 6 | ours | — | TBD | — |

基线 KIVI 无官方快照 → 原生实现（`src/dartkv/methods/kivi.py`；与 SKVQ 自带 KIVI_mode 交叉验证过）。

## 目录结构

```
docs/        论文精读、设计决策、实验日志（experiments.md、skvq.md、benchmark.md）
external/    上游快照，gitignore 全忽略（只在本机）：KVarN/、SKVQ/、ifeval_official/、longbench_official/
bt-kvcatch/  合作者的 TurboQuant 代码（TQ，git 跟踪，未集成）
src/dartkv/
  quant/     非对称均匀量化、Hadamard、VarN、SKVQ codec（均与官方逐位对齐）
  alloc/     MCKP 拉格朗日 + Bennett 反注水（RDKV）
  methods/   full / kivi / kvarn / rdkv / skvq（三区分组布局；skvq 为精确滑窗变体）
  cache/     CompressedCache —— HF transformers Cache 路由到方法
  tasks/     benchmark 任务（line_retrieval、longbench、ifeval + ifeval_checker、math500、gsm8k）
  bench.py   统一 runner：model × method × task → results/*.json
scripts/     入口（run_bench.py、smoke_cache.py、calibrate_skvq.py、compare_official.py 等，均为无前缀主流程脚本）
scratch/     临时脚本（_ 前缀的探针/队列驱动/草稿，2026-11-11 自 scripts/ 移出；ROOT 解析与 scripts/ 相同，可从仓库根直接运行）
configs/     实验配置 + skvq_calib/ 重排文件（*.pt 被 gitignore，需要就 git add -f）
tests/       单元测试（CPU、无模型下载；test_skvq.py 依赖 external/SKVQ 快照，缺失则跳过）
results/     实验输出
papers/ data/   论文 PDF / 数据集与校准缓存（均 gitignore）
```

## 快速开始

```bash
PY=/home/daodao/anaconda3/envs/dart312/bin/python
$PY tests/test_methods.py && $PY tests/test_quant_alloc.py && $PY tests/test_skvq.py
# Line-Retrieval 试点（cuda1 + hf-mirror）
$PY scripts/run_bench.py --model Qwen/Qwen3-4B --method kvarn --lines 100 200 --n 20 --tag pilot
```

## 环境（已确认）

- GPU: 2× RTX 5090 32GB (sm_120 Blackwell)。**cuda0 被占用，所有实验用 cuda1**（`CUDA_VISIBLE_DEVICES=1`）。
- conda env: `dart312` → `/home/daodao/anaconda3/envs/dart312/bin/python`（Python 3.12.13, torch 2.9.0+cu128, transformers 5.20.1, triton 3.5.0, datasets 4.8.5; 无 flash-attn/vllm → 用 SDPA）。
- 权限：`.claude/settings.local.json` 白名单（Auto 模式的安全检查服务失效，只能靠显式规则）。

## 统一 benchmark（详见 docs/benchmark.md）

两级：
- **Core（快速迭代）**: GSM8K(200子集) + MATH500 + Line-Retrieval(100–600行) + RULER-NIAH(4k/16k/32k, 3子集)
- **Full（对齐论文/出报告）**: + HumanEval(164) + AIME24 + LongBench子集 + IFEval

统一口径：有效 bits/cached-element (BPE) 或 FP16-equivalent token 预算两者都记录；一律 HF transformers + SDPA，压缩后 dequant→dense attention 保数值等价；性能(速度/显存)测量后置。

## Phases

### P0 — 基础设施（基本完成）
- [x] 论文全文获取+精读笔记（docs/papers/*.md）
- [x] KVarN 源码快照 → external/KVarN（数值细节的 ground truth）
- [x] src/dartkv 骨架：quant 原语（非对称均匀量化、Hadamard、VarN、bit打包、MCKP）、CompressedCache、方法接口（full/kivi/kvarn）
- [x] 单元测试 17/17 通过（tests/test_quant_alloc.py + tests/test_methods.py）：量化 round-trip、VarN 收敛+精确重构、MCKP 预算、Hadamard 保内积、tile 编解码界、16-bit 近无损（防转置/广播回归）、2-bit 下 KVarN<KIVI 误差、三区 sawtooth 布局
- [x] CompressedCache 冒烟（scripts/smoke_cache.py，tiny-Llama @ cuda1）：手动 prefill+decode 循环与 generate() 均通过；kivi/kvarn 分组路径实际触发
- [ ] bench harness（runner + 任务：Line-Retrieval 最先）——P1 一起做
- [ ] 模型下载：Llama-3.1-8B-Instruct（gated，需 HF token）+ Qwen3-4B（ungated，走 hf-mirror）；wikitext 校准集

### P1 — KVarN 复现（最先做：有官方源码可对齐，且无预算耦合）
- 实现：Hadamard(通道) + VarN(双轴) + 2bit RTN；sink=128/组=128/尾=128 三区布局；decode 在线量化
- **KVarN 论文对齐 · Line-Retrieval**（严格）: Llama-3.1-8B-Instruct Line-Retrieval 100–600 行 vs 论文 Tab.4（KVarN 99/98/98/95/91/89; KIVI 98/97/90/84/80/83; FP16 100/99/99/96/93/92）
- **KVarN 论文对齐 · IFEval**: Llama-3.1-8B IFEval strict/loose vs Tab.3（71.0/76.5, FP16 71.1/76.8）
- **KVarN 论文对齐 · MATH500 等**（若加 Qwen3-4B）: MATH500/HumanEval/AIME24 vs Tab.1/2（thinking mode 参数）
- 产出：伪解码(pseudo-decode)累积误差曲线复现（论文 Fig.5 的 Llama 版）

### P2 — RDKV 复现
- 实现：prefill probe(w_t, w_c) + MCKP 反注水 {0,2,4,8,16} + ε表校准 + 压缩 cache（dequant 路径；TriZone 打包/ Triton 后置 P5）
- **RDKV 论文对齐 · LongBench**: Llama-3.1-8B LongBench 16 任务 @64L/128L/512L/1024L vs 论文 Tab.1（1024L avg 49.47, FullKV 49.82; 64L 领先 baseline 2.7）
- **RDKV 论文对齐 · RULER**: RULER 11 任务 @2048L 4k–128k vs Tab.9（4k 98.59; 64k 83.20）
- 基线（统一实现）：SnapKV/AdaKV 可用 kvpress 或自实现（同等 probe S_w=32,w=5）
- 注意：RDKV 是长 prompt 短生成 regime；与 P1 的 decode regime 在统一套件中分别报告

### P3 — RAQ-MLA → RAQ-MHA 适配
- 实现：offline fit（alternating minimization + CG + requantized line search）；K: per-channel INT4 + score-aware A_K（query 侧补偿）；V: per-token INT2 + value-aware A_V（输出侧 d×d 补偿）
- **RAQ 论文对齐 · 方法对比**（MHA 等价）: Llama-3.1-8B 上 KIVI/QuaRot(Hadamard)/RAQ-MHA 同 BPE 对比，趋势对齐 RAQ 论文 Tab.1/3 排序（RAQ > OSCAR/Hadamard > 裸量化）；量化器细节(94% clip, 页调度, BPE 记账)与论文口径一致
- **RAQ 论文对齐 · 角色度量**（方法学核心）: role metric vs M=I vs Hadamard 的 attention-output 误差对比（论文 Fig.5/7：role metric 23.3%→21.1%）
- **二期（MLA 原生）**: DeepSeek-Coder-V2-Lite / Moonlight-16B on cuda1，跑论文 Tab.1 子集验证 fit 算法本身
- 风险最高：fit 成本、per-token M_t 的近似（token 子采样 256/layer）、κ_max/λ 网格超参

### P4 — 统一对比 + 我们的方法
- 全方法 × core benchmark 矩阵（同 BPE 口径归一：每方法报 2.3/3.25/预算曲线）
- 迭代方向（候选）：RDKV 的 decode 阶段再预算化（论文自己指出的 future work）；KVarN 校准免费 + RAQ 角色感知的结合；token-scale 误差与 role-aware 度量的统一
- 真问题坐标（k2v2 口径缺口带来的机会）：2.3 bpe 在长检索上的真实前沿是 84（L100）/75（L200），到 93+ 需 4 bpe——标称 2/2 的 98+ 在我们与独立第三方实现下均不可复现（官方公开代码 2 比特配置直接抛错、社区验证请求无回复），即 2 比特长上下文本是开放问题；K 侧可动杠杆：SKVQ 通道重排在 Llama 未试（Qwen3 上 2/2 从 13 拉到 63）、同预算非均匀比特分配（多数通道 2 比特加离群通道 3–4 比特，平均仍约 2.3）、量化前缩尾已到顶（84），再往上须动档位摆法（非均匀档/对数档）而非范围变换
- 淘汰决策点：若某方法在我们的 MHA 统一套件上无法体现论文优势（复现失败/口径不合），记录原因并降级为基线
- 下一步实验队列（2026-11-14 复现收官后刷新；细节与判决全部见 experiments.md，下表只留未完成项）：
    1. **方向保护方法 MVP（新方法主线）**：K 按查询统计投影分解——前 32 主方向系数 fp16 + 正交 96 维 2-bit（≈5.5 bit/维，无需真值 K，通用基底即可）。oracle 已钉死收益上限（+14/+8.1/+7.8）；MVP 要回答的增量问题：真实存储路径的等价性、m 与冷门维比特的成本-无损边界（冷门 1-bit 能否压到 ~3.6 bit/维）、与 KIVI/KVarN/SKVQ 同 bpe 对比
    2. **失效考卷第二轮**：逐出 × 中段藏针（lost-in-the-middle，测「重要但注意力低」）、链式/对抗行的逐出格、多键降难度重标定（裸模型仅 0.44）；第二轮量化考题：数字回填 @V1.5、链式 @K2/V1.5
    3. RULER 对齐（RDKV 论文行；链式/词频考点已被考卷部分覆盖）
    4. SKVQ 数字级裁决：换 llama2-7b-chat + pre-RoPE + 逐组校准 clip 复刻论文栈对 Table 1（现 Llama-3.1 近似口径 −30% vs 论文 <5%）
    5. 小项：KVarN Fig.5 pseudo-decode 曲线；KIVI/SKVQ 上跑失效考卷（交叉验证「K 敏感是任务属性」）

### P5 — 性能测量（可选后置）
- TriZone 风格打包 + Triton dequant-fused attention；或接 KVarN 的 vLLM 路径做速度对比
- 显存：实际打包存储 vs BPE 理论值

## 当前状态（里程碑式；过程细节见 experiments.md 与 git 历史）

- **2026-11-14 · 三篇论文复现主线全部闭环**：KVarN 对齐行 + k2v2 口径缺口（定位 V@2 加 K≥4 有效比特，issue #28 待作者）；SKVQ 对齐行 + 比特边界（「2 比特」实为 3.0 bpe/g32，头条配置 g128 在 LongBench −30% 未复现论文 <5%）；RDKV 预算曲线 n512/n128/n64 定案（−0.66/−1.91/−3.91，逐出与 K 量化损伤互补）。
- **2026-11-13~14 · 额外实验链完整落地，统一机理成型**：敏感度谱（V@2 全域免费、K@2 画像=任务属性）→ q 谱（各向异性真实但与任务敏感度正交）→ 误差拆半注入（**杀伤全在 q 活跃子空间，冷门 96 维误差五个任务家族全免费；护前 32 维 ≈5.5 bit/维 挽回 +14/+8/+8；通用基底即可**）→ 失效考卷（K 压缩列 4/4 命中，边距敏感假设成立）。一句话机理：**2-bit K 误差大（比特层）→ 落在查询常用方向的那 25% 能量造成几乎全部损伤（几何层）→ 只在薄边距挑选任务上兑现（任务层）；逐出走另一条路（信息摊薄），与之互补**。
- **2026-11-13 · 硬件与基础设施**：双卡 5090 在重载下反复掉卡，定位为散热+功率（已双卡清灰、锁定 400W 地板上限）；bench.py 内建温度反馈节流（DARTKV_TMAX/TRESUME 环境变量，80°C 停 72°C 续）+ 双卡哨兵 + 温度记录器，此后双卡满载长跑稳定。
- **2026-11-11~12 · 跨方法判决**：2.25 bpe 路线两模型家族不成立；V@2→V@1.5→V@1 = 免费→重伤→全灭；L>1000 损伤随长度放大、SKVQ 斜率最陡；MATH500/IFEval/GSM8K 对齐关闭。
- **2026-11-09~10 · 启动与地基**：三篇论文精读、量化原语 + CompressedCache、KVarN/SKVQ/RDKV 接入（codec 与官方逐位/逐元素等价证明）、KVarN Llama 对齐行、k2v2 口径立案。

**当前焦点**：方向保护方法 MVP（见 P4 队列 1）。SKVQ E 块最后一格（multi_news 重试）在跑，跑完即无任何在途实验。

## 遗留问题（跨方法）

1. ~~Llama-3.1-8B-Instruct 的 HF 下载需要 token/镜像？~~ 已探明（2026-11-10）：HF 镜像对 gated 仓库无效；**ModelScope 免 token 可下** `LLM-Research/Meta-Llama-3.1-8B-Instruct`（已验证 config 可拉）。本地 `/mnt/new1t/models/Meta-Llama-3___1-8B` 经行为验证是 **base 版**（复读 prompt、raw 续写），不能做指令评测。用户决定暂不下载 Instruct，先用 Qwen3-4B 推进（MATH500 对齐本就是 Qwen3 实验）。
2. ~~transformers 5.x 的 Cache API 适配~~ 已解决：CompressedCache(DynamicCache) 重写 update(key,value,layer_idx,**kw)，pass 边界用 layer_idx 回绕检测；tiny 模型实测 generate() 可用。
3. RDKV ε 表的校准数据：论文用 LongBench prefill 前缀；我们先用 wikitext，对齐实验时换 LongBench 前缀。
4. LongBench 评测脚本的口径（max_len 截断、chat template）需与 RDKV 论文对齐——他们未完全公开细节，用 LongBench 官方默认。
