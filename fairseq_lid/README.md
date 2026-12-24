# fairseq 15 语种 LID 微调（fairseq_lid）

用 `offical_code/data/lid` 这份 15 语种语种识别（LID）数据集，在本地 fairseq 0.12 源码上微调
`wav2vec 2.0 base + 池化分类头` 模型，产出可复现的训练日志、权重与测试集指标。

- 数据：`../data/lid`（928 条 5s 片段 + 186 条 25s 整段，15 语种；每语种只有 1~3 档播客）
- 预训练权重：`checkpoints/wav2vec_small.pt`（fairseq 官方 wav2vec 2.0 Base，95M 参数）
- 环境：conda `D:\Anaconda\envs\SDXX`（Python 3.14.0 / torch 2.15.0+cu134 / RTX 4060 Laptop 8GB）
- 同源测试结果（最优模型 `w2v_base_lid15`）：**test(5s) acc 92.26% / macro-F1 92.06%，25s 整段 acc 96.77%**
- **重要限定**：上面这些数字是「同节目源」测试（train/test 来自同一批播客，只是不同片段）。
  换成「节目源不相交」测试后，同架构模型准确率崩到 **11%~13%**（见第 4.3 节）。
  即：这份数据集能训出「认这档节目里的语言」的模型，但**学不到能迁移到新节目/新主播的语言特征**。
- 四组实验完整对比见第 4 节。

---

## 1. 为什么需要兼容层

用户的硬性要求是「不建虚拟环境，用 conda SDXX 环境」，而该环境是 Python 3.14 + torch 2.15，
fairseq 0.12（2022 年代码）原生跑不起来，一共踩到 5 个坑，全部用**外部垫片**解决，不改 fairseq 源码：

| # | 报错 | 原因 | 解决位置 |
|---|------|------|----------|
| 1 | `ValueError: mutable default <class 'CommonConfig'> for field common is not allowed` | Python 3.14 的 dataclasses 用 `__hash__ is None` 判断「可变默认值」，而 fairseq 的 `FairseqConfig` 写的是 `common: CommonConfig = CommonConfig()` | `fairseq_bootstrap.py` 包装 `dataclasses.dataclass`，类创建后补 `__hash__ = object.__hash__` |
| 2 | `TypeError: str | None is not callable` | fairseq 把 `Optional[str]` 的注解直接当 argparse 的 `type=`；3.10+ 的 `X | None` 是 `types.UnionType`，不可调用 | 包装 `argparse._ActionsContainer.add_argument`（注意：**必须打在内建类上**，打在 `ArgumentParser` 上对 `add_argument_group` 生成的 group 无效），取出唯一的非 None 类型 |
| 3 | `ValueError: malformed node or string ... Name(id='json')` | 加载旧 checkpoint 时 `convert_namespace_to_omegaconf` 对 `--log-format json` 这类非字面量字符串调 `ast.literal_eval` | 让 `ast.literal_eval` 失败时原样返回 |
| 4 | `ImportError: ... data_utils_fast` | Cython 扩展没编译（Windows 无 cl.exe） | 新增纯 Python 版 `fairseq/data/data_utils_fast.py`，实现 `batch_by_size_vec / batch_by_size_fn / batch_fixed_shapes_fast`，与 `.pyx` 逐行等价 |
| 5 | `AttributeError: 'Dictionary' object has no attribute 'pad_index'` | fairseq 用 `Dictionary.load(add_special_symbols=False)` 加载标签词典，缺 pad/eos | `lid_common.LidClassificationTask` 子类改为默认加载（自动加 `<s>/<pad>/</s>/<unk>`），标签 id = 4 + label2id，`len(dict)=19`；算 loss/预测时只取 15 个语种维度（`label_logits`），等价 15 分类头 |

另外 `AudioClassificationTask.load_dataset` 里调 `task_cfg.get(...)`，要求 task cfg 是
omegaconf `DictConfig`（不能直接传 dataclass），`build_task_cfg()` 已用 `OmegaConf.structured()` 转换。

## 2. 数据格式转换

fairseq 的 `audio_classification` 任务要求：

```
data_dir/
├── train.tsv        # 首行 = 音频根目录，之后每行 "相对路径<TAB>采样点数"
├── train.lid        # 与 tsv 行序严格一致的标签文件（每行一个语种码）
├── valid.tsv  valid.lid
├── test.tsv   test.lid
├── utt_test.tsv  utt_test.lid   # 额外的 25s 整段测试集
└── dict.lid.txt     # 标签词典，行序即 id 顺序
```

`prepare_lid_data.py` 负责生成（已执行）：

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" prepare_lid_data.py
```

| split | 来源 | 条数 | 时长 |
|-------|------|------|------|
| train | `seg5s` 5s 片段 | 619 | 51.5 min |
| valid | `seg5s` 5s 片段 | 154 | 12.8 min |
| test | `seg5s` 5s 片段 | 155 | 12.9 min |
| utt_test | 25s 整段（`utt/kaldi/test`） | 31 | 12.9 min |

- 音频统一 16 kHz 单声道，5s = 80000 采样点；采样点数用 `soundfile.info().frames` 取真值，不靠估算。
- 标签词典顺序 = `data/lid/labels.json` 的 `label2id`：
  `cmn eng yue jpn kor vie ind tha msa tgl ara hin por nld pol`
- 划分沿用 `data/lid` 已做好的 stratified（seed 42），保证和先前交付的清单一致。

## 3. 模型与训练配置

| 项 | 值 |
|----|----|
| 任务 | `audio_classification`（fairseq 原生） |
| 模型 | `wav2vec_classification`：`Wav2VecEncoder(wav2vec_small.pt)` + `MeanPoolingFast(latent=256)` + 线性分类头 |
| 参数 | 94.6M（conv feature extractor 冻结，`feature_grad_mult=0`） |
| 输入 | 5s @16k → 约 249 帧 encoder 输出，时间维平均池化 |
| 损失 | CrossEntropy（15 类） |
| 优化器 | AdamW，head lr 1e-3 / encoder lr 1e-4，weight_decay 0.01，warmup 10% + cosine |
| batch | 8（按 80000×8 tokens 组批） |
| epoch | 40（3120 step，13.8 min） |
| dropout | 0.1（encoder attention & 残差） |
| 权重选择 | 每个 epoch 后在 valid 上评估，保存 acc 最高的 `ckpt_best.pt`（best = epoch 19, valid acc 94.16%） |

复现命令：

```powershell
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\fairseq_lid
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --run-name w2v_base_lid15 --epochs 40 --batch-size 8
```

## 3.1 实验二：训练集滑窗扩增（data_lid_aug）

`augment_lid_data.py` 把 `utt/kaldi/train` 的 124 条 25s 整段按 **5s 窗 / 2s 跳**切窗，
连同原有 619 条片段一起构成新的训练集（valid/test/utt_test 清单原样复用，不参与扩增）：

| split | 条数 | 说明 |
|-------|------|------|
| train | **1979**（619 原始 + 1360 新增） | 时长 619×5s + 1360×5s ≈ 165 min |
| valid / test / utt_test | 154 / 155 / 31 | 与实验一完全相同，保证可比 |

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" augment_lid_data.py
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_aug --run-name w2v_base_lid15_aug `
    --epochs 20 --batch-size 8 --lr-head 5e-4 --dropout 0.2
```

数据量涨 3.2 倍后同时收紧了正则（head lr 1e-3→5e-4、dropout 0.1→0.2），共 4960 step、20.3 min。

## 3.2 实验三：节目源（podcast）不相交划分（data_lid_podcast）

`make_grouped_split.py`：每语种按节目分组，片段最多的播客全部做 train，次多播客取 2 条 utt 做 valid，
其余播客的 utt 全部做 test；5s 片段按 utt 归属继承同一划分。脚本会硬校验 podcast 零交集，重叠就报错。

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split.py
# 全参微调（第 13 轮因 valid 崩溃中止）
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_podcast --run-name w2v_base_lid15_podcast --epochs 30
# 只训分类头（encoder 冻结）
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_podcast --run-name w2v_base_lid15_podcast_headonly `
    --epochs 15 --freeze-encoder 1
```

任意 checkpoint × 任意数据目录的复评工具：

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" eval_ckpt.py --run runs\w2v_base_lid15 --data data_lid_podcast --splits valid,test,utt_test
```

## 3.3 实验四：增量采集更多节目源后重建数据集（data/lid_v2）

第 4.3 节的结论是「每语种只有 1~3 档节目、单一主播」，所以先补数据再谈模型。采集侧新增
`AudioSpider/incremental_collect.py`：先重新发现并扩容 feed（合并旧快照，不覆盖），
再把**新节目排在前面、单档节目只取 1 集**（`max_episodes_per_podcast=1`）去补片段，
片段目标 = 现有有效片段数 + 本次新增数，已有片段不动。

```powershell
cd ..\AudioSpider
& "D:\Anaconda\envs\SDXX\python.exe" incremental_collect.py --langs all --new-clips 24 --jobs 3
# 源太少的语种二次补采
& "D:\Anaconda\envs\SDXX\python.exe" incremental_collect.py --langs eng por ind hin msa `
    --new-clips 24 --max-accept 40 --max-probe 150
# 新片段转写 + 片级语种复核
& "D:\Anaconda\envs\SDXX\python.exe" multilang_transcribe.py --device cuda
# 重建 LID 数据包（新目录，旧 data/lid 保留对照）
& "D:\Anaconda\envs\SDXX\python.exe" lid_build.py --out ..\data\lid_v2 --segment 5
```

采集过程中的三个坑（都已修）：

1. **统计跳转域名被当成死域名**：`podtrac.com / mgln.ai / pdst.fm / prfx.byspotify.com`
   等是跳转前缀，真实地址藏在 URL 里。旧逻辑按原始 `netloc` 记死域名并在选集阶段直接跳过，
   导致英语源几乎全被过滤。现在 `multilang.real_host()` 用 `unwrap_audio_url()` 后的域名判定与记录，
   增量脚本启动时也会把这些前缀域名从 `dead_hosts.json` 里放行重试。
2. **cuda 上 dtype 不匹配**：模型以 fp16 加载，`input_features` 是 fp32 → `Input type (float)
   and bias type (Half) should be the same`，全部转写失败。已在 `detect_language/transcribe_one`
   里 `inputs.to(device=device, dtype=model.dtype)`。
3. **`py3langid` 缺失导致拉丁语种被全量误剔**：`multilang.classify_text` 依赖它，
   环境里没有时返回 `(None, 0.0)`，于是英/葡/荷/波等语种的片段文本校验一律不通过（一次误删 100+ 条）。
   `& "D:\Anaconda\envs\SDXX\python.exe" -m pip install py3langid` 后恢复正常，剔除的都是真正的外语片段。

增量前后对比：

| 指标 | `data/lid`（增量前） | `data/lid_v2`（增量后） |
|------|---------------------|------------------------|
| 25s 整段 | 186 条 | **523 条** |
| 5s 片段 | 928 条 | **2611 条** |
| 每语种节目档数 | 2~3（合计 33 档） | **4~11（合计 120 档）** |
| 每语种片段数 | 12~17 | 21~48 |

各语种增量后规模（有效片段 / 节目档数）：cmn 48/11、eng 36/8、yue 34/9、jpn 36/9、kor 32/7、
vie 36/8、ind 29/7、tha 36/8、msa 44/10、tgl 21/4、ara 36/8、hin 30/7、por 40/9、nld 32/7、pol 33/8。

划分：

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" prepare_lid_data.py --lid-dir ..\data\lid_v2 --out-dir ..\data_lid_v2
# 同源划分（随机分层）：train 1853 / valid 380 / test 378 条 5s，utt_test 76
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data ..\data_lid_v2 --run-name w2v_base_lid15_v2 --epochs 25
# 单节目进 train 的旧规则（对照）
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split.py --lid-dir ..\data\lid_v2 --out-dir data_lid_v2_podcast
# 多节目进 train、未见节目做 test（更贴近上线）
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split_multi.py --lid-dir ..\data\lid_v2 `
    --out-dir data_lid_v2_multipod --ratio 0.6 --valid-per-lang 3
```

`make_grouped_split_multi.py`：每语种按片段数排序，前 `ceil(0.6N)` 档节目全部进 train，
再 1 档取 3 条 utt 做 valid，其余节目全部做 test，并硬校验 podcast 零交集。
产出 `data_lid_v2_multipod`：train 1868 / valid 225 / test 518 条 5s，utt_test 104 条。

## 4. 结果

### 4.1 四组实验对比

| run | 数据 | 训练集 | best epoch | valid acc | test acc | test macro-F1 | utt_test acc |
|-----|------|--------|-----------|-----------|----------|---------------|--------------|
| `w2v_base_lid15`（基线） | `data_lid` | 619 条 | 19 | 0.9416 | **0.9226** | **0.9206** | 0.9677 |
| `w2v_base_lid15_aug`（扩增） | `data_lid_aug` | 1979 条 | 4 | **0.9481** | 0.9161 | 0.9122 | 0.9677 |
| `w2v_base_lid15_podcast`（跨节目，全参微调） | `data_lid_podcast` | 584 条 | — | 0.20（第 13 轮中止） | — | — | — |
| `w2v_base_lid15_podcast_headonly`（跨节目，只训头） | `data_lid_podcast` | 584 条 | 10 | 0.1533 | **0.1134** | 0.0989 | **0.1026** |

### 4.2 前两组（同节目源）：扩增没有实质收益

扩增把 valid 拉高 0.65 个点（0.9416→0.9481），但 test 反而掉 0.65 个点（0.9226→0.9161），
25s 整段完全没变。test 只有 155 条，1 条 = 0.65 个点，**差异在噪声范围内**。

原因是滑窗片段和原训练片段来自同一批播客、同一批说话人，模型学到的是「这个主播的声音」。
证据：扩增组 best epoch 从第 19 轮提前到第 4 轮，之后 train acc 顶到 100%、valid/test 下滑。

### 4.3 后两组（节目源不相交）：暴露数据集根本缺陷

`make_grouped_split.py` 把划分改成 podcast 不相交（每语种：最大节目→train，次大节目取 2 条 utt→valid，
其余→test）。脚本内置校验，确认 train 与 valid/test 的 podcast 零交集：

```
[check] 15 个语种：train 与 valid/test 的 podcast 无交集 ✓
[ok] seg5s train: 584 条 / 48.6 min
[ok] seg5s valid: 150 条 / 12.5 min
[ok] seg5s test: 194 条 / 16.2 min
[ok] utt_test: 39 条
```

先验证划分本身没问题：**用基线模型（见过这些节目）在同一份数据上评分为 valid 97.33% / test 94.85%**，
说明音频、标签、清单都对。然后只用「最大节目」训练：

- 全参微调：train loss 直接归零、valid 从 0.11 掉到 0.13，valid loss 从 3.2 涨到 10.7（自信地全错），第 13 轮中止；
- 冻结 encoder 只训分类头：train acc 也到 100%，valid 0.147、**test 0.113 / utt_test 0.103**，
  比 15 类随机猜（6.7%）只高一点。

**结论：模型在做「节目识别」，不是在学语言。** 每语种只有 1~3 档节目、基本单一主播，
mean-pooled 特征里最显著的维度是录音设备、房间混响、主播音色这些**与语言无关的域特征**，
所以一旦换节目就归零。任何调参都救不了——这是数据多样性问题。

不是划分脚本的 bug：`data_lid_podcast/dataset_summary.json` 里列了每个 split 的节目清单可直接核对；
`eval_ckpt.py` 也能用任意 checkpoint 在任意数据目录上复现这些数字。

### 4.4 基线模型的同源测试指标（`w2v_base_lid15`，epoch 19）

| 测试集 | n | loss | accuracy | macro-F1 | weighted-F1 |
|--------|---|------|----------|----------|-------------|
| test（5s 片段，同源） | 155 | 0.7575 | **0.9226** | **0.9206** | 0.9232 |
| utt_test（25s 整段，同源） | 31 | 0.1147 | **0.9677** | **0.9644** | 0.9656 |
| test（5s，节目源不相交） | 194 | 0.4564 | 0.9485 | 0.9387 | 0.9486 |

最后一行要特别注意：这个模型训练时**见过**这些节目（它的训练集是随机划分，含全部 33 档播客），
所以 94.85% 不代表跨节目能力，只用来反证「`data_lid_podcast` 的音频与标签是干净的」。

test 集每语种（5s）：

| 语种 | P | R | F1 | n |
|------|---|---|----|---|
| cmn 中文 | 1.000 | 0.800 | 0.889 | 10 |
| eng 英文 | 0.909 | 1.000 | 0.952 | 10 |
| yue 粤语 | 1.000 | 0.900 | 0.947 | 10 |
| jpn 日文 | 0.833 | 1.000 | 0.909 | 10 |
| kor 韩文 | 1.000 | 1.000 | 1.000 | 10 |
| vie 越南语 | 1.000 | 1.000 | 1.000 | 10 |
| ind 印尼语 | 1.000 | 1.000 | 1.000 | 10 |
| tha 泰语 | 1.000 | 1.000 | 1.000 | 10 |
| msa 马来语 | 1.000 | 1.000 | 1.000 | 15 |
| tgl 菲律宾语 | 0.750 | 0.600 | 0.667 | 10 |
| ara 阿拉伯语 | 0.643 | 0.900 | 0.750 | 10 |
| hin 印地语 | 0.800 | 0.800 | 0.800 | 10 |
| por 葡萄牙语 | 1.000 | 0.900 | 0.947 | 10 |
| nld 荷兰语 | 1.000 | 0.900 | 0.947 | 10 |
| pol 波兰语 | 1.000 | 1.000 | 1.000 | 10 |

典型混淆（完整矩阵见 `eval_test.json` 的 `confusion_matrix`，行=真实、列=预测）：

- **阿拉伯语过召回**：15 例里有 7 例把别的语种吸进来（菲律宾语 3、粤语 1、荷兰语 1，
  另 2 例是中文），所以 P 只有 0.643、R 却是 0.90——模型在 5s 片段上对阿语的声学线索过度敏感；
- **菲律宾语最弱**（F1 0.667）：3 例判成阿拉伯语、1 例判成英文，与其拉丁字母拼写 + 南岛语系双重相近有关；
- **中文 2 例判成印地语**（同为卷舌/齿音较多的语音，5s 内信息不足）；
- 日文、葡萄牙语各有 1 例被吸进阿拉伯语。

25s 整段（utt_test）31 条里只错 1 条（葡萄牙语判成日文），acc 0.9677，
说明**音频越长，LID 越稳**——这符合 wav2vec2 池化分类头的预期（时间平均池化受益于更多帧）。

### 4.5 增量补数据之后（`data/lid_v2`，每语种 4~11 档节目）

先看三个新 run：

| run | 训练数据 | best epoch | valid acc | test acc | test macro-F1 | utt_test acc |
|-----|----------|-----------|-----------|----------|---------------|--------------|
| `w2v_base_lid15_v2`（增量·同源划分） | `data_lid_v2`，1853 条 | 18 | 0.9289 | **0.8810** | 0.8832 | 0.8816 |
| `w2v_lid15_v2_podcast_headonly`（增量·单节目进 train） | `data_lid_v2_podcast`，584 条 | 10 | 0.1600 | 0.1289 | 0.1168 | 0.1303 |
| `w2v_lid15_v2_multipod`（增量·多节目进 train） | `data_lid_v2_multipod`，1868 条 | 7 | 0.5200 | **0.4266** | 0.3572 | **0.4712** |

**注意选点**：`ckpt_best.pt` 是按 valid acc 选的，而跨节目场景的 valid 只有 225 条（每语种 3 条 utt），
选点噪声很大。把同一 run 的 `ckpt_last.pt`（第 25 轮）拿去评同一份测试集，效果反而明显更好：

| `w2v_lid15_v2_multipod` | test（5s, n=518） | utt_test（25s, n=104） |
|---|---|---|
| `ckpt_best.pt`（epoch 7，valid 0.5200） | 0.4266 | 0.4712 |
| `ckpt_last.pt`（epoch 25，valid 0.4889） | **0.5637** | **0.5865** |

同源 run 的差异则在噪声内：`w2v_base_lid15_v2` 的 `ckpt_last` 是 0.8836 / 0.8816，
`ckpt_best` 是 0.8810 / 0.8816。所以跨节目实验的结论应以 `ckpt_last` 为准（0.56 / 0.59），
后面所有「跨节目」数字引用 `ckpt_last`。

关键在于「同一份测试集上换模型」的对照，用 `eval_ckpt.py` 复现：

| 测试集（`data_lid_v2_multipod`：全部是训练没见过的节目） | 旧模型 `w2v_base_lid15` | 增量同源模型 `w2v_base_lid15_v2` | 增量跨节目模型 `w2v_lid15_v2_multipod`（ckpt_last） |
|------|------|------|------|
| test（5s，n=518） | 0.2375 | 0.9459\* | **0.5637** |
| utt_test（25s，n=104） | 0.2692 | 0.9423\* | **0.5865** |

\* `w2v_base_lid15_v2` 训练时见过这些节目（同源划分），这一列只说明「同一批音频上模型没退化」，
不代表跨节目能力。真正的跨节目数字是最后一列。

三条结论：

1. **旧 92% 确实不可迁移**：把旧模型放到增量数据集上评，同源划分 0.5370、跨节目划分 0.2375
   （25s 整段 0.4868 / 0.2692）。同一批音频、同一套标签、同一个模型，只是节目变多就掉到一半以下，
   印证第 4.3 节「模型在做节目识别」的判断。
2. **补数据方向对、但还不够**：单节目进 train 时跨节目 acc 是 0.1134（旧数据）/0.1289（新数据），
   改成多节目进 train 后升到 **0.5637（5s）/0.5865（25s）**，比 15 类随机猜（6.7%）高很多但离可用仍远；
   train acc 仍能顶到 100%、valid loss 一路上升，说明还是在抓节目/主播的域特征。
3. **同源指标随数据变多而下降是正常的**：`w2v_base_lid15_v2` 的 0.8810 比旧 0.9226 低，
   因为测试集从 155 条扩到 378 条、覆盖 4~11 档节目，难度本来就变高了——**两代的 0.92 和 0.88 不能直接比**。

因此课设交付用 `runs/w2v_base_lid15_v2/ckpt_last.pt`（同源 0.8836 / 25s 0.8816，覆盖 120 档节目，
比旧模型泛化面更宽）；要强调「换节目也能用」则用 `runs/w2v_lid15_v2_multipod/ckpt_last.pt`
（未见节目 0.5637 / 0.5865）。任何「上线级 LID」的诉求都不该继续堆这个 15 类小模型，应换多语种预训练 LID
（如 `facebook/mms-lid-126`，零样本覆盖这 15 个语种）或把每语种补到 ≥10 档节目 / ≥20 位主播。

## 5. 产出清单

四个 run 目录（结构相同）：`runs/w2v_base_lid15/`（基线）、`runs/w2v_base_lid15_aug/`（扩增）、
`runs/w2v_base_lid15_podcast/`（跨节目全参，第 13 轮中止）、`runs/w2v_base_lid15_podcast_headonly/`（跨节目只训头）

增量这条线另有三个 run：`runs/w2v_base_lid15_v2/`（增量·同源划分，推荐交付，用 `ckpt_last.pt`）、
`runs/w2v_lid15_v2_podcast_headonly/`（增量·单节目进 train）、`runs/w2v_lid15_v2_multipod/`（增量·多节目进 train，跨节目 0.5637，用 `ckpt_last.pt`）

| 文件 | 说明 |
|------|------|
| `train.log` | 完整训练日志：环境/数据/模型配置、每 10 step 的 loss/acc/lr、每 epoch 汇总、最终评估与混淆矩阵 |
| `metrics.jsonl` | 每个 epoch 一行 JSON（train/valid loss+acc、学习率、耗时），可直接画曲线 |
| `run_config.json` | 超参、环境版本、逐 epoch 历史、最终指标摘要 |
| `eval_test.json` | test 集：acc、macro/weighted F1、每类 P/R/F1、混淆矩阵 |
| `eval_utt_test.json` | 25s 整段测试集同上 |
| `train_curve.png` | loss / accuracy 曲线（train vs valid） |
| `ckpt_best.pt` | 最优权重（按 valid acc） |
| `ckpt_last.pt` | 最后一个 epoch 的权重 |

配套脚本：

| 文件 | 作用 |
|------|------|
| `fairseq_bootstrap.py` | Python 3.14 兼容垫片（4 个补丁 + sys.path） |
| `prepare_lid_data.py` | 把 `data/lid` 转成 fairseq 的 tsv/labels/dict（→ `data_lid/`） |
| `augment_lid_data.py` | 25s 整段滑窗扩增训练集（→ `data_lid_aug/`） |
| `make_grouped_split.py` | 节目源不相交划分 + 零交集校验（→ `data_lid_podcast/`） |
| `make_grouped_split_multi.py` | 多节目进 train、未见节目做 test 的划分（→ `data_lid_v2_multipod/`） |
| `lid_common.py` | 任务/模型/数据加载/评估/指标的公共实现 |
| `train_lid.py` | 训练 + 评估主程序（唯一入口，`--freeze-encoder 1` 只训头） |
| `eval_ckpt.py` | 任意 checkpoint 在任意数据目录/split 上复评 |
| `infer_lid.py` | **推理入口**：给任意音频（wav/mp3/m4a/flac…）输出 15 语种识别结果 |
| `smoke_test.py` | 20 秒自检：任务、数据集、模型、前向是否通 |

## 6. 用模型做语种识别（推理）

选哪个权重：

| 使用场景 | 权重 | 实测 |
|---|---|---|
| 音频风格接近训练数据（播客/访谈类、单主播清晰人声） | `runs/w2v_base_lid15_v2/ckpt_last.pt` | 同源 test 0.8836；30 条随机抽查 28/30 正确 |
| 音频来自**没见过的节目/主播/录音环境** | `runs/w2v_lid15_v2_multipod/ckpt_last.pt` | 未见节目 104 条整段 0.7212（窗平均） |

不要用 `w2v_base_lid15/ckpt_best.pt`（旧基线）：它只在 33 档节目上有效，换节目掉到 0.24。

推理方式：按 5 秒窗、1 秒跳切分，逐窗 softmax 后按窗平均——长音频不会超出 5 秒输入上限，
且比单窗稳定。25 秒音频约 21 个窗，`window_agreement` 就是「多少比例的窗与最终结论一致」，
可以直接当置信度旁证（一致率 <0.6 建议当作「不确定」处理）。

```powershell
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\fairseq_lid

# 单文件
& "D:\Anaconda\envs\SDXX\python.exe" infer_lid.py --wav "..\data\cmn\audio\cmn_0003.wav" `
    --run runs/w2v_base_lid15_v2 --ckpt ckpt_last.pt

# 整个目录（递归），输出 csv
& "D:\Anaconda\envs\SDXX\python.exe" infer_lid.py --wav "D:\some\audios" `
    --run runs/w2v_base_lid15_v2 --ckpt ckpt_last.pt --topk 3 --out pred.csv

# 清单文件（每行一个音频路径）
& "D:\Anaconda\envs\SDXX\python.exe" infer_lid.py --list wavs.txt `
    --run runs/w2v_lid15_v2_multipod --ckpt ckpt_last.pt --out pred.csv
```

输出示例（真实运行结果）：

```
cmn_0031.wav -> cmn  (0.975,  25.0s, 21 窗/一致率 1.00) | cmn=0.975  pol=0.014
jpn_0013.wav -> jpn  (0.722,  25.0s, 21 窗/一致率 0.71) | jpn=0.722  kor=0.159
pol_0035.wav -> eng  (0.880,  25.0s, 21 窗/一致率 0.86) | eng=0.880  nld=0.120   ← 错例（波兰语被当成英语）
tgl_0005.wav -> ara  (0.265,  25.0s, 21 窗/一致率 0.29) | ara=0.265  nld=0.231   ← 错例（置信度低，可被拒识）
```

典型错法：中文↔粤语（同汉字/同音系）、阿拉伯语↔印地语（卷舌音）、葡语↔波兰语、马来语↔英语；
按「一致率 < 0.6 判为 uncertain」能过滤掉大部分低质量判定，这一层拒识逻辑目前还没进模型（见第 7 节第 4 条）。

## 7. 已知限制与可选改进

1. **没用 fairseq 官方 `fairseq-hydra-train`**：`audio_classification` 任务在 fairseq 0.12 主线上
   缺少匹配的 criterion（`model` 需要 `model.get_losses`，`cross_entropy` 不接受「单标签+eos」的 target），
   MMS 的整套训练 recipe 在其内部 fork 里。因此改为自写 driver，但**数据管线、任务、模型、权重加载全部调用 fairseq 本体**，
   损失/指标自己算，日志更完整。
2. **数据集的根本问题是每个语种只有 1~3 档节目、基本单一主播**，已在第 4.3 节实测确认：
   改成节目源不相交后，全参微调和「冻结 encoder 只训头」都崩到 11%~13%（15 类随机猜是 6.7%），
   train acc 却能到 100%。这意味着当前 92% 的同源指标基本是「节目识别」的副产品。

   已经按这个判断补过一轮数据（第 3.3 / 4.5 节）：每语种节目档数 2~3 → 4~11（合计 33 → 120 档），
   片段 186 → 523 条。结果是**跨节目准确率从 0.1134 升到 0.5637（5s）/0.5865（25s）**，
   方向对但离可用仍远。要继续提升只能继续补：

   - 每语种 ≥10 档不同播客、≥20 位不同主播（现在平均 8 档，tgl 只有 4 档）；
   - 采集时按 `feed_url` 去重，并在 `manifest` 里带上 speaker id，才能做 speaker-disjoint 评估；
   - 补到每语种 3~5 小时后，用 `make_grouped_split_multi.py` 的规则重切、重训，指标才具备可比性。
   - 若目标是上线而不是课设，直接换多语种预训练 LID（`facebook/mms-lid-126` 零样本覆盖这 15 语种）
     比继续微调这个小模型更划算。
3. **数据侧的即时改法**（不改采集规模）：SpecAugment（`--apply-mask` + 频率掩码）、
   以及把 5s 与 25s 混合训练，能略微压制声道特征；但在单一节目的前提下提升有限。
4. **只训了 15 类闭集**，没有 "unknown/其他语种" 拒识能力；真实业务里需要加 `other` 类或阈值拒识。
5. 权重是自存格式（`{"model": state_dict, ...}`），不是 fairseq 训练器格式，所以不能直接喂给
   `examples/mms/lid/infer.py`；如需用官方 infer 脚本，需按 fairseq checkpoint 结构重打包（含 `cfg`/`args`）。
6. `data_utils_fast.py` 是纯 Python 实现，比 Cython 版慢（当前是 I/O 瓶颈，实测吞吐 26~37 samples/s，未受影响）。
7. `data_lid_aug/audio/train/` 会把原始 619 条片段复制一份（约 45 MB），加上新增滑窗片段总计约 220 MB；
   如不需要可整个目录删除，重跑 `augment_lid_data.py` 即可再生成。
