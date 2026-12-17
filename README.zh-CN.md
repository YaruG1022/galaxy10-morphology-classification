# 星系形态分类（Galaxy Morphology Classification）

[English](README.md)

使用 Galaxy10 DECaLS 的十类星系图片，比较基于手工特征（handcrafted features）的传统分类方法、从头训练的卷积神经网络（Convolutional Neural Network, CNN），以及预训练卷积神经网络（pretrained CNNs）和视觉变换器（vision transformers）。

本次复现（reproduction）使用固定的 [v2 数据划分（data split）](metadata/data_v2/summary.json)，比较五种传统模型（classical models）、五种图像网络（image networks）和多数类基线（majority-class baseline）。[评估方案（evaluation protocol）](docs/FINAL_EVALUATION_PROTOCOL.md) 记录了实验设置与原集群运行（cluster run）的差异。旧版 v1 结果单独保留。

[12 月复现结果（reproduction results）](docs/reproduction/README.md)列出了与报告逐项对照的分数。ConvNeXt-Tiny 的测试集宏平均 F1 分数（test macro F1 score）为 0.8421，略高于 Swin-Tiny 的 0.8414。Swin-Tiny 的准确率（accuracy）最高，达到 86.27%。

## 用已有预测重建结果

在项目根目录（project root）使用 Python 3.12 执行以下命令。程序会核对[已归档的 72 个文件](reproduction/README.md)，然后重建 12 月 16–17 日的验证集（validation set）和测试集（test set）结果。安装依赖（dependencies）后即可离线运行，无需下载原始数据或使用图形处理器（graphics processing unit, GPU）。

```shell
python -m pip install -r requirements-reproduction.txt
python reproduce_results.py
```

主表保存在 `runs/reproduced_v2/test/table1.csv`。程序会将八张表和测试摘要中的关键数据与[已发布的复现结果（reproduction results）](docs/reproduction/)核对。报告与幻灯片采用 12 月 7 日的 Kamiak 实验。两次实验的数据划分（data split）相同，分数和训练时间有差异。图 9 需要单独完成 40 轮训练（training epochs）。

## 研究问题

- 从基于手工特征（handcrafted features）的传统模型（classical models）到从头训练的卷积神经网络（CNN）和微调的预训练模型（fine-tuned pretrained models），分类效果会怎样变化？
- 对于受扰动星系（Disturbed）和并合星系（Merging），视觉变换器（vision transformers）的召回率（recall）是否高于规模相近的卷积神经网络（CNN）？
- 不同模型容易混淆哪些类别和图片？
- 按类别加权的训练（class-weighted training）能否改善少数类别的表现？

## 比较的方法

| 类型 | 方法 |
| --- | --- |
| 基于手工特征（handcrafted features） | 多项逻辑回归（multinomial logistic regression）、k 近邻（k-nearest neighbors, kNN）、径向基函数支持向量机（Radial Basis Function Support Vector Machine, RBF SVM）、随机森林（random forest）、极端梯度提升（Extreme Gradient Boosting, XGBoost） |
| 从头训练的卷积神经网络（CNN） | 包含五个卷积块（convolutional blocks）的自定义网络 |
| 预训练卷积神经网络（pretrained CNNs） | ResNet-50、ConvNeXt-Tiny |
| 预训练视觉变换器（pretrained vision transformers） | ViT-Small/16、Swin-Tiny |

另设始终预测最多类别的基准方法（majority-class baseline），用于检查结果，不计入上述十种方法。

## 数据与特征（data and features）

### 1. 数据准备（data preparation）

核对原始文件的校验值（checksum）、图片尺寸、数据类型（data types）及类别标注（class labels），检查异常图片和重复图片，并保存排除原因。

共排除 20 张图片：1 张所有像素值相同的图片、17 张冗余截图，以及 2 张相互重叠但类别标注冲突的图片。最终保留 17,655 张。原始文件保持不变，排除决定记录在样本清单（sample manifest）中。重复筛查有范围限制，不能保证所有重复情况均已消除。

所有方法必须使用同一份固定数据划分（data split），当前版本为 data v2：

| 用途 | 图片数 | 原始行号文件（original-row index file） |
| --- | ---: | --- |
| 训练集（training set） | 12,359 | [train_indices.json](metadata/data_v2/train_indices.json) |
| 验证集（validation set） | 2,650 | [validation_indices.json](metadata/data_v2/validation_indices.json) |
| 测试集（test set） | 2,646 | [test_indices.json](metadata/data_v2/test_indices.json) |

比例约为 70/15/15，随机种子（random seed）为 42。上述文件保存的是从 0 开始的原始行号（original row indices），图片仍从同一个原始文件读取，没有复制成三个图片文件夹。

data v2 在不改变排除决定和各类别数量的前提下修正了 v1 的划分。相邻的星系（大多属于同一个并合系统）会出现在彼此的切图里，v1 把其中 47 组分到了不同的划分。data v2 让每组只属于一个划分，在 17,655 个分配中改动了 87 个：验证集和测试集各替换约 1% 的图片（23 张和 24 张），训练集替换 40 张。data v1 保持不变，用于溯源。下文的探索性分析和特征模块基于 v1 训练集计算，建模前需要在 v2 训练集上重新拟合只用训练集的预处理。

完整记录见[数据说明](docs/DATA.md)，逐张图片的保留、排除及划分记录见 [sample_manifest.csv](metadata/data_v2/sample_manifest.csv)。

### 2. 探索性数据分析（EDA）

已生成七张图，涵盖类别数量、每类图片示例、类别平均图片、像素强度、图片通道差异，以及红移（redshift）和像素尺度（pixel scale）。所有基于图片的统计和示例选择只使用训练集（training set）；全体类别数量来自固定的样本清单（sample manifest）。每类使用固定随机种子（random seed）选取四张示例图片。

最多的类别有 2,640 张图片，最少的只有 333 张，相差约 7.93 倍。这种类别不平衡（class imbalance）意味着整体准确率（accuracy）可能掩盖少数类别的问题。图片中的邻近天体、背景和目标大小差异，也可能影响整张图片的统计值。

这些图描述数据特点，没有给出分类性能结论。记录见[探索性分析](docs/eda/README.md)，执行过程见 [01_exploration.ipynb](notebooks/01_exploration.ipynb)。

### 3. 手工特征工程（handcrafted feature engineering）

已为全部 17,655 张保留图片提取颜色统计、形态代理量（morphology proxies）、形状描述量（shape descriptors）、质量标记（quality flags），以及方向梯度直方图（Histogram of Oriented Gradients, HOG）。

每张图片有 54 个数值及质量描述量、1,764 个原始纹理特征（texture features）。缺失值填补（imputation）、标准化（standardization）及主成分分析（Principal Component Analysis, PCA）只从训练数据学习处理参数，将纹理部分压缩为 64 个分量，最终得到每张图片 118 个输入特征（input features）。

- 类别标注（class labels）、原始行号（original row indices）、红移（redshift）、像素尺度（pixel scale）和天空坐标（sky coordinates）均不作为输入特征（input features）。
- 训练图片中没有出现无法计算的数值描述量；2,082 张图片的目标掩膜（target masks）触及预设检测边界，占 16.85%。
- 固定的 64 个主成分（principal components）保留了标准化纹理数据方差（variance）的 42.03%。本次复现固定保留 64 个分量，在每个训练折（training fold）内重新拟合（fit）。
- 形态代理量（morphology proxies）来自显示合成图（display composites），不是经过天文标定的物理测量。
- 训练特征的统一流形逼近与投影（Uniform Manifold Approximation and Projection, UMAP）只用于观察二维分布，没有使用类别标注（class labels）参与拟合（fitting），不能作为分类性能证据。预训练表示（pretrained representations）的统一流形逼近与投影（UMAP）尚未完成。

记录见[特征说明](docs/features/README.md)、[固定配置](configs/features_v1.json)和 [02_handcrafted_features.ipynb](notebooks/02_handcrafted_features.ipynb)。

## 评估规则（evaluation rules）

主要指标为宏平均 F1 分数（macro-averaged F1 score）。传统模型（classical models）使用原始描述量（raw descriptors），在分层分组五折交叉验证（stratified five-fold group cross-validation）的每个训练折（training fold）中重新拟合预处理器（preprocessor）。深度模型（deep models）使用 42、123 和 2026 三个随机种子（random seeds）。模型选择（model selection）只使用训练集（training set）与验证集（validation set）。原项目已经使用过测试集（test set），本次评估的是同一批图片上结果的可复现性（reproducibility）。

## 在本地运行

如需重新训练，在独立环境（isolated environment）中使用 Python 3.12。从 [Zenodo](https://zenodo.org/records/10845026) 下载 `Galaxy10_DECals_NoDuplicated.h5`，放入 `data/raw/`。以下命令均在项目根目录（project root）执行。只需核对已有分数时，请用[上方的重建步骤](#用已有预测重建结果)。

检查原始文件与已保存的数据划分（data split）：

```powershell
python -m pip install -r requirements-data.txt
python check_data.py
python validate_data_preparation.py
python validate_data_v2.py --output runs/data_v2/validation_report.json
```

`check_data.py` 检查未修改的原始文件，因此仍会报告已记录的原始问题。`validate_data_preparation.py` 检查清理记录、原始文件校验值（checksum）和固定数据划分（data split），包括是否完整、是否互不重叠，以及已知重复候选（duplicate candidates）是否跨越不同划分。`validate_data_v2.py` 独立重新计算相邻星系之间的关联，并检查 v2 划分：排除决定和各类别数量不变，没有关联组跨越不同划分，相对 v1 的每处改动都有记录，且能由 v1 和随机种子复现。

重新生成探索性分析（EDA）：

```powershell
python -m pip install -r requirements-eda.txt
python eda.py
python validate_eda.py
```

提取并检查手工特征（handcrafted features）：

```powershell
python -m pip install -r requirements-features.txt
python build_features.py
python validate_features.py
```

### 复现十种模型的比较

准备好原始特征（raw features）后，安装适合本机显卡的 PyTorch 2.8.0 和 torchvision 0.23.0。初次训练需要下载或事先缓存四套预训练权重（pretrained weights）。以下命令执行至验证（validation）结束，包含[评估方案（evaluation protocol）](docs/FINAL_EVALUATION_PROTOCOL.md)确定后补做的元数据对照（metadata comparison）。`python compare_metadata_v2.py` 仅使用训练集（training set）与验证集（validation set），固定树深（tree depth）为 4，结果保存在 `runs/metadata_v2/comparison.json`。

```shell
python -m pip install -r requirements-final.txt
python train_classical_v2.py --jobs 4
python compare_metadata_v2.py
python run_deep_suite.py --device cuda
python finalize_v2.py
```

如需在两组验证通过后执行一次测试（test），运行 `python finalize_v2.py --confirm-test`。已有预测（predictions）时，运行 `python make_report_figures.py --split test` 即可重新生成结果表与图。独立的 40 轮补充实验（training-budget study）和两套 Python 环境的用法见[评估方案（evaluation protocol）](docs/FINAL_EVALUATION_PROTOCOL.md)。

以下命令运行项目检查用例（test cases）。


```powershell
python -m unittest discover -s tests -v
```

运行完整测试套件（test suite）需要安装训练依赖（training dependencies）。特征提取（feature extraction）会处理全部保留图片，耗时取决于机器配置。

`prepare_data.py` 用于重建筛查和清理过程，默认拒绝覆盖已经完成的固定版本。若要重新检查，应使用新的输出和缓存目录（cache directories），先执行 `--scan-only`，记录复核决定后再执行 `--finalize`；具体说明见[数据记录](docs/DATA.md)。`prepare_split_v2.py` 由 data v1 生成 data v2，同样拒绝覆盖已有版本。

## 文件位置

| 路径 | 内容 |
| --- | --- |
| [reproduction/inputs/](reproduction/inputs/) | 42 份逐图预测（per-image predictions）和 30 份训练记录（training records） |
| [docs/reproduction/](docs/reproduction/) | 已核对的分数、与报告的对照和图表 |
| `runs/reproduced_v2/` | 用 72 个文件在本地重建的表格和图 |
| `data/raw/` | 原始图片文件，仅保存在本地 |
| `runs/classical_v2/` | 分组交叉验证（group cross-validation）、选定参数（parameters）、验证与测试预测（predictions） |
| `runs/deep_v2/` | 各模型与种子（seeds）的检查点（checkpoints）、学习曲线（learning curves）及预测（predictions） |
| `runs/report_v2/` | 固定输入（frozen inputs）、评估指标（evaluation metrics）、与报告的对照和图表 |
| `metadata/data_v1/` | 最初的固定数据划分（data split）、样本清单（sample manifest）、清理决定及校验记录，保留用于溯源 |
| `metadata/data_v2/` | 当前的固定数据划分（在 v1 基础上让相邻星系组只属于一个划分）、样本清单、相邻星系对、相对 v1 的改动及校验记录 |
| `data/processed/preparation_v1/` | 本地缩略图缓存（thumbnail cache）及图片复核表 |
| `docs/eda/` | 探索性分析（EDA）的图表、统计表和解释 |
| `data/processed/eda_v1/` | 本地逐张图片诊断（per-image diagnostics）及缓存数组（cached arrays） |
| `docs/features/` | 特征提取（feature extraction）的方法、诊断图和限制 |
| `metadata/features_v1/` | 特征定义、处理配置、拟合行号（fit indices）及校验记录 |
| `data/processed/features_v1/` | 本地特征矩阵（feature matrices）及预处理器（preprocessor） |
| `notebooks/` | 已执行的交互式笔记本（notebooks） |
| [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) | 计划方法、评价指标（metrics）、目标和待定事项 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | 后续阶段和计划分工 |
| [docs/ENVIRONMENT_PLAN.md](docs/ENVIRONMENT_PLAN.md) | 运行环境和计算资源计划 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 协作与实验记录约定 |
| [.github/ISSUE_TEMPLATE](.github/ISSUE_TEMPLATE) | 任务和实验模板 |
| [.gitignore](.gitignore) | 本地环境、密钥、数据、模型产物（model artifacts）及 `AGENTS.md` 的忽略规则（ignore rules） |

`metadata/data_v1/` 中的 `review_decisions.json` 记录排除决定和复核来源；`summary.json` 记录数量、随机种子（random seed）、文件哈希值（file hashes）和筛查限制。`metadata/data_v2/` 中的 `neighbor_pairs.csv` 列出 114 对相关联的图片，`changes_from_v1.csv` 列出 87 处改动及原因。

`data/processed/features_v1/` 中的 `raw_features.npz` 保存原始描述量（raw descriptors）；`train_features.npz`、`validation_features.npz`、`test_features.npz` 保存各部分已经处理的 118 维特征（features）。类别和原始行号另存，不包含在输入数组 `X` 中。标量特征表（scalar feature table）中的 `original_index`、`label` 和 `split` 同样只是附带信息，不是模型输入。

原始数据、大型矩阵和本地运行环境由 `.gitignore` 排除，不会随代码上传。小型配置、记录和整理后的图表保存在版本控制（version control）中。

## 团队分工

项目计划中的分工如下。

- **Yaru Gao：** 数据获取、清理、重复检查、固定数据划分（data split）、探索性分析（EDA）和手工特征（handcrafted features）。
- **Zhongyan Zhang：** 传统模型（classical models）、参数调优（hyperparameter tuning）和统一评价。
- **Zijian Zhang：** 深度模型（deep models）、计算任务和可解释性分析（interpretability analysis）。
- **全体成员：** 错误分析（error analysis）、研究报告和展示。

已完成的工作与后续研究见[项目进度](docs/ROADMAP.md#current-status)。

## 数据来源与许可

数据来自 Leung 和 Bovy 整理的 [Galaxy10 DECaLS](https://zenodo.org/records/10845026)，图片来自 DESI Legacy Imaging Surveys，类别标注（class labels）来自 Galaxy Zoo。数据采用知识共享署名 4.0 国际许可（Creative Commons Attribution 4.0 International, CC BY 4.0）；说明见[数据记录](docs/DATA.md)。项目尚未选择软件许可证（software license）。

本项目使用的去重版文件有 17,675 张图片，不能套用原始发布版的 17,736 张；清理后用于比较的是 17,655 张。

研究计划以团队 2026 年 10 月 7 日修订的提案为基础，原始材料保留在本地，不会上传。协作和工作来源记录见 [CONTRIBUTING.md](CONTRIBUTING.md)；团队需要理解并独立核实数据准备决定和分析解释。
