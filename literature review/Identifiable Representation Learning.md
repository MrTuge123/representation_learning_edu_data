# Identifiable Representation Learning 可识别表征学习

**Honors Thesis 选题综述 · 2026 年 12 月 22 日 · 23 篇研究**

> 一个模型能准确预测你会如何回答每道题。我们凭什么相信，第一个隐藏坐标真的衡量了外向性？

**结论。** 这个问题取决于你给模型的额外信息，以及你允许哪些坐标变化。对已有的题项因子模型，最直接的研究机会是考察**锚题的假设出错时，预测有多好、因子含义偏了多少、反复训练能否发现偏差**。已有研究用自编码器估计验证性题项因子模型 [2](https://doi.org/10.1080/00273171.2025.2456598)，也有研究用稀疏解码器识别非线性因子 [3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf)。单独把这两类方法接在一起，创新性有限。

## 一、先分清四个问题

设每个人的因子向量为 $f_i$，第 $j$ 道题的载荷为 $\lambda_j$。在二元问卷的例子中，答“是”的概率是 $\sigma(\lambda_j^\top f_i)$。把 $F$ 和 $\Lambda$ 的行分别排成人和题，整张预测量矩阵是 $F\Lambda^\top$。本文采用人作行的记号，与 Cui & Xu §2.2 的矩阵互为转置。$F$ 的列对应你想解释的特征，列的排列和方向可以按约定统一 [1](https://doi.org/10.1080/01621459.2026.2687835)。

| 问题 | 如何检验 | 结论的边界 |
|---|---|---|
| 能否预测回答？ | 看未参与估计的回答上的对数损失 | 同一张概率矩阵可由不同因子产生 |
| 因子理论上是否唯一？ | 证明同一观测分布下的所有合法解只相差允许的变换 | 模拟几次成功无法证明唯一性 |
| 算法能否恢复生成数据的因子？ | 在模拟中对齐后，比较估计分数与真值 | 样本量、噪声、优化都影响结果 |
| 换随机种子后还一样吗？ | 在同一数据上重复训练、对齐并比较 | 稳定的算法也可能反复得到错误坐标 [4](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f67e5f99b23b108a3a6665f410034bcd-Abstract-Conference.html) |

**读论文先找 “up to what?”** 如果允许任意可逆线性变换，两个维度仍能相互混合 [12](https://proceedings.mlr.press/v139/roeder21a.html)。若只允许逐坐标变换和置换，各维可以重定标，但不同因子不能随意混合 [14](https://papers.nips.cc/paper_files/paper/2022/hash/6801fa3fd290229efc490ee0cf1c5687-Abstract-Conference.html)。Cui & Xu 在对应约束下只容许符号与顺序变化 [1](https://doi.org/10.1080/01621459.2026.2687835)。逐坐标非线性变换和一般线性混合各自容许不同的操作，不能把所有结果排成一条简单的强弱序列。即使完全确定了坐标，给它取名“外向性”仍需要问卷设计或外部证据。

## 二、文献如何回答这个问题

### 1. 从因子分析走向神经网络

Chen、Li 与 Zhang [6](https://doi.org/10.1080/01621459.2019.1635485) 讨论当人数和题目数同时增长时，测量设计如何决定因子方向的可识别性。Cui 与 Xu [1](https://doi.org/10.1080/01621459.2026.2687835) 则明确研究何种零约束布局能够排除旋转，并推导联合 MLE 的误差界与渐近分布。后者的 Theorems 1–2 在相应正规化下分别讨论正交与斜交设计，**必要性限定在恰好使用最少零约束的情况**。只数零的个数而忽略位置和秩，会误读这两条定理。

加入神经网络时，先问改的是哪一端。Molenaar、Grasman 与 Cúri [2](https://doi.org/10.1080/00273171.2025.2456598) 用共享的 encoder 从每个人的回答估计分数，保留可解释的题项模型。Moran 等 [3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf) 改变生成端，让每个观测量只依赖少数因子。前者主要改变**怎样估计**，后者改变**允许什么生成关系**。Cui & Xu 的联合 MLE 定理不能直接当作这两种网络的收敛证明。对于未知的非线性测量关系，Zhang 等 [9](https://doi.org/10.1016/j.jmva.2025.105577) 还给出高斯过程方案。

### 2. 为什么重构得好仍然不够

对普通自编码器，若函数类足够灵活，可以把编码器 $e$ 换成 $T\circ e$，同时把解码器 $d$ 换成 $d\circ T^{-1}$。只要 $T$ 可逆，两者复合后的输出就保持不变。即便加入潜变量分布，也要检查哪些变换仍然保留该分布。Locatello 等 [5](https://proceedings.mlr.press/v97/locatello19a.html) 给出了缺乏合适归纳偏置时无监督解耦的困难。后续的正面结果通过额外假设排除一部分变换，所以与这项结论并不矛盾。

| 信息从哪里来 | 代表性结果 | 读时特别注意 |
|---|---|---|
| 测量设计或稀疏生成关系 | 指定零约束 [1](https://doi.org/10.1080/01621459.2026.2687835)、锚定特征 [3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf)、非线性混合结构稀疏 [14](https://papers.nips.cc/paper_files/paper/2022/hash/6801fa3fd290229efc490ee0cf1c5687-Abstract-Conference.html) | [3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf) 的 A1 要求每个因子至少两个专属观测特征，且这两个特征的条件均值映射相同。随意指定几个零不够 |
| 时间、环境或类别 $u$ | 辅助变量非线性 ICA [10](https://proceedings.mlr.press/v89/hyvarinen19a.html) 和 iVAE [11](https://proceedings.mlr.press/v108/khemakhem20a.html) | 需要潜变量分布随 $u$ 有足够变化。iVAE 基本定理保留充分统计量的线性不确定性，更强结论另需条件 |
| 生成器类别与先验 | 混合先验和分段仿射映射 [15](https://proceedings.neurips.cc/paper_files/paper/2022/hash/649f080d8891ab4d4b262cb9cd52e69a-Abstract-Conference.html)、一般含噪非参数因子模型 [17](https://proceedings.mlr.press/v258/zheng25a.html) | 逐项检查函数类别、噪声与支持集，普通 VAE 不自动满足 |
| 任务、配对、干预 | 判别表示 [12](https://proceedings.mlr.press/v139/roeder21a.html)、对比学习 [13](https://proceedings.mlr.press/v139/zimmermann21a.html)、干预数据 [16](https://proceedings.mlr.press/v202/ahuja23a.html) | 线性可对齐、恢复几何和识别因果变量是不同的目标。普通问卷不自带干预 |
| 潜在机制与局部几何 | 机制稀疏 [18](https://jmlr.org/papers/v27/24-0771.html)、机制独立 [19](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b287c2f8630583f5fac5dcf4f544c7c9-Abstract-Conference.html)、函数正交 [20](https://proceedings.mlr.press/v306/simon26b.html) | 有的理论允许成组纠缠。解码器 Jacobian 列正交约束的是局部影响方向，与 $F^\top F/N=I$ 不同 |

### 3. 近期研究给选题的提醒

**2025–2026 年值得跟的主线是“识别了什么，能否可靠估出”。** [4](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f67e5f99b23b108a3a6665f410034bcd-Abstract-Conference.html) 把跨训练稳定性与对真实因素的恢复分开。即使在同一问卷上反复训练都得到同样的第一维，也要用已知真值的模拟检验它代表什么。[17](https://proceedings.mlr.press/v258/zheng25a.html) 考虑更一般的噪声，[19](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b287c2f8630583f5fac5dcf4f544c7c9-Abstract-Conference.html) 允许因素间存在统计依赖，[20](https://proceedings.mlr.press/v306/simon26b.html) 从生成函数几何入手。这三条路线都需要额外条件。

**“Sparse” 有三种常见含义。** [3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf) 限制一个输出能使用哪些输入因子，[18](https://jmlr.org/papers/v27/24-0771.html) 限制潜变量随时间或外部动作变化的依赖图，[21](https://proceedings.mlr.press/v306/nelson26a.html) 限制每个样本激活的编码。研究问卷的指定零约束，最直接对应第一种。多研究稀疏 VAE 的近期预印本 [22](https://arxiv.org/abs/2601.18128) 进一步区分跨研究共享与特有结构。另一篇预印本 [23](https://arxiv.org/abs/2609.33273) 讨论给定潜变量后观测量仍有依赖，这与某道题存在遗漏的交叉载荷要分开设计实验。

## 三、一个能手算的反例

假设外向性 $u$ 和宜人性 $v$ 已中心化，都有单位方差且互不相关。拟合时允许因子相关。第一道题叫“我喜欢主动认识并帮助别人”，第二道题叫“我愿意帮助别人”。真实预测量是

$$
\eta_1=u+\delta v,\qquad \eta_2=v.
$$

研究者把第一题当成纯外向性锚题，要求两个题目各只测一个因子。定义

$$
u'=\frac{u+\delta v}{\sqrt{1+\delta^2}},\qquad v'=v.
$$

这样新因子仍有单位方差，且 $\eta_1=\sqrt{1+\delta^2}\,u'$、$\eta_2=v'$。其他自由题目原本的预测量 $a u+b v$ 也可精确改写为 $a\sqrt{1+\delta^2}\,u'+(b-a\delta)v'$。所以在只有这两个锚题约束、其余载荷自由、因子允许相关的例子里，**所有回答的预测概率完全不变**。

| 真实交叉载荷 $\delta$ | 新坐标与真实外向性的相关 | 两个新因子的相关 | 最大概率变化 |
|---|---:|---:|---:|
| 0 | 1.000 | 0.000 | 0 |
| 0.2 | 0.981 | 0.196 | 0 |
| 0.5 | 0.894 | 0.447 | 0 |

数值来自上式，保留三位小数。原本互不相关的特征，现在看起来相关了。即使无限多数据能够确定这张概率矩阵，单凭拟合度也无法选择哪一种语义。原坐标在 $\delta\ne0$ 时不满足研究者指定的零，所以这里没有构造出两个满足同一套正确约束的解，也没有推翻 [1](https://doi.org/10.1080/01621459.2026.2687835)。

**怎样打破这个等价？** 再加一道已知只测 $u$ 的题。它在新坐标下会依赖 $v'$，就无法同时满足两道题都纯测外向性的要求。这说明比较最少锚题与额外锚题，比单独增加人数更能回答这个问题。以上是为本综述推导的示例，未运行训练实验。

## 四、适合 Honors Thesis 的研究设计

**暂定题目**　When Good Predictions Hide Misaligned Factors: Anchor Misspecification in Amortized Item Factor Models

**主问题**　在相关因子二元问卷中，少量误设的锚题如何影响共享编码器与直接联合估计的因子恢复？有额外锚题时，能否更早发现误设？

**先例与边界。** [2](https://doi.org/10.1080/00273171.2025.2456598) 已比较自编码器与多种似然估计。[7](https://doi.org/10.1037/a0026802) 在结构方程模型中容许接近零的交叉载荷，[8](https://doi.org/10.1007/s11336-023-09911-y) 研究稀疏斜交旋转。可检验的方向是把锚题冗余、已知交叉载荷扰动和估计方法放在同一设计中，分别量化预测、恢复与稳定性。这是候选问题，本轮检索不足以断言首创。

| 设计环节 | 建议的第一轮实验 |
|---|---|
| 数据 | $K=2$，$N=1000$，$J=30$。生成中心化且标准化的因子，设相关系数为 0 或 0.6。其余题目载荷固定并确保两列满秩。二元回答按 logistic 模型独立抽样 |
| 干预设计 | 每因子预设 1 或 3 道锚题，主载荷为 1。只给第一题加 $\delta\in\{0,0.2,0.5\}$ 的真实交叉载荷，拟合时仍把它固定为 0。每组只比较同一生成数据下的模型 |
| 估计方法 | A 直接优化个体分数与载荷，B 共享 encoder 产生分数。两者用相同的 logistic 解码器、相同的零约束和因子尺度约定。另设知道真实交叉载荷的参照，用于估计误设代价 |
| 可选扩展 | 保留一组可信纯锚题，只对额外的可疑交叉载荷施加软惩罚。若没有其他锚点，软惩罚本身可能只挑出某个旋转 |
| 预测指标 | 从同一真实概率独立抽取第二份回答，仅用第一份拟合与编码，第二份算平均负对数似然。不要把用于评分的回答也输给 encoder |
| 恢复指标 | 在统一尺度下找出使因子分数误差最小的符号与排列，对载荷施加相同变换。报告因子和载荷 RMSE、因子相关偏差，另报不受换基影响的预测量 RMSE |
| 稳定性与不确定性 | 先用 5 份独立模拟数据、每份 3 个随机种子调试。正式分析增加独立数据重复次数，按数据集计算成对差值及 Monte Carlo 标准误。随机种子不算独立数据集 |

**判读结果。** 若预测量误差小、分数恢复差，而模型重复训练稳定，优先检查锚题定义。若同一数据、不同种子差异很大，检查优化与约束实施。若两种方法都偏离真值，先检查第三节的结构性等价。任意线性对齐可能消除正想检测的因子混合，因此只适合作为辅助诊断。

这个实验能检验有限样本下的现象。若要复现 [1](https://doi.org/10.1080/01621459.2026.2687835) 的双渐近结果，需要额外改变 $N,J$、遵守其估计约束与正则条件，并分开比较平均和最大误差。共享 encoder 改变了估计问题，不能由模拟结果推出它满足相同的渐近定理。

## 五、阅读路线与检索边界

1. **先读 [2](https://doi.org/10.1080/00273171.2025.2456598)，再回到 [1](https://doi.org/10.1080/01621459.2026.2687835) §2.3。** 画出两张流程图，标出谁直接优化每个人的分数、谁训练一个共享函数。
2. **接着看 [3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf) A1 和 Theorem 1。** 把“纯题”“成对且同映射的锚题”“载荷矩阵的某个元素固定为零”区别开。
3. **看 [4](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f67e5f99b23b108a3a6665f410034bcd-Abstract-Conference.html) 和 [5](https://proceedings.mlr.press/v97/locatello19a.html) 的摘要与定义。** 写下自己的选择标准，避免用重构损失一个数字评价全部目标。
4. **若转向非线性理论，读 [11](https://proceedings.mlr.press/v108/khemakhem20a.html)、[14](https://papers.nips.cc/paper_files/paper/2022/hash/6801fa3fd290229efc490ee0cf1c5687-Abstract-Conference.html)、[17](https://proceedings.mlr.press/v258/zheng25a.html)、[20](https://proceedings.mlr.press/v306/simon26b.html)。** 若想做实证，优先读 [6](https://doi.org/10.1080/01621459.2019.1635485)、[7](https://doi.org/10.1037/a0026802)、[8](https://doi.org/10.1007/s11336-023-09911-y)，再实现第三节的无噪声校验。

本综述针对问卷因子分析、神经网络和非线性 ICA 的交集选择文献。检索覆盖 PMLR、NeurIPS、ICLR、JMLR、期刊页面、PubMed 与 arXiv，关键词包括 identifiable representation learning、sparse decoding、nonlinear ICA、amortized joint maximum likelihood、confirmatory item factor model、anchor features、cross-loadings、misspecified structure。重点核对了 [1](https://doi.org/10.1080/01621459.2026.2687835) 的本地原文、[3](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf) 与 [11](https://proceedings.mlr.press/v108/khemakhem20a.html) 的相关理论段落。其余以论文摘要、会议记录和可访问的正文片段为主，尤其 [2](https://doi.org/10.1080/00273171.2025.2456598) 的完整模拟设置需在正式复现时核对。以下按阅读优先级和主题编排，年份按所列版本标注。这是一份有选择的叙述性综述，不是穷尽性系统评价。

## 六、带导读的文献索引

配套 [BibTeX 文件](identifiable_representation_learning.bib) 可导入 Zotero。每条末尾的短名称是 LaTeX 引用键。

### 最先读的五篇

**1. Cui & Xu (2026)**　[Identifiability and Inference for Generalized Latent Factor Models](https://doi.org/10.1080/01621459.2026.2687835) · *Journal of the American Statistical Association*  
在给定 K 的双线性预测量下联合估计 F、Λ。最少零约束时还要求特定布局和秩条件。先读 Definition 1、Theorems 1–2 和 §2.3，再看推断。 `CuiXu2026`

**2. Molenaar et al. (2025)**　[Autoencoders for Amortized Joint Maximum Likelihood Estimation of Confirmatory Item Factor Models](https://doi.org/10.1080/00273171.2025.2456598) · *Multivariate Behavioral Research*  
最直接的先例。用共享网络从回答估算个体分数，并与受约束 JML 和边际似然方法比较。关注作者如何改变因子分数分布、如何评价偏差。 `Molenaar2025`

**3. Moran et al. (2022)**　[Identifiable Deep Generative Models via Sparse Decoding](https://yixinwang.github.io/papers/MoranSridharWangBlei2022.pdf) · *Transactions on Machine Learning Research*  
把稀疏连接带进非线性生成模型。读 A1 和 Theorems 1–2，分别记录已知锚点和需要检测锚点的假设。 `Moran2022`

**4. Nelson et al. (2026)**　[Statistical and structural identifiability in representation learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f67e5f99b23b108a3a6665f410034bcd-Abstract-Conference.html) · *ICLR*  
区分重复训练是否一致、表示是否与真实结构一致。论文定义的 statistical identifiability 指跨次训练稳定性，与经典参数可识别性的用词不同。 `NelsonStructural2026`

**5. Locatello et al. (2019)**　[Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html) · *ICML*  
缺少适当的模型和数据假设时，观测分布可以容纳多个纠缠方式。找出你的算法到底额外使用了哪些信息。 `Locatello2019`

### 测量设计与误设

**6. Chen et al. (2020)**　[Structured Latent Factor Analysis for Large-scale Data: Identifiability, Estimability, and Their Implications](https://doi.org/10.1080/01621459.2019.1635485) · *Journal of the American Statistical Association*  
从测量设计研究双渐近下的因子方向与可估计性。对照 Cui & Xu 的有限维旋转唯一性与分布推断。 `Chen2020`

**7. Muthén & Asparouhov (2012)**　[Bayesian Structural Equation Modeling: A More Flexible Representation of Substantive Theory](https://doi.org/10.1037/a0026802) · *Psychological Methods*  
用小方差先验表达交叉载荷接近零，提供硬约束与软约束的早期比较思路。 `Muthen2012`

**8. Liu et al. (2023)**　[Rotation to Sparse Loadings Using Lₚ Losses and Related Inference Problems](https://doi.org/10.1007/s11336-023-09911-y) · *Psychometrika*  
在探索性因子分析中用稀疏目标挑选斜交旋转。适合思考不知道零位置时，可以用什么替代指定掩码。 `Liu2023`

**9. Zhang et al. (2026)**　[Bayesian Analysis of Nonlinear Structured Latent Factor Models with a Gaussian Process Prior](https://doi.org/10.1016/j.jmva.2025.105577) · *Journal of Multivariate Analysis*  
保留验证性测量结构，用高斯过程先验估计未知非线性关系。展示了从传统因子模型走向非线性的另一条路线。 `Zhang2026`

### 表示学习与非线性识别

**10. Hyvärinen et al. (2019)**　[Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning](https://proceedings.mlr.press/v89/hyvarinen19a.html) · *AISTATS*  
借助时间或环境等辅助变量，将匹配数据与打乱配对的数据区分开。识别依赖条件独立与足够丰富的条件变化。 `Hyvarinen2019`

**11. Khemakhem et al. (2020)**　[Variational Autoencoders and Nonlinear ICA: A Unifying Framework](https://proceedings.mlr.press/v108/khemakhem20a.html) · *AISTATS*  
iVAE 将辅助信息放进条件先验。读 §4.1–4.2，辨别充分统计量的线性不确定性与更强的分块排列结论。 `Khemakhem2020`

**12. Roeder et al. (2021)**　[On Linear Identifiability of Learned Representations](https://proceedings.mlr.press/v139/roeder21a.html) · *ICML*  
研究判别模型学到的表示函数能否在线性变换下对齐。即便能线性对齐，原始坐标的含义仍可能不同。 `Roeder2021`

**13. Zimmermann et al. (2021)**　[Contrastive Learning Inverts the Data Generating Process](https://proceedings.mlr.press/v139/zimmermann21a.html) · *ICML*  
在给定生成分布与配对机制等条件下分析 InfoNCE 恢复的几何结构。阅读时注意正样本对携带的额外信息。 `Zimmermann2021`

**14. Zheng et al. (2022)**　[On the Identifiability of Nonlinear ICA: Sparsity and Beyond](https://papers.nips.cc/paper_files/paper/2022/hash/6801fa3fd290229efc490ee0cf1c5687-Abstract-Conference.html) · *NeurIPS*  
在独立源与特定混合结构等条件下识别到置换和逐分量变换。把理论里的结构稀疏与训练时给权重加惩罚分开。 `Zheng2022`

**15. Kivva et al. (2022)**　[Identifiability of Deep Generative Models Without Auxiliary Information](https://proceedings.neurips.cc/paper_files/paper/2022/hash/649f080d8891ab4d4b262cb9cd52e69a-Abstract-Conference.html) · *NeurIPS*  
在混合先验和分段仿射生成映射等限制下讨论多种强度的识别。检查哪些结论仍允许仿射变换。 `Kivva2022`

**16. Ahuja et al. (2023)**　[Interventional Causal Representation Learning](https://proceedings.mlr.press/v202/ahuja23a.html) · *ICML*  
利用干预造成的支持集变化。在相应生成模型和完美干预条件下，可达到置换与缩放意义的识别。一般问卷没有这样的干预数据。 `Ahuja2023`

**17. Zheng et al. (2025)**　[Nonparametric Factor Analysis and Beyond](https://proceedings.mlr.press/v258/zheng25a.html) · *AISTATS*  
关注依赖潜变量的噪声和一般非线性生成关系。先识别几何结构，再借结构或分布变化得到更强结论。 `Zheng2025`

### 2026 年的机制、几何与稳定性研究

**18. Lachapelle et al. (2026)**　[Nonparametric Partial Disentanglement via Mechanism Sparsity: Sparse Actions, Interventions and Sparse Temporal Dependencies](https://jmlr.org/papers/v27/24-0771.html) · *Journal of Machine Learning Research*  
约束辅助变量或过去状态到当前潜变量的依赖图。其等价关系允许部分纠缠，适合时序扩展。 `Lachapelle2026`

**19. Matthes et al. (2026)**　[Mechanistic Independence: A Principle for Identifiable Disentangled Representations](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b287c2f8630583f5fac5dcf4f544c7c9-Abstract-Conference.html) · *ICLR*  
从因素对观测的作用方式推断潜在子空间。可以容许统计依赖，结果可能停在子空间层面。 `Matthes2026`

**20. Simon et al. (2026)**　[Unsupervised Disentanglement Without Compromises: How Functional Orthogonality Enforces Identifiability](https://proceedings.mlr.press/v306/simon26b.html) · *ICML*  
在潜在取值组合充分等条件下，约束生成映射 Jacobian 的列方向。局部的函数正交与样本因子分数正交是不同假设。 `Simon2026`

**21. Nelson et al. (2026)**　[Toward Identifiable Sparse Autoencoders](https://proceedings.mlr.press/v306/nelson26a.html) · *ICML*  
用字典学习分析神经网络激活的稀疏编码及稳定性。适合进一步研究 LLM 表征，注意稀疏发生在编码层。 `NelsonSAE2026`

### 2026 年预印本，按所列 arXiv 版本引用

**22. Moran & Krishnan (2026)**　[Nonlinear Multi-study Sparse Factor Analysis](https://arxiv.org/abs/2601.18128) · *arXiv*  
多研究稀疏 VAE，区分共享与研究特有的因子。关键结论涉及因子分布与支持结构，读 v2。 `MoranKrishnan2026`

**23. Li et al. (2026)**　[Towards Identifiable Representations under Misspecified Structure](https://arxiv.org/abs/2609.33273) · *arXiv*  
研究条件独立被破坏时的精确或近似识别。此处错的是条件分解，与把真实非零的载荷固定为零是两种误设。 `Li2026`

