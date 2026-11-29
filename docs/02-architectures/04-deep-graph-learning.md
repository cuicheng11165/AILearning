# Deep Graph Learning（深度图学习）介绍

**Deep Graph Learning（深度图学习）** 是将深度学习方法应用于**图结构数据（Graph）**的机器学习分支，核心目标是从节点、边及整体拓扑结构中自动学习有效的低维向量表示（Graph Representation Learning），以解决预测、推理与生成等下游任务。

---

## 1. 为什么需要深度图学习？

传统深度学习模型主要面向**欧几里得数据**：

- **CNN** 处理规则网格（如图像像素）
- **RNN / Transformer** 处理有序序列（如文本、语音）

但现实世界中大量数据是**非欧几里得、关系驱动**的图结构 $G = (V, E)$（例如社交网络、分子结构、知识图谱、交易网络、交通路网）。图结构具有**节点数不固定、邻居数量不一、节点无固定排列顺序（置换不变性）**等特点，因此需要专门的神经网络架构来建模。

---

## 2. 核心思想：消息传递机制（Message Passing）

绝大多数图神经网络（GNN）都可以统一到 **MPNN（Message Passing Neural Network）** 框架下。每一层包含两个核心步骤：

1. **聚合（Aggregate）**：收集目标节点 $v$ 的所有邻居 $u \in \mathcal{N}(v)$ 的特征信息。
2. **更新（Update）**：将聚合后的邻居信息与节点自身特征融合，得到新一层的节点表示。

$$
h_v^{(l+1)} = \text{UPDATE}\left(h_v^{(l)},\; \text{AGGREGATE}\left(\{h_u^{(l)} : u \in \mathcal{N}(v)\}\right)\right)
$$

通过堆叠 $K$ 层，每个节点可以捕获其 $K$-hop 邻域内的结构与属性信息。

---

## 3. 代表性模型与发展脉络

### 3.1 浅层图嵌入（早期）

- **DeepWalk / Node2Vec**：通过随机游走将图转为节点序列，再借鉴 Word2Vec 学习节点向量；缺点是偏向直推式学习（Transductive），无法直接泛化到未见过的新节点。

### 3.2 经典图神经网络（GNN）

- **[GCN（Graph Convolutional Network）](./06-gcn.md)**：谱图卷积的一阶近似，按节点度归一化聚合邻居特征，是图深度学习的里程碑。
- **[GraphSAGE](./03-graphsage.md)**：引入邻居采样与可学习聚合函数，支持超大规模图训练和**归纳学习（Inductive Learning）**。
- **[GAT（Graph Attention Network）](./05-gat.md)**：引入注意力机制，自适应地为不同邻居分配权重。
- **GIN（Graph Isomorphism Network）**：采用求和聚合 + MLP，在理论上达到 1-WL 图同构测试的表达能力上限。

### 3.3 进阶与前沿方向

- **Graph Transformer**（如 Graphormer、GPS）：结合全局自注意力与图位置/结构编码（PE/SE），突破局部邻域限制，捕捉长距离依赖。
- **异构图与动态图网络**（如 R-GCN、HAN、HGT、TGN）：分别面向多类型节点/边以及随时间演化的图。
- **图自监督学习与图生成**（如 GraphCL、GraphMAE、图扩散模型）：减少对标注数据的依赖，并支持分子、材料等结构生成。
- **Graph + LLM**（如 GraphRAG、文本属性图 TAG、图基础模型）：将大语言模型的语义理解能力与图的结构推理能力结合。

---

## 4. 三大核心任务

| 任务层级 | 典型任务 | 应用示例 |
| :--- | :--- | :--- |
| **节点级（Node-level）** | 节点分类、节点回归 | 金融反欺诈账户识别、论文主题分类 |
| **边级（Edge-level）** | 链接预测、关系推理 | 商品/好友推荐、知识图谱补全 |
| **图级（Graph-level）** | 图分类、属性预测、图生成 | 分子毒性/溶解度预测、新药与材料设计 |

---

## 5. 面临的主要挑战

1. **过平滑（Over-smoothing）**：网络层数加深后，所有节点的表示趋于一致，丧失区分度。
2. **过挤压（Over-squashing）**：远距离节点的信息经过狭窄的拓扑瓶颈时被严重压缩而丢失。
3. **表达能力受限**：标准消息传递受限于 1-WL 测试，难以区分某些对称拓扑（如计数特定环结构）。
4. **异质图与大规模扩展**：在相连节点往往属于不同类别的图（Heterophilic Graph）上表现易退化；超大规模图训练容易遇到“邻居爆炸”带来的显存与计算瓶颈。

---

## 6. 常用工具与典型应用

- **主流框架**：**PyTorch Geometric（PyG）**、**DGL（Deep Graph Library）**
- **经典基准**：**OGB（Open Graph Benchmark）**、Cora / CiteSeer / PubMed、QM9 / ZINC（分子图）
- **典型应用场景**：推荐系统（如 PinSage）、AI for Science（分子性质预测与新药研发）、金融风控与反洗钱、知识图谱与 GraphRAG、芯片布线与交通预测。
