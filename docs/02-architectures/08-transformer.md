# Transformer 架构、LLM 关系与核心组件（Transformer Blocks & MLP Weights）

**Transformer** 是 Google 在 2017 年论文 *《Attention Is All You Need》* 中提出的深度学习架构。它彻底抛弃了传统的循环神经网络（RNN/LSTM）与卷积结构，**完全基于注意力机制（Attention）** 建模序列数据，现已成为现代大语言模型（LLM）与多模态模型的核心基石。

---

## 1. Transformer 架构总览

### 1.1 整体结构（Encoder-Decoder）

原始 Transformer 采用 **编码器-解码器（Encoder-Decoder）** 架构，最初面向机器翻译等序列到序列任务：

```text
输入序列 ──► Embedding + 位置编码 ──► [ Encoder × N ] ──┐
                                                       ▼ (提供 K, V)
输出序列 ──► Embedding + 位置编码 ──► [ Decoder × N ] ──► Linear + Softmax ──► 预测下一个 Token
```

- **Encoder（编码器）**：由 $N$ 个相同层堆叠（原论文为 6 层），负责充分理解输入序列的上下文语义。
- **Decoder（解码器）**：同样由 $N$ 层堆叠，结合编码器输出与已生成的内容，**自回归（逐个 Token）** 地生成输出序列。

### 1.2 五大核心组件

1. **输入嵌入与位置编码（Embedding & Positional Encoding）**
   - **Token Embedding**：将离散词元（Token）映射为连续的高维向量。
   - **位置编码**：注意力机制本身没有序列顺序感（排列不变性），因此必须显式注入位置信息。原论文采用正弦/余弦绝对位置编码，现代 LLM 普遍采用 **RoPE（旋转位置编码）** 以获得更好的长文本外推能力。

2. **缩放点积注意力与多头注意力（Scaled Dot-Product & Multi-Head Attention）**
   - 每个 Token 向量通过三个线性投影矩阵分别生成 **Query（$Q$，查询）**、**Key（$K$，键）** 和 **Value（$V$，值）**，核心公式为：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

   - **除以 $\sqrt{d_k}$ 的原因**：避免高维点积方差过大导致 softmax 饱和与梯度消失。
   - **Multi-Head（多头）**：将 $Q, K, V$ 拆分到多个子空间并行计算注意力后再拼接，使不同的“头”能同时捕捉指代关系、语法结构、局部语境等多维特征。
   - **三种常见形态**：
     - **Self-Attention（双向自注意力）**：用于 Encoder，每个位置可见全序列。
     - **Masked Self-Attention（因果掩码自注意力）**：用于 Decoder，通过上三角掩码遮挡未来词，保证生成第 $t$ 个词时只依赖前 $t$ 个词。
     - **Cross-Attention（交叉注意力）**：连接 Encoder 与 Decoder，$Q$ 来自 Decoder，$K, V$ 来自 Encoder。

3. **前馈神经网络（Feed-Forward Network, FFN / MLP）**
   - 紧随注意力层之后，对**每个 Token 独立**进行升维再降维的非线性变换（原版使用 ReLU，现代 LLM 多用 **SwiGLU**），承担了模型中大部分知识存储与特征加工。

4. **残差连接与层归一化（Add & Norm）**
   - 包裹在每个子层外部，缓解深层网络梯度消失、稳定训练。
   - 原论文采用 **Post-LN**；现代 LLM 普遍改用 **Pre-LN** 并将 LayerNorm 替换为更轻量的 **RMSNorm**。

5. **输出投影层（Linear + Softmax）**
   - 将最后一个 Block 输出的隐藏向量映射回词表维度，转化为下一个 Token 的概率分布。

### 1.3 三大主流架构变体

| 架构类型 | 结构特点 | 代表模型 | 典型场景 |
| :--- | :--- | :--- | :--- |
| **Encoder-only** | 仅保留编码器，双向注意力 | BERT, RoBERTa | 文本分类、实体识别、向量检索（Embedding） |
| **Decoder-only** | 仅保留解码器，单向因果注意力 | GPT 系列, LLaMA, Qwen, DeepSeek | 对话、代码生成、逻辑推理（**当前 LLM 绝对主流**） |
| **Encoder-Decoder** | 完整编码器 + 解码器 | T5, BART, Whisper | 机器翻译、文本摘要、语音转文字 |

### 1.4 核心优势与瓶颈优化

- **核心优势**：
  - **训练高度并行**：摆脱 RNN 按时间步串行依赖，充分利用 GPU 算力。
  - **长距离依赖强**：任意两个 Token 直接一步交互，路径长度为 `O(1)`。
  - **极佳的可扩展性（Scaling Law）**：扩大参数量与数据规模时，效果可持续提升。
- **主要瓶颈与现代优化**：
  - 标准自注意力的计算与显存复杂度均为 `O(n²)`（$n$ 为序列长度）。
  - 围绕此瓶颈演化出了 **KV Cache**（加速自回归推理）、**GQA / MQA / MLA**（压缩 KV Cache 显存）、**FlashAttention**（硬件 IO 感知加速）及 **MoE（混合专家）** 等关键技术。

---

## 2. LLM 与 Transformer 的关系

一句话总结：**Transformer 是底层的“神经网络架构（设计蓝图）”，而 LLM（大语言模型）主要是基于这张蓝图放大规模，并经海量数据预训练与对齐后得到的“成品系统”。**

### 2.1 概念边界（高度重叠但不等价）

- **绝大多数现代 LLM 基于 Transformer**：主流大模型底层几乎全部采用 Transformer 的 **Decoder-only** 变体。
- **Transformer 不只用于 LLM**：它同样广泛用于视觉（ViT）、图像/视频生成（DiT）、语音识别（Whisper）和科学计算（AlphaFold）；小参数量的 Transformer（如 BERT-base）一般也不称为现代意义上的“大”语言模型。
- **LLM 不强制绑定 Transformer**：业界也有状态空间模型（如 **Mamba**）、循环改进架构（**RWKV**）以及 Transformer + Mamba 混合架构的探索，但目前 Transformer 仍占绝对主导。

### 2.2 Transformer 在完整 LLM 流水线中的位置

```text
用户输入文本
    │
    ▼
[1. Tokenizer 分词器]      ── 将文本切分为数字 Token ID（如 BPE）
    │
    ▼
[2. Transformer 主干网络]   ── ★ 核心算力与知识载体（堆叠几十至上百层 Decoder + 权重参数）
    │
    ▼
[3. 采样与解码策略]         ── 根据概率分布选择下一个 Token（Temperature / Top-P 等）
    │
    ▼
[4. Tokenizer 反解码]      ── 将 Token ID 还原为人类可读文字（循环往复，逐字输出）
```

### 2.3 从原版 Transformer 到现代 LLM 的三层演进

1. **架构裁剪与升级**：保留 Decoder-only，升级为 `Pre-LN + RMSNorm`、`RoPE`、`SwiGLU`、`GQA/MLA`、`MoE` 等。
2. **海量预训练（Pre-training）**：在万亿级 Token 语料上进行 Next Token Prediction（下一词预测），将世界知识与语言规律压缩到权重中，得到擅长续写的 **Base Model（基座模型）**。
3. **后训练与对齐（Post-training）**：通过 **SFT（监督微调）** 与 **强化学习（RLHF / RLVR / GRPO 等）**，使模型学会遵循指令、多轮对话与深度推理。

---

## 3. 深入内部：Transformer Blocks 与 MLP Weights

如果把 LLM 比作摩天大楼，**Transformer Block** 就是结构相同的“标准楼层”，**MLP Weights** 则是每层中最庞大的“知识仓库”。

### 3.1 Transformer Block 的内部结构与残差流

一个 LLM 主干由几十到上百个结构相同、参数独立的 Transformer Block 串联堆叠而成（如 LLaMA-3-8B 有 32 层，GPT-3 有 96 层），每层输入输出维度一致（`[序列长度, d_model]`）：

```text
输入 x（残差流 Residual Stream）
  │
  ├───────────────────────────────┐
  ▼                               │
[ RMSNorm ]                       │
  ▼                               │
[ Masked Multi-Head Attention ]   │  ◄── 阶段一：跨 Token 交流（混合上下文信息）
  │                               │
  ▼ (+) ◄─────────────────────────┘  （残差连接）
  │
  ├───────────────────────────────┐
  ▼                               │
[ RMSNorm ]                       │
  ▼                               │
[ MLP / FFN ]                     │  ◄── 阶段二：单 Token 思考（特征加工、检索知识）
  │                               │
  ▼ (+) ◄─────────────────────────┘  （残差连接）
  │
输出 x'（送入下一个 Transformer Block）
```

- **核心分工**：
  - **Attention（横向沟通）**：在序列维度混合不同 Token 的信息，把相关上下文搬运到当前 Token。
  - **MLP（纵向深加工）**：对每个 Token 独立做非线性变换与知识调用，Token 之间互不干扰。
- **残差流（Residual Stream）视角**：主干线如同信息传送带，每层 Attention 和 MLP 读取当前表征、算出增量更新并叠加回传送带。浅层 Block 偏向词法与局部语法，中深层 Block 偏向抽象语义、推理与世界知识。

### 3.2 MLP Weights 的组成与参数占比

在标准稠密（Dense）Transformer Block 中，**MLP 占据了约 2/3（~67%）的参数量**，Attention 约占 1/3。MLP Weights 具体指构成 MLP 的线性变换矩阵：

1. **经典两层 MLP（如原版 Transformer、GPT-2）**：包含 2 个权重矩阵

$$
\text{MLP}(x) = W_{\text{down}} \cdot \text{GELU}(W_{\text{up}} x + b_1) + b_2
$$

   - **$W_{\text{up}}$（升维矩阵）**：将隐藏维度通常放大 4 倍（`d_model → 4 × d_model`）。
   - **$W_{\text{down}}$（降维矩阵）**：经非线性激活后压缩回 `d_model`。

2. **现代 LLM 主流 MLP（SwiGLU，如 LLaMA、Qwen、DeepSeek）**：包含 3 个权重矩阵（通常省略偏置项）

$$
\text{MLP}(x) = W_{\text{down}} \Big( \text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x) \Big)
$$

   - **$W_{\text{gate}}$（门控矩阵）**：经 SiLU 激活后作为“开关”，动态控制哪些特征通路放行。
   - **$W_{\text{up}}$（升维矩阵）**：提取候选特征，与门控逐元素相乘（$\odot$）。
   - **$W_{\text{down}}$（降维矩阵）**：将筛选后的结果投影回 `d_model`。
   - 为保持总参数量与传统 4 倍宽度两层 MLP 相当，SwiGLU 中间维度通常设为约 `8/3 × d_model`（约 2.67 倍）。

### 3.3 MLP Weights 存了什么？（键值记忆库视角）

根据可解释性研究（如 *《Transformer Feed-Forward Layers Are Key-Value Memories》*），**MLP 权重本质上充当了一个庞大的神经“键值记忆库（Key-Value Memory）”**：

- **升维/门控权重（$W_{\text{up}}, W_{\text{gate}}$） ≈ 模式检测器（Keys）**：每一行负责监听某种特定语境模式；当输入向量命中对应语义模式时，相应神经元被激活。
- **降维权重（$W_{\text{down}}$） ≈ 知识存储值（Values）**：对应神经元激活后，将 $W_{\text{down}}$ 对应列中存储的知识语义方向加回残差流。

这一特性直接支撑了两类重要技术：
- **MoE（混合专家架构）**：将单个 Block 中的大 MLP 拆分为多个小 MLP（专家），每个 Token 仅激活其中少数几个专家，大幅提升知识容量而不线性增加推理计算量。
- **微调与知识编辑（LoRA / ROME 等）**：注入新知识或修正模型事实记忆时，调整各层 Block 的 MLP 权重往往最为直接有效。

---

## 关联笔记

- [Self-Attention（自注意力机制）介绍](../01-fundamentals/04-self-attention.md)
- [前馈神经网络（MLP / FNN）介绍](./01-mlp-and-fnn.md)
