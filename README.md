# GPT Architecture Experiments

A collection of controlled experiments on GPT-style language models.

I built this repository to understand transformer architecture choices by changing one component at a time and measuring what happens during training. Along with validation loss, I looked at gradient flow, hidden-state statistics, activation behavior, throughput, and representation dynamics.

Experiments include:

* Residual connection ablations
* PreNorm vs. PostNorm
* ReLU vs. GELU
* Attention-head scaling
* Baseline GPT-2 training

Most small-scale experiments use TinyShakespeare. The larger residual study uses a ~124M parameter GPT-style model trained on OpenWebText.

---

## Results at a Glance

| Experiment               | Main Result                                                                        |
| ------------------------ | ---------------------------------------------------------------------------------- |
| **Residual Connections** | Full residual model strongly outperformed partial/no-residual variants             |
| **PreNorm vs. PostNorm** | PreNorm: **1.495** val loss vs. PostNorm: **1.562**                                |
| **ReLU vs. GELU**        | GELU: **1.472** val loss vs. ReLU: **1.493**                                       |
| **Attention Heads**      | 2–12 heads had similar validation loss, while throughput decreased with more heads |

These results describe the configurations tested here and are not intended as universal architecture claims.

---

## 1. Residual Connection Ablations

I compared four transformer configurations:

1. Full Residual
2. Attention-Only Residual
3. FFN-Only Residual
4. No Residual

The experiment was repeated at approximately **10M and 124M parameters**.

| Configuration     | ~10M Val Loss | ~124M Val Loss |
| ----------------- | ------------: | -------------: |
| **Full Residual** |    **1.4751** |     **3.4988** |
| Attention Only    |        3.3534 |         7.4328 |
| FFN Only          |        3.3475 |         7.5974 |
| No Residual       |        3.3523 |         7.6009 |

What stood out to me was that keeping only one residual pathway did not recover much of the full model's performance.

At ~124M parameters, the Full Residual model reached **33.1 validation perplexity**, while the ablated models were around **1691–2000**.

### Training Curves

![Residual training curves](residual-connections-gpt/figures/124M/PUB_fig1_loss_curves.png)

### Gradient Flow

![Residual gradient flow](residual-connections-gpt/figures/124M/PUB_fig4_gradient_flow.png)

### Hidden-State Dynamics

![Hidden-state norms](residual-connections-gpt/figures/124M/PUB_fig5_hidden_norms.png)

My current interpretation is that the attention and FFN residual pathways behave more like a **coupled optimization mechanism** than two independent shortcuts. This is still a hypothesis rather than a causal conclusion.

---

## 2. PreNorm vs. PostNorm

This experiment changes only the position of LayerNorm around the attention and FFN blocks.

| Metric                |      PreNorm |     PostNorm |
| --------------------- | -----------: | -----------: |
| Train Loss            |    **1.239** |        1.332 |
| Validation Loss       |    **1.495** |        1.562 |
| Validation Perplexity |     **4.46** |         4.77 |
| Throughput            | ~26.2K tok/s | ~26.2K tok/s |

PreNorm reached better validation performance with almost identical throughput.

![PreNorm vs PostNorm](pre-norm%20vs%20post_norm/fig1_loss_perplexity.png)

I also tracked gradient and representation behavior during training.

![Gradient flow](pre-norm%20vs%20post_norm/fig2_gradient_flow.png)

---

## 3. ReLU vs. GELU

This experiment compares the activation function inside the transformer feed-forward network.

| Metric          |             ReLU |         GELU |
| --------------- | ---------------: | -----------: |
| Train Loss      |        **1.069** |        1.095 |
| Validation Loss |            1.493 |    **1.472** |
| Throughput      | **22.66K tok/s** | 22.05K tok/s |
| Training Time   |       **2169 s** |       2229 s |

ReLU trained slightly faster and reached lower training loss, while GELU produced better validation performance.

![ReLU vs GELU](RELU_VS_GELU/fig1_loss_curves.png)

I also inspected activation distributions and neuron utilization to understand how the two nonlinearities behaved internally.

![Activation distributions](RELU_VS_GELU/fig2_activation_histograms.png)

---

## 4. Attention-Head Scaling

I varied the number of attention heads while keeping model width and parameter count approximately fixed.

| Heads | Head Size |  Val Loss |       Throughput |
| ----: | --------: | --------: | ---------------: |
|     1 |       384 |     1.503 | **31.72K tok/s** |
|     2 |       192 |     1.488 |     29.24K tok/s |
|     3 |       128 |     1.489 |     28.63K tok/s |
|     4 |        96 |     1.493 |     26.49K tok/s |
|     6 |        64 | **1.483** |     24.80K tok/s |
|     8 |        48 |     1.482 |     22.27K tok/s |
|    12 |        32 |     1.487 |     19.76K tok/s |

Increasing head count did not consistently improve validation loss, but it clearly reduced throughput.

The 1-head model processed **31.72K tokens/s**, compared with **19.76K tokens/s** for 12 heads.

![Attention head scaling](Heads/fig2_summary.png)

---

## Experimental Approach

I try to keep each study simple:

```text
Question
   ↓
Change one architectural component
   ↓
Train comparable models
   ↓
Measure loss + internal behavior
   ↓
Compare and interpret
```

The goal is not to train state-of-the-art models. It is to understand transformer behavior through controlled experiments.

---

## Repository Structure

```text
GPT_Experiments/
│
├── residual-connections-gpt/    # Residual ablations (~10M + ~124M)
├── pre-norm vs post_norm/       # LayerNorm placement
├── RELU_VS_GELU/                # Activation functions
├── Heads/                       # Attention-head scaling
└── GPT-2 Normal/                # Baseline GPT experiment
```

Each experiment contains its notebook or training code along with saved metrics and figures.

---

## Limitations

These experiments are controlled studies, not large-scale architecture benchmarks.

* Most configurations currently use a single training run.
* Several experiments use relatively small models and TinyShakespeare.
* Results may change with model scale, dataset, optimizer, or training budget.
* The experiments do not yet establish statistical significance across multiple random seeds.
* Internal diagnostics such as gradient or representation changes show correlations, not necessarily causality.

The residual study includes a larger ~124M parameter replication, but broader multi-seed and multi-scale experiments would be needed to make stronger claims.

---



## Tech

**Python · PyTorch · GPT/Transformers · CUDA · Mixed Precision · AdamW · Python Notebooks · Matplotlib**
