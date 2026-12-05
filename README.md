<p align="center">
  <img src="assets/genesis_banner.png" alt="Genesis banner" style="max-width:100%; height:auto;" />
</p>

# 🧠 Genesis — GPT-2 From Scratch

<div align="center">

**A 163M parameter language model built from scratch using PyTorch.**
*No HuggingFace `transformers`. No pretrained weights. Every layer written by hand.*

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## GB10 Spark restart (current path)

Genesis keeps its original GPT-style model, about **162.6M parameters** at the
new default 512-token context (the old 1,024-token version has 163.0M). The new
Spark path trains it from random initialization on a more varied 80/20 token
mix: [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
and [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus).
Both dataset cards list ODC-BY; review their terms and provenance for your use.
This is base language-model training, so it does not create a chat assistant by
itself. A 163M model will also have limited factual reliability and reasoning.

The earlier WikiText, Colab, and Mac instructions below describe historical
experiments. They do not feed into this fresh run.

### Set up on Spark

Use a Spark-compatible **CUDA PyTorch build** supplied by the machine or its
NVIDIA development environment. Avoid replacing it with an unrelated wheel.
Install the other packages and verify CUDA/BF16 before downloading data:

```bash
python3 -m pip install numpy tiktoken datasets flask
python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -i 0
```

The final two values should be `True`, and `nvidia-smi` must return a numeric
temperature. If temperature is unavailable, the trainer refuses to start by
default. `--allow-missing-temperature` is an explicit override that disables
automatic heat pausing; use it only after arranging another way to monitor the
Spark. GPU temperature alone does not measure chassis or room temperature.

### Prepare data and train

```bash
# Streams the sources, tokenizes once on the CPU, writes about 6 GB of tokens.
python3 prepare_spark_data.py --out spark_data

# One conservative 60-minute session; restarts use the same command plus --resume.
python3 spark_train.py --data spark_data --out spark_run
python3 spark_train.py --data spark_data --out spark_run --resume
```

Preparation targets 2.4B FineWeb-Edu and 0.6B Cosmopedia tokens, with separate
document-level validation splits. It streams data rather than loading a whole
dataset into RAM. The `.bin` files and `manifest.json` are required for resume;
do not edit them mid-run. Choose an empty output directory for a new dataset.
Allow substantial free disk space for token files, source download caches, and
the roughly 2 GB training checkpoint plus its temporary copy.

Defaults: context 512, microbatch 1, gradient accumulation 16, BF16, two CPU
threads, 5 minutes active / 2 minutes idle, temperature check every 5 updates,
pause at 75 °C and resume below 65 °C, checkpoint every 500 updates, and
checkpoint/exit after 60 minutes. These temperatures are adjustable operating
choices, **not** an NVIDIA safety rating. Schedule runs around the Spark's
primary application; an active training burst still uses the GPU heavily.

At the default 8,192 tokens/update, 366,210 updates request roughly 3B training
tokens. This is an ambitious long run for shared hardware, and useful quality
is not guaranteed. First run a small pipeline pilot, then use the full data and
settings after checking its resource use with the Spark owner:

```bash
python3 prepare_spark_data.py --out spark_pilot_data \
  --fineweb-tokens 1000000 --cosmopedia-tokens 250000 \
  --val-tokens-per-source 20000
python3 spark_train.py --data spark_pilot_data --out spark_pilot_run \
  --max-steps 20 --eval-every 20 --save-every 20
```

The pilot checks the pipeline, not model quality. Inspect validation loss during
the long run and periodically generate samples. The `--max-steps` value is part
of the learning-rate schedule and must stay the same when resuming a run.

To pause: press Ctrl+C in the training terminal, or send `SIGUSR1`/`SIGTERM`
to its PID. The current optimizer update finishes, then `spark_run/latest.pt`
is saved atomically and the process exits. Resume with `--resume`. The 60-minute
limit and normal completion also save. Temperature pauses keep the process
alive, doing no training work until the reading cools; Ctrl+C still exits.
Never use `kill -9` for a planned stop. Run inference from a checkpoint with:

```bash
python3 generate.py --ckpt spark_run/latest.pt --prompt 'Explain photosynthesis:' --tokens 80
GENESIS_CKPT=spark_run/latest.pt python3 app.py
```

Training code: `prepare_spark_data.py`, `spark_train.py`, `model.py`, and
`attention.py`. PyTorch scaled dot product attention uses an optimized backend
when the installed build and input permit it; this script does not require
third-party FlashAttention packages.

---

## What is this?

Genesis is a GPT-2 language model implemented **entirely from scratch** — from the multi-head attention mechanism to the byte-pair tokenizer wrapper to the production training loop. This is my first deep learning project, built to truly understand how large language models work under the hood.

```
"The French Revolution began in 1866. The Spanish were the last
two-year-old boyhood – the Spanish-speaking War of 1878..."
```
*— Genesis at step 91k. Grammatically fluent, factually hilarious.*

---

## Architecture

Genesis follows the **GPT-2** architecture (Radford et al., 2019):

```
Token IDs ──→ Token Embedding + Positional Embedding ──→ Dropout
                              │
                              ▼
                  ┌───────────────────────┐
                  │  × 12 Transformer     │
                  │  Blocks (Pre-LN):     │
                  │                       │
                  │  LayerNorm → MHA      │  ← Causal masked multi-head attention
                  │  + Residual           │
                  │                       │
                  │  LayerNorm → FFN      │  ← GELU activation, 4× expansion
                  │  + Residual           │
                  └───────────────────────┘
                              │
                              ▼
                  Final LayerNorm → Linear Head → Logits
```

### Model Specs

| Parameter | Value |
|:----------|:------|
| Parameters | 163,009,536 (~163M) |
| Vocabulary | 50,257 (GPT-2 BPE via tiktoken) |
| Context Length | 1,024 tokens |
| Embedding Dim | 768 |
| Attention Heads | 12 |
| Transformer Layers | 12 |
| FFN Hidden Dim | 3,072 (4 × 768) |
| Activation | GELU (tanh approximation) |
| Normalization | Pre-LayerNorm |

> **Why 163M instead of 124M?** GPT-2 ties its input embedding and output head weights (saving ~38.6M params). Genesis keeps them separate — a deliberate choice to understand the full parameter space.

---

## Training Pipeline

Genesis is trained in three phases:

```
Phase 1                    Phase 2                         Phase 3
WikiText-103        Cosmopedia-100k + TinyStories       Chat Fine-tune
~130M tokens              ~515M tokens                    (Future)
──────────────►  ──────────────────────────────►  ──────────────────►
  Foundation          Diverse knowledge +            Conversational
  knowledge          narrative coherence               behavior
```

### Phase 1 — WikiText-103 (Complete)

| Detail | Value |
|:-------|:------|
| Dataset | [Salesforce/wikitext-103-v1](https://huggingface.co/datasets/Salesforce/wikitext) |
| Tokens | ~130M |
| GPU | Tesla T4 (15GB VRAM) |
| Training | 3 epochs, cosine LR (3e-4 → 1e-5), AMP FP16, grad accum = 8 |
| Best Val Loss | ~3.29 (perplexity ≈ 27) |

### Phase 2 — Cosmopedia + TinyStories (In Progress)

| Detail | Value |
|:-------|:------|
| Datasets | [Cosmopedia-100k](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-100k) (~50M tokens) + [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (~465M tokens) |
| Purpose | Diverse educational content + narrative coherence (Microsoft Research designed TinyStories specifically for small LMs) |
| LR | 1e-4 (lower to preserve WikiText knowledge) |
| Forgetting Check | WikiText val loss monitored every 500 steps |

### Phase 3 — Chat Fine-tuning (Future)

Instruction fine-tuning on a conversational dataset to teach the model turn-taking and Q&A behavior.

---

## Project Structure

```
Genesis-124M/
├── model.py                  # GPTModel, TransformerBlock, LayerNorm, FeedForward, GELU
├── attention.py              # MultiHeadAttention with causal masking
├── embeddings.py             # Token + Positional embeddings (educational reference)
├── tokenizer.py              # tiktoken BPE wrapper + educational SimpleTokenizerV2
├── data.py                   # GPTDataset, sliding-window DataLoader factory
├── clean_data.py             # WikiText preprocessing (headers, @-@, <unk>, HTML entities)
│
├── train.py                  # Production training loop — AMP, cosine LR, grad accum,
│                             #   gradient clipping, checkpointing, CSV logging
├── run_wiki.py               # Local CPU/MPS training runner (with thermal throttling)
│
├── finetune_cosmopedia.py    # Phase 2: Cosmopedia + TinyStories continued pretraining
│                             #   with memory-efficient dataset + WikiText forgetting check
│
├── generate.py               # Inference — temperature, top-k, top-p (nucleus) sampling
│                             #   + auto config detection from checkpoint weights
├── app.py                    # Flask web UI — retro CRT terminal for interactive generation
│
├── colab_124m.ipynb          # Colab notebook for Phase 1 (WikiText) training
├── colab_cosmopedia.ipynb    # Colab notebook for Phase 2 (Cosmopedia + TinyStories)
├── kaggle_resume_train.ipynb # Kaggle training notebook
│
└── genesis_hall_of_frame.txt # Sample outputs from the model at various checkpoints
```

---

## Quick Start

### Requirements

```bash
pip install torch tiktoken datasets flask
```

### Generate text with a trained model

```bash
python generate.py \
    --ckpt best_model.pt \
    --prompt "The history of Rome" \
    --tokens 100 \
    --temp 0.8 \
    --topk 40
```

### Run the web UI

```bash
python app.py
# Open http://localhost:5000
```

### Train from scratch (locally)

```bash
# Small model (~27M params) for testing
python run_wiki.py

# Phase 2 on an Apple Silicon MacBook Air (downloads and caches data locally)
python finetune_cosmopedia.py \
  --phase1 ./path/to/phase1_best_model.pt \
  --save_dir ./Dataset \
  --ckpt_dir ./Model \
  --save_path ./Model/manual.pt \
  --wiki_val ./wikitext103_val.txt

# While training, save manually from another terminal (macOS):
kill -USR1 $(pgrep -f "finetune_cosmopedia.py")

# Resume an interrupted local Phase 2 run
python finetune_cosmopedia.py \
  --resume ./Model/manual.pt \
  --save_dir ./Dataset \
  --ckpt_dir ./Model

# The full 124M model works on MPS, but is intentionally conservative:
# batch=1, context=512, gradient accumulation=32, and cooling pauses.
# Install `osx-cpu-temp` separately if you want temperature polling:
#   brew install osx-cpu-temp
# Add `--require_temp_sensor` to refuse to start without that reading.
```

### Train on Colab (historical)

1. Open `colab_124m.ipynb` in Google Colab
2. Set runtime to **T4 GPU**
3. Run cells 1 → 8
4. Training auto-resumes from Drive checkpoints across sessions

---

## Training Features

The training pipeline includes:

- **Mixed Precision (AMP)** — FP16 on CUDA with TF32 enabled
- **Cosine LR Schedule** — Linear warmup → cosine decay
- **Gradient Accumulation** — Effective batch size of 32 on T4 (batch=4 × accum=8)
- **Gradient Clipping** — `clip_grad_norm_(params, 1.0)`
- **Checkpointing** — Colab saves to Drive every 500 steps; local Mac runs save manually with `SIGUSR1`
- **CSV Logging** — Step, loss, LR, tokens/sec — persists across sessions
- **Sample Generation** — Prints model outputs during training for qualitative monitoring
- **WikiText Forgetting Check** (Phase 2) — Monitors whether new data causes catastrophic forgetting

---

## Sample Outputs

### At Step 91,000 (Phase 1 — WikiText)

```
>> The French Revolution began in
The French Revolution began in 1866. The Spanish were the last 
two-year-old boyhood – the Spanish-speaking War of 1878.

>> Albert Einstein discovered that
Albert Einstein discovered that he was pregnant with the car. 
According to the New York Times, "the first time a young man 
would have been the first time he had a"...
```

The model has learned fluent English grammar and Wikipedia-style structure — but factual accuracy is, shall we say, *creative*. This is expected for a 163M model at this training stage.

---

## Key Implementation Details

### What I built from scratch

- **Multi-head causal self-attention** with parallel head processing via reshape (not head loops)
- **Pre-LayerNorm transformer blocks** matching GPT-2 paper
- **Tanh-approximated GELU** activation
- **Sliding-window dataset** with configurable stride for next-token prediction
- **Production training loop** with all the bells and whistles (AMP, cosine LR, gradient accumulation, checkpointing)
- **Inference engine** with temperature, top-k, and top-p (nucleus) sampling
- **Auto config detection** — `generate.py` inspects checkpoint weight dimensions to reconstruct model config without needing the config dict

### What I used (not built from scratch)

- **tiktoken** — OpenAI's BPE tokenizer (GPT-2 vocabulary)
- **PyTorch** — Tensor operations, `nn.Module`, `nn.Embedding`, `nn.Linear`, autograd
- **Flask** — Web server for the interactive UI
- **HuggingFace datasets** — Dataset downloading for Phase 2

---

## Lessons Learned

1. **Data quality > quantity** — WikiText-103 alone teaches grammar but not coherent multi-sentence output. Adding TinyStories dramatically improves narrative flow.
2. **Small models hallucinate confidently** — 163M parameters is enough for fluent English but not for factual accuracy. Einstein being "pregnant with the car" is a feature, not a bug (at this scale).
3. **Checkpoint everything** — Colab disconnects are inevitable. Saving to Drive every 500 steps saved me dozens of hours.
4. **Weight tying matters** — The difference between 124M and 163M params is entirely the un-tied embedding weights. Something to fix in v2.
5. **Learning rate is everything** — Phase 2 uses 1e-4 (not 3e-4) to avoid catastrophic forgetting of Phase 1 knowledge.

---

## Roadmap

- [x] Phase 1: WikiText-103 pretraining (~130M tokens)
- [ ] Phase 2: Cosmopedia-100k + TinyStories (~515M tokens)
- [ ] Phase 3: Conversational fine-tuning
- [ ] Weight tying (163M → 124M params)
- [ ] FlashAttention / PyTorch SDPA integration
- [ ] KV Cache for faster inference
- [ ] `torch.compile()` optimization

---

## Hardware Used

| Phase | GPU | VRAM Used | Training Time |
|:------|:----|:----------|:-------------|
| Phase 1 | Tesla T4 (Colab) | ~0.71 GB | ~10+ Colab sessions |
| Phase 2 | Tesla T4 (Colab) | ~0.71 GB | ~3-4 sessions (est.) |

---

## References

- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019) — GPT-2 paper
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) — Transformer architecture
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023) — Microsoft's small LM dataset
- [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) — HuggingFace synthetic textbook dataset

---

## License

MIT

---

<div align="center">

*Built from scratch with curiosity and way too many Colab sessions.*

*Used Claude AI to refactor this code for making it public (didn't use AI to write the whole code).*

</div>
