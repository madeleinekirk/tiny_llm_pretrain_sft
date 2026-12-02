# Tiny LLM: Pretraining and Supervised Fine-Tuning from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeleinekirk/tiny_llm_pretrain_sft/blob/main/tiny_llm_pretrain_sft.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A small language model taken through the full LLM training pipeline: training a tokenizer, pretraining a GPT-2-style model from scratch, instruction-tuning it, and measuring how fine-tuning changes what the model has learned.

**Authors:** Madeleine Kirk and Megan Hanson
*Built for COMP 6970 at Auburn University, Spring 2026*

## Pipeline

| Stage | What it does |
|---|---|
| **1. Tokenizer** | Trains an 8,000-token BPE tokenizer with SentencePiece on Penn Treebank (5.9M characters → 1.3M tokens) |
| **2. Pretraining** | Trains a 5.2M-parameter GPT-2-style model (4 layers, 4 heads, 256-dim embeddings, 128-token context) from random initialization with next-token prediction, for 3,000 steps |
| **3. Supervised fine-tuning (SFT)** | Instruction-tunes the pretrained model on a sample of [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), computing loss on response tokens only (prompt tokens masked with `-100`) |
| **4. Ablation** | Compares fine-tuning on 200 vs 2,000 instruction examples |
| **5. Decoding** | Compares greedy decoding with a hand-written top-p (nucleus) sampler across four checkpoints: random init, pretrained, SFT-200, and SFT-2000 |
| **6. Representation analysis** | Compares embedding nearest neighbors, contextual word representations, and forgetting before and after SFT |

## Results

### Pretraining and fine-tuning

| Checkpoint | Validation perplexity |
|---|---|
| Random initialization (step 1) | 5,411 on Penn Treebank |
| After pretraining (3,000 steps) | **178** on Penn Treebank* |
| After SFT on 200 examples (8 epochs) | 205 on Dolly |
| After SFT on 2,000 examples (5 epochs) | **94** on Dolly |

\* Perplexities are estimated on 100 randomly sampled validation batches, so re-measuring the same checkpoint gives slightly different numbers. That is why the forgetting comparison below reports 179 for the pretrained model.

![Pretraining loss curve](assets/pretraining_loss.png)

Ten times more instruction data cut fine-tuning perplexity by more than half. The 200-example run also started overfitting: its validation perplexity bottomed out at 195 in epoch 5 and rose after that while training loss kept falling.

### What fine-tuning changed

- **Catastrophic forgetting:** Penn Treebank perplexity rose from **179 to 1,157** after SFT. Fine-tuning on Dolly largely overwrote the Wall Street Journal patterns learned in pretraining.
- **Word sense separation:** The cosine similarity between the model's representations of "bank" in *"I went to the bank to deposit money"* and *"The river overflowed the bank after the storm"* dropped from **0.73 to 0.55**. The model began separating the financial and river senses, even though neither sentence appears in the fine-tuning data.
- **Embedding neighbors:** The nearest neighbors stayed semantically sensible through fine-tuning. For example, *bank* → banks, loan, banking, reserve, and *money* → funds, investment, assets.

### Decoding

Greedy decoding collapsed into repeating a single token at every checkpoint. Top-p sampling produced varied text, and after SFT on 2,000 examples, fragments of sentence structure began to appear. At 5M parameters, neither method produces usable answers, which is expected for a model this small.

## Known limitations

- **Unknown tokens in output:** Penn Treebank is all lowercase, so the tokenizer never learned capital letters. Any capitalized text, including most of Dolly, maps partly to the unknown token `⁇`, which is why generated text looks like `⁇ he ⁇ nited`. Training the tokenizer on both datasets would fix this.
- **No end-of-sequence token in SFT examples:** The model never learns when to stop, which adds to the repetition in greedy outputs.
- **Scale:** The model is about 5M parameters, trained for about 3,000 steps. The goal is to show each stage of the pipeline and how it behaves, not to produce a capable assistant.

## How to run

1. Open `tiny_llm_pretrain_sft.ipynb` in Google Colab with the badge above and select a GPU runtime, such as a T4.
2. Run all cells. The first cell installs `datasets<4.0.0`, `sentencepiece`, `transformers`, `accelerate`, and `matplotlib`.

The datasets download automatically from Hugging Face. A fixed seed (42) is used throughout.

To run locally instead, install the dependencies with `pip install -r requirements.txt` and skip the `!pip` lines in the first cell. A GPU is strongly recommended.

## Built with

PyTorch · Hugging Face Transformers and Datasets · SentencePiece · NumPy · Matplotlib

## License

Released under the [MIT License](LICENSE).
