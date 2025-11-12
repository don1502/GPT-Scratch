# GPT Scratch — A Minimal Transformer Language Model

This project is a **from-scratch implementation of a GPT-style language model** built using pure PyTorch. It’s inspired by Andrej Karpathy’s _“nanoGPT”_ and _“minGPT”_ — designed to help understand the inner workings of Transformer architectures, including **multi-head self-attention**, **feedforward layers**, and **token embeddings**.

---

## 🚀 Features

- Fully functional **Transformer decoder** built from scratch
- Implements:
  - Multi-Head Self-Attention
  - Positional and Token Embeddings
  - Layer Normalization
  - Feedforward Network with Dropout
- Learns directly from text data (`input.txt`)
- Character-level text generation
- Configurable hyperparameters for training
- Compatible with **CPU** or **CUDA GPU**

---

## 🧠 Model Overview

The architecture roughly follows the structure of GPT:

```
Token + Positional Embeddings
        ↓
Stack of Transformer Blocks (Attention + FFN)
        ↓
Layer Normalization
        ↓
Linear Head → Vocabulary Logits
```

Each **Transformer Block** performs:

1. Multi-Head Self-Attention
2. Add & Norm
3. Feedforward Network
4. Add & Norm

---

## ⚙️ Requirements

Install dependencies:

```bash
pip install torch
```

Make sure you have a dataset named **`input.txt`** in the project directory:

```bash
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

---

## 🧩 Usage

### 1. Train the Model

Run the training script:

```bash
python gpt_scratch.py
```

By default, it trains on **Tiny Shakespeare** for a few thousand iterations and prints:

- Training and validation loss
- Number of model parameters
- Generated text sample at the end

You can tweak hyperparameters (like layers, heads, or embedding size) at the top of the file:

```python
n_embd = 64
n_head = 4
n_layer = 4
block_size = 32
learning_rate = 1e-3
```

---

## 🧾 Example Output

```
step 0: train loss 4.1254, val loss 4.1298
step 100: train loss 2.3456, val loss 2.5678
...
0.42 M parameters
Generated Text:
ROMEO: Then let me come to thee, and I will say—
LADY: What light is yonder breaks from thine eyes...
```

---

## 🧮 File Structure

```
├── gpt_scratch.py       # Main training and model definition file
└── input.txt            # Training data (e.g., Tiny Shakespeare)
```

---

## 🧰 Components

| Component             | Description                                             |
| --------------------- | ------------------------------------------------------- |
| `Head`                | Implements a single self-attention head                 |
| `MultiHeadAttention`  | Combines multiple attention heads                       |
| `FeedForward`         | Linear → ReLU → Linear feedforward layer                |
| `Block`               | Transformer block (Attention + FeedForward + LayerNorm) |
| `BigramLanguageModel` | Full model integrating embeddings and blocks            |
| `estimate_loss()`     | Computes average train/validation loss                  |
| `generate()`          | Produces new text tokens autoregressively               |

---

## 🧠 How It Learns

The model is trained to predict the next character in a sequence given a context window (`block_size`).  
The loss function used is **Cross-Entropy**, and optimization is done with **AdamW**.

---

## 🧬 Generate Text

After training, the script automatically generates text:

```python
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=2000)[0].tolist()))
```

---

## 🛠️ Future Improvements

- Add model checkpoint saving/loading
- Implement BPE tokenization for word-level modeling
- Integrate a sampling temperature for diverse generations
- Extend context length and embedding dimensions
