# Llama 3 Implementation from Scratch

## Overview

The forward pass of Llama 3 8B in about 300 lines of PyTorch: tokenizer, embeddings, RMSNorm, rotary
position embeddings, grouped-query attention and SwiGLU, using Meta's original weight file. It reads a
prompt and prints the **one** next token the model finds most likely.

It is a restructured version of
[naklecha/llama3-from-scratch](https://github.com/naklecha/llama3-from-scratch) (MIT). That notebook
goes one matrix multiplication at a time; here the same steps are grouped into classes, in the spirit
of Andrej Karpathy's code. I made it to learn, and I am grateful to both for teaching in the open.

The prompt is the one from the original notebook, because The Hitchhiker's Guide to the Galaxy is goated.

## How to run

You need the original Meta weights (about 16 GB, licence required) and enough free memory to load them.

1. Request access at <https://llama.meta.com/llama-downloads/> and download the 8B model with the
   script Meta gives you (a copy from June 2024 is in `images/download.sh`; on Windows use Git Bash).
   You should have:

   ```text
   Meta-Llama-3-8B/consolidated.00.pth
   Meta-Llama-3-8B/params.json
   Meta-Llama-3-8B/tokenizer.model
   ```

2. Install and run:

   ```bash
   pip install -r requirements.txt
   python main.py
   ```

To use another prompt, change `prompt` at the bottom of `main.py`.

## Limits

- One token per run: no generation loop, no sampling and no KV cache.
- Attention loops over the heads in Python. This is easy to read and slow.
- 8B only: the head size (128) and the four query heads per key/value head are written into the code.
- Inference on the CPU only, no training.

The rest of this page explains the theory first. If you know it, go straight to `main.py`.

## Theory

Llama 3 is a large-scale transformer-based language model designed to generate human-like text. The key components of the model include:

1. **Tokenization**: 

Converting text into a sequence of tokens that the model can process.

![alt text](images/token.png)

What is Tokenization?

Tokenization converts raw text into tokens, which are the basic units of meaning in the text. These tokens can be words, subwords, or even individual characters, depending on the tokenization method used. In LLMs, tokenization is essential because it transforms text into a format that can be understood and processed by the model.

Byte Pair Encoding (BPE)

Many modern LLMs, including Llama 3, use Byte Pair Encoding (BPE) for tokenization. BPE is a type of subword tokenization that iteratively merges the most frequent pairs of characters or subwords in the text until a predefined vocabulary size is reached. This method allows the model to handle rare words and new words efficiently.

Steps in BPE Tokenization

Initialize the Vocabulary: Start with a vocabulary of individual characters.

Count Frequencies: Count the frequency of each pair of tokens in the training data.

Merge Frequent Pairs: Merge the most frequent pair of tokens to form a new token. Add this new token to the vocabulary.

Repeat: Repeat the counting and merging steps until the desired vocabulary size is reached.

Example
Consider the word "low" and "lower". Initially, the vocabulary consists of individual characters: {"l", "o", "w", "e", "r"}.

Count the frequency of pairs:

("l", "o"): 1
("o", "w"): 1
("l", "o"): 1
("o", "w"): 1
("w", "e"): 1
("e", "r"): 1
Merge the most frequent pair ("l", "o") to form "lo":

New tokens: {"lo", "w", "e", "r"}
Repeat the process until the desired vocabulary size is reached.

2. **Embedding**: Transforming tokens into dense vector representations.

Embedding is a fundamental concept in Large Language Models (LLMs) like Llama 3. It involves transforming discrete tokens (words, subwords, or characters) into continuous vector representations that capture their meanings and relationships in a high-dimensional space. 

![alt text](images/embedding.svg)

What is an Embedding?

An embedding is a dense vector representation of a token. Unlike one-hot encoding, where each token is represented by a binary vector with a single high value, embeddings are continuous vectors of fixed dimensions. These vectors capture semantic information about the tokens, allowing the model to understand and process language more effectively.

Why are Embeddings Important?

Embeddings serve several crucial purposes in LLMs:

Dimensionality Reduction: Embeddings reduce the high-dimensional space of one-hot encodings into a lower-dimensional space, making computations more efficient.

Semantic Meaning: Embeddings capture the semantic meanings and relationships between tokens. Tokens with similar meanings are represented by vectors that are close to each other in the embedding space.

Handling Sparsity: Embeddings provide dense representations, overcoming the sparsity problem of one-hot encodings.

How are Embeddings Learned?

Embeddings are typically learned during the training of the language model. The training process adjusts the embeddings so that they capture the relationships and meanings of tokens in the context of the tasks the model is trained on.

3. **Attention Mechanism**: Allowing the model to focus on different parts of the input sequence.

# Self-Attention and Multi-Head Self-Attention in Detail

Self-attention and multi-head self-attention are key mechanisms in transformer models, including large language models (LLMs) like Llama 3. These mechanisms allow the model to weigh the importance of different words in a sequence, enabling it to understand context and relationships effectively.

## Self-Attention

Self-attention, also known as scaled dot-product attention, is a mechanism that allows each word in a sequence to focus on other words in the sequence. This helps the model capture dependencies between words, regardless of their distance from each other.

![alt text](images/attention.png)

### Key Components: Q, K, and V

- **Query (Q)**: A vector that represents the current word we are focusing on.
- **Key (K)**: A vector that represents each word in the sequence.
- **Value (V)**: A vector that also represents each word in the sequence, used to construct the final output.

### Steps in Self-Attention

1. **Linear Transformations**:
   - For each word in the input sequence, we create Query, Key, and Value vectors by multiplying the word embedding by three learned matrices \( W_Q \), \( W_K \), and \( W_V \).

2. **Calculate Scores**:
   - We calculate a score for each pair of words by taking the dot product of the Query vector of the current word with the Key vectors of all words.
   - This gives us a measure of similarity or relevance between the current word and all other words.

3. **Scale Scores**:
   - The scores are scaled by dividing by the square root of the dimension of the Key vectors (\( \sqrt{d_k} \)). This step stabilizes the gradients during training.

4. **Softmax**:
   - We apply the softmax function to the scaled scores to obtain attention weights. The weights represent the importance of each word in the sequence relative to the current word.

5. **Weighted Sum**:
   - We multiply the Value vectors by the attention weights and sum them up. This gives us a new representation for the current word that incorporates information from all other words.

### Mathematical Formulation

Given:
- Input sequence: \( X \in \mathbb{R}^{n \times d} \) (where \( n \) is the sequence length and \( d \) is the embedding dimension)
- Learned weight matrices: \( W_Q, W_K, W_V \in \mathbb{R}^{d \times d_k} \)

The steps are:
1. \( Q = XW_Q \)
2. \( K = XW_K \)
3. \( V = XW_V \)
4. \( \text{Scores} = \frac{QK^T}{\sqrt{d_k}} \)
5. \( \text{Attention Weights} = \text{softmax}(\text{Scores}) \)
6. \( \text{Output} = \text{Attention Weights} \cdot V \)

### Code Example (Simplified)

```python
import torch
import torch.nn.functional as F

def self_attention(query, key, value):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, value)
    return output, attention_weights

# Example usage
query = torch.randn(10, 5, 64)  # (batch_size, sequence_length, embedding_dim)
key = torch.randn(10, 5, 64)
value = torch.randn(10, 5, 64)

output, attention_weights = self_attention(query, key, value)
```
## Multi-Head Self-Attention

![alt text](images/multihead.png)

Multi-head self-attention is an extension of self-attention that allows the model to focus on different parts of the sequence simultaneously. It achieves this by using multiple sets of Query, Key, and Value weight matrices, known as heads.

### Benefits of Multi-Head Self-Attention

1. **Captures Different Relationships**: Each head can focus on different aspects of the relationships between words.
2. **Improves Expressiveness**: By combining the outputs from multiple heads, the model can represent more complex patterns and dependencies.

### Steps in Multi-Head Self-Attention

1. **Linear Transformations**:
   - For each head, we create separate Query, Key, and Value vectors by multiplying the word embedding by different learned matrices.
   
2. **Self-Attention Calculation**:
   - We apply the self-attention mechanism independently for each head.
   
3. **Concatenation**:
   - We concatenate the outputs from all heads.
   
4. **Final Linear Transformation**:
   - We apply a final linear transformation to the concatenated outputs to produce the final result.

### Code Example (Simplified)

```python
import torch
import torch.nn.functional as F

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        
        self.linear_q = torch.nn.Linear(d_model, d_model)
        self.linear_k = torch.nn.Linear(d_model, d_model)
        self.linear_v = torch.nn.Linear(d_model, d_model)
        self.linear_out = torch.nn.Linear(d_model, d_model)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        q = self.linear_q(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.linear_k(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, v)
        
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        output = self.linear_out(output)
        
        return output, attention_weights

# Example usage
x = torch.randn(10, 5, 64)  # (batch_size, sequence_length, embedding_dim)
mhsa = MultiHeadSelfAttention(d_model=64, num_heads=8)
output, attention_weights = mhsa(x)
```

### Explanation

- **Initialization**: The `MultiHeadSelfAttention` class is initialized with the model dimension (`d_model`) and the number of heads (`num_heads`).
- **Linear Transformations**: The input `x` is linearly transformed to create Query, Key, and Value vectors for each head.
- **Reshape for Multi-Head**: The vectors are reshaped and transposed to separate the heads.
- **Self-Attention for Each Head**: Self-attention is applied independently for each head.
- **Concatenate and Final Linear Transformation**: The outputs from all heads are concatenated and passed through a final linear layer to produce the final output.

## Architecture

Now let's move to the Llama 3 part

![alt text](images/llama3.png)

Components of the Architecture

- **Input Embeddings**:
  - The input text is first tokenized into a sequence of tokens.
  - Each token is converted into a dense vector representation (embedding) using an embedding layer.
  - This embedding layer transforms the discrete tokens into continuous vector space, allowing the model to process them efficiently.

- **Rotary Positional Encodings**:
  - LLaMA uses Rotary Positional Encodings (RoPE). Nothing is added to the embeddings: inside each attention layer, the query and key vectors are rotated by an angle that depends on the position of the token.
  - The score between two tokens then depends on the distance between them.

- **RMS Normalization (RMS Norm)**:
  - Root Mean Square (RMS) normalization is applied to stabilize the training and inference process.
  - RMS normalization helps in maintaining numerical stability by normalizing the activations based on their root mean square values.

- **Self-Attention Layer**:
  - The self-attention mechanism allows the model to weigh the importance of each token in the sequence relative to every other token.
  - LLaMA uses Grouped-Query Attention: several query heads (four in the 8B model) share one key head and one value head, which saves memory. Real servers also keep a KV (Key-Value) cache between tokens; this implementation does not.
  - The self-attention layer produces three sets of vectors: Query (Q), Key (K), and Value (V).

- **Feed-Forward Network (SwiGLU)**:
  - Following the self-attention layer, the output is passed through a feed-forward network.
  - The feed-forward network has three linear layers. SwiGLU (Swish-Gated Linear Unit) multiplies `silu(w1(x))` by `w3(x)`, element by element, and `w2` maps the result back to the model size.
  - This component helps in transforming the representations further, adding non-linearity and complexity to the model.

- **Residual Connections and RMS Normalization**:
  - Residual connections (skip connections) are added around the self-attention and feed-forward layers. These connections help in preserving the original input information and improving gradient flow during backpropagation.
  - RMS normalization is applied before the attention, before the feed-forward network, and once more after the last layer.

- **Output Linear and Softmax Layers**:
  - The final output from the feed-forward network goes through a linear transformation.
  - A softmax function is applied to the output to convert it into probabilities. This is typically used during the generation of text, where the model predicts the next token in the sequence.

### Detailed Process Flow

1. **Embedding Layer**:
   - **Input**: Tokenized text
   - **Output**: Dense vector representations (embeddings)

2. **Self-Attention Layer**:
   - **Input**: Normalized embeddings
   - **Output**: Contextualized token representations using self-attention
   - **Operations**: Query, Key, and Value computations, rotation of queries and keys by position, attention score calculations, softmax, and weighted sum

3. **Feed-Forward Network**:
   - **Input**: Contextualized token representations
   - **Output**: Transformed token representations
   - **Operations**: `w2(silu(w1(x)) * w3(x))`

4. **Residual Connections and RMS Normalization**:
   - **Input**: Transformed token representations
   - **Output**: Normalized and residual-enhanced representations

5. **Final Linear and Softmax Layers**:
   - **Input**: Normalized representations
   - **Output**: Probability distributions over the vocabulary (for predicting the next token)

### Iterative Process (Nx)

The architecture includes multiple layers (Nx), where "N" represents the number of such layers stacked together. Each layer contains the self-attention and feed-forward sub-layers.

The output of one layer becomes the input to the next layer, allowing the model to build increasingly complex and abstract representations.

![alt text](images/llama_pic.webp)