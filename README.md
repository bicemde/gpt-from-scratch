# Shakespeare Language Model

## Overview

This project implements a small GPT-style language model from scratch using PyTorch. The goal is to understand the main components of a Transformer-based language model and train it to generate text based on the Shakespeare corpus.

Instead of using a pretrained model or PyTorch's built-in Transformer modules, the architecture is implemented from individual components, including causal self-attention, multi-head attention, feed-forward layers and Transformer blocks.

The model learns patterns in Shakespeare's writing and predicts the next token based on the preceding context. It can then generate new text by repeatedly predicting and sampling the next token.

## How It Works

The project follows a typical language-modeling pipeline:

1. Load and preprocess the Shakespeare dataset.
2. Train a Byte Pair Encoding (BPE) tokenizer.
3. Convert the text into token IDs.
4. Create batches of input sequences and their shifted targets.
5. Train a GPT model using causal self-attention.
6. Evaluate the model using training loss, validation loss and perplexity.
7. Generate new text from different prompts.

## Dataset

### Shakespeare

The main dataset is the Tiny Shakespeare corpus, downloaded from:

[ Tiny Shakespeare dataset](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

The text is normalized before training. Empty lines are removed, and the remaining lines are split into three subsets:

- **Training set:** 80%
- **Validation set:** 10%
- **Test set:** 10%

The training set is used to train the tokenizer and language model. The validation set is used to monitor training and compare different hyperparameter configurations. The test set is reserved for final evaluation.

### Wall Street Journal (WSJ)

A second dataset from the Penn Treebank is used to evaluate how well the trained model generalizes to a different text domain.

The WSJ test data can be downloaded from:

[ Penn Treebank test dataset](https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt)

This dataset is used only for evaluation, not training. It provides a way to compare the model's performance on Shakespeare with its performance on a different type of English text.

## Tokenization

Before training, the Shakespeare text is converted into token IDs using a custom Byte Pair Encoding (BPE) tokenizer.

BPE starts with smaller units and repeatedly merges frequently occurring pairs into larger tokens. This allows the tokenizer to represent common sequences efficiently while still handling less frequent words and character combinations.

The number of merge operations (`k`) controls the size of the vocabulary. The project evaluates three configurations:

- `k = 250`
- `k = 1000`
- `k = 4000`

Special tokens are also added:

- `<bos>`: marks the beginning of a sequence.
- `<eos>`: marks the end of a sequence.

The tokenizer is trained only on the training data. The same tokenizer is then used to encode the validation and test sets.

## GPT Architecture

The model is implemented from scratch in PyTorch. It follows the decoder-only Transformer architecture.

### 1. Token and Positional Embeddings

Each input token ID is converted into a vector using a token embedding layer.

Since the model also needs information about token positions, positional embeddings are added to the token embeddings. This gives the model information about both the identity and position of each token.

### 2. Causal Self-Attention

Self-attention allows the model to use information from previous tokens when predicting the next token.

For each position, the model computes query, key and value representations. Attention scores are calculated using the queries and keys, scaled, and converted into attention weights.

A causal mask prevents the model from accessing future tokens. This ensures that each position can only attend to itself and earlier positions.

### 3. Multi-Head Attention

Instead of calculating attention only once, the model uses multiple attention heads.

Each head learns different relationships between tokens. Their outputs are concatenated and projected back into the embedding dimension.

### 4. Feed-Forward Network

After attention, each Transformer block applies a feed-forward neural network independently to each token position.

This network consists of linear transformations, a ReLU activation and dropout.

### 5. Transformer Blocks and Output Layer

The model stacks multiple Transformer blocks. Residual connections allow information to pass through the network more easily.

The final hidden representations are passed through a language-modeling output layer, which produces logits over the vocabulary.

A softmax operation can convert these logits into probabilities for the next token.

### Architecture Configuration

The default CPU configuration is:

| Parameter | Value |
|---|---:|
| Embedding dimension | 128 |
| Number of attention heads | 4 |
| Number of Transformer layers | 3 |
| Context window (`block_size`) | 64 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Dropout | 0.1 |
| Training steps | 2000 |
| Random seed | 42 |

## Training

The model is trained using next-token prediction.

For each training example, the input consists of a sequence of tokens, while the target is the same sequence shifted one position to the right.

For example:

```text
Input:  To be or not
Target: be or not to
```

The model learns to predict the target token at every position using only the preceding context.

Training uses:

- **Loss function:** Cross-entropy loss
- **Optimizer:** AdamW
- **Evaluation:** Training and validation loss
- **Batching:** Randomly sampled sequences of fixed length

The training loop performs the following operations:

1. Sample a batch of input sequences and targets.
2. Pass the input through the GPT model.
3. Calculate the cross-entropy loss.
4. Clear the previous gradients.
5. Backpropagate the loss.
6. Update the model parameters using AdamW.

Training and validation losses are recorded during training and visualized to monitor model performance.

## Experiments

The project includes several experiments to investigate the effect of different model configurations.

### Experiment 1 – Vocabulary Size

The model is trained with three different BPE vocabulary configurations:

- `k = 250`
- `k = 1000`
- `k = 4000`

The remaining model and training parameters are kept fixed.

The results are compared using validation and test perplexity per token and per character. This experiment examines how the number of BPE merges affects vocabulary size and language-model performance.

### Experiment 2 – Hyperparameter Comparison

Two hyperparameters are investigated:

**Number of Transformer layers (`n_layer`):**

- 1 layer
- 2 layers
- 3 layers

**Learning rate (`lr`):**

- 0.0003
- 0.001
- 0.003

Each parameter is varied independently while the other settings remain at their baseline values.

Validation perplexity is recorded for each configuration, and the results are visualized to compare their effects on model performance.

### Experiment 3 – Model Comparison

The GPT model is evaluated alongside the count-based n-gram model and the neural n-gram model developed in the earlier assignments.

The comparison considers language-model performance, model size and training characteristics.

This helps illustrate the differences between count-based prediction, a neural n-gram model with a fixed context and a Transformer model that uses self-attention.

## Text Generation

After training, the GPT model can generate new text based on a starting prompt.

The generation process works iteratively:

1. The model receives a prompt.
2. It predicts a probability distribution over the vocabulary for the next token.
3. A token is selected from this distribution.
4. The selected token is added to the context.
5. The process repeats until the maximum number of tokens is reached or an `<eos>` token is generated.

Two generation modes are used:

- **Sampling:** Selects the next token according to the predicted probability distribution. This produces more varied outputs.
- **Argmax:** Always selects the token with the highest predicted probability. This produces more deterministic outputs.

The project generates multiple samples using the same prompts to compare the outputs of the two modes. It also compares generated text from the count-based, neural n-gram and GPT models.

## Evaluation

Model performance is measured using cross-entropy loss and perplexity.

Perplexity measures how well a language model predicts a sequence of tokens. Lower perplexity generally indicates better predictive performance.

Both token-level and character-level perplexity are reported where applicable.

The evaluation includes:

- Training and validation loss curves.
- Validation and test perplexity.
- Perplexity comparisons across different BPE vocabulary sizes.
- Hyperparameter comparisons.
- Evaluation on the WSJ test dataset.
- Text generation using sampling and argmax decoding.

The WSJ evaluation is particularly useful for examining domain generalization. Since the model is trained on Shakespeare, its performance is expected to be worse on modern newspaper text.

