# How to train a sparse autoencoder on language-model activations

For a single-site sparse autoencoder (SAE), **one training example is the activation vector for one token position at one chosen site in a frozen language model. The input and the reconstruction target are the same vector.** The SAE learns to express that vector as a sum of a few learned directions. This guide uses the ReLU encoder and decoder-norm-weighted L1 objective described in [*Scaling Monosemanticity*, “Sparse Autoencoders”](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html).

## 1. Build the activation dataset

Choose a model checkpoint and one recording site. For example, use the residual stream immediately after transformer block 5. Record the exact module or hook name so you can collect validation activations and later apply the SAE at the same point.

1. Split representative text into training and validation documents. Tokenize each sequence with the model's tokenizer, keep token order intact, and pass the attention mask when batching padded sequences.
2. Run the frozen model in evaluation mode with gradient recording disabled. At the chosen site, collect a tensor of shape `[sequences, positions, d]`, where `d` is the activation width.
3. Discard padding positions and flatten the other two dimensions. Each remaining row is one contextual activation of shape `[d]`. Shuffle these rows for training. Retain the document and position alongside each row if you want to inspect the passages that activate a feature.
4. Compute one scale factor on the training rows. Following the paper, use $s=\sqrt{d/\mathbb{E}_{\rm train}\|r\|_2^2}$ for raw activation $r$, so the mean squared norm of $x=sr$ is $d$. Save $s$ and apply it to validation and inference data.

For example, capture the last token of *crane* in “At the building site, the crane lifted a beam.” Call its raw vector $r$. The encoder receives $x=sr$, and the decoder is scored against that same $x$. Repeat with “Beside the marsh, a crane spread its wings.” The different prefix gives the model different context at *crane*. Each recording yields its own input–target pair, with no “machine” or “bird” label.

| Quantity | Example for a batch of 256 token positions |
| --- | --- |
| Input | $X$ of shape $[256,d]$ |
| Reconstruction target | The same $X$, with the same row order and scaling |
| Learned feature activations | $Z$ of shape $[256,F]$, where $F$ is the chosen dictionary width |
| Predicted reconstruction | $\hat X$ of shape $[256,d]$ |

The corpus supplies contexts. The frozen model supplies the numerical targets. Next-token labels and human feature names play no role in this loss.

## 2. Encode, decode, and score one batch

For one normalized vector $x$, compute

$$
z=\operatorname{ReLU}(W_e x+b_e),\qquad
\hat x=b_d+W_d z=b_d+\sum_{i=1}^F z_i w_i,
$$

where $w_i$ is column $i$ of $W_d$. The encoder chooses the strength $z_i$ of each feature for this token. The decoder column gives the direction that feature contributes. A dictionary can have more features than the activation width ($F>d$) because any one token uses only a subset of the dictionary.

Minimize the batch average of

$$
\mathcal L(x)=\underbrace{\|x-\hat x\|_2^2}_{\text{reconstruction error}}
+\lambda\underbrace{\sum_i z_i\|w_i\|_2}_{\text{sparsity penalty}}.
$$

The reconstruction term measures the discrepancy in every coordinate. The sparsity term charges for using features. Weighting by decoder-column norm means halving $z_i$ while doubling $w_i$ leaves both the contribution and its cost unchanged. Tune $\lambda$ against held-out reconstruction and sparsity together.

## 3. Fit the SAE

This minimal PyTorch loop accepts batches of normalized activation rows. Set `d` to the hook width. Choose `n_features`, `lr`, and `l1_coeff` for your run. Keep the batch iterable outside the model so the same code can consume cached rows or a stream of frozen activations.

```python
import torch
from torch import nn


class SparseAutoencoder(nn.Module):
    def __init__(self, d, n_features):
        super().__init__()
        self.encoder = nn.Linear(d, n_features)
        self.decoder = nn.Linear(n_features, d)

    def forward(self, x):
        z = torch.relu(self.encoder(x))
        return self.decoder(z), z


def train_epoch(sae, batches, optimizer, l1_coeff):
    sae.train()
    for x in batches:
        x = x.detach().to(sae.encoder.weight)
        x_hat, z = sae(x)
        reconstruction = (x_hat - x).square().sum(dim=1)
        column_norms = sae.decoder.weight.norm(dim=0)
        sparsity = (z * column_norms).sum(dim=1)
        loss = (reconstruction + l1_coeff * sparsity).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

Instantiate the SAE once, create an optimizer such as `torch.optim.Adam(sae.parameters(), lr=lr)`, and call `train_epoch` with newly shuffled batches each epoch. Only the SAE's encoder, decoder, and biases receive optimizer updates. The code sums over coordinates and averages over examples, matching the formula above. Averaging the reconstruction over coordinates as well would change the effective strength of the sparsity penalty.

## 4. Evaluate the learned representation

- **Reconstruction.** On held-out sequences, measure the squared reconstruction error. Compare it with the error from always predicting the training-set mean activation.
- **Sparsity.** Report the mean number of positive features per token ($L_0$) and the fraction of features that never activate on the evaluation sample. Give the sample size so the latter measure is interpretable.
- **Effect on the language model.** For a behavioral check, replace the activation at the same hook with $\hat x/s$, continue the forward pass, and compare next-token loss with the unmodified model. This uses next-token labels for evaluation.
- **Feature meaning.** Inspect held-out passages that strongly activate a feature and test the proposed interpretation on contrasting contexts. The training objective supplies reconstruction targets; feature names come from this later analysis.

For comparison, the repository's CLT guide uses paired recordings of residual inputs and MLP outputs across layers. Here a single recording site supplies both sides of the reconstruction pair. [How to train a cross-layer transcoder](CLT_TRAINING.md)
