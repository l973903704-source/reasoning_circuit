# How to train a cross-layer transcoder

A cross-layer transcoder (CLT) learns a sparse set of features that predicts what a frozen transformer's MLPs write into the residual stream. Each feature reads from one layer at one token position. Its activation can contribute to the predicted MLP output at that same position in its own layer and in every later layer. The training targets come directly from the transformer. Human-readable names such as “divide by 5” are assigned during subsequent analysis. [Ameisen et al., *Circuit Tracing*, §2.1](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

## 1. Collect aligned inputs and targets

Run representative sequences through the frozen model with gradients disabled. For each non-padding token position, record two vectors at every layer that has an MLP:

| Tensor for one token | Where to read it | Role |
| --- | --- | --- |
| $x^j$ | Residual stream at the input site of MLP $j$ | Input to the encoder at layer $j$ |
| $y^j$ | MLP $j$'s output contribution to the residual stream, before the residual addition | Target for the reconstruction at layer $j$ |

For a model with $L$ MLP layers and residual width $d$, one example contains two arrays of shape $[L,d]$. A batch of $B$ token positions has shape $[B,L,d]$ for each array. The model processes the original sequences in order, so each recorded vector already reflects its preceding context. Shuffle the **completed token records** for CLT training, keeping all layers and targets for each position together.

The authors normalize the residual inputs and MLP targets separately for each layer. For an implementation, split the corpus by sequence before collecting train and validation records, fit normalization statistics on the training records, and save them with the CLT. You will need the same input transform and the inverse target transform when inserting predictions back into the model. Appendix D.2 describes the separate normalization and token-level shuffling. [Training details](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#:~:text=We%20shuffle%20our%20training%20data%20at%20the%20token%20level)

## 2. Encode each layer and reconstruct across layers

Use a learned encoder $E_j$ and feature thresholds $\theta_j$ at each layer. With $F$ features per layer, $E_j$ has shape $[F,d]$. In the equations below, inputs and targets are in training-normalized units.

$$
h^j=E_j x^j, \qquad a^j_i=h^j_i\,\mathbf{1}[h^j_i>\theta^j_i].
$$

The second operation is JumpReLU. A feature below its threshold has zero activation. For every source layer $j$ and destination layer $k$ with $j\le k$, learn a decoder matrix $D_{j,k}$ of shape $[d,F]$. Predict each target by adding all contributions that can reach it:

$$
\hat y^k=\sum_{j=1}^{k} D_{j,k}a^j.
$$

For three layers, the decoder has six blocks. Follow the same activation $a^1$ across the three rows:

| Target | Prediction |
| --- | --- |
| First MLP output | $D_{1,1}a^1$ |
| Second MLP output | $D_{1,2}a^1+D_{2,2}a^2$ |
| Third MLP output | $D_{1,3}a^1+D_{2,3}a^2+D_{3,3}a^3$ |

For example, suppose one layer-1 feature activates at strength 2. If its layer-2 decoder column is $(0.3,-0.1)$, it contributes $(0.6,-0.2)$ to the predicted layer-2 output. Its layer-3 column can point in a different direction. Training learns both columns from their respective reconstruction errors.

## 3. Compute the loss and update the CLT

Average the following per-token objective over the batch. For a feature $i$ at layer $j$, let $v_{j,i}$ be the concatenation of its decoder columns from $D_{j,j}$ through $D_{j,L}$.

$$
\mathcal L =
\underbrace{\sum_{k=1}^{L}\|\hat y^k-y^k\|_2^2}_{\text{MLP reconstruction}}
+
\underbrace{\lambda(t)\sum_{j,i}\tanh\!\left(c\,\|v_{j,i}\|_2\,a_i^j\right)}_{\text{feature sparsity}}.
$$

The first term rewards accurate MLP predictions. The second charges for activating features. Including the decoder norm keeps a feature from reducing its penalty simply by shrinking its activations and proportionally enlarging its decoder weights. The authors ramp $\lambda(t)$ linearly from zero to its final value over the full training run. They use a straight-through gradient estimator for JumpReLU so the thresholds can learn. Their reported starting threshold is 0.03 and estimator bandwidth is 1.0. For Haiku runs they also add a preactivation penalty proportional to $\sum_{j,i}\max(0,-h_i^j)$, with coefficient $3\times10^{-6}$, to reduce dead features. [*Circuit Tracing*, Appendix D.2](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#:~:text=We%20train%20our%20cross-layer%20transcoder%20using)

The batch loop below uses zero-based layer indices and row-major tensors. It shows tensor operations in pseudocode. `jump_relu_ste` denotes JumpReLU with the threshold gradient estimator; a plain Boolean comparison in autodiff would omit that threshold gradient.

```python
for step, (x, y) in enumerate(training_batches):
    # x and y are normalized, aligned recordings with shape [B, L, d].
    h = [x[:, j] @ encoder[j].T for j in range(L)]
    a = [jump_relu_ste(h[j], threshold[j]) for j in range(L)]
    prediction = [
        sum(a[j] @ decoder[j, k].T for j in range(k + 1))
        for k in range(L)
    ]
    reconstruction = sum(
        (prediction[k] - y[:, k]).square().sum(dim=-1) for k in range(L)
    )  # [B]
    sparsity = 0
    for j in range(L):
        # One norm per source feature, across all its destination layers.
        columns = cat([decoder[j, k] for k in range(j, L)], dim=0)
        feature_norm = columns.norm(dim=0)  # [F]
        sparsity += tanh(c * feature_norm * a[j]).sum(dim=-1)  # [B]

    loss = (reconstruction + sparsity_weight(step) * sparsity).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()  # CLT encoders, decoders and thresholds only
```

This loop shows the two core loss terms. To match the Haiku variant, include the auxiliary preactivation term before backpropagation. Keep all encoder inputs tied to the original transformer's recordings throughout training. A prediction error at layer 3 can then update all three encoders and all three decoder blocks that contributed to that output.

## 4. Evaluate reconstruction and behavior separately

1. **Held-out reconstruction.** Report error per layer on unseen sequences. Compare CLTs at similar sparsity and report $L_0$, the mean number of active features per token summed over layers. A smaller error obtained by activating many more features has a different interpretability cost.
2. **End-to-end replacement.** Run a fresh forward pass, replacing each MLP output with the CLT prediction in the original units and letting attention run normally. Later encoders now read residuals produced by the replacement model itself. Compare its next-token distribution with the frozen model's using top-1 agreement and KL divergence. This test exposes accumulated errors that cached-input reconstruction can miss.
3. **Feature interpretation.** Inspect examples that strongly activate a feature, then test a proposed interpretation on new examples or by intervention. In the companion study, the authors linked a group of learned features to the intermediate value $4/5=0.8$ and tested its role by inhibition. That interpretation was an experimental result obtained after training. [CLT evaluation, §§2.2 and 5.1](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [Companion study, §11](https://transformer-circuits.pub/2025/attribution-graphs/biology.html#dives-cot)
