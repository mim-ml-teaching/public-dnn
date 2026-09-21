# Introduction to `einsum`


`einsum` looks like a magic string. `einsum('ij,jk->ik', A, B)` is a matrix product, `'ii->'` is a trace, `'bhqd,bhkd->bhqk'` is half of attention. 
People tend to memorize these strings one at a time, even though the idea behind them is over a century old.
The notation comes from physics and mathematics, where the [Einstein summation convention](https://mathworld.wolfram.com/EinsteinSummation.html) was invented to strip cluttered $\sum$ signs out of vector, matrix, and tensor equations. 

Scientific computing borrowed this shorthand and turned it into a framework-independent language for tensors: [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html), [PyTorch](https://pytorch.org/docs/stable/generated/torch.einsum.html), [JAX](https://jax.readthedocs.io/en/latest/_autosummary/jax.numpy.einsum.html), and [TensorFlow](https://www.tensorflow.org/api_docs/python/tf/einsum) all share the exact same `einsum` syntax, and [einops](https://github.com/arogozhnikov/einops) extends it to readable axis names. 
At first glance it can look like yet another cryptic, regex-like syntax, but once you get familiar with it, it is far more obvious than `reshape`, `squeeze`, and standard PyTorch operations.

There is a simpler mental model: every `einsum` is a loop nest. Once you can see the loops, you can read and write any einsum without memorizing anything.
This post shows those loops, one multiply-add at a time. 

---

## The one rule

Here is the whole of `einsum` in one sentence:

> **Multiply the elements indexed by the corresponding letters, and sum over the letters missing after `->`.**

Each letter labels a dimension of a tensor, and wherever the same letter appears, those dimensions must have equal size. Letters that appear after the arrow have their dimension *preserved* in the output, and each becomes an outer loop. Letters that disappear after the arrow are *summed*: each becomes an inner loop that adds things up. For the matrix product `'ij,jk->ik'`, the dimensions `i` and `k` are preserved while `j` is summed:

```python
import torch

I, J, K = 2, 3, 4
A = torch.randn(I, J)
B = torch.randn(J, K)

out = torch.zeros(I, K)
for i in range(I):          # preserved
    for k in range(K):      # preserved
        for j in range(J):  # summed
            out[i, k] += A[i, j] * B[j, k]

# Identical to:
out_einsum = torch.einsum('ij,jk->ik', A, B)
```

Notice what happens if we want to swap dimensions: we do not need to run a transposition (`.T` or `.transpose()`). 
We just swap the order of the letters. If `A` has shape `(J, I)` instead of `(I, J)`, we write `'ji,jk->ik'`. 

```python
A_T = torch.randn(J, I)

# No .T or .transpose() needed—just swap the letters:
out1 = torch.einsum('ji,jk->ik', A_T, B)   # same as A_T.T @ B
```

or if we want the output itself transposed, we swap the letters after the arrow to `'ij,jk->ki'`:

```python
A_T = torch.randn(J, I)
out2 = torch.einsum('ij,jk->ki', A, B)     # same as (A @ B).T

```

This is the power of **relabelling**: each letter acts as a label for a dimension, so we no longer need to memorize numeric axis positions like `dim=0`, `dim=1`, or `transpose(-2, -1)`. 
Once every dimension has a letter, `einsum` tracks which dimensions belong together, no matter what order you write them in.

---

## Pure products and pure sums

The rule has two extremes. If every letter is preserved after `->`, nothing is added up and every output entry is a single product. The outer product `'i,j->ij'` is the classic example:

```python
import torch

I, J = 2, 3
a = torch.randn(I)
b = torch.randn(J)

out = torch.zeros(I, J)
for i in range(I):      # preserved
    for j in range(J):  # preserved
        out[i, j] = a[i] * b[j]

# Identical to:
out_einsum = torch.einsum('i,j->ij', a, b)  # or torch.outer(a, b)

```

The element-wise (Hadamard) product `'ij,ij->ij'` is the same idea with two matrices: shared letters preserved after the arrow mean "same index", not "sum":

```python
A = torch.randn(I, J)
B = torch.randn(I, J)

out = torch.zeros(I, J)
for i in range(I):      # preserved
    for j in range(J):  # preserved
        out[i, j] = A[i, j] * B[i, j]

# Identical to:
out_einsum = torch.einsum('ij,ij->ij', A, B)  # or A * B

```

At the other extreme, `einsum` with a single tensor reduces it by summing. Dropping `j` in `'ij->i'` sums across each row, while dropping both letters in `'ij->'` sums every entry into a scalar (`A.sum()`):

```python
out = torch.zeros(I)
for i in range(I):      # preserved
    for j in range(J):  # summed
        out[i] += A[i, j]

# Identical to:
out_einsum = torch.einsum('ij->i', A)  # or A.sum(dim=1)

```

A letter repeated *inside one operand* means those two dimensions share the same index. `'ii'` therefore walks along the main diagonal `S[i, i]` in a single loop. Preserve `i` (`'ii->i'`) and you extract the diagonal; drop it (`'ii->'`) and you sum those diagonal entries into the trace:

```python
N = 3
S = torch.randn(N, N)

# Diagonal: 'ii->i'
diag = torch.zeros(N)
for i in range(N):      # preserved
    diag[i] = S[i, i]

# Trace: 'ii->'
trace = torch.tensor(0.0)
for i in range(N):      # summed
    trace += S[i, i]

# Identical to:
diag_einsum = torch.einsum('ii->i', S)    # or torch.diagonal(S)
trace_einsum = torch.einsum('ii->', S)    # or torch.trace(S)

```

## Batches come for free

A letter that appears in every operand and is *preserved* after `->` acts as a batch dimension: `einsum` wraps the whole operation in an outer loop over `b` and runs the exact same computation independently for each slice. Batched matrix multiplication is just the standard matrix product with a `b` placed in front of every operand:

```python
import torch

batch, I, J, K = 2, 3, 4, 5
A = torch.randn(batch, I, J)
B = torch.randn(batch, J, K)

out = torch.zeros(batch, I, K)
for b in range(batch):          # preserved (batch)
    for i in range(I):          # preserved
        for k in range(K):      # preserved
            for j in range(J):  # summed
                out[b, i, k] += A[b, i, j] * B[b, j, k]

# Identical to:
out_einsum = torch.einsum('bij,bjk->bik', A, B)  # or torch.bmm(A, B)

```

What if `b` appears in only one operand and is preserved in the output? Then the second tensor is reused across every item in the batch. That is the exact pattern of a linear layer. PyTorch stores the weight matrix `W` of `nn.Linear` with shape `(out_features, in_features)` (`(O, I)`), so standard PyTorch requires `x @ W.T`. With `einsum`, there is no transpose to remember—the shared summed letter `i` pairs the input features automatically:

```python
batch, I, O = 2, 4, 3
x = torch.randn(batch, I)
W = torch.randn(O, I)

out = torch.zeros(batch, O)
for b in range(batch):          # preserved (batch)
    for o in range(O):          # preserved
        for i in range(I):      # summed
            out[b, o] += x[b, i] * W[o, i]

# Identical to:
out_einsum = torch.einsum('bi,oi->bo', x, W)  # or x @ W.T

```

Finally, passing the same matrix twice with different row letters gives all pairwise dot products between its rows—the Gram matrix `'nd,md->nm'`:

```python
N, D = 3, 4
X = torch.randn(N, D)

out = torch.zeros(N, N)
for n in range(N):              # preserved
    for m in range(N):          # preserved
        for d in range(D):      # summed
            out[n, m] += X[n, d] * X[m, d]

# Identical to:
out_einsum = torch.einsum('nd,md->nm', X, X)  # or X @ X.T

```

Notice how `'nd,md->nm'` sums over the feature dimension `d` while preserving both row indices `n` and `m`. That is the exact first step of attention.





## More than two operands

Nothing limits `einsum` to two tensors. With three or more inputs, the loop nest simply multiplies more factors together in each step.

The bilinear form $x^\top A y$ uses three operands: a vector `x` with dimension `i`, a matrix `A` with dimensions `i, j`, and a vector `y` with dimension `j`. Because neither `i` nor `j` appears after `->`, both dimensions are *summed* and the result collapses to a single number:

```python
import torch

I, J = 3, 4
x = torch.randn(I)
A = torch.randn(I, J)
y = torch.randn(J)

out = torch.tensor(0.0)
for i in range(I):      # summed
    for j in range(J):  # summed
        out += x[i] * A[i, j] * y[j]

# Identical to:
out_einsum = torch.einsum('i,ij,j->', x, A, y)  # or x @ A @ y

```

Adding a batch letter turns the exact same pattern into a batched bilinear layer (`'bi,ij,bj->b'`), where `b` is preserved as the outer loop.

With three or more operands, the *order* in which intermediate tensors are multiplied starts to matter enormously for speed and memory, even though the final result is identical. Rather than running one giant loop over every letter at once, `einsum` breaks the expression into a sequence of pairwise contractions. PyTorch automatically chooses a fast contraction path under the hood (using `opt_einsum`), while in NumPy you should pass `np.einsum(..., optimize=True)`—or inspect the chosen plan with `np.einsum_path`—so you do not accidentally build huge intermediate arrays.

---

## Attention is two einsums and a softmax

Scaled dot-product attention  is now within reach. Given:
* `queries` of shape `(q_len, d_head)`, 
* `keys` of shape `(k_len, d_head)`, 
* `values` of shape `(k_len, d_head)`, 

attention computes pairwise similarity `scores` of shape `(q_len, k_len)` $S_{qk}$, normalizes each row with a softmax into attention `weights` of shape `(q_len, k_len)`, and uses those `weights` to take a weighted average of `values`—producing an `output` of shape `(q_len, d_head)`:

$$S_{qk} = \frac{1}{\sqrt{D}} \sum_{d} Q_{qd} K_{kd}, \qquad P_{qk} = \operatorname{softmax}_k(S_{qk}), \qquad O_{qd} = \sum_{k} P_{qk} V_{kd}.$$

Each sum is a single `einsum`. The first one (`'qd,kd->qk'`) preserves the query index `q` and key index `k` while summing over the feature dimension `d`—the exact Gram-matrix pattern from earlier, with no `.T` needed on `keys`. Softmax is the only step that is not an `einsum`: it normalises each row of `scores` along `k` so the `weights` sum to $1$. The second `einsum` (`'qk,kd->qd'`) switches the summed letter to `k` and preserves `q` and `d`:

```python
import torch

q_len, k_len, d_head = 3, 4, 2
queries = torch.randn(q_len, d_head)
keys = torch.randn(k_len, d_head)
values = torch.randn(k_len, d_head)

# 1. Attention scores: 'qd,kd->qk' (q, k preserved; d summed)
raw_scores = torch.zeros(q_len, k_len)
for q in range(q_len):              # preserved
    for k in range(k_len):          # preserved
        for d in range(d_head):     # summed
            raw_scores[q, k] += queries[q, d] * keys[k, d]

scores = raw_scores / (d_head ** 0.5)
# Identical to:
scores_einsum = torch.einsum('qd,kd->qk', queries, keys) / (d_head ** 0.5)

# 2. Softmax normalises each row along k (not an einsum)
weights = scores.softmax(dim=-1)

# 3. Attention output: 'qk,kd->qd' (q, d preserved; k summed)
output = torch.zeros(q_len, d_head)
for q in range(q_len):              # preserved
    for d in range(d_head):         # preserved
        for k in range(k_len):      # summed
            output[q, d] += weights[q, k] * values[k, d]

# Identical to:
output_einsum = torch.einsum('qk,kd->qd', weights, values)

```

In real multi-head attention, the `batch` and `heads` dimensions sit in front of everything, giving `queries` of shape `(batch, heads, q_len, d_head)` and `keys`, `values` of shape `(batch, heads, k_len, d_head)`:

```python
batch, heads = 2, 4
queries = torch.randn(batch, heads, q_len, d_head)
keys = torch.randn(batch, heads, k_len, d_head)
values = torch.randn(batch, heads, k_len, d_head)

scores = torch.einsum('bhqd,bhkd->bhqk', queries, keys) / (d_head ** 0.5)
# scores = scores.masked_fill(causal_mask, float('-inf'))  # optional causal mask
weights = scores.softmax(dim=-1)                            # normalize over k
output = torch.einsum('bhqk,bhkd->bhqd', weights, values)

```

Because `b` and `h` appear in every operand and are preserved after `->`, they behave just like batch letters: `einsum` wraps both loop nests in two outer loops (`for b in range(batch):` and `for h in range(heads):`) and runs single-head attention independently for every batch item and head—with no `.transpose(-2, -1)` to keep track of.

---

## Names instead of letters (optional)

Everything in this post works with built-in `torch.einsum` alone—you do not need any extra libraries. Still, single letters get crowded once tensors have four or five dimensions. **`torch.einsum` and `np.einsum` only accept single letters**: if you pass `'batch d_in, ...'`, they read the string character by character and raise an error.

If you want readable dimension names, the optional [einops](https://github.com/arogozhnikov/einops) library (`uv add einops`) offers its own `einops.einsum`. It accepts full words separated by spaces, takes the tensors *first* and the pattern *last*, and always requires the `->` arrow.

The underlying loops are identical—only the loop variable names become self-documenting:

```python
import torch
import einops

batch, d_in, d_out = 2, 4, 3
inputs = torch.randn(batch, d_in)
weights = torch.randn(d_out, d_in)

out = torch.zeros(batch, d_out)
for b in range(batch):          # preserved
    for o in range(d_out):      # preserved
        for i in range(d_in):   # summed
            out[b, o] += inputs[b, i] * weights[o, i]

# Identical to:
out_einops = einops.einsum(inputs, weights, "batch d_in, d_out d_in -> batch d_out")
# Same result as torch.einsum("bi,oi->bo", inputs, weights)

```

This pays off most in multi-head attention, where `'bhqd,bhkd->bhqk'` becomes self-explanatory at a glance:

```python
scores = einops.einsum(
    queries, keys,
    "batch heads q_len d_head, batch heads k_len d_head -> batch heads q_len k_len",
) / (d_head ** 0.5)

```

Good catch—those two features are what take `einsum` from neat matrix tricks to handling real neural network architectures without `.view()`, `.reshape()`, or rank checks.

---

## Wildcards and grouped dimensions: `...` and `()`

Two final pieces of syntax eliminate almost every remaining `.view()`, `.reshape()`, and rank-checking boilerplate in neural networks: the **ellipsis (`...`)** and **parentheses (`()`)**.

### Broadcast any leading dimensions with `...`

Suppose you write a linear layer `'bi,oi->bo'`. It works for a 2D batch `(batch, d_in)`, fails on a 1D vector `(d_in,)`, and fails on a 3D sequence `(batch, seq_len, d_in)`.

The ellipsis `...` acts as a wildcard for **zero or more leading dimensions**. In loop terms, `...` gathers whatever dimensions sit at the front of the tensor and wraps the entire operation in an outer loop over every index in those leading dimensions, preserving their shape in the output:

```python
import torch

d_in, d_out = 4, 3
weights = torch.randn(d_out, d_in)

# The same einsum works for 1D, 2D, 3D, or any leading batch dimensions:
y_1d = torch.einsum('...i,oi->...o', torch.randn(d_in), weights)        # shape (3,)
y_2d = torch.einsum('...i,oi->...o', torch.randn(2, d_in), weights)     # shape (2, 3)
y_3d = torch.einsum('...i,oi->...o', torch.randn(2, 5, d_in), weights)  # shape (2, 5, 3)

```

`...` works in both `torch.einsum` and `einops.einsum` (for example, `"... d_in, d_out d_in -> ... d_out"`), making it the cleanest way to write utility functions that should not care whether inputs are unbatched, batched, or have extra sequence and head axes.

### Split and merge dimensions with `()` (`einops` only)

Standard `torch.einsum` strictly maps one letter to one existing dimension—it does **not** support parentheses. Whenever you need to split one axis into two (such as splitting `d_model` into `heads` and `d_head`) or flatten two axes back into one, PyTorch forces you to sandwich `.view()` or `.reshape()` around your `einsum`.

`einops.einsum` solves this with parentheses `(...)`, which group multiple dimensions into a single flattened axis—or unpack a flattened axis into separate dimensions—inline:

```python
import torch
import einops

batch, heads, q_len, d_head, d_model = 2, 4, 3, 8, 32

# 1. Merge heads and project in one step (sizes inferred automatically from `output`):
output = torch.randn(batch, heads, q_len, d_head)
W_out = torch.randn(d_model, heads * d_head)

# Replaces output.transpose(1, 2).reshape(batch, q_len, d_model) @ W_out.T
projected = einops.einsum(
    output, W_out,
    "batch heads q_len d_head, d_model (heads d_head) -> batch q_len d_model",
)

# 2. Project and split into heads in one step (pass `heads` since it is not in any input):
x = torch.randn(batch, q_len, d_model)
W_q = torch.randn(heads * d_head, d_model)

# Replaces (x @ W_q.T).view(batch, q_len, heads, d_head).transpose(1, 2)
queries = einops.einsum(
    x, W_q,
    "batch seq d_model, (heads d_head) d_model -> batch heads seq d_head",
    heads=heads,
)

```


## Try your own

Before checking the cheat sheet below, test the loop rule on a few real deep learning building blocks. For each exercise, decide which letters are **preserved** (outer loops) and which are **summed** (inner loops), then write the `torch.einsum` call.

1. **RGB to grayscale without `.permute()`:** You have a batch of images `images` with shape `(batch, height, width, channels)` and a 1D tensor of colour weights `rgb_weights` with shape `(channels,)`. Collapse the channel dimension into a grayscale batch of shape `(batch, height, width)`.
2. **Multi-Query Attention (MQA):** Standard multi-head attention uses `'bhqd,bhkd->bhqk'`, where every head has its own queries, keys, and values. In Multi-Query Attention (used in many modern LLMs to shrink the KV cache), `queries` still has shape `(batch, heads, q_len, d_head)`, while `keys` and `values` share a single head and have shape `(batch, k_len, d_head)`. Write the two `einsum` strings for MQA scores and MQA output—no `.unsqueeze()` or `.expand()` needed.
4. **Relative positional attention scores:** Some attention variants add a content-to-position score between `queries` of shape `(batch, heads, q_len, d_head)` and relative position embeddings `rel_pos` of shape `(q_len, k_len, d_head)`. Write the `einsum` that produces positional scores of shape `(batch, heads, q_len, k_len)`.
5. **Multi-head output projection without `.reshape()`:** After computing attention `output` of shape `(batch, heads, q_len, d_head)`, standard Transformer code transposes and flattens the heads before applying a linear layer. If the output projection weight `W_out` has shape `(heads, d_head, d_model)`, write a single `einsum` that contracts across *both* `heads` and `d_head` to produce `(batch, q_len, d_model)`.
6. **LoRA (Low-Rank Adaptation) forward pass:** A LoRA adapter updates a layer using two small matrices: `A` of shape `(rank, d_in)` and `B` of shape `(d_out, rank)`. Given `inputs` of shape `(batch, d_in)`, compute the adapter output of shape `(batch, d_out)` in one three-operand `einsum`.

---

## Cheat sheet

| Operation | PyTorch equivalent | `einsum` |
| --- | --- | --- |
| dot product | `torch.dot(a, b)` | `'i,i->'` |
| outer product | `torch.outer(a, b)` | `'i,j->ij'` |
| matrix × vector | `A @ x` | `'ij,j->i'` |
| matrix × matrix | `A @ B` | `'ij,jk->ik'` |
| transpose | `A.T` | `'ij->ji'` |
| tensor permute | `images.permute(0, 3, 1, 2)` | `'bhwc->bchw'` |
| row sums | `A.sum(dim=1)` | `'ij->i'` |
| sum of all entries | `A.sum()` | `'ij->'` |
| trace | `torch.trace(S)` | `'ii->'` |
| diagonal | `torch.diagonal(S)` | `'ii->i'` |
| element-wise product | `A * B` | `'ij,ij->ij'` |
| bilinear form | `x @ A @ y` | `'i,ij,j->'` |
| batched matrix product | `torch.bmm(A, B)` | `'bij,bjk->bik'` |
| linear layer | `inputs @ weights.T` | `'bi,oi->bo'` |
| Gram matrix | `X @ X.T` | `'nd,md->nm'` |
| attention scores | `queries @ keys.transpose(-2, -1)` | `'bhqd,bhkd->bhqk'` |
| attention output | `weights @ values` | `'bhqk,bhkd->bhqd'` |
| broadcast leading dims | `inputs @ weights.T` (any rank) | `'...i,oi->...o'` |
| split / merge axes (`einops`) | `.view()` / `.reshape()` + `@` | `'b h q d, m (h d) -> b q m'` |


