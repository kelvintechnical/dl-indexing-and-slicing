# Lab 05: Indexing, Slicing, and Reshaping — Moving Data Around

**Series:** `dl-foundations-math` · **Lab 5 of the Novice → Expert path**
**Subjects covered:** integer indexing, slicing, fancy indexing, boolean masks, reshape, view, flatten, permute, transpose, squeeze, gather, scatter
**Career arcs covered:** ML Engineer (data wrangling), AI Engineer (token routing), Kaggle (feature selection), Interview (top debugging skill), Research (paper code reading)
**Prerequisite:** [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes), [`dl-tensor-operations`](https://github.com/kelvintechnical/dl-tensor-operations), [`dl-matrix-multiplication`](https://github.com/kelvintechnical/dl-matrix-multiplication), [`dl-broadcasting`](https://github.com/kelvintechnical/dl-broadcasting)
**Time Estimate:** 45–60 minutes
**Difficulty arc:** Tasks 1–6 foundation · 7–12 practical · 13–17 advanced · 18–20 interview-realistic

---

## 🎯 Objective

Become fluent in moving values into and out of tensors. By the end of this lab you can use any of: integer indexing, slicing, boolean masks, fancy indexing, reshape, view, permute, transpose, squeeze, gather, and scatter — and know when each is the right tool.

---

## 🧠 Concept: Two Big Operations, Many Variations

```
1. SELECT  - pick values out
   - integer index:  x[2]
   - slice:          x[1:4]
   - boolean mask:   x[x > 0]
   - fancy:          x[[0, 2, 4]]
   - gather:         x.gather(dim, indices)

2. RESHAPE - rearrange the same values
   - reshape:        x.reshape(3, 4)
   - view:           x.view(3, 4)
   - flatten:        x.flatten()
   - permute:        x.permute(0, 2, 1)
   - transpose:      x.transpose(0, 1)
   - squeeze:        x.squeeze()
   - unsqueeze:      x.unsqueeze(0)
```

> **The view/copy rule:** Slicing and reshape *usually* return **views** (shared memory). Boolean masks and fancy indexing *always* return **copies**.

---

## 📚 Indexing Reference Table

| Op | Code | View or copy | Use case |
|---|---|---|---|
| Single element | `x[i, j]` | view (scalar) | Inspect one value |
| Row | `x[i]` | view | Get a row |
| Column | `x[:, j]` | view | Get a column |
| Slice | `x[a:b]` | view | Get a range |
| Step slice | `x[::2]` | view | Every other element |
| Boolean mask | `x[mask]` | **copy** | Filter by condition |
| Fancy index | `x[[0, 2, 4]]` | **copy** | Pick rows by index list |
| Gather | `x.gather(1, idx)` | new tensor | Per-row index lookup |

## 📚 Reshape Reference Table

| Op | Code | View or copy | Use case |
|---|---|---|---|
| Reshape | `x.reshape(...)` | view if possible, else copy | Safe |
| View | `x.view(...)` | view only (errors on non-contig) | Strict |
| Flatten | `x.flatten(start_dim=1)` | view | Before `nn.Linear` |
| Squeeze | `x.squeeze()` | view | Remove size-1 dims |
| Unsqueeze | `x.unsqueeze(dim)` | view | Add size-1 dim |
| Transpose | `x.transpose(d0, d1)` | view (non-contig) | Swap two dims |
| Permute | `x.permute(...)` | view (non-contig) | Reorder all dims |

> **The non-contig rule:** After `transpose`, `permute`, or some `expand` calls, memory is no longer contiguous. Some ops require `.contiguous()` first.

---

## 🛣️ Career Pathway Sidebar

| Level | Why this lab matters |
|---|---|
| Self-taught | Every data preprocessing script uses these |
| Kaggle | Feature selection and batching |
| ML Engineer interview | "Convert this batch to model-ready shape" |
| AI Engineer (LLM) | Token routing, padding masks, KV-cache slicing |
| Research | Reading any modern model implementation requires this |

---

## 🔧 The 20 Tasks

> Each task has the standard four blocks (**Purpose / code / Expected output / Switches / Output decoded / Troubleshoot**) **plus** an **In plain English** narration with an analogy.

---

### Task 1 — Single element and row indexing

```python
import torch
x = torch.tensor([[10, 11, 12],
                  [20, 21, 22],
                  [30, 31, 32]])

print("x[1, 2]:", x[1, 2])
print("x[0]   :", x[0])
print("x[-1]  :", x[-1])
```

**In plain English:**
> "`x[1, 2]` gives ONE cell. `x[0]` gives the whole first row. `x[-1]` gives the last row (negative indices count from the end)."

**Analogy:** Like a spreadsheet's address bar. `B3` picks one cell; clicking the row 3 header selects the whole row. Negative indices are the spreadsheet's `Ctrl+End` — they take you to the back.

**What we're proving:** A **single index** drops that dimension. The result has one fewer rank than the input. `x[1, 2]` is a 0D scalar; `x[0]` is a 1D row.

**Expected output:**

```
x[1, 2]: tensor(22)
x[0]   : tensor([10, 11, 12])
x[-1]  : tensor([30, 31, 32])
```

**Switches**

| Token | Meaning |
|---|---|
| `x[i, j]` | Single cell |
| `x[i]` | Whole row `i` |
| `x[-1]` | Last row |

**Output decoded**

| Line | Meaning |
|---|---|
| `tensor(22)` | A 0D tensor (scalar) |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `IndexError` | Print `.shape` first |

---

### Task 2 — Slicing rows and columns

```python
import torch
x = torch.arange(12).reshape(3, 4)
print(x)
print("rows 0-1   :", x[0:2])
print("col 2      :", x[:, 2])
print("every other:", x[:, ::2])
```

**In plain English:**
> "Slice rows 0 through 1. Pick column 2 (one column — drops the column dim). Step-slice every other column with `::2`."

**Analogy:** Python list slicing, but in 2D. The `:` means *'all'* along that axis; `::2` is *'every other,'* like skipping every other stair on the way up.

**What we're proving:** Slicing **keeps** the dim (even if length 1). `x[:, 2]` returns a 1D vector; `x[:, 2:3]` returns a 2D column. The `[a:b]` notation is **exclusive on `b`**, just like Python lists.

**Expected output:**

```
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])
rows 0-1   : tensor([[0, 1, 2, 3],
                     [4, 5, 6, 7]])
col 2      : tensor([ 2,  6, 10])
every other: tensor([[ 0,  2],
                     [ 4,  6],
                     [ 8, 10]])
```

**Switches**

| Token | Meaning |
|---|---|
| `x[a:b]` | Rows `a` through `b-1` |
| `x[:, j]` | All rows, column `j` |
| `x[:, ::2]` | All rows, every other column |

**Output decoded**

| Line | Meaning |
|---|---|
| Column drops a dim | `x[:, 2]` removes the column axis |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Got `(N, 1)` instead of `(N,)` | Use `x[:, j]` not `x[:, j:j+1]` if you want to drop the dim |

---

### Task 3 — Boolean masking

```python
import torch
x = torch.tensor([5, 10, 15, 20, 25])
mask = x > 12
print("mask:", mask)
print("vals:", x[mask])
```

**In plain English:**
> "Build a True/False mask from `x > 12`. Index by the mask. Only True positions survive — and the result is always flat (1D)."

**Analogy:** A sieve. The mask is the sieve pattern; values that line up with True fall through. The True/False shape was 2D? Doesn't matter — the output is always 1D.

**What we're proving:** Boolean indexing returns a **1D tensor** of the values where the mask is True. Always a **copy** (not a view).

**Expected output:**

```
mask: tensor([False, False,  True,  True,  True])
vals: tensor([15, 20, 25])
```

**Switches**

| Token | Meaning |
|---|---|
| `x > 12` | Element-wise comparison returns bools |
| `x[mask]` | Select positions where mask is `True` |

**Output decoded**

| Line | Meaning |
|---|---|
| Filtered 1D tensor | Flat by default |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Mask shape mismatch | Mask must match the tensor's shape |

---

### Task 4 — Fancy indexing with a list of indices

```python
import torch
x = torch.tensor([100, 101, 102, 103, 104, 105])
idx = torch.tensor([0, 2, 4])
print(x[idx])
```

**In plain English:**
> "Use a tensor of indices `[0, 2, 4]` to pick those specific positions from `x`. Output shape matches the index tensor."

**Analogy:** A shopping list. You hand the cashier a list — *'one of #0, one of #2, one of #4'* — and they fetch exactly those items in the order you asked. Duplicates allowed: `[0, 0, 1]` returns three things.

**What we're proving:** Fancy indexing is always a **copy** (not a view). Order matters; duplicates are allowed. Output shape equals the index tensor's shape.

**Expected output:**

```
tensor([100, 102, 104])
```

**Switches**

| Token | Meaning |
|---|---|
| `x[[0, 2, 4]]` or `x[idx]` | Pick specific positions |

**Output decoded**

| Line | Meaning |
|---|---|
| Same-shape selection | Output shape matches `idx` shape |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Got duplicates | That is expected; `[0, 0, 1]` returns three values |

---

### Task 5 — Slicing returns views (not copies)

```python
import torch
x = torch.arange(6).reshape(2, 3)
row = x[0]
row[0] = 999
print(x)
```

**In plain English:**
> "Slice row 0 into `row`. Mutate `row[0]`. The original `x[0, 0]` changes too — same memory."

**Analogy:** Opening a window into a house. The window isn't a separate house — looking through it shows you the actual house. Painting what you see through the window paints the real house.

**What we're proving:** Slicing returns a **view** (shared memory). Modifying the view modifies the source. If you need an independent copy, use `.clone()`.

**Expected output:**

```
tensor([[999,   1,   2],
        [  3,   4,   5]])
```

**Switches**

| Token | Meaning |
|---|---|
| `x[0]` | View into row 0 |
| Mutation propagates | Same memory |

**Output decoded**

| Line | Meaning |
|---|---|
| `x[0, 0]` is 999 | Confirms shared memory |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Want a copy | `row = x[0].clone()` |

---

### Task 6 — Boolean mask returns a copy

```python
import torch
x = torch.tensor([1, 2, 3, 4, 5])
mask = x > 2
selected = x[mask]
selected[0] = 999
print(x)
print(selected)
```

**In plain English:**
> "Boolean mask filters values into `selected`. Mutate `selected[0]`. The original `x` is **unchanged**."

**Analogy:** Photocopying a document and writing on the copy. The original stays clean. Unlike slicing (which is a window), boolean masking is a Xerox.

**What we're proving:** Boolean indexing **always copies** (unlike slicing, which usually returns a view). This is the asymmetry that trips up most beginners — and the reason you should remember which is which.

**Expected output:**

```
tensor([1, 2, 3, 4, 5])
tensor([999,   4,   5])
```

**Switches**

| Token | Meaning |
|---|---|
| `x[mask]` | Always returns a new tensor |

**Output decoded**

| Line | Meaning |
|---|---|
| `x` unchanged | Boolean masks copy data |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wanted in-place edit | Use `x[mask] = value` directly |

---

### Task 7 — Reshape

```python
import torch
x = torch.arange(12)
print(x.reshape(3, 4))
print(x.reshape(2, 2, 3).shape)
```

**In plain English:**
> "12 numbers in 1D. Reshape to `(3, 4)`. Reshape to `(2, 2, 3)`. Same 12 numbers; new addresses."

**Analogy:** Rearranging the same set of marbles. 12 marbles in one row, or 3 rows of 4, or a `2 × 2 × 3` cube. The marbles are unchanged — only the seating chart.

**What we're proving:** Reshape never adds or removes values. The **product of dims must equal `numel`**. `reshape(3, 5)` on 12 elements fails because `3 * 5 ≠ 12`.

**Expected output:**

```
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])
torch.Size([2, 2, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `x.reshape(...)` | New shape; same values |
| Product of dims | Must equal `numel` |

**Output decoded**

| Line | Meaning |
|---|---|
| `(2, 2, 3)` → 12 elements | Same `numel` as `(12,)` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Shape product mismatch | New shape must multiply to original `numel` |

---

### Task 8 — `view` vs `reshape`

```python
import torch
x = torch.arange(12).reshape(3, 4)
xt = x.T

try:
    xt.view(12)
except RuntimeError as e:
    print("view fails:", e)

print("reshape works:", xt.reshape(12))
```

**In plain English:**
> "`view` is **strict** — requires contiguous memory. `reshape` is **forgiving** — silently copies if needed. After `.T` (transpose), memory is non-contiguous, so `view` fails but `reshape` succeeds."

**Analogy:** `view` is a strict guard at the door: no ID, no entry. `reshape` is the same guard, but if your ID is wrong they'll quickly photocopy a replacement and let you in. The photocopy costs memory; the strict check is free.

**What we're proving:** When in doubt, use `reshape`. It always works (maybe slowly). Use `view` when you want explicit confirmation that no copy happened — `view` will fail loudly if it would have to copy.

**Expected output:**

```
view fails: view size is not compatible with input tensor's size and stride...
reshape works: tensor([ 0,  4,  8,  1,  5,  9,  2,  6, 10,  3,  7, 11])
```

**Switches**

| Token | Meaning |
|---|---|
| `view` | Strict, requires contiguous |
| `reshape` | Forgiving, copies if needed |

**Output decoded**

| Line | Meaning |
|---|---|
| `reshape` worked on non-contig | It copied internally |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `view` fails after `transpose` | Use `reshape` or `.contiguous().view(...)` |

---

### Task 9 — Flatten

```python
import torch
batch = torch.randn(32, 3, 8, 8)
flat = batch.flatten(start_dim=1)
print(flat.shape)
```

**In plain English:**
> "Image batch `(32, 3, 8, 8)`. Flatten everything from dim 1 onward → `(32, 192)`. Now ready for `nn.Linear`."

**Analogy:** Origami crane → flat sheet of paper. Same paper, collapsed for easy feeding into a printer (or in our case, a dense layer).

**What we're proving:** `flatten(start_dim=1)` **preserves** the batch dim and collapses everything after it into one feature dim. This is the standard prep step before a classifier head. Forget `start_dim=1` and you'll flatten the batch dim too.

**Expected output:**

```
torch.Size([32, 192])
```

**Switches**

| Token | Meaning |
|---|---|
| `flatten(start_dim=1)` | Keep batch dim, fold the rest |
| `flatten()` | Folds everything into 1D |

**Output decoded**

| Line | Meaning |
|---|---|
| `(32, 192)` | `3 * 8 * 8 = 192` features |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Lost batch dim | Add `start_dim=1` |

---

### Task 10 — Squeeze and unsqueeze

```python
import torch
x = torch.zeros(1, 3, 1, 5)
print("before:", x.shape)
print("squeeze:", x.squeeze().shape)
print("squeeze(0):", x.squeeze(0).shape)
print("unsqueeze:", x.squeeze().unsqueeze(0).shape)
```

**In plain English:**
> "`squeeze()` removes **all** size-1 dims. `squeeze(0)` removes only dim 0 if it's size 1. `unsqueeze(dim)` inserts a new size-1 dim at that position."

**Analogy:** **Squeeze** = "remove the cardboard packing inserts you don't need." **Unsqueeze** = "add an insert here to fit a specific slot." The product (the actual data) is unchanged.

**What we're proving:** Always prefer **`squeeze(dim)` with an explicit dim** over generic `squeeze()`. The generic version will silently remove a batch dim if it happens to be size 1 — a subtle bug source in batched code.

**Expected output:**

```
before: torch.Size([1, 3, 1, 5])
squeeze: torch.Size([3, 5])
squeeze(0): torch.Size([3, 1, 5])
unsqueeze: torch.Size([1, 3, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `squeeze()` | Remove **ALL** size-1 dims |
| `squeeze(dim)` | Remove that specific size-1 dim |
| `unsqueeze(dim)` | Insert a size-1 dim at that position |

**Output decoded**

| Line | Meaning |
|---|---|
| `(3, 5)` | Both size-1 dims removed |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Accidentally squeezed batch dim | Use `squeeze(dim)` with explicit dim |

---

### Task 11 — Permute

```python
import torch
img = torch.randn(32, 3, 224, 224)
nhwc = img.permute(0, 2, 3, 1)
print(nhwc.shape)
```

**In plain English:**
> "Image batch `(32, 3, 224, 224)` — PyTorch's `(B, C, H, W)`. Permute to `(B, H, W, C)` — TensorFlow's `NHWC` format."

**Analogy:** Rearranging four columns of a spreadsheet into a new order. Same rows of data, different column ordering. `permute(0, 2, 3, 1)` says *"new order = original dim 0, then 2, then 3, then 1."*

**What we're proving:** `permute` reorders **all** dimensions in one call. Essential for interop between PyTorch (`NCHW`) and TensorFlow/Keras/NumPy image conventions (`NHWC`).

**Expected output:**

```
torch.Size([32, 224, 224, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `permute(0, 2, 3, 1)` | New dim order: `(B, H, W, C)` |

**Output decoded**

| Line | Meaning |
|---|---|
| `(B, H, W, C)` | The TensorFlow / numpy image format |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `view` after permute fails | Call `.contiguous()` first |

---

### Task 12 — Transpose

```python
import torch
A = torch.randn(2, 3, 4)
print(A.transpose(0, 1).shape)
print(A.transpose(-1, -2).shape)
```

**In plain English:**
> "Swap dim 0 and 1 → `(3, 2, 4)`. Or swap the last two dims with `.transpose(-1, -2)` → `(2, 4, 3)` (the form used in matmul)."

**Analogy:** Swapping **two specific cards** in a hand of cards while leaving the rest in place. `permute` shuffles the whole hand; `transpose` only trades two cards.

**What we're proving:** `transpose(d0, d1)` swaps two dims. `permute(...)` reorders all dims. `.T` is shorthand that only works clearly on 2D — for 3D+ always use `transpose(-1, -2)`.

**Expected output:**

```
torch.Size([3, 2, 4])
torch.Size([2, 4, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `transpose(d0, d1)` | Swap two specific dims |
| `.T` | Only swaps last two; less general |

**Output decoded**

| Line | Meaning |
|---|---|
| Single-dim swap | Permute would do the same with more arguments |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `.T` on 3D gave unexpected shape | Use `transpose(-1, -2)` for the last two only |

---

### Task 13 — Gather

```python
import torch
x = torch.tensor([[10, 11, 12],
                  [20, 21, 22],
                  [30, 31, 32]])
idx = torch.tensor([[2, 1, 0],
                    [0, 2, 1],
                    [1, 0, 2]])

print(x.gather(1, idx))
```

**In plain English:**
> "For each row of `x`, pick values according to the corresponding row of `idx`. Per-row lookups happening in parallel."

**Analogy:** Three customers at three different ATMs, each typing in their own withdrawal pattern. Customer 1 wants `(2, 1, 0)`; customer 2 wants `(0, 2, 1)`; customer 3 wants `(1, 0, 2)`. Each row of `idx` independently controls which positions get pulled from the corresponding row of `x`.

**What we're proving:** `gather` is the vectorized **per-row index** operation. It's how you do "look up the right token's logits per sample" in batched LLM code, how beam search picks top-k candidates per beam, and how you read from batched embeddings.

**Expected output:**

```
tensor([[12, 11, 10],
        [20, 22, 21],
        [31, 30, 32]])
```

**Switches**

| Token | Meaning |
|---|---|
| `x.gather(dim, idx)` | For each position, replace with `x[..., idx, ...]` |

**Output decoded**

| Line | Meaning |
|---|---|
| Row-wise lookup | Each row reshuffled by `idx`'s row |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Shape mismatch | `idx` must have same dims as `x` (different content per dim) |

---

### Task 14 — Scatter

```python
import torch
x = torch.zeros(3, 5)
idx = torch.tensor([[0], [2], [4]])
values = torch.tensor([[1.0], [1.0], [1.0]])
x.scatter_(1, idx, values)
print(x)
```

**In plain English:**
> "Start with a `(3, 5)` zero matrix. Scatter `1.0` into specific positions specified by `idx`. The **inverse** of gather."

**Analogy:** Archery. You aim at specific targets (positions in `idx`), and the arrows (`values`) land there. Everywhere else stays empty (zero). Row 0's arrow lands at column 0; row 1's at column 2; row 2's at column 4.

**What we're proving:** `scatter_` is in-place. This is how one-hot encodings are built **from scratch** (Task 18), how you build masking patterns, and how you assemble batched outputs from per-sample positions.

**Expected output:**

```
tensor([[1., 0., 0., 0., 0.],
        [0., 0., 1., 0., 0.],
        [0., 0., 0., 0., 1.]])
```

**Switches**

| Token | Meaning |
|---|---|
| `scatter_(dim, idx, values)` | Write `values` into positions in `idx`, in-place |

**Output decoded**

| Line | Meaning |
|---|---|
| One-hot pattern | Scatter is how you write one-hot encodings by hand |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wrong dim | Confirm `dim` matches the axis where `idx` indexes |

---

## Task 15 — Human-English Breakdown: Reshape Math

The big idea:
> Reshaping **never** adds or removes values. It only rearranges them. The **product of the new shape's dimensions must equal the product of the old shape's dimensions**.

---

### Lab 15a — The shape product law

```python
import torch
x = torch.arange(24)
print("numel:", x.numel())
print(x.reshape(2, 3, 4).shape)
print(x.reshape(6, 4).shape)
print(x.reshape(4, 6).shape)
print(x.reshape(24, 1).shape)
```

**Human English:**
> "All four reshape calls succeed because `2*3*4 = 6*4 = 4*6 = 24*1 = 24`."

**Analogy:** Rearranging 24 students into different formations (rows × columns). The total count never changes — only the geometry.

**What we are proving:** The reshape law is multiplication. If the products match, reshape works.

---

### Lab 15b — Use `-1` to let PyTorch figure out one dim

```python
import torch
x = torch.arange(12)
print(x.reshape(3, -1).shape)
print(x.reshape(-1, 6).shape)
```

**Human English:**
> "`-1` is a wildcard. PyTorch solves it by computing `numel / (product of the other dims)`."

**What we are proving:** `-1` saves you arithmetic. You can use it **once per call**.

---

### Lab 15c — Row-major layout

```python
import torch
x = torch.arange(6)
print(x.reshape(2, 3))
print(x.reshape(3, 2))
```

**Human English:**
> "Values fill **rows first**. PyTorch (like NumPy) is row-major."

**Analogy:** Reading English left-to-right, top-to-bottom. The first row gets filled completely before the second row starts.

---

### Lab 15d — When does reshape return a view?

```python
import torch
x = torch.arange(12)
print(x.is_contiguous())
print(x.reshape(3, 4).data_ptr() == x.data_ptr())
```

**Human English:**
> "When the source is contiguous and the new shape fits the strides, reshape returns a view (same data pointer)."

**What we are proving:** Reshape is **free** when it can be. Otherwise it costs a copy.

---

### Lab 15e — Why transpose breaks `view`

```python
import torch
x = torch.arange(12).reshape(3, 4)
print(x.stride())
print(x.T.stride())
print(x.T.is_contiguous())
```

**Human English:**
> "Transpose changes the **strides** (the byte-step pattern) without moving memory. The new strides don't match what `view` expects."

**Analogy:** Like rewriting the index of a book without moving any pages. The text is the same; the addressing is reversed. `view` requires the addressing to match the physical layout; `reshape` is willing to copy.

---

### Lab 15f — Fixing it with `.contiguous()`

```python
import torch
x = torch.arange(12).reshape(3, 4).T
print(x.contiguous().is_contiguous())
print(x.contiguous().view(12).shape)
```

**Human English:**
> "`.contiguous()` forces a physical reorder of bytes so `view` can succeed."

**What we are proving:** When in doubt, sprinkle `.contiguous()` before `view`. Or just use `reshape`.

---

### Lab 15g — Flatten for `nn.Linear`

```python
import torch
batch = torch.randn(32, 3, 8, 8)
print(batch.flatten(start_dim=1).shape)
```

**Human English:**
> "The most common reshape in a model: collapse spatial dims for a Linear layer."

**What we are proving:** `flatten(start_dim=1)` is the universal "prepare for classifier head" call.

---

### Lab 15h — Multi-head attention head split

```python
import torch
x = torch.randn(2, 5, 16)
H = 4
d_head = 16 // H
heads = x.reshape(2, 5, H, d_head).transpose(1, 2)
print(heads.shape)
```

**Human English:**
> "The famous 'split into heads, then transpose' pattern is **one reshape + one transpose**."

**What we are proving:** Multi-head attention's only "trick" is two cheap shape ops.

---

### Lab 15i — Final mental model

Reshape is a **relabel**, not a **re-layout**. If the labels still fit the underlying memory, you get a view. If they don't, PyTorch copies for you (with `reshape`) or errors out (with `view`).

---

### Task 16 — `repeat_interleave` vs `repeat`

```python
import torch
x = torch.tensor([1, 2, 3])
print(x.repeat(3))
print(x.repeat_interleave(3))
```

**In plain English:**
> "`repeat(3)` tiles the whole tensor 3 times: `[1, 2, 3, 1, 2, 3, 1, 2, 3]`. `repeat_interleave(3)` repeats each element 3 times in place: `[1, 1, 1, 2, 2, 2, 3, 3, 3]`."

**Analogy:** `repeat` is photocopying an entire deck of cards 3 times and stacking the decks. `repeat_interleave` is making 3 copies of each individual card and grouping them. Same total count (9), completely different ordering.

**What we're proving:** Different patterns for different use cases. `repeat_interleave` is what you'd use to expand class labels into per-sample-per-segment labels (common in dense prediction).

**Expected output:**

```
tensor([1, 2, 3, 1, 2, 3, 1, 2, 3])
tensor([1, 1, 1, 2, 2, 2, 3, 3, 3])
```

**Switches**

| Token | Meaning |
|---|---|
| `repeat(3)` | Tile the whole tensor |
| `repeat_interleave(3)` | Repeat each element in place |

**Output decoded**

| Line | Meaning |
|---|---|
| Two different orderings | Different use cases |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Got the wrong pattern | Pick `repeat` for tile, `repeat_interleave` for per-element |

---

### Task 17 — Advanced fancy indexing

```python
import torch
x = torch.arange(20).reshape(4, 5)
rows = torch.tensor([0, 2, 3])
cols = torch.tensor([1, 3, 4])
print(x[rows, cols])
```

**In plain English:**
> "Pair-wise indexing: `x[rows, cols]` picks **one element per `(row, col)` pair** — not the cartesian product. So `(0, 1), (2, 3), (3, 4)` returns 3 elements, not 9."

**Analogy:** Asking for specific GPS coordinates. *"Give me the value at `(0, 1)`, then `(2, 3)`, then `(3, 4)`."* Three answers — not a 3×3 grid.

**What we're proving:** Multi-dim fancy indexing is **element-wise across the index tensors**. For the full cartesian grid (every row × every col), use `x[rows][:, cols]` instead.

**Expected output:**

```
tensor([ 1, 13, 19])
```

**Switches**

| Token | Meaning |
|---|---|
| `x[rows, cols]` | One pair per output element |

**Output decoded**

| Line | Meaning |
|---|---|
| Three values | One per `(rows[i], cols[i])` pair |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Got a 2D result | Use `x[rows][:, cols]` for the cartesian version |

---

### Task 18 — Build one-hot encoding with scatter

**Purpose:** Replicate `F.one_hot` from scratch.

```python
import torch
import torch.nn.functional as F

labels = torch.tensor([2, 0, 1, 3])
num_classes = 4

one_hot_hand = torch.zeros(len(labels), num_classes)
one_hot_hand.scatter_(1, labels.unsqueeze(1), 1.0)

one_hot_torch = F.one_hot(labels, num_classes).float()

print(one_hot_hand)
print("match:", torch.equal(one_hot_hand, one_hot_torch))
```

**In plain English:**
> "Start with `(N, num_classes)` zeros. For each row, scatter a `1.0` at the column specified by the label. `labels.unsqueeze(1)` reshapes the labels into the `(N, 1)` form scatter expects."

**Analogy:** A roll call. The teacher reads labels `(2, 0, 1, 3)`, and each row gets a checkmark in **exactly one column** — the one matching the label. Row 0 → column 2. Row 1 → column 0. And so on.

**What we're proving:** This is precisely what `F.one_hot` does internally. Building it from scratch makes you fluent in `scatter_` — and proves the framework function isn't magic.

**Expected output:**

```
tensor([[0., 0., 1., 0.],
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 1.]])
match: True
```

**Switches**

| Token | Meaning |
|---|---|
| `scatter_` | In-place write |
| `labels.unsqueeze(1)` | Make labels a `(N, 1)` column for scatter |

**Output decoded**

| Line | Meaning |
|---|---|
| Built-in matches hand version | You just implemented one-hot |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Mismatch | Check that scatter `dim=1` not `dim=0` |

---

### Task 19 — Debug a shape mismatch with permute

**Purpose:** Interview classic in computer vision pipelines.

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(3, 16, 3, padding=1)
img_hwc = torch.randn(4, 224, 224, 3)

try:
    out = conv(img_hwc)
except RuntimeError as e:
    print("error:", e)

img_chw = img_hwc.permute(0, 3, 1, 2).contiguous()
out = conv(img_chw)
print("fixed shape:", out.shape)
```

**In plain English:**
> "`Conv2d` expects `(B, C, H, W)` — PyTorch's NCHW. You feed it `(B, H, W, C)` — TF/NumPy's NHWC. It fails. Fix: `.permute(0, 3, 1, 2).contiguous()` to swap the dims into PyTorch order."

**Analogy:** Trying to plug a European appliance into a US outlet. An adapter is needed (`permute`), and you have to push it in firmly so the prongs connect (`.contiguous()`).

**What we're proving:** PyTorch is **channel-first** (NCHW). TensorFlow/Keras/most image-loading libraries default to **channel-last** (NHWC). Always permute on import. The `.contiguous()` call ensures the kernel can read memory at full speed.

**Expected output:**

```
error: Given groups=1, weight of size [16, 3, 3, 3], expected input[4, 224, 224, 3]...
fixed shape: torch.Size([4, 16, 224, 224])
```

**Switches**

| Token | Meaning |
|---|---|
| `permute(0, 3, 1, 2)` | NHWC → NCHW |
| `.contiguous()` | Conv needs contiguous |

**Output decoded**

| Line | Meaning |
|---|---|
| Now matches Conv | Standard fix |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Slow without `.contiguous()` | Some kernels run faster on contig memory |

---

### Task 20 — Interview scenario: build a transformer KV-cache slice

**Task statement:** *"Given a KV cache of shape `(B, H, T, D)` and a new key/value of shape `(B, H, 1, D)`, append it to the cache along the time dim and return positions for the last 5 time steps."*

```python
import torch

B, H, T, D = 2, 4, 10, 8
cache_k = torch.randn(B, H, T, D)
cache_v = torch.randn(B, H, T, D)

new_k = torch.randn(B, H, 1, D)
new_v = torch.randn(B, H, 1, D)

cache_k = torch.cat([cache_k, new_k], dim=2)
cache_v = torch.cat([cache_v, new_v], dim=2)
print("cache shape:", cache_k.shape)

last5_k = cache_k[:, :, -5:, :]
last5_v = cache_v[:, :, -5:, :]
print("last 5     :", last5_k.shape)
```

**In plain English:**
> "Cache is `(B, H, T, D) = (2, 4, 10, 8)`. New token is `(B, H, 1, D)`. Concatenate along `dim=2` (time). Cache grows to `(2, 4, 11, 8)`. Slice the last 5 tokens with `[:, :, -5:, :]`."

**Analogy:** A scrolling chat log. New messages get **appended** at the bottom; you read the most recent 5 by slicing **from the end**. Each turn the log grows by one entry.

**What we're proving:** This is the exact operation **every LLM** uses during autoregressive generation. The cache stores prior K/V values so the model doesn't recompute them from scratch each token. Without KV-caching, generation would be `O(T²)` per token instead of `O(T)`.

**Expected output:**

```
cache shape: torch.Size([2, 4, 11, 8])
last 5     : torch.Size([2, 4, 5, 8])
```

**Step-by-step rationale**

| Step | Why |
|---|---|
| `torch.cat([cache, new], dim=2)` | Grow along the time dim |
| `[:, :, -5:, :]` | Slice last 5 time steps |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wrong dim grew | `dim=2` is time; double-check shape |

---

## 🔍 Indexing & Reshape Decision Guide

```
Need to pick values out?
  +-- One position           -> x[i, j]
  +-- One row or column      -> x[i] or x[:, j]
  +-- Range                  -> x[a:b]
  +-- By condition           -> x[mask]
  +-- By list of indices     -> x[idx]
  +-- Per-row lookup         -> x.gather(dim, idx)

Need to rearrange values?
  +-- New shape, same numel  -> reshape (safe) or view (strict)
  +-- Collapse spatial dims  -> flatten(start_dim=1)
  +-- Add a dim              -> unsqueeze or [..., None]
  +-- Remove size-1 dims     -> squeeze
  +-- Swap two dims          -> transpose(d0, d1)
  +-- Reorder all dims       -> permute(...)

Reshape error?
  -> Print .shape, .stride(), .is_contiguous()
  -> If non-contig, add .contiguous() before view, or use reshape
```

---

## ✅ Lab Checklist (20 Tasks)

- [ ] 01 Single element and row indexing
- [ ] 02 Slicing rows and columns
- [ ] 03 Boolean masking
- [ ] 04 Fancy indexing
- [ ] 05 Confirm slicing returns a view
- [ ] 06 Confirm boolean mask returns a copy
- [ ] 07 Reshape between dims
- [ ] 08 View vs reshape (and `.contiguous()`)
- [ ] 09 Flatten before Linear
- [ ] 10 Squeeze and unsqueeze
- [ ] 11 Permute for NHWC → NCHW
- [ ] 12 Transpose specific dims
- [ ] 13 Gather per-row indices
- [ ] 14 Scatter for one-hot
- [ ] 15 Reshape math (15a–15i)
- [ ] 16 `repeat` vs `repeat_interleave`
- [ ] 17 Advanced fancy indexing
- [ ] 18 Build one-hot with scatter
- [ ] 19 Debug permute in a CNN
- [ ] 20 KV-cache slice (LLM-style)

---

## ⚠️ Common Pitfalls

| Mistake | Symptom | Fix |
|---|---|---|
| Modified a view, source changed | Surprising mutation | Use `.clone()` |
| Used `view` after transpose | "view size not compatible..." | Use `reshape` or `.contiguous().view()` |
| Used `.T` on 3D+ | Unexpected swap | Use `transpose(d0, d1)` or `permute` |
| Forgot `start_dim=1` in `flatten` | Lost batch dim | Pass `start_dim=1` |
| `squeeze()` removed wrong dim | Lost data | Pass explicit dim |
| `gather` shape mismatch | Cryptic error | `idx` shape must match `x` except on `dim` |
| Mixed up scatter `dim` | Wrong positions | Sketch the shape first |

---

## 🎯 Career & Interview Strategy

**Self-learner**
- The **view vs copy** distinction is the most under-taught concept in PyTorch. Memorize Tasks 5 and 6.

**Kaggle / portfolio**
- Tasks 9 and 11 are required for every CNN / Vision Transformer pipeline.

**ML Engineer interview**
- Task 18 (one-hot from scatter) is asked when the interviewer wants to test for low-level fluency.

**AI Engineer (LLM)**
- Task 20 (KV-cache) is the bread and butter of inference engineering.

**Research**
- Reading lucidrains-style transformer code is half about reshaping and permuting cleanly.

---

## 🔗 Related Labs

| Lab | Connection |
|---|---|
| [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes) | Prereq |
| [`dl-tensor-operations`](https://github.com/kelvintechnical/dl-tensor-operations) | Mask + filter ops |
| [`dl-matrix-multiplication`](https://github.com/kelvintechnical/dl-matrix-multiplication) | Reshape feeds matmul |
| [`dl-broadcasting`](https://github.com/kelvintechnical/dl-broadcasting) | Combine reshape + broadcast |

---

## 👤 Author

**Kelvin R. Tobias**
[kelvinintech.com](https://kelvinintech.com) · [GitHub](https://github.com/kelvintechnical) · [LinkedIn](https://www.linkedin.com/in/kelvin-r-tobias-211949219)
