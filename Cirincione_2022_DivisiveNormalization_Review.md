# Implementing Divisive Normalization in CNNs — Paper Review

**Paper:** Cirincione, Verrico, Pant, Hagras, Dapello, DiCarlo, Schmid. *Implementing Divisive Normalization in CNNs Improves Robustness to Common Image Corruptions.* **NeurIPS 2022 — SVRHM Workshop.**

This README is a part-by-part walkthrough of the paper. It covers the corruption-robustness problem, the divisive-normalization mechanism, the VOneNet backbone, the new DN block, the Gaussian-kernel constraint on the normalization weights, the architecture diagram, the Tiny ImageNet / Tiny ImageNet-C evaluation setup, and the headline accuracy numbers.

---

## Part 1 — The Core Problem

**Q: Why do CNNs fail in the real world?**

Modern CNNs such as **ResNet18** can classify images from the ImageNet dataset with impressive accuracy — roughly 68–70% on the Tiny ImageNet benchmark. The problem: **if you corrupt the images slightly (noise, blur, weather, digital artefacts), the accuracy collapses drastically.** A tiny corruption that a human barely notices can cause the network to fail completely. This is unacceptable for self-driving cars, medical imaging, and other high-stakes applications.

The benchmark for this is **ImageNet-C** (Hendrycks & Dietterich, 2019), which systematically tests models on **15 different types of corruption at 5 severity levels.**

**Q: Why does natural (biological) vision not fail like this, but CNNs do?**

**Answer:** biological visual systems have a specific computational mechanism — **divisive normalization** — that makes them robust to variations in contrast, luminance, and related corruptions.

**Paper's hypothesis:** if we add this mechanism to a CNN, the CNN will become more robust.

---

## Part 2 — What is Divisive Normalization?

The general canonical form (Eq. 1 of the paper):

$$
\boxed{\; z_l(x) \;=\; \frac{ y_l^{\,n_l}(x) }{ \sigma_l^{\,n_l} \;+\; \sum\limits_{k \in K} p_{kl}\; y_k^{\,n_k}(x) } \;}
$$

> Enhances contrast • improves stability • prevents over-activation.

**Intuition:**

- The **numerator** is the raw response of neuron $l$ to stimulus $x$, raised to the power $n_l$.
- $\sigma_l^{\,n_l}$ → **semi-saturation constant**. It prevents division by zero and controls how quickly the neuron saturates.
- $\sum_{k \in K} p_{kl} \cdot y_k^{\,n_k}(x)$ → a **weighted sum of the responses of all other neurons in the pool $K$**.

The result $z_l(x)$ is the **normalized response**: the neuron's output after accounting for the activity of its neighbours. **If all your neighbours are firing strongly, your own response gets suppressed, and vice versa.** That is what gives the mechanism its robustness — neurons compete for activation rather than firing independently.

---

## Part 3 — VOneNet: What and Why?

The paper does **not** build a brand-new CNN from scratch on top of ResNet18. It builds on top of an existing biologically-inspired CNN family called **VOneNet**, developed by Dapello et al.

The first layer of VOneNet is constrained to behave like **V1** in primate visual cortex. The key tool here is the **Gabor filter**.

### Gabor filters

A **Gabor filter** is a linear filter for texture analysis and edge detection. It looks like a striped pattern that fades at the edges:

```
═══════════════════════════════════════
    ════════════════════
        ═══════════════════════
    ════════════════════
═══════════════════════════════════════
```

It is the product of a **sinusoidal wave** (with frequency and orientation) and a **Gaussian envelope** (which limits the filter's spatial extent — making it local, like a real receptive field). These two together model **simple cells** of the visual cortex.

Shape and sensitivity are determined by **5 parameters**:

| Parameter | Symbol | Meaning |
|---|---|---|
| Wavelength | $\lambda$ | Spatial period of the sinusoidal wave |
| Orientation | $\theta$ | Angle of the stripes |
| Phase offset | $\psi$ | Where the sinusoid starts |
| Aspect ratio | $\gamma$ | Ellipticity of the filter |
| Standard deviation | $\sigma$ | Width of the Gaussian envelope |

### How CNNs normally treat the first layer

In a standard CNN, the filters in the first convolution layer are initialised randomly and learned from scratch via backpropagation. **Gabor filters enhance this process** — they are used either as a weight initialisation or as a hard architectural constraint.

**Weight initialisation:** instead of random noise, the first conv layer is initialised with a **Gabor filter bank** (various orientations and scales). This gives a strong inductive bias and a head-start by pre-defining edges and textures. It leads to:

- faster convergence (fewer epochs)
- improved accuracy
- less training data needed

**Gabor Convolutional Networks** take this further: they only learn $(\theta, \sigma, \lambda)$, **rather than individual pixel weights**. This is parameter-efficient — about 2× less computational cost and memory footprint — and gives **robustness**: more resistant to noise.

**Preprocessing (hybrid):** for medical images, sometimes GCN goes first and CNN goes after.

---

## Part 4 — The DN Block: New Contribution, Every Detail

The **core contribution** of this paper is the **DN block**. It is inserted between the **VOneBlock output** and the **ResNet18 backend**. Together, the VOneBlock + DN block form the complete V1 stage of the new model, combined called **VOneResNet18DN**.

### Setting up the channels

The **VOneBlock** produces **512 channels** for each image — 512 feature maps, each the size of the processed image ($32 \times 32$ pixels in the Tiny ImageNet implementation, projected from $64 \times 64$). Each channel $z_l(x)$ is the response of one **V1 neuron type** (one Gabor filter followed by a nonlinearity) to the input image $x$.

### What the DN block does

The DN block takes these 512 channels and **normalizes each one by a weighted combination of all other channels**. The paper's Eq. 2:

$$
\boxed{\; Z_l(x) \;=\; \frac{ z_l(x) }{ \beta \;+\; \sum\limits_{k \in K} \alpha_{kl}\; z_k(x) } \;}
$$

- $Z_l(x)$ → divisively-normalized response channel — the output of the DN block for channel $l$. This is what gets passed to the ResNet18 backend, instead of the raw VOneBlock output.
- $z_l(x)$ → the raw response channel from VOneBlock for channel $l$. Input to the DN block.
- $\beta$ → **bias term**, plays the same role as $\sigma_l^{\,n_l}$ in Eq. 1.
- $\alpha_{kl}$ → **normalization weights** — how strongly channel $k$ suppresses channel $l$. Learned during training.

**Crucially, the paper does NOT allow these weights to be arbitrary.** They are *constrained to the shape of a 2D Gaussian function* — this is what makes the model trainable on Tiny ImageNet with a sensible number of parameters.

### What are channels, exactly?

An image in RGB form is `Height × Width × Channel`, e.g., $224 \times 224 \times 3$. Red, Green, Blue → channels → their intensities → separate grayscale images.

**Inside a CNN**, after the first filter layer, channels are **no longer colours** — they become **feature maps**.

After the first conv: $224 \times 224 \times 3 \;\longrightarrow\; 224 \times 224 \times 64$. Each channel detects *something* — edges, textures, patterns — and shows where in the image that pattern exists.

```
One filter → One channel
```

- Filters → pattern detectors
- Channels → detection maps

So in DN: **channels = neurons detecting one feature.**

### The convolution formula (filter math)

$$
y(i, j) \;=\; \sum_{u,\, v,\, c} w(u, v, c)\; \cdot\; x(i+u,\; j+v,\; c)
$$

- $(i, j)$ → image position
- $(u, v)$ → inside-filter position
- $c$ → channel

High value → the pattern is present at $(i, j)$. Low → no pattern. The operation is similarity between the learned parameters (the filter) and the local image region — a dot product modulating across channels (feature maps).

---

## Part 5 — The Gaussian Kernel Constraint (Eq. 3): Why?

Question: how much does each neuron contribute to each other neuron's normalization? Naively, with $512 \times 512$ pairs, this is far too many free parameters. The paper resolves this by constraining $\alpha_{kl}$ to a **smooth 2D Gaussian shape**, parameterised by a small number of values:

$$
\boxed{\; \alpha_{k, l} \;=\; h(k, l \mid \theta, \nu, \omega, \rho, \sigma, A) \;=\; \frac{A}{2 \pi \rho \sigma}\, \exp\!\left( -\frac{1}{2}\!\left[\, \frac{(x_{\text{rot}} - \nu)^2}{\rho^2} \;+\; \frac{(y_{\text{rot}} - \omega)^2}{\sigma^2} \,\right] \right) \;}
$$

with the rotation:

$$
x_{\text{rot}} \;=\; x \cos\theta \;+\; y \sin\theta, \qquad y_{\text{rot}} \;=\; -x \sin\theta \;+\; y \cos\theta
$$

This produces a **smooth bell-shaped surface in 2D space**. Parameters:

- $A$ → amplitude
- $(\nu, \omega)$ → centre of the Gaussian
- $(\rho, \sigma)$ → spread along the two principal axes (controls anisotropy)
- $\theta$ → rotation of the Gaussian

The constraint encodes a strong prior: **neurons with similar tuning (close in the feature space) normalize each other more strongly than dissimilar ones.** This is biologically motivated (V1 normalization pools are local in orientation/spatial-frequency space) and parameter-efficient.

---

## Part 6 — Figure 1: Architecture Diagram, Every Element

The full forward path of **VOneResNet18DN**:

```
                       ┌──────────────┐
   Input image  ──▶    │  VOneBlock   │
                       │              │
                       │  Gabor       │
                       │  filters     │
                       │     │        │
                       │     ▼        │
                       │  fixed to    │
                       │  empirical   │
                       │  macaque V1  │
                       │  data        │
                       │     │        │
                       │     ▼        │
                       │  simple cell │
                       │  + complex   │
                       │  cell        │
                       │  (energies)  │
                       └─────┬────────┘
                             │  raw channels  z_l(x)
                             ▼
                       ┌──────────────┐
                       │   DN block   │     weighted sum of channel
                       │              │  ◀── activity + bias, kernel
                       │  Eq. 2 & 3   │     parameters θ, ν, ω, ρ, σ, A
                       │              │     learned via backprop on
                       │              │     classification task
                       └─────┬────────┘
                             │  normalized channels  Z_l(x)
                             ▼
                       ┌──────────────┐
                       │   ResNet18   │
                       │   backend    │  ◀── learned via backprop on
                       │              │     Tiny ImageNet classification
                       └─────┬────────┘
                             │
                             ▼
                          Output

```

**Complex cells:** after the Gabor filter, the response passes through the *sum of squared responses to a filter and its 90°-phase-shifted version*. This makes the complex cell **phase invariant** — exactly as in primate V1.

**Learned vs fixed:** the VOneBlock parameters are *fixed to match empirical macaque V1 data*. The DN-block parameters $(\theta, \nu, \omega, \rho, \sigma, A)$ for all 262,144 kernels are *learned via backpropagation* on the classification task. The ResNet18 backend is also learned.

---

## Part 7 — What is Tiny ImageNet (the dataset)?

The paper uses **Tiny ImageNet** rather than full ImageNet, with:

- **200 classes** (instead of 1000)
- **$64 \times 64$ pixels** images (instead of $224 \times 224$)
- Training set: **100,000 images** (500 per class)
- Validation set: **10,000 images** (50 per class)

VOneResNet18DN has **262,144 Gaussian kernel parameters** — expensive but tractable at this scale.

**Tiny ImageNet-C** is the corruption test set: it applies all **15 corruption types at all 5 severity levels** to the validation images.

---

## Part 8 — The 15 Corruption Types

The 15 corruptions are organised into 4 groups:

- **Noise group:** Gaussian noise, shot noise, impulse noise
- **Blur group:** defocus blur, glass blur, motion blur, zoom blur
- **Weather group:** snow, frost, fog, brightness
- **Digital effect group:** contrast, elastic transform, pixelate, JPEG compression

Each is applied at 5 severity levels.

---

## Part 9 — The Main Robustness Result (in detail)

The headline metric is **relative accuracy** under corruption, summarised across the 15 corruption types.

The paper compares three models:

| Model | What it is |
|---|---|
| **ResNet18** | Standard baseline |
| **VOneResNet18** | ResNet18 with the VOneBlock front-end (Gabor + V1) |
| **VOneResNet18DN** | ResNet18 with VOneBlock + the new DN block |

For each corruption, the model with the highest relative accuracy is the most robust.

---

## Part 10 — Absolute Accuracy Numbers

**Top-1 accuracy averaged over the 15 corruption types**, for all 3 models:

### Clean (no corruption)

| Model | Top-1 |
|---|---|
| ResNet18 | **58.69%** |
| VOneResNet18 | 55.3% |
| VOneResNet18DN | 57.8% |

### Contrast corruption

| Model | Top-1 |
|---|---|
| ResNet18 | 8.8% |
| VOneResNet18 | 9.5% |
| VOneResNet18DN | **18.3%** |

→ Roughly a **3× relative accuracy claim** for divisive normalization on the contrast corruption.

### Fog corruption (greyness = luminance + contrast)

| Model | Top-1 |
|---|---|
| ResNet18 | 21.6% |
| VOneResNet18 | 22.9% |
| VOneResNet18DN | **29.2%** |

→ Roughly a **28% relative accuracy gain.**

### Where DN does *not* help: Blur corruptions

For blur, **VOneResNet18 > VOneResNet18DN.** Why?

> Blur disrupts the high-frequency content that Gabor filters and divisive normalization are tuned for, and the normalization mechanism may actually **amplify high-frequency noise** while trying to compensate for the blur.

So DN is most useful for corruptions that change **contrast / luminance statistics** of the image (contrast, fog, brightness), and least useful when the corruption removes the high-frequency signal that V1-style features depend on (blur family).

---

## Summary

The paper inserts a biologically-motivated **divisive normalization block** between a fixed V1-like front-end (VOneBlock) and a standard ResNet18 backend. The DN block normalizes each of the 512 V1 channels by a weighted combination of the others (Eq. 2), with the normalization weights constrained to a smooth **2D Gaussian shape** (Eq. 3) — making the model trainable on Tiny ImageNet. The result is substantially improved robustness to **contrast-type corruptions** (≈ 3× on contrast, ≈ 28% relative gain on fog), with a small clean-accuracy cost and no benefit on blur-type corruptions.

---

*Reference: Cirincione, A., Verrico, R., Pant, A. R., Hagras, P., Dapello, J., DiCarlo, J. J., & Schmid, A. C. (2022). Implementing divisive normalization in CNNs improves robustness to common image corruptions. NeurIPS 2022 Workshop on Shared Visual Representations in Human and Machine Intelligence (SVRHM).*
