# Visual Search Asymmetry in Deep Nets and Humans — Paper Review

**Paper:** Gupta, Tseng, Pradhan, Zhang, Kreiman. *Visual Search Asymmetry: Deep Nets and Humans Share Similar Inherent Biases.* **NeurIPS 2021.**

This README is a concept-by-concept walkthrough of the paper, written as I worked through it. It covers the cognitive-science setup, the eccNET model, the two governing equations (eccentricity-dependent pooling and top-down attention), the search pipeline, the Asymmetry Index, the training-data ablations, and the results.

---

## Concept 1 — Visual Search

**Visual search** is the task of finding a target object among a set of distractor objects.

In controlled experiments, performance is measured by **reaction time (RT)**: the number of milliseconds from when the image appears to when the subject presses a button saying *"yes, I found it."*

**Set size** is the number of objects in the image. Set size has a different effect on RT depending on the task:

- A single red dot among many blue dots → **easy**, RT is roughly flat as set size increases (parallel / pop-out search).
- A target letter `Q` among distractors `O` → **hard**, RT grows roughly linearly with set size, because the brain has to scan each item one by one (serial search).

```
        RT |                    RT |        / hard to spot
           |____ easy              |       /
           |                       |      /         ← brain scans each
           |________________       |_____/_________   item one by one
                  set size                set size
```

The *slope* of RT vs. set size is the key behavioural signature.

---

## Concept 2 — Search Asymmetry

**Search asymmetry** is the central phenomenon of this paper.

- Search A: find a **curved line** among **straight lines**.
- Search B: find a **straight line** among **curved lines** (the inverse).

Both tasks have difficulty, but **A is consistently easier than B**. The same target/distractor pair, with roles swapped, gives different RT slopes. This direction-dependence is the asymmetry.

The paper's explanation: **your visual system is biased by what it has seen throughout its life.** The natural world contains more straight lines than curved lines, and more light coming from above (the sun). So:

- common things → become **background** (your visual system filters them out)
- uncommon things → become **signal** (they "pop out")

The hypothesis the paper tests is whether a CNN trained on natural images develops the *same* asymmetry bias purely from its training data, with no asymmetry-specific supervision.

---

## Concept 3 — How the Human Visual System Processes Images

Two key biological ideas: the **fovea** and **eccentricity**.

**Fovea:** the small high-resolution centre of the retina, responsible for sharp, detailed vision. The "clear region" of your visual field is the fovea.

**Eccentricity:** the distance from the centre of your gaze.

| Distance from centre | Region        | Vision quality            |
|----------------------|---------------|---------------------------|
| Low                  | Fovea         | Very sharp, high detail   |
| Medium               | Parafovea     | Reduced detail            |
| High                 | Periphery     | Blurry, motion-sensitive  |

**Eye movements (saccades):** your eyes constantly jump to bring new things into the fovea. So instead of seeing everything at once clearly, the visual system *rapidly scans* and builds up a high-resolution understanding over time.

---

## Concept 4 — Receptive Fields

A **receptive field** is the region of the input image that affects a given neuron's response. If you drew a box around those pixels and changed them, the neuron's output would change — that box is its receptive field.

In the ventral visual pathway, receptive fields grow from V1 → V2 → V4 → IT. This is also the reason **deeper layers of a CNN capture more abstract, semantic features**, while early layers capture simple features like edges.

---

## Concept 5 — VGG16 and Pooling Layers

**VGG16** is a deep CNN for ImageNet image classification (1000 classes), with 16 layers of learnable weights.

A simplified VGG16 architecture as blocks:

```
[conv → conv → pool]                  → edges
[conv → conv → pool]                  → shapes
[conv → conv → conv → pool]           → object parts
[conv → conv → conv → pool]           → objects
[conv → conv → conv → pool]
→ fully connected layers → output
```

Design choices: small 3×3 filters everywhere, goes deep (many layers stacked), simple and uniform design.

**Pooling** is where spatial compression happens. It reduces the spatial size of the feature map while keeping the important information.

**Example — max pooling (used in VGG16)** with a 2×2 window:

$$
\begin{bmatrix} 1 & 3 \\ 2 & 0 \end{bmatrix} \;\longrightarrow\; \max = 3
$$

Slide this window across the image: a $4 \times 4$ input becomes a $2 \times 2$ output — the image shrinks.

What pooling does:
1. **Reduces computation** → smaller feature maps → faster processing.
2. **Builds invariance** (very important) → if the object shifts slightly, $(x, y) \to (x+1, y)$, max pooling still captures it, so the model becomes robust to small shifts.
3. **Increases receptive field** → after pooling, each neuron corresponds to a larger area of the original image. Pooling *accelerates* receptive-field growth.

So the recipe is:
- **Conv layers** → extract features (edges, textures)
- **Pool layers** → compress and summarise features
- **Repeat**

VGG16 essentially does: image → edges → shapes → parts → objects.

---

## Concept 6 — The Limitation of VGG16

VGG16 uses **uniform pooling**: the pooling window is the same everywhere in the image.

This means VGG16 makes **no distinction** between the centre of the image (where, in a human, the fovea provides high detail / high resolution) and the edge of the image (where the periphery provides low detail / low resolution). VGG16 treats **all spatial locations equally**.

**eccNET** modifies this idea.

---

## Concept 7 — eccNET: Eccentricity-Dependent Pooling

The core architectural change. Instead of uniform pooling:

- Near the centre (low eccentricity) → **small pooling window** → preserve detail.
- Far from the centre (high eccentricity) → **large pooling window** → reduce detail.

So: fovea → small pooling, periphery → large pooling. The pooling window size **grows linearly with eccentricity**. This introduces fovea-like processing — different pooling based on eccentricity.

### Equation 1 — Pooling size

$$
\boxed{\; r^{\,j}_{l+1,n} \;=\; \left\lfloor\, \eta_{l+1}\, \gamma_{l+1} \left( d^{\,j}_{l+1,n} - \delta_{l+1} \right) + 2.5 \,\right\rfloor \;}
$$

This says the **receptive field size $r$** of unit $j$ at layer $l{+}1$ during fixation $n$ is a linear function of $d$, the Euclidean distance of that unit from the current fixation location.

- $d^{\,j}_{l+1,n}$ → distance of the neuron from the fixation point.
- $\gamma$ → controls the growth rate (the slope). Small $\gamma$ → slow increase; large $\gamma$ → fast increase.
- $\delta$ → fovea region size. Inside the fovea, the window is fixed at 2 pixels regardless.
- $\lfloor \cdot \rfloor$ → floor function: round down to the nearest integer (valid kernel size).

In one line:

$$
\text{Pooling size} \;\approx\; (\text{distance from fixation}) \times (\text{growth rate})
$$

Linear growth means a smooth transition. Larger pooling → larger receptive field → more context, less detail. The farther away you are from the fixation, the larger the pooling window.

### Why does this matter for search asymmetry?

When you fixate on a location, the model sees *that location* in high resolution and *everything else* in progressively lower resolution — just like your eyes do. This means features that are **unusual relative to the background pop out more strongly**, because they are processed differently from the surrounding context. The asymmetry then emerges from how the trained features interact with this fovea/periphery split.

---

## Concept 8 — Top-Down vs. Bottom-Up Attention

**Bottom-up attention:** driven purely by the image itself, with no knowledge of what you're looking for. Bright colours, sudden motion, high contrast — these automatically grab your attention regardless of your goal. Reflexive and fast.

**Top-down attention:** goal-directed. When you're looking for your keys, you are actively holding a mental template ("small, silver, jagged") and using that to guide where your eyes go. Requires storing information about your target and comparing it against what you see.

### How eccNET implements top-down attention

The model takes the **target image** (what you're looking for) and the **search image** (the scene to search in), processes both through the CNN with **shared weights**, and computes a top-down attention map that highlights regions of the search image that are similar to the target.

### Equation 2 — Top-down attention map

$$
\boxed{\; A_{\,l+1 \to l,\, n} \;=\; m\!\left(\phi^{\,t}_{l+1},\; \phi^{\,s}_{l,n}\right) \;}
$$

where $m(\cdot)$ is a **2D convolution**.

**In words:** the target's feature map at layer $l{+}1$ is used as a convolution kernel on the search image's feature map at layer $l$. Where this convolution produces high values, the target-like features are present in the search image — so the model should look there.

This happens at **three different layers** (layers 9, 13, 17 in VGG16 notation), meaning the model does this matching at multiple levels of abstraction simultaneously:

- low-level features at layer 9
- mid-level features at layer 13
- high-level features at layer 17

The final attention map is a **weighted combination of all three**. Example — if I am looking for keys:

- shape matters
- colour matters
- context matters

eccNET captures all three, at the corresponding layers.

### The eccNET search pipeline

1. Fixate somewhere.
2. Apply eccentricity-dependent pooling → centre is sharp, periphery is blurry.
3. Compute the top-down attention map → compare target with search.
4. Move fixation to the best location.

Full pipeline:

- **Step 1:** Start fixating at the centre of the search image.
- **Step 2:** Process both the target image and the search image through eccNET's eccentricity-dependent VGG16. Because the fixation is at the centre, the centre is in high resolution and the periphery in low resolution.
- **Step 3:** Compute the top-down attention map — find where in the search image the features look most like the target's features at 3 different layers.
- **Step 4:** Combine the 3 attention maps into one overall map, using a weighted linear combination, where higher-activation maps get higher weights.
- **Step 5:** Use **winner-takes-all**: pick the location with the highest attention value. That becomes the next fixation point.
- **Step 6:** Move fixation to that location. Now re-process the image — but everything is *relative to the new fixation point*, so the resolution distribution has shifted.
- **Step 7:** Repeat until the oracle says the fixation fell within the target's bounding box (i.e., the model found it).
- **Step 8:** Count the number of fixations needed, convert to reaction time using a linear formula:

$$
RT \;=\; 252.36 \cdot N \;+\; 376.27 \quad \text{(milliseconds, fitted from human eye-tracking data).}
$$

### Layer-attention weights $w_{l,n}$

The weight given to the attention map from layer $l$ during fixation $n$ — computed *without overfitting* — is:

$$
A_n \;=\; \sum_{l \in \{9, 13, 17\}} w_{l,n}\; \frac{A_{\,l+1 \to l,\, n} - \min A_{\,l+1 \to l,\, n}}{\max A_{\,l+1 \to l,\, n} - \min A_{\,l+1 \to l,\, n}}
$$

This is **min–max normalisation** of each layer's map before combining them. The weight is given by:

$$
w_{l,n} \;=\; \frac{\max A_{\,l+1 \to l,\, n}}{\sum_{l' \in \{9, 13, 17\}} \max A_{\,l'+1 \to l',\, n}}
$$

So the weight of each layer's attention map is proportional to its maximum activation value. If a layer produces a very strong response (high max), it has features relevant to the particular target.

---

## Concept 9 — The Asymmetry Index

The paper needs a *single number* to compare model behaviour with humans for each experiment. They use the **Asymmetry Index**:

$$
\boxed{\; AI \;=\; \frac{H - E}{H + E} \;}
$$

- $H$ → slope of RT vs. set size for the **hard** condition.
- $E$ → slope of RT vs. set size for the **easy** condition.

Interpretation:

- $AI > 0$ → the model shows the same asymmetry direction as humans (hard condition has steeper slope than easy).
- $AI = 0$ → no asymmetry.
- $AI < 0$ → opposite pattern (reversed polarity).

The point of using AI is that it's **normalised** — it doesn't matter if the model's absolute RTs differ from human RTs. It only cares about the *relative difference* between the two conditions. That's why eccNET can match the human asymmetry pattern even when its absolute reaction times do not perfectly match human reaction times.

---

## Concept 10 — The Training Data Experiment (the deep insight of the paper)

The model was trained on **ImageNet** (millions of natural photographs). The paper then asks:

> What if we change the training data? Would the asymmetry disappear, or reverse?

Three conditions:

1. **Train eccNET on MNIST** (handwritten digits) instead of ImageNet → **asymmetry disappears completely.** Without the natural-image bias, no asymmetry emerges.
2. **Train on ImageNet rotated 90°** → every image is turned sideways. Tests the "light from above" / orientation prior.
3. **Apply a fisheye transform to ImageNet** that reduces straight lines and increases curves → **the asymmetry for the curvature experiment reverses.**

This is what makes the paper compelling: the asymmetry is *not* hard-coded into the architecture. It comes purely from statistical regularities in the training images, exactly mirroring the proposed mechanism in humans (a lifetime of natural-image exposure).

### Reaction Time conversion formula

$$
RT \;=\; \alpha \cdot N \;+\; \beta
$$

- $N$ → number of fixations
- $\beta$ → motor response time (constant)
- $\alpha$ → average duration of one saccade + one fixation

**Limitation:** the paper assumes these parameters are constant across all 6 experiments. In reality, individual experiments might have different saccade timings depending on the difficulty of the discrimination required.

---

## Concept 11 — Results

- **eccNET correctly captures the asymmetry direction in 5 out of 6 experiments** without any task-specific training. This is the headline result.
- **Figure 3 — eccentricity dependence matches macaque visual cortex.**
  - Panel A: periphery is heavily blurred in the deeper layers.
  - Panel B: receptive-field size vs. eccentricity — deeper levels have steeper slopes.
  - Eccentricity-dependent field scaling is also observed in primate visual cortex. This makes eccNET biologically plausible.
- **Figure 4 — RT vs. set size for all experiments**, all flat except Experiment 5.
- **Figure 5 — comparing eccNET to its alternatives.**
  - Scatter chart: humans (x-axis) vs. eccNET (y-axis) Asymmetry Index. The top-right quadrant is "both positive, agree"; top-left and bottom-right are "disagree"; bottom-left is "both negative, reversed polarity."
  - Bar chart: eccNET outperforms all baselines.
- **Figure 5B — ablation study** shows that *both* eccentricity-dependent pooling *and* multi-layer top-down attention are necessary. Remove either one, and performance drops significantly.

---

## Summary

The paper shows that a CNN equipped with two biologically-motivated modifications — **eccentricity-dependent pooling** (Equation 1) and **multi-layer top-down attention** (Equation 2) — reproduces the human search-asymmetry pattern in 5 of 6 classical experiments. Crucially, training-data ablations (MNIST, rotated ImageNet, fisheye ImageNet) show that the asymmetry **is inherited from natural-image statistics**, not from the architecture itself. The Asymmetry Index gives a normalised, comparable measure of behavioural agreement between model and human.

---

*Reference: Gupta, S. K., Zhang, M., Wu, C. C., Wolfe, J. M., & Kreiman, G. (2021). Visual search asymmetry: Deep nets and humans share similar inherent biases. Advances in Neural Information Processing Systems 34 (NeurIPS 2021).*
