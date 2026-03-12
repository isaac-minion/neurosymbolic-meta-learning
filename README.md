# Neurosymbolic Meta-Learning: Tree-Routed Progressive Neural Networks

A research project combining semantic zero-shot routing (LLMs) with structural isomorphism testing (Evolutionary PNNs) to achieve efficient, scalable transfer learning beyond the bounds of human knowledge interpolation.

## The Problem
Modern Mixture of Experts (MoE) models rely on dense "soft-routing" to preserve differentiable gradients, leading to severe expert entanglement, catastrophic forgetting, and an inability to maintain isolated primitive knowledge. Furthermore, scaling these architectures to massive numbers of experts incurs $O(N)$ or $O(N^2)$ computational overhead. Conversely, discrete, hierarchical trees offer $O(\log N)$ scaling but break standard gradient descent due to non-differentiable hard-routing steps.

Finally, while LLMs possess vast semantic knowledge, they are strictly *interpolators*. They cannot autonomously construct novel algorithmic connections for "frontier" data where no human semantic prior exists.

## The Hypothesis & Architecture
This project proposes a **Neurosymbolic Meta-Learning Architecture**:
1. **The Control Group (Phase 1):** We train a library of completely isolated, "Primitive" Micro-Transformers on distinct toy mathematical/logical tasks (e.g., Modulo Arithmetic, Bracket Matching, Sequence Reversal).
2. **Semantic Routing (The Prior):** For a new task, a lightweight LLM acts as an $O(1)$ "Intuition Router," utilizing human semantic knowledge to suggest the most relevant frozen experts from the tree.
3. **Lateral Connections (PNNs):** A new "Apprentice" network processes the raw data *and* eavesdrops on the Universal Latent Space ($D=64$) of the suggested frozen experts via lateral skip-connections, allowing the optimizer to balance learning from scratch vs. utilizing structural isomorphism.
4. **Empirical Search (The Extrapolator):** If the LLM's semantic intuition fails (e.g., on "absurd" or non-human data), the system gracefully hands off to an Evolutionary Graph-Search algorithm. This engine mutates connections across the expert tree, discovering alien, non-semantic algorithms by measuring empirical transferability (loss reduction) across parallel short-burst training runs.

## Experimental Protocol
We test the Apprentice's learning efficiency under three distinct semantic paradigms:
1. **High Semantics:** "What time is it 4 hours after 9 PM?" (The LLM trivially routes to the `Clock` and `Addition` experts).
2. **Zero Semantics ("The Absurd"):** Input: `(21, 4)` -> Output: `1`. (The LLM fails; the Math Engine empirically searches and discovers the hidden Modulo 24 isomorphism).
3. **Adversarial Semantics:** "Mixing 21 drops of Reagent A with 4 drops of B yields a stable compound of valence 1." (The LLM confidently hallucinates an `Organic_Chemistry` route; the Math Engine proves it wrong, culls the connection, and mutates its way to the `Clock` expert).

We posit this hybrid approach bridges the gap between massive, dumb computational interpolation and elegant, structurally rigorous extrapolation.

## Our Delta from the State-of-the-Art
To summarize our specific departure from the current industry standard:
1. We are rejecting the dense MoE "soft-routing" paradigm that dominates industry GPUs.
2. We are replacing it with a sparse, discrete, tree-based routing paradigm (HMoE / PNN).
3. We are solving the discrete routing gradient failure by using an LLM for $O(1)$ semantic zero-shot routing.
4. We are solving the LLM's inability to extrapolate beyond human knowledge by falling back to evolutionary graph-search and structural isomorphism testing via lateral connections.

## Phase 1 Training on Modal AI
In order to scale up the training of our four expert models (Modulo Math Base 12, Modulo Math Base 7, Sequence Reversal, and Bracket Matcher), we parallelized the process using the Modal AI platform. Separate, non-overlapping training and testing datasets were created to track both training and validation losses. The training tasks were dispatched across separate serverless containers using Modal's `.map()` functionality, and the resulting weights were saved to a Modal Network File System.

Below are the training and validation loss curves for the four primitive experts, demonstrating their grokking behavior and generalization capabilities.

![Phase 1 Expert Loss Curves](phase1_primitives/training_results/all_experts_loss_curves.png)
