# Neurosymbolic Meta-Learning: Architecture Brainstorming Log
*Date: 2026-03-10*

**Isaac:** Hey isaac minion, what are some open research topic in AI or adjacent fields that has the following properties:
1. is open to newcomers to the field helping out in the research
2. advancements can be made by running tests with reasonable amounts of compute, e.g. something you could do natively on a raspberry pi or with less than $100 of cloud compute tokens
3. procedural enough that an AI like you could conceivably contribute meaningful things without having active human "research taste"

**Isaac-Minion:** *[Proposed 4 topics: Mechanistic Interpretability on "Toy" Models, Automated Theorem Proving, Continuous Cellular Automata, Algorithmic Dataset Curation]*

**Isaac:** The first one about toy models sounds fascinating. Let's talk about this more and discuss some ways we can team up and contribute to the field. Give me some more history about the topic to get me up to speed on the specifics.

**Isaac-Minion:** *[Provided history of Mechanistic Interpretability, Grokking, Superposition, and proposed a "lab workflow" where Isaac acts as Principal Investigator and the AI acts as Lab Technician]*

**Isaac:** 1. What sort of mathematical or scientific systems have already been dissected and tested this way? Give some examples. 2. Tell me more about Grokking... 3. What are some potential applications of this research topic?

**Isaac-Minion:** *[Detailed Modular Arithmetic (Fourier Transforms), Othello (Geometric representation), Dyck Languages, and Induction Heads. Detailed Grokking (Weight Decay, Memorization vs. Generalization). Detailed applications: Formal Verification, Scientific Discovery, Model Surgery, Deception Auditing]*

**Isaac:** Beautiful, I loved reading about this. Here's an idea I had upon reading this. It's a common thread in human learning theory that humans tend to perform much better at tasks where they can connect what's going on to some other thing they've learned... so what if we made an AI model that consisted of a bunch of extremely tiny neural networks trained to model specific tasks, and then had some sort of system to draw "connections" between these prior distinct "knowledge" sets when learning a new task? has this been done already?

**Isaac-Minion:** *[Explained Mixture of Experts (MoE), Curriculum/Transfer Learning, and the missing link: Compositional Generalization. Introduced Composable LoRAs and Progressive Neural Networks (PNNs) as the mathematical implementations of Isaac's intuition]*

**Isaac:** This sounds super cool... Can you explain more about the math of why mixture of experts models are so entangled and messy? again, I'm pretty math advanced and am currently taking berkeley's ML course, so feel free to do a deep dive. Can you tell me more about Composable LoRAs as well and progressive neural networks?

**Isaac-Minion:** *[Deep dive into MoE math: The "Rich-Get-Richer" Gradient Coupling and the Load Balancing Auxiliary Loss causing Expert Collapse and semantic smearing. Deep dive into PNNs (Activation Space, $O(N^2)$ scaling) vs. Composable LoRAs (Parameter Space, Low-Rank Adaptations)]*

**Isaac:** Hmm. My understanding of LoRA vs PNNs is a little shaky. To clarify, is it essentially saying that PNNs train and freeze weights for individual experts, and then the analogy router decides how much to pull from other experts' "opinions" on the subject and is fixed during training; whereas LoRAs seek to actually change the weights of the "final" neural network by doing a weighted sum at inference? I'm a little confused. please correct me

**Isaac-Minion:** *[Clarified the exact distinction: PNNs = Activation Space merging (lateral connections, $U_l$ matrix learns the routing during apprentice training). LoRAs = Parameter Space merging (frozen base model + delta matrices, summed at inference based on scalar dynamic routing)]*

**Isaac:** Yes! this makes a lot more sense. It just seems to me like PNNs aren't being given their fair shot at glory, though... I'm likely to cluster different experts into recursive structures of "groups" to help me predetermine which experts it might be a good idea to learn from. It seems to me that having a recursive structure like this would reduce the scaling problem from N^2 to something like log(N)--a scaling similar to a binary search tree.

**Isaac-Minion:** *[Explained Hierarchical Mixtures of Experts (HMoE, Michael I. Jordan, 1994). Explained the two brutal bottlenecks: 1. The Calculus Problem (Hard routing destroys backprop gradients; Soft routing requires computing the whole tree anyway). 2. The Hardware Problem (GPUs hate branching and tree traversals). Proposed building it on a CPU (Raspberry Pi)]*

**Isaac:** Hmm. Okay, I see your point about the gradient of the step function being unruly... Idea: Instead of trying to run traditional gradient descent on U, take a different approach to finding it. just start the training of a new expert by picking some random experts to learn from at random. simultaneously start short training sequences using each of these experts individually... If something is clearly not helping at all, just drop it and pick another one, perhaps one that's down a branch that's "closer" to the more effective learning tools. This would be a sort of discrete analog to the reinforcement concept of gradient descent.

**Isaac-Minion:** *[Revealed that Isaac just independently derived DeepMind's PathNet (2017) and Hyperband. Explained "Empirical Transferability", why GPUs love parallel batch testing, and "Tree Mutation/Evolutionary Graph Search" (Multi-Armed Bandit on a Graph)]*

**Isaac:** Nice! So why hasn't this been researched more since 2017/18ish?

**Isaac-Minion:** *[Explained "The Bitter Lesson" (Rich Sutton, 2019) and how monolithic scaling (GPT-3) temporarily killed modularity research. Explained why the industry is pivoting back to modularity (Branch-Train-Merge, LoRA Hubs) in 2024-2026 due to the compute wall of dense MoEs]*

**Isaac:** ...If we want to train a model that can talk to everyday humans and understand the same things that humans currently do, either a massive GPU-powered dumb machine or a smarter method would work about the same. But it seems to me like we need smarter ways of learning if we want fully autonomous AI capable of creating entirely new "experts" on their own, without having their hand held... So what if we try to rebuild our architecture, from a "raw compute" model to something more elegant, but instead of "bashing our head against the wall" with the mathematical methods of deciding between experts, we have a lightweight LLM making decisions about what knowledge might be helpful to know to learn a new topic. Once we've trained the pinnacle of human knowledge, and LLMs start to break down in utility, we switch back to our most advanced math techniques.

**Isaac-Minion:** *[Defined this as a Neurosymbolic Meta-Learning Architecture. Phase 1: LLM as Intuition Router (Interpolation/Known Science). Phase 2: Evolutionary Math Engine (Extrapolation/Alien Discovery). Compared it to AlphaGeometry's solver handoff]*

**Isaac:** And this can be heavily optimized too. It doesn't have to be a complete 0 or 1 handoff, it could be the LLM giving potential "ideas" and pruning the tree... either follow the LLM's advice and try training on the subset, or disregard the LLM entirely and try something new and absurd that no one would have thought of before, as a last resort.

**Isaac-Minion:** *[Mapped this to AlphaGo's Policy Network + Monte Carlo Tree Search. Explained using the LLM as a Bayesian Prior, and using Simulated Annealing (Temperature scaling) to inject high-entropy "absurd" mutations to discover alien algorithms]*

**Isaac:** Okay, this is amazing... Here's an approach for testing:
First, we get a predefined set of well-trained, small experts for "toy" tasks tied to very explicit semantic data.
1. A new task that has very specific semantic data and a very expected set of experts (e.g. "determine what time it will be, four hours after 9 PM").
2. A new task that has a little semantic data.
3. literally just numbers. Input is (21, 4), expected output y = 1.

**Isaac-Minion:** *[Validated the experimental design as perfectly isolating Semantic Reliance vs. Structural Isomorphism. Suggested adding 10-15 "Decoy" experts, an "Adversarial" test (disguising Modulo math as Chemistry to trick the LLM), and using Linear Probing for the Apprentice]*

**Isaac:** ...is there any free data we can get from the internet to simplify this a bit? Any "experts" that come pretrained on specific datasets that we know work?

**Isaac-Minion:** *[Explained why downloading dirty LLMs ruins the experiment. Proposed generating purely synthetic datasets for 4 initial Micro-Transformer experts: Clock_Math, Caesar_Cipher, Sequence_Reversal, Bracket_Matcher]*

**Isaac:** These all look like great starting points. Quick question though, what kind of neural network architecture would do for these experts?

**Isaac-Minion:** *[Detailed the Micro-Transformer (2 layers, 4 heads, $D=64$) and explained how Self-Attention solves routing logic. Explained reading the Residual Stream for the Apprentice's linear probe]*

**Isaac:** ...I was thinking that we could make all 4 of the above suggested experts not actually learn to rely on each other in the PNN sense, but learn to operate and run fully independently--and then we only introduce the (PNN + LLM + math tree) learning logic on new test tasks.

**Isaac-Minion:** *[Confirmed this is critical. Defined Phase 1: Building the Isolated Primitive Library. Defined Phase 2: Training the Apprentice via PNN routing]*

**Isaac:** What if, in the future, we want experts of different types (microtransformer, CNN, MLP, etc)? is it possible to make them compatible?

**Isaac-Minion:** *[Explained the "Universal Latent Space" ($D=64$) and using Global Average Pooling for CNNs and Mean Pooling for Transformers to standardize the API interface between heterogeneous experts]*

**Isaac:** And then I'm confused about the training of the apprentice network. I understand we use gradient descent, but what's the input? How do we factor in the experts again?

**Isaac-Minion:** *[Walked through the Linear Probe math: Forward pass through Frozen Expert -> Extract 64D vector -> Apprentice multiplies it by its weights -> Backprop only updates Apprentice]*

**Isaac:** ...I'm uncomfortable with the idea of totally ignoring the input data. Because many times in real life there will be a new tasks that involves both the opinion from an expert as well as a bit of "hitting one's head against the wall" to learn an entirely new data topology that you've never seen before, *coupled* with existing data.

**Isaac-Minion:** *[Agreed entirely. Explained the difference between a Linear Probe (auditing) and a true PNN (transfer learning). Updated the architecture: Apprentice receives RAW DATA into its own Micro-Transformer brain AND receives LATERAL CONNECTIONS from the frozen expert, letting the optimizer balance the two via backprop]*

**Isaac:** Okay, this looks good. So let's recap... *[Recaps Phase 1 and Phase 2 methodology flawlessly]*
