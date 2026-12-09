[Open the website](https://p4r4dox82.github.io/diffusion-and-flow) · [GitHub repository](https://github.com/p4r4dox82/diffusion-and-flow)

# README

This page explains **how models learn rules that turn noise into data, and how those rules shape particle trajectories and evolving distributions**. MNIST provides a visual introduction to generation. The main focus is comparing the characteristics and generation paths of score-based and flow-based approaches.

## Chapter 00 — Introduction to Diffusion · MNIST

Diffusion defines a process that adds noise to data, then uses a trained model to generate samples in the opposite direction. This chapter connects the forward diffusion process, noise prediction training, and reverse generation in DDPM, showing how handwritten MNIST digits emerge from noise.

The chapter helps explain **the relationship between noise prediction as a training objective and image generation as a sampling process**. Generation does not simply rewind a particular original image; it produces new samples resembling the data. Sampling steps are also different from the training steps and epochs used to update model weights. The MNIST results here are a DDPM example, separate from the SDE, ODE, and Flow Matching comparisons in later chapters.

### Comparing Images and Following the Generation Process

Use **Curated Generated Digits / Real MNIST** to switch between generated digits and real handwriting. Move the **Noise → Generation** slider to watch the same 16 images change from noise into digits. Move it slowly and look for the stages at which strokes become visible.

This control does not generate new images. It shows different times in the same precomputed samples. Click an explanation heading to expand the mathematical derivation or training instructions.

At first, the samples look like noise that cannot readily be read as digits. As generation proceeds, strokes and outlines emerge, and the samples develop into different handwriting styles. This illustrates how the model builds structure through repeated local corrections appropriate to the current noisy input, rather than directly outputting one predetermined correct digit. The results include both readable digits and ambiguous shapes, so successful learning should not be confused with perfect results for every sample. In particular, the curated gallery illustrates what the model can generate; it does not provide quantitative evidence of the quality or diversity of all generated samples.

## Chapter 01 — Intuition Behind Generative Models

This chapter broadens the view from a single image to an entire collection of samples. It follows the trajectories of 1,280 generated MNIST samples to show how a population of random noise develops digit structure over time. It then introduces **learning the score, which points toward increasing density**, and **directly learning velocity, which describes movement**.

The main lesson is that **an individual particle's trajectory and changes in the overall distribution are different perspectives**. The plot of 784-dimensional images on two PCA axes is a projection for observation. Overlapping points or paths on the screen do not necessarily represent identical images or intersecting trajectories in the original high-dimensional space.

### Changing the View to Observe the Distribution

Start with **3D View** and drag the plot to rotate it. You can also rotate with the arrow keys and change its size with the zoom buttons. The long X-axis represents generation time; the other two axes are PCA coordinates of the images.

Click **−X · Noise** to face the initial noise distribution. Click **+X · Current Distribution**, then move the time slider to see where the points gather as generation progresses.

If the plot is crowded, click **Deselect All**, then check only the digits you want to see. **Select All** restores every trajectory. The colors represent estimated labels of the final generated images. Click **What Is PCA Projection?** to learn what the coordinates mean.

The same result appears as moving sample trajectories in the 3D view and as a distribution at a particular time in the front view. How complicated the paths look and where the population gathers are different pieces of information. Digit filters separate trajectories using their estimated final classes, but these classes are assigned after generation and then displayed at earlier times as well. They do not mean that each initial noise sample was given a correct digit label in advance.

Overlapping points and paths of different colors should not immediately be interpreted as generation failures or model confusion. The two PCA axes retain only about 16.9% of the variance in the reference images, so different images may occupy similar projected coordinates. The plot is therefore useful for reading changes in movement and distribution, but it cannot by itself establish the actual appearance of a digit or whether trajectories intersect in the original high-dimensional space.

## Chapter 02 — Score-based Models

This chapter explains why Gaussian noise prediction can be used to estimate the score. Averaging the conditional scores for possible original images, weighted by their posterior probabilities, gives the score of the overall noisy-data distribution. A noise predictor trained with MSE estimates the conditional mean noise needed for this relationship.

The learned score is used to construct a reverse SDE and a probability flow ODE, and to compare the different noising processes of VP and VE. Adjusting η changes both noise and drift, connecting the deterministic PF ODE to the stochastic reverse SDE. Viewing particle trajectories together with histograms reveals the effects of randomness, initial noise scale, and target distribution.

The key point is that **the same score can support different generation dynamics, and particle trajectories can differ even when the target distribution is the same**. SDE–ODE equivalence concerns time-dependent marginal distributions under ideal conditions. It does not imply identical individual paths or perfectly matching results from approximate numerical calculations. The early VE distribution plot distinguishes the actual narrowing of a broad initial distribution from the effect of zooming the axes.

### Comparing SDE, ODE, and η Under the Same Conditions

Section 02.3 shows **Reverse SDE**, **Probability Flow ODE**, and **η Sampler** plots for both VP and VE. Start by moving only the time slider, leaving the other settings unchanged. The left side shows particle trajectories. The histogram on the right shows where the particles are concentrated at that time.

Enable **Highlight One Particle** to make one particle stand out. Click another trajectory or press **Choose Another Random Particle** to change the selected particle. Compare how the same initial particle moves under the SDE and ODE.

Move the **Stochasticity η** slider, then click **Apply η · Propagate Again**. At η = 0, the result matches the ODE; at η = 1, it matches the SDE. Compare these endpoints first, then try an intermediate value such as 0.5. Recalculation uses the same initial random numbers, making it easier to isolate the effect of changing η.

The highlighted reverse SDE trajectory shows random changes added at each step, while the PF ODE moves deterministically according to its learned velocity field. Different endpoints from the same initial particle do not contradict equivalence: the equivalence concerns the density of the whole population at each time, not the particle with the same index. Matching the baseline ODE and SDE at the endpoints of η, with intermediate values changing stochasticity, also demonstrates that one score model can support multiple sampling rules without retraining. Differences between actual histograms should not immediately be treated as a failure of the theory; score approximation and numerical integration errors must also be considered.

To change the target distribution, enable **Adjust p_data**. Mean controls the locations of the two component peaks, Variance controls their spread, and Weight controls the proportion of each component. After changing the values, click **Apply Distribution · Propagate Again**. Variance means variance, not standard deviation.

Click **Resample from Prior** to start again with new initial particles. Read the histogram together with the dashed curve: the histogram is the current sample distribution, while the dashed curve is the target distribution to be reached at the end.

The first noticeable difference between VP and VE is the scale of their starting distributions. The VP prior has standard deviation 1, while the VE prior has standard deviation approximately 20. The same random draws therefore produce different physical starting positions. In the early VE plot, a narrowing spread and rising peak indicate that a broad distribution is becoming concentrated. Because this auxiliary plot uses a fixed position axis, it helps separate actual contraction from the automatic zoom in the main plot. When changing the target means, variances, or weights, examine how the histogram's peak locations, widths, and mass allocation respond, rather than judging only one particle's endpoint.

## Chapter 03 — Flow-based Models

Flow Matching learns a velocity field directly rather than first learning a score. The initial and final distributions alone do not determine the target velocity at intermediate positions, so a conditional path is defined between noise and data, and its derivative provides the training target. Linear and cosine/sine interpolation, together with VP and VE diffusion paths, illustrate that **the choice of path determines the intermediate distributions and the velocities to be learned**. Even when training interpolation paths are straight, actual particle trajectories need not be straight: the learned flow follows a conditional average of possible target velocities.

### Distinguishing Training Paths from Time Progression in FM

The FM results offer **VP / VE / Linear / Cos·Sin**. **Linear** and **Cos·Sin** select separately trained models: one uses linear interpolation between noise and data, while the other uses cosine and sine coefficients. These options change the intermediate training path and target velocity, not merely the playback speed of one model.

By contrast, selecting **VP or VE** shows two plots that apply **Linear / Cos·Sin time progression** to the same FM model trained on the selected diffusion path. These plots follow the same flow at different rates; they are not different trained models. It is therefore important to distinguish the independently trained Linear and Cos/Sin models from the time-progression comparison within VP or VE.

Start with **Linear** and move the time slider. Then select **Cos·Sin** to compare intermediate states. When you select **VP / VE**, the two time-progression plots appear together, so you can compare trajectories and histograms at the same progress value. Changing the path preserves the target distribution and initial random numbers.

Different histograms at the same progress value are not enough to conclude that one model was trained better. Within VP or VE, the difference includes following the same flow at different rates. Between the independently trained Linear and Cos/Sin options, it includes differences in both the training path and the model. This distinction shows that a common final target does not uniquely determine the intermediate states used to reach it.

### Comparing the Teacher with Up to 10 Reflow Rounds

Reflow uses the starting points and endpoints connected by the preceding model as new training pairs. It reconnects those endpoints with straight interpolation paths and uses their constant displacements as target velocities, training a new flow intended to reduce detours. Training proceeds sequentially as **Teacher → Round 1 → Round 2 → … → Round 10**, while the interface displays **Rounds 1, 3, 5, and 10**. Round 3, for example, is trained on endpoints generated by Round 2, not directly on the results of Round 1.

In the Reflow panel, first choose the original teacher from **Linear / Cos·Sin / VP / VE**. Then use the **Teacher / Round 1 / Round 3 / Round 5 / Round 10** checkboxes to keep only the results you want to view. Begin with the teacher and Round 1, then add other rounds one at a time.

This panel does not have a separate time-progression selector. Comparisons use each teacher's original training time, with the VP and VE teacher's end time mapped to the common progress axis. Every Reflow student is trained on linear paths connecting the preceding model's endpoint pairs.

Click **Compare in One Plot** to overlay the selected rounds in different colors. Click it again to return to separate plots. Enable **Highlight One Particle** to compare the same initial particle across rounds. Select another particle by clicking a trajectory or pressing **Choose Another Random Particle**.

To change the target distribution or start from new initial particles, use **Adjust p_data** or **Resample from Prior**, just as in Chapter 02.

This comparison presents final histograms and individual trajectories together. Even when endpoint distributions look similar, the speeds and paths used to reach them may differ. Reflow therefore changes how a distribution is transported, rather than focusing only on the final distribution. Showing Rounds 1, 3, 5, and 10 selects checkpoints from a longer sequential training process; it does not mean that the unshown rounds were skipped during training.

### Reading the Reference Line and RMSE

When **Highlight One Particle** is enabled, a **faint dashed line** appears alongside the trajectory. It is the straight, constant-speed reference connecting the selected particle's starting point to its final endpoint. Move the time slider to see how far the darker actual trajectory deviates from this line. This reference is different from the dashed target-density curve in the histogram on the right.

The model name or color legend also shows **RMSE**. It measures the difference between the actual trajectory and the reference line; a smaller value means the trajectory is closer to constant-speed linear motion. It is calculated over the full generation interval, so moving the time slider does not change it. Selecting a different particle displays that particle's value.

This comparison illustrates **both the mechanism behind Reflow straightening and the limitation that more rounds do not necessarily reduce every particle's error at every round**. The theoretical measure averages velocity-based non-straightness across particles, whereas the interface shows a single particle's position-based RMSE. Finite training, sampling, and integration errors also remain. RMSE should therefore be read alongside the final histogram's agreement with the target density, rather than used alone as a measure of generation quality. Straight trajectories and accurate final distributions are distinct properties. If a low RMSE occurs together with a histogram that misses the target density, the flow may move at nearly constant speed while still producing an inaccurate endpoint distribution. Conversely, a higher RMSE does not by itself imply worse agreement with the data distribution. Round-by-round values are tools for studying how these properties change together, not a scoreboard that must improve monotonically.

---

References: [DDPM](https://arxiv.org/abs/2006.11239), [Score-Based SDEs](https://arxiv.org/abs/2011.13456), [Flow Matching](https://arxiv.org/abs/2210.02747), [Rectified Flow and Reflow](https://arxiv.org/abs/2209.03003).
