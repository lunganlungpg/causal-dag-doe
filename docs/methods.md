# Methods

## What observation leaves open

The variables $1, \dots, p$ are the nodes of a directed acyclic graph $D$, and each is a function of its parents and of independent noise. Two graphs with the same edges (without direction) and the same colliders $a \to c \leftarrow b$, $a$ and $b$ not joined, imply the same conditional independences. Observation cannot tell them apart. The *essential graph* shows a class: an arrow if all members agree, an open edge $a - b$ if two members disagree. `essential` orients the colliders and then applies the four rules of Meek (1995); `members` lists the class.

## What an experiment reveals

An experiment with *target* $I$ sets all factors $a \in I$ at random levels, independent of everything else. This cuts all arrows into $I$. If $a \in I$ and $b \notin I$ are joined, then $b$ reacts to $a$ if $a \to b$, and does not if $b \to a$. So the direction of every edge across the border of $I$ is revealed, and Meek's rules may orient more. Edges inside $I$ are cut or invisible, edges outside stay open.

**Which batches always work?** A family of targets orients every member of the class if and only if each open edge $a - b$ is *separated*: some $I$ contains exactly one of $a$ and $b$.

*Sufficient*: see above. *Necessary*: open edges form chordal graphs, and each such graph has a member in which $a$ and $b$ come first, $a \to b$ followed by all others. Reversing this one arrow gives another member with the same edges and colliders, and an experiment that does not separate $a$ and $b$ cannot distinguish the two.

**How many?** Write for each variable the list of experiments in which it is set. Joined variables need different lists, so the lists are a colouring with $2^k$ colours, and the smallest number is

$$k = \lceil \log_2 \omega \rceil ,$$

with $\omega$ the largest number of variables that are all joined by open edges (chordal graphs need exactly $\omega$ colours; Hauser and Bühlmann 2014). If nothing is known, $k = \lceil \log_2 p \rceil$; with one factor in each experiment it is $p - 1$.

## Other questions

| Question | An experiment must set | and must not set |
| --- | --- | --- |
| direction of $a - b$ | one of the two | the other |
| pair $(a, y)$ | $a$ | $y$ |
| total effect of $a$ on $y$ | $a$ | $y$ and everything that may lie between |
| direct effect of $a$ on $y$, not through $M$ | $a$ and $M$ | $y$ |

The last three stay valid if hidden variables act on several of the measured ones, because the comparison uses only levels that were set at random.

**All ordered pairs.** Now the list of $a$ must not be contained in that of $y$, for all pairs. The largest family of such lists has $\binom{k}{\lfloor k/2 \rfloor}$ members, so $k$ is the smallest number with $\binom{k}{\lfloor k/2 \rfloor} \ge p$ (Spencer 1970): four experiments for 4 to 6 variables, five for 7 to 10. In the field example one variable has no causes and one no effects, which saves an experiment.

**Direct effects of a linear system.** Let $x = B^\top x + e$ with correlated $e$ (hidden causes). In the experiment $I$ let $t_I(a, y)$ be the effect of $a \in I$ on $y \notin I$. Then

$$t_I(a, y) = B_{ay} + \sum_{u \notin I,\thinspace  u \ne y} t_I(a, u)\thinspace  B_{uy} .$$

All $t_I$ are estimated by regression on the randomised levels. What remains is linear in the unknown $B_{\cdot y}$ and is solved by least squares over all experiments. If every ordered pair is covered, the solution is unique (Hyttinen, Eberhardt and Hoyer 2012).

## The smallest batch

All target sets that respect the limits are candidates $z_I \in \lbrace 0, 1\rbrace $. The integer program

$$\min \sum_I c_I z_I \quad \text{such that} \quad \sum_{I \text{ answers } q} z_I \ge 1 \ \text{ for every question } q$$

is solved exactly by HiGHS. By default $c_I = 1$ plus a tiny amount for each factor set, so that among the smallest batches the one with the least work is found. Costs of your own can be given.

**One experiment at a time.** `next_experiment` lists all graphs that agree with the results so far and computes for each target how they would split into groups of sizes $n_g$. It minimises $\sum_g \frac{n_g}{n} \log_2 n_g$, the expected remaining uncertainty if all graphs are equally likely (He and Geng 2008), or the largest group.

## From targets to plots and back

- `levels` gives balanced settings $\pm 1$ in which all factors of a target are uncorrelated: a full factorial if it fits, otherwise a regular fraction.
- `orient` tests for every separated edge whether the set variable has an effect on the other one, takes the clearest decisions first, and rejects a decision that would create a cycle or a new collider.
- `plots_needed`: moving $a$ from $-1$ to $+1$ changes $b$ by $\delta$, and $b$ has standard deviation $\sigma$ at fixed settings. The effect is noticed with probability $1 - \beta$ if

$$n \ge \left( \frac{2 (z_{1-\alpha/2} + z_{1-\beta})\thinspace  \sigma}{\delta} \right)^2 .$$

**Why multi-factor experiments need fewer plots.** In a balanced factorial each contrast uses all $n$ plots, whatever the number of factors. With $N$ plots in total, $k$ experiments give $N/k$ plots for each contrast. Setting other causes of $b$ also removes their natural variation from the noise.

## Checks

- All 543 graphs with four variables fall into 185 classes, and for each the essential graph equals the union of the class.
- With random targets, the graph after the experiment equals the union of the members that agree on the edges across the border.
- Separation of all open edges is equivalent to full orientation, by listing all members for random graphs and targets.
- The integer program needs $\lceil \log_2 \omega \rceil$ experiments without limits; with at most two factors no smaller family works (all families tried); for all ordered pairs it agrees with Spencer's number.
- The PC algorithm returns the essential graph for exact correlations of 20 random systems.
- `fit_linear` recovers all direct effects with three hidden causes; data from one experiment are refused.
- `plots_needed`: simulated power 90 % within the simulation error.
