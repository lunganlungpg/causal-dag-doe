![causal-dag-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/causal-dag-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/causal-dag-doe/actions/workflows/tests.yml)

Soil, microbiome, nutrients and genotype influence each other, and observation alone often cannot tell what drives what. This package chooses the smallest set of multi-factor experiments that orients every arrow of a causal graph, or that separates direct from mediated effects, writes the field book, and turns the data back into arrows.

**[Plan the experiments in the browser](https://lunganlungpg.github.io/causal-dag-doe/)** · [Maths](docs/methods.md)

![Three experiments orient all arrows of a field system with eight variables](assets/plan.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/causal-dag-doe
cd causal-dag-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import dagdoe as D

names = ["genotype", "nitrogen", "microbiome", "disease", "yield"]
G = D.with_order(5, first=[0], last=[4])  # nothing causes the genotype, yield causes nothing

plan = D.minimal_batch(G, fixed=[4])  # fixed: cannot be set by the experimenter
print(plan.table(names))  # 2 experiments orient all arrows

wish = D.minimal_batch(G, fixed=[4], direct=[(1, (2, 3), 4)])  # nitrogen on yield, not through 2 and 3
print(wish.table(names))
print(D.field_book(wish.targets, plots=16, names=names, low_high={"nitrogen": (0, 120)}, rng=1)[0])

print(D.plots_needed(change=1.0, sd=1.0, power=0.9))  # 43 plots to notice a change of one sd
```

`pc` finds the open graph from observational data, `next_experiment` plans one experiment at a time, `orient` and `fit_linear` analyse the results.

## What came out

Experiments needed for eight variables if only this is known: nothing causes the genotype, and yield causes nothing.

| Question | 1 factor each | up to 2 | up to 3 | any number |
| --- | ---: | ---: | ---: | ---: |
| Direction of all arrows (no hidden common causes) | 5 | 4 | 3 | 3 |
| All direct effects (linear, hidden causes allowed) | 7 | 6 | 5 | 4 |
| Total effect of each factor on yield | 7 | 7 | 7 | 7 |
| Direct effect of nitrogen on yield | – | – | – | 1 |

- **Setting several factors together saves experiments and plots.** On 400 random graphs with eight variables, two experiments with several factors oriented 95 % of the arrows correctly with 96 plots in total. Single-factor experiments needed about twice as many for the same.
- **All direct effects from four experiments.** With hidden causes in the system and the same number of plots, the error was about half that of seven single-factor experiments, so the latter need three to four times as many plots.
- **Total effects do not profit.** If a mediator is set as well, the effect through it disappears. As long as the graph is unknown, the total effect of a factor needs an experiment in which only this factor is set.
- **Adjusting for a measured mediator can mislead.** With a hidden cause of mediator and yield as strong as the noise, the estimated direct effect of nitrogen averaged −0.10 instead of 0.30. A 2 × 2 factorial with the mediator gave 0.30.
- **One experiment at a time saves a little more.** For random graphs with six variables: 1.40 experiments on average instead of 1.66 with any number of factors, 1.77 instead of 2.15 with one. A batch takes one season, a sequence several.
- **Observation is a weak start with field-sized data.** The arrows of the invented field system could all be found from observation in theory. With 200 plots the PC algorithm missed 38 % of the edges, with 2000 still 22 %.

```mermaid
flowchart LR
  K[Tiers, known arrows] --> G[Open graph]
  O[Observational data] --> P[PC algorithm]
  P --> G
  G --> B[Smallest batch, integer program]
  Q[Questions: direction, direct, total] --> B
  B --> F[Field book, balanced factorials]
  F --> D[Data]
  D --> A[Arrows and direct effects]
```

## Limits

- Orienting arrows assumes that no unmeasured variable acts on two of the measured ones, that there are no cycles, and that effects do not cancel. The questions `pairs`, `total` and `direct` do not need the first assumption.
- To set a factor means to cut all its natural causes. Fertiliser can be set; a microbiome can be inoculated or suppressed, but hardly fixed. An incomplete manipulation is not modelled.
- `orient` reads "no effect found" as an arrow in the other direction. With too few plots this is wrong, so check `plots_needed` first.
- Many factors in few plots mean fractional factorials: interactions between set factors are then mixed up with their main effects.
- The number of target sets doubles with each factor. Up to about 15 factors are practical, more with a limit on the number set at once.
- The field system is invented. Its arrows are not findings.

## References

- Eberhardt, F., Glymour, C. and Scheines, R. (2005). On the number of experiments sufficient and in the worst case necessary to identify all causal relations among N variables. *Proceedings of UAI*, 178–184.
- Hauser, A. and Bühlmann, P. (2012). Characterization and greedy learning of interventional Markov equivalence classes of directed acyclic graphs. *Journal of Machine Learning Research* 13, 2409–2464.
- Hauser, A. and Bühlmann, P. (2014). Two optimal strategies for active learning of causal models from interventional data. *International Journal of Approximate Reasoning* 55, 926–939.
- He, Y.-B. and Geng, Z. (2008). Active learning of causal networks with intervention experiments and optimal designs. *Journal of Machine Learning Research* 9, 2523–2547.
- Hyttinen, A., Eberhardt, F. and Hoyer, P. O. (2012). Learning linear cyclic causal models with latent variables. *Journal of Machine Learning Research* 13, 3387–3439.
- Meek, C. (1995). Causal inference and causal explanation with background knowledge. *Proceedings of UAI*, 403–410.
- Spencer, J. (1970). Minimal completely separating systems. *Journal of Combinatorial Theory* 8, 446–447.
- Spirtes, P., Glymour, C. and Scheines, R. (2000). *Causation, Prediction, and Search*, 2nd ed. MIT Press.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
