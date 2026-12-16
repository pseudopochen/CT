# Weights

| directory | model | epoch |
|---|---|---|
| `zsd2/` | hybrid LPD, seed 2 | 629 |
| `zsd3/` | hybrid LPD, seed 3 | 629 |

Each directory holds the checkpoint (`ep629.pt`: network weights and the settings the loader reads; no training
state) and `same_rays.json` (the model's ray-selection convention, required by the loader). The paper reports the mean
over both seeds and their last four checkpoints; either seed alone is within the seed spread (≤ 0.004 in correlation).

**Licence:** the weights are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): cite this
repository and the paper, and the training data set (doi:10.7937/9npb-2637). **Research use only; not a medical device.**
