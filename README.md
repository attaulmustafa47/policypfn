# PolicyPFN

**Paper:** [arXiv:2612.42840](https://arxiv.org/abs/2612.42840)

A pretrained transformer that estimates the effect of a policy from panel data. You give it an outcome for units over years, which units had the policy, and when it started. It returns the effect and a 90% interval. No training, tuning or graphics card is needed.

PolicyPFN was trained on about 43 million simulated panels. It predicts what would have happened to the treated units without the policy and never sees their outcomes after the policy when it does so.

## Accuracy

Placebo policies with a true effect of zero were assigned to real public panels. On 12 panels held back until the model was final:

| Method | PolicyPFN error against it | Panels with lower PolicyPFN error |
|---|---|---|
| Event study (last year before the policy) | 10.9% lower | 7 of 12 |
| Synthetic difference in differences | 13.7% lower | 12 of 12 |
| Matrix completion | 24.4% lower | 12 of 12 |
| Difference in differences | 40.6% lower | 12 of 12 |
| Synthetic control | 60.9% lower | 12 of 12 |

Its 90% intervals contained the truth 88% of the time. The gain over the event study is not statistically significant on these 12 panels alone, but it is over all 23 panels tested.

## Install

You need Python 3.9 or later. Download this repository (green **Code** button, then **Download ZIP**), unzip it, open a terminal in the folder and run

```
pip install -r requirements.txt
```

## Use it on your data

Your `.csv` or `.xlsx` file needs one row per unit and year and four columns: the unit, the year, the outcome, and a treatment column that is 1 in the years when the unit has the policy and 0 otherwise. Try the example first, California's tobacco programme of 1989:

```
python estimate_policy.py example_california.csv --unit State --time Year --outcome PacksPerCapita --treatment treated
```

It should print an effect of about -13.0 packs per person with an interval from -20.1 to -5.8. Add `--log` to use the logarithm of the outcome and `--out results.xlsx` to save the results.

In Python:

```python
import pandas as pd
from estimate_policy import policy_effect

df = pd.read_csv("mydata.csv")
result = policy_effect(df, unit="state", time="year", outcome="jobs", treatment="law")
print(result["overall"], result["groups"], result["notes"])
```

Units may start the policy at different dates. Each group of adopters is compared with units that stay without the policy during its window.

## Limits

- At least 3 periods before the policy. At most 12 before and 6 after are used.
- At least 5 comparison units, and preferably 10 or more units in all.
- No covariates. The policy must stay in place once it starts.
- With several hundred units the interval is somewhat too narrow (81% coverage at 500 units).
- The usual conditions hold: units do not react before the policy starts, and it does not spill over to the comparison units.
- There is no guarantee for data that behave unlike anything in the simulations. Report it beside an event study.

## Repeat the paper

| File | What it does |
|---|---|
| `policypfn.py` | The simulator, the model, the training and the main test |
| `policy_compare.py` | The comparison with matrix completion and MatrixFormer (needs one more package, see the top of the file) |
| `extra_tests.py` | Larger panels, staggered adoption and four well known policies |

`python policypfn.py` repeats the main test with the trained model. To train a new one, run `python policypfn.py --model my_model.pt`, which takes 5 hours on a small graphics card.

## Cite

Atta ul Mustafa (2026). PolicyPFN, a Pretrained Transformer for Estimating Policy Effects from Panel Data. arXiv preprint [arXiv:2612.42840](https://arxiv.org/abs/2612.42840).

```bibtex
@misc{mustafa2026policypfn,
  title         = {{PolicyPFN}, a Pretrained Transformer for Estimating Policy Effects from Panel Data},
  author        = {Mustafa, Atta ul},
  year          = {2026},
  eprint        = {2612.42840},
  archivePrefix = {arXiv},
  primaryClass  = {econ.EM},
  url           = {https://arxiv.org/abs/2612.42840}
}
```

## License and data

The code and the model are under the MIT License. `example_california.csv` comes from the [synthdid](https://github.com/synth-inference/synthdid) package and keeps its own license (GPL 2 or later, or BSD 3-Clause). The test panels are downloaded from [Rdatasets](https://github.com/vincentarelbundock/Rdatasets) when a test runs.
