# Claims Multilabel Signals

A review model that emits four scores still needs evidence for four decisions. This experiment fits one logistic head per fictional review reason using eight decision-time fields. The validation rule withholds a threshold when a label has too few examples. The [rare-label test](tests/test_signals.py#L13) checks that the prediction remains available for analysis while the decision abstains.

The 2,000 training records, 600 validation records and 800 test records come from disjoint families. Three labels cleared the support requirement. On those same three labels, validation-selected thresholds yield **0.6075 macro F1**, versus **0.5830** with a fixed 0.5 threshold. Document-gap F1 fell from 0.6766 to 0.6601. Macro average precision was 0.7194 on the reference test slice and 0.6078 under a deliberately changed feature-label relation. [Label and slice metrics](results/metrics.json)

Inspect the [selected thresholds](results/threshold-selection.json), [test predictions](results/predictions.csv) and [fitted coefficients](models/linear-heads.json) together. A fourth score with no supported cutoff should never be read as a negative label. All 3,400 records are synthetic. These figures describe advisory review signals and supply no estimate of fraud capture or insurance eligibility.

## Refit the heads

In a Python 3.11 virtual environment, install the pinned NumPy, SciPy and scikit-learn packages.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --output runs/local
```

[Data card](docs/data-card.md) · [Run manifest](results/manifest.json) · [Source and contribution notes](docs/provenance.md)
