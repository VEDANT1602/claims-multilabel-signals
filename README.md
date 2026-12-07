# Claims Multilabel Signals

The model produces four scores on every fictional claim, but one label had only 16 positive examples in the 600-row validation set. The experiment keeps that score and withholds its decision threshold. The other three labels each cleared the 25-positive and 25-negative minimum. [Validation counts and cutoffs](results/threshold-selection.json)

On 800 test records from 200 unseen families, tuning the three supported cutoffs raised macro F1 from **0.5830 to 0.6075**. The paired 95% interval for the gain was **0.0030 to 0.0453** when resampling test families with the fits and thresholds held fixed. Document-gap F1 fell from 0.6766 to 0.6601. When the simulation changed how inputs related to labels, supported-label macro average precision moved from 0.7194 to 0.6078. [Label and slice metrics](results/metrics.json)

Inspect the [selected thresholds](results/threshold-selection.json), [test predictions](results/predictions.csv) and [fitted coefficients](models/linear-heads.json) together. A fourth score with no supported cutoff should never be read as a negative label. All 3,400 records are synthetic. These figures describe advisory review signals and supply no estimate of fraud capture or insurance eligibility.

## Refit the heads

In a Python 3.11 virtual environment, install the pinned NumPy, SciPy and scikit-learn packages.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --output runs/local
```

[Data card](docs/data-card.md) · [Run manifest](results/manifest.json) · [Source and contribution notes](docs/provenance.md)
