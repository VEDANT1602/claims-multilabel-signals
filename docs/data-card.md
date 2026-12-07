# Fictional claims and their review reasons

The generator creates four records per family. The 500 training families supply 2,000 rows. Another 150 families supply 600 validation rows and the remaining 200 supply 800 test rows. Family IDs keep related records together across threshold selection, evaluation and bootstrap sampling. [Generator](../generate.py)

The eight numeric fields are available at review time. Each of the four labels has its own linear logistic head. A validation cutoff requires at least 25 positive and 25 negative examples. For the specialist route only 16 validation records were positive. A decision of `-1` in the prediction file means the system withheld the cutoff. [Decision rules](../core.py) · [Per-record decisions](../results/predictions.csv)

Half the held-out records use a changed relationship between features and labels. The two slices test this simulated shift. Thresholds maximize validation F1, so they have no direct interpretation as a financial cost, insurance eligibility decision or fraud-capture rate.
