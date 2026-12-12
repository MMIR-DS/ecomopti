# Dataset provenance and redistribution notice

EcomOpti's tracked `data/raw/telco.csv` is the unchanged IBM Telco Customer Churn sample (7,043 rows). The independent audit compared the bytes with IBM's archived source file and reported the matching SHA-256:

`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

Upstream source:
- IBM archived repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Original CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Kaggle mirror: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The IBM repository carries an Apache-2.0 repository license. That repository-level license is not treated here as conclusive proof that every data file has a separate, unrestricted redistribution license. The Kaggle mirror's notice identifies the data files as © Original Authors. The independent audit did not establish that the current repository's inclusion is unlawful, but it did identify missing source/version/data-specific attribution.

This notice records provenance and uncertainty; it is not legal advice or a grant of data rights. Before commercial use or further redistribution, verify the current upstream data-specific terms and any required attribution. To reduce additional redistribution while those terms are unresolved, built wheels and source distributions deliberately exclude the raw CSV. The public source repository retains the file for reproducibility. A local Phase 1 run therefore requires the source CSV at `data/raw/telco.csv`; verify its SHA-256 against the value above before use.
