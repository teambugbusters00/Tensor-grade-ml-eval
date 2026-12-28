# UCI Optical Recognition of Handwritten Digits — official source data

**Data attribution:** Alpaydin, E., & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49

Source: [official UCI dataset page](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits) and [download archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip).

The two files in this directory are unmodified original splits, separately licensed by the source under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). They are **not relicensed under the surrounding repository's code license**. A fixed 20% development validation partition is created at training time from the official training split only; nothing in the official test split is used during discovery. Original dataset descriptions report 30 contributing training writers and 13 distinct test writers. Each record has 64 integer 8×8 features in [0,16] and a final digit label 0–9.

| Source file | Rows | SHA-256 |
|---|---:|---|
| optdigits.tra | 3823 | e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd |
| optdigits.tes | 1797 | 6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8 |

The source ZIP SHA-256 is 0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0. Use the independent source download script to fetch and verify the official archive.
