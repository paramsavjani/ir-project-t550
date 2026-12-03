# Fusion-function comparison

Every number is NDCG@10 on the official test split. Tunable functions pick
their parameter on a train/dev split and are then frozen; where a collection
has no such split, the parameter tuned on SciFact is carried over unchanged.
The `best on test` column is an upper bound no deployed system could reach and
is there only to show what the frozen parameter gives up.

## SciFact (in-domain)

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| CC (zscore) | score-based | 0.7363 | 0.35 | 0.7363 | 0.00 |
| CC (max) | score-based | 0.7361 | 0.1 | 0.7361 | 0.00 |
| CC (tmm) | score-based | 0.7361 | 0.1 | 0.7361 | 0.00 |
| CC (sum) | score-based | 0.7347 | 0.05 | 0.7347 | 0.00 |
| CC (log) | score-based | 0.7345 | 0.4 | 0.7373 | 0.28 |
| CombMNZ (tuned w) | score-based | 0.7342 | 0.3 | 0.7342 | 0.00 |
| CombSUM (zscore) | score-based | 0.7330 | - | - | - |
| RRF (tuned k) | rank-based | 0.7323 | 2 | 0.7323 | 0.00 |
| CombMNZ (minmax) | score-based | 0.7321 | - | - | - |
| CombSUM (log) | score-based | 0.7314 | - | - | - |
| CC (minmax) | score-based | 0.7314 | 0.4 | 0.7329 | 0.15 |
| CC (power gamma) | score-based | 0.7314 | (0.4, 1.0) | 0.7322 | 0.08 |
| CC+RR (score-rank) | score+rank | 0.7314 | (0.4, 1.0) | 0.7328 | 0.15 |
| RBC (tuned w,phi) | rank-based | 0.7306 | (0.4, 0.9) | 0.7306 | 0.00 |
| CombSUM (minmax) | score-based | 0.7304 | - | - | - |
| CombMED (minmax) | score-based | 0.7304 | - | - | - |
| RRF (tuned w,k) | rank-based | 0.7283 | (0.4, 10) | 0.7323 | 0.40 |
| CombSUM (sigmoid) | score-based | 0.7280 | - | - | - |
| Learned (logistic) | learned | 0.7278 | - | - | - |
| ISR | rank-based | 0.7267 | - | - | - |
| ISR (tuned w) | rank-based | 0.7267 | 0.2 | 0.7267 | 0.00 |
| RBC (tuned phi) | rank-based | 0.7257 | 0.9 | 0.7285 | 0.28 |
| CC (rank) | score-based | 0.7245 | 0.1 | 0.7259 | 0.15 |
| Borda (tuned w) | rank-based | 0.7245 | 0.1 | 0.7259 | 0.15 |
| CC (sigmoid) | score-based | 0.7243 | 0.3 | 0.7280 | 0.38 |
| RRF (k=60) | rank-based | 0.7232 | - | - | - |
| RBC (phi=0.98) | rank-based | 0.7228 | - | - | - |
| Learned (GBDT) | learned | 0.7225 | - | - | - |
| Borda | rank-based | 0.7217 | - | - | - |
| CombMIN (minmax) | score-based | 0.7168 | - | - | - |
| Dense only | baseline | 0.7127 | - | - | - |
| CC (raw, no norm) | score-based | 0.7127 | 0.0 | 0.7127 | 0.00 |
| CombSUM (tmm) | score-based | 0.7125 | - | - | - |
| CombMAX (minmax) | score-based | 0.7091 | - | - | - |
| CombANZ (minmax) | score-based | 0.7030 | - | - | - |
| CombSUM (raw, no norm) | score-based | 0.6892 | - | - | - |
| BM25 only | baseline | 0.6762 | - | - | - |

## NFCorpus (in-domain)

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| CC (sum) | score-based | 0.3669 | 0.05 | 0.3669 | 0.00 |
| Learned (logistic) | learned | 0.3645 | - | - | - |
| CC+RR (score-rank) | score+rank | 0.3640 | (0.4, 0.75) | 0.3640 | 0.00 |
| CombSUM (minmax) | score-based | 0.3627 | - | - | - |
| CombMED (minmax) | score-based | 0.3627 | - | - | - |
| CC (log) | score-based | 0.3626 | 0.45 | 0.3626 | 0.00 |
| CC (minmax) | score-based | 0.3620 | 0.4 | 0.3655 | 0.34 |
| CombSUM (log) | score-based | 0.3619 | - | - | - |
| CC (max) | score-based | 0.3617 | 0.1 | 0.3617 | 0.00 |
| CC (tmm) | score-based | 0.3617 | 0.1 | 0.3617 | 0.00 |
| CombMNZ (minmax) | score-based | 0.3605 | - | - | - |
| RRF (tuned k) | rank-based | 0.3604 | 40 | 0.3660 | 0.56 |
| RBC (phi=0.98) | rank-based | 0.3603 | - | - | - |
| RBC (tuned phi) | rank-based | 0.3603 | 0.98 | 0.3639 | 0.36 |
| RRF (k=60) | rank-based | 0.3595 | - | - | - |
| Borda (tuned w) | rank-based | 0.3591 | 0.2 | 0.3591 | 0.00 |
| Learned (GBDT) | learned | 0.3591 | - | - | - |
| CC (rank) | score-based | 0.3585 | 0.25 | 0.3591 | 0.06 |
| CC (zscore) | score-based | 0.3581 | 0.4 | 0.3606 | 0.25 |
| CombMNZ (tuned w) | score-based | 0.3581 | 0.3 | 0.3606 | 0.26 |
| CombSUM (zscore) | score-based | 0.3577 | - | - | - |
| RBC (tuned w,phi) | rank-based | 0.3576 | (0.2, 0.99) | 0.3639 | 0.62 |
| CombSUM (sigmoid) | score-based | 0.3574 | - | - | - |
| CC (power gamma) | score-based | 0.3570 | (0.2, 0.25) | 0.3627 | 0.57 |
| Borda | rank-based | 0.3570 | - | - | - |
| RRF (tuned w,k) | rank-based | 0.3569 | (0.2, 100) | 0.3660 | 0.91 |
| CombSUM (tmm) | score-based | 0.3568 | - | - | - |
| CC (raw, no norm) | score-based | 0.3563 | 0.05 | 0.3563 | 0.00 |
| CC (sigmoid) | score-based | 0.3560 | 0.25 | 0.3581 | 0.21 |
| ISR | rank-based | 0.3559 | - | - | - |
| ISR (tuned w) | rank-based | 0.3519 | 0.2 | 0.3559 | 0.41 |
| CombMAX (minmax) | score-based | 0.3493 | - | - | - |
| Dense only | baseline | 0.3430 | - | - | - |
| CombMIN (minmax) | score-based | 0.3429 | - | - | - |
| CombSUM (raw, no norm) | score-based | 0.3414 | - | - | - |
| CombANZ (minmax) | score-based | 0.3308 | - | - | - |
| BM25 only | baseline | 0.3177 | - | - | - |

## SciDocs (out-of-domain (params from scifact))

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| Dense only | baseline | 0.2052 | - | - | - |
| CC (raw, no norm) | score-based | 0.2052 | 0.0 | 0.2052 | 0.00 |
| CC (zscore) | score-based | 0.2052 | 0.35 | 0.2078 | 0.26 |
| CC (log) | score-based | 0.2049 | 0.4 | 0.2078 | 0.28 |
| Learned (logistic) | learned | 0.2045 | - | - | - |
| CC (minmax) | score-based | 0.2043 | 0.4 | 0.2075 | 0.32 |
| CC (power gamma) | score-based | 0.2043 | (0.4, 1.0) | 0.2077 | 0.34 |
| CC+RR (score-rank) | score+rank | 0.2043 | (0.4, 1.0) | 0.2077 | 0.34 |
| CC (sigmoid) | score-based | 0.2036 | 0.3 | 0.2068 | 0.32 |
| RRF (tuned w,k) | rank-based | 0.2035 | (0.4, 10) | 0.2071 | 0.35 |
| ISR (tuned w) | rank-based | 0.2035 | 0.2 | 0.2036 | 0.01 |
| CC (sum) | score-based | 0.2034 | 0.05 | 0.2052 | 0.17 |
| CC (rank) | score-based | 0.2034 | 0.1 | 0.2052 | 0.18 |
| Borda (tuned w) | rank-based | 0.2034 | 0.1 | 0.2034 | 0.00 |
| RBC (tuned w,phi) | rank-based | 0.2025 | (0.4, 0.9) | 0.2061 | 0.36 |
| CC (max) | score-based | 0.2015 | 0.1 | 0.2066 | 0.50 |
| CC (tmm) | score-based | 0.2015 | 0.1 | 0.2066 | 0.50 |
| CombMNZ (tuned w) | score-based | 0.2012 | 0.3 | 0.2029 | 0.17 |
| CombSUM (minmax) | score-based | 0.1993 | - | - | - |
| CombMED (minmax) | score-based | 0.1993 | - | - | - |
| CombSUM (log) | score-based | 0.1991 | - | - | - |
| CombSUM (zscore) | score-based | 0.1987 | - | - | - |
| RBC (tuned phi) | rank-based | 0.1968 | 0.9 | 0.1968 | 0.00 |
| RRF (tuned k) | rank-based | 0.1963 | 2 | 0.1967 | 0.04 |
| CombMNZ (minmax) | score-based | 0.1956 | - | - | - |
| Learned (GBDT) | learned | 0.1953 | - | - | - |
| CombSUM (sigmoid) | score-based | 0.1942 | - | - | - |
| ISR | rank-based | 0.1933 | - | - | - |
| RRF (k=60) | rank-based | 0.1911 | - | - | - |
| RBC (phi=0.98) | rank-based | 0.1910 | - | - | - |
| Borda | rank-based | 0.1900 | - | - | - |
| CombMAX (minmax) | score-based | 0.1883 | - | - | - |
| CombMIN (minmax) | score-based | 0.1854 | - | - | - |
| CombANZ (minmax) | score-based | 0.1832 | - | - | - |
| CombSUM (tmm) | score-based | 0.1783 | - | - | - |
| CombSUM (raw, no norm) | score-based | 0.1594 | - | - | - |
| BM25 only | baseline | 0.1505 | - | - | - |

## BRIGHT Pony (out-of-domain (params from scifact))

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| RRF (k=60) | rank-based | 0.0883 | - | - | - |
| CombMIN (minmax) | score-based | 0.0856 | - | - | - |
| Borda | rank-based | 0.0840 | - | - | - |
| CombSUM (tmm) | score-based | 0.0807 | - | - | - |
| CombMNZ (minmax) | score-based | 0.0798 | - | - | - |
| RBC (phi=0.98) | rank-based | 0.0795 | - | - | - |
| CC (max) | score-based | 0.0794 | 0.1 | 0.0819 | 0.25 |
| CC (tmm) | score-based | 0.0794 | 0.1 | 0.0819 | 0.25 |
| CombSUM (sigmoid) | score-based | 0.0772 | - | - | - |
| CC (sum) | score-based | 0.0763 | 0.05 | 0.0820 | 0.57 |
| CC (sigmoid) | score-based | 0.0750 | 0.3 | 0.0781 | 0.31 |
| CombMNZ (tuned w) | score-based | 0.0748 | 0.3 | 0.0819 | 0.71 |
| CombSUM (zscore) | score-based | 0.0724 | - | - | - |
| CC (zscore) | score-based | 0.0704 | 0.35 | 0.0724 | 0.20 |
| CombSUM (log) | score-based | 0.0681 | - | - | - |
| CC (rank) | score-based | 0.0675 | 0.1 | 0.0840 | 1.64 |
| Borda (tuned w) | rank-based | 0.0675 | 0.1 | 0.0840 | 1.64 |
| Learned (GBDT) | learned | 0.0664 | - | - | - |
| Learned (logistic) | learned | 0.0647 | - | - | - |
| CombSUM (minmax) | score-based | 0.0640 | - | - | - |
| CombMED (minmax) | score-based | 0.0640 | - | - | - |
| CC (log) | score-based | 0.0632 | 0.4 | 0.0681 | 0.49 |
| RRF (tuned w,k) | rank-based | 0.0629 | (0.4, 10) | 0.0906 | 2.77 |
| CC (minmax) | score-based | 0.0615 | 0.4 | 0.0652 | 0.37 |
| CC (power gamma) | score-based | 0.0615 | (0.4, 1.0) | 0.0845 | 2.29 |
| CC+RR (score-rank) | score+rank | 0.0615 | (0.4, 1.0) | 0.0883 | 2.68 |
| RBC (tuned w,phi) | rank-based | 0.0585 | (0.4, 0.9) | 0.0897 | 3.13 |
| RBC (tuned phi) | rank-based | 0.0584 | 0.9 | 0.0897 | 3.14 |
| RRF (tuned k) | rank-based | 0.0571 | 2 | 0.0893 | 3.21 |
| ISR (tuned w) | rank-based | 0.0556 | 0.2 | 0.0565 | 0.09 |
| ISR | rank-based | 0.0547 | - | - | - |
| Dense only | baseline | 0.0538 | - | - | - |
| CC (raw, no norm) | score-based | 0.0538 | 0.0 | 0.0786 | 2.48 |
| CombSUM (raw, no norm) | score-based | 0.0513 | - | - | - |
| BM25 only | baseline | 0.0497 | - | - | - |
| CombMAX (minmax) | score-based | 0.0479 | - | - | - |
| CombANZ (minmax) | score-based | 0.0435 | - | - | - |

## BRIGHT TheoremQA-T (out-of-domain (params from scifact))

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| CC (zscore) | score-based | 0.0504 | 0.35 | 0.0543 | 0.40 |
| CC (rank) | score-based | 0.0502 | 0.1 | 0.0502 | 0.00 |
| Borda (tuned w) | rank-based | 0.0502 | 0.1 | 0.0502 | 0.00 |
| CC (sigmoid) | score-based | 0.0498 | 0.3 | 0.0521 | 0.23 |
| CC (log) | score-based | 0.0490 | 0.4 | 0.0565 | 0.75 |
| Learned (GBDT) | learned | 0.0489 | - | - | - |
| CC (minmax) | score-based | 0.0489 | 0.4 | 0.0548 | 0.59 |
| CC (power gamma) | score-based | 0.0489 | (0.4, 1.0) | 0.0551 | 0.63 |
| CC+RR (score-rank) | score+rank | 0.0489 | (0.4, 1.0) | 0.0545 | 0.56 |
| Learned (logistic) | learned | 0.0486 | - | - | - |
| Dense only | baseline | 0.0480 | - | - | - |
| CC (raw, no norm) | score-based | 0.0480 | 0.0 | 0.0480 | 0.00 |
| CC (max) | score-based | 0.0468 | 0.1 | 0.0511 | 0.43 |
| CC (tmm) | score-based | 0.0468 | 0.1 | 0.0511 | 0.43 |
| CombMNZ (tuned w) | score-based | 0.0451 | 0.3 | 0.0487 | 0.36 |
| CC (sum) | score-based | 0.0449 | 0.05 | 0.0480 | 0.32 |
| ISR (tuned w) | rank-based | 0.0415 | 0.2 | 0.0470 | 0.54 |
| RRF (tuned w,k) | rank-based | 0.0415 | (0.4, 10) | 0.0486 | 0.71 |
| Borda | rank-based | 0.0403 | - | - | - |
| RRF (k=60) | rank-based | 0.0398 | - | - | - |
| CombANZ (minmax) | score-based | 0.0397 | - | - | - |
| RBC (tuned w,phi) | rank-based | 0.0397 | (0.4, 0.9) | 0.0485 | 0.88 |
| CombSUM (zscore) | score-based | 0.0393 | - | - | - |
| RBC (phi=0.98) | rank-based | 0.0380 | - | - | - |
| CombSUM (sigmoid) | score-based | 0.0380 | - | - | - |
| CombSUM (minmax) | score-based | 0.0377 | - | - | - |
| CombMED (minmax) | score-based | 0.0377 | - | - | - |
| CombMNZ (minmax) | score-based | 0.0366 | - | - | - |
| ISR | rank-based | 0.0365 | - | - | - |
| CombMAX (minmax) | score-based | 0.0351 | - | - | - |
| CombSUM (tmm) | score-based | 0.0341 | - | - | - |
| CombMIN (minmax) | score-based | 0.0335 | - | - | - |
| RRF (tuned k) | rank-based | 0.0333 | 2 | 0.0398 | 0.65 |
| CombSUM (log) | score-based | 0.0332 | - | - | - |
| RBC (tuned phi) | rank-based | 0.0330 | 0.9 | 0.0394 | 0.64 |
| BM25 only | baseline | 0.0167 | - | - | - |
| CombSUM (raw, no norm) | score-based | 0.0167 | - | - | - |

## BRIGHT Economics (out-of-domain (params from scifact))

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| CombMNZ (minmax) | score-based | 0.1769 | - | - | - |
| CombSUM (minmax) | score-based | 0.1762 | - | - | - |
| CombMED (minmax) | score-based | 0.1762 | - | - | - |
| CombMNZ (tuned w) | score-based | 0.1761 | 0.3 | 0.1781 | 0.19 |
| Learned (logistic) | learned | 0.1761 | - | - | - |
| CombSUM (zscore) | score-based | 0.1759 | - | - | - |
| Borda | rank-based | 0.1748 | - | - | - |
| CC (log) | score-based | 0.1746 | 0.4 | 0.1746 | 0.00 |
| RBC (phi=0.98) | rank-based | 0.1745 | - | - | - |
| RRF (k=60) | rank-based | 0.1743 | - | - | - |
| CC (zscore) | score-based | 0.1740 | 0.35 | 0.1784 | 0.44 |
| CC (minmax) | score-based | 0.1739 | 0.4 | 0.1762 | 0.22 |
| CC (power gamma) | score-based | 0.1739 | (0.4, 1.0) | 0.1834 | 0.95 |
| CC+RR (score-rank) | score+rank | 0.1739 | (0.4, 1.0) | 0.1781 | 0.41 |
| CC (sum) | score-based | 0.1732 | 0.05 | 0.1825 | 0.94 |
| CC (sigmoid) | score-based | 0.1726 | 0.3 | 0.1758 | 0.32 |
| Learned (GBDT) | learned | 0.1715 | - | - | - |
| CombSUM (log) | score-based | 0.1714 | - | - | - |
| RRF (tuned k) | rank-based | 0.1707 | 2 | 0.1757 | 0.51 |
| CombSUM (sigmoid) | score-based | 0.1700 | - | - | - |
| RRF (tuned w,k) | rank-based | 0.1700 | (0.4, 10) | 0.1815 | 1.14 |
| CC (max) | score-based | 0.1698 | 0.1 | 0.1799 | 1.00 |
| CC (tmm) | score-based | 0.1698 | 0.1 | 0.1799 | 1.00 |
| CombSUM (tmm) | score-based | 0.1677 | - | - | - |
| ISR | rank-based | 0.1676 | - | - | - |
| CombMIN (minmax) | score-based | 0.1670 | - | - | - |
| RBC (tuned phi) | rank-based | 0.1666 | 0.9 | 0.1745 | 0.79 |
| CC (rank) | score-based | 0.1651 | 0.1 | 0.1765 | 1.14 |
| Borda (tuned w) | rank-based | 0.1651 | 0.1 | 0.1759 | 1.08 |
| RBC (tuned w,phi) | rank-based | 0.1632 | (0.4, 0.9) | 0.1771 | 1.39 |
| CombSUM (raw, no norm) | score-based | 0.1563 | - | - | - |
| BM25 only | baseline | 0.1552 | - | - | - |
| ISR (tuned w) | rank-based | 0.1524 | 0.2 | 0.1676 | 1.52 |
| CombMAX (minmax) | score-based | 0.1505 | - | - | - |
| Dense only | baseline | 0.1434 | - | - | - |
| CC (raw, no norm) | score-based | 0.1434 | 0.0 | 0.1664 | 2.30 |
| CombANZ (minmax) | score-based | 0.1414 | - | - | - |

## BRIGHT Psychology (out-of-domain (params from scifact))

| Fusion function | Family | NDCG@10 | param | best on test | gave up |
|---|---|---|---|---|---|
| CC (sum) | score-based | 0.2086 | 0.05 | 0.2086 | 0.00 |
| CombMNZ (tuned w) | score-based | 0.2068 | 0.3 | 0.2068 | 0.00 |
| Learned (logistic) | learned | 0.2066 | - | - | - |
| CC (max) | score-based | 0.2026 | 0.1 | 0.2078 | 0.52 |
| CC (tmm) | score-based | 0.2026 | 0.1 | 0.2078 | 0.52 |
| CC (zscore) | score-based | 0.2024 | 0.35 | 0.2102 | 0.78 |
| CC (sigmoid) | score-based | 0.2019 | 0.3 | 0.2019 | 0.00 |
| CC (minmax) | score-based | 0.1969 | 0.4 | 0.2017 | 0.48 |
| CC (power gamma) | score-based | 0.1969 | (0.4, 1.0) | 0.2046 | 0.77 |
| CC+RR (score-rank) | score+rank | 0.1969 | (0.4, 1.0) | 0.2049 | 0.79 |
| CombSUM (zscore) | score-based | 0.1963 | - | - | - |
| CombSUM (tmm) | score-based | 0.1960 | - | - | - |
| CC (log) | score-based | 0.1955 | 0.4 | 0.1997 | 0.41 |
| CombMNZ (minmax) | score-based | 0.1947 | - | - | - |
| CombMIN (minmax) | score-based | 0.1942 | - | - | - |
| RRF (tuned w,k) | rank-based | 0.1916 | (0.4, 10) | 0.1993 | 0.77 |
| CombSUM (log) | score-based | 0.1911 | - | - | - |
| CombSUM (minmax) | score-based | 0.1908 | - | - | - |
| CombMED (minmax) | score-based | 0.1908 | - | - | - |
| RRF (k=60) | rank-based | 0.1902 | - | - | - |
| CombSUM (sigmoid) | score-based | 0.1898 | - | - | - |
| RBC (phi=0.98) | rank-based | 0.1853 | - | - | - |
| Borda | rank-based | 0.1807 | - | - | - |
| CC (rank) | score-based | 0.1800 | 0.1 | 0.1908 | 1.08 |
| Borda (tuned w) | rank-based | 0.1800 | 0.1 | 0.1883 | 0.83 |
| RBC (tuned w,phi) | rank-based | 0.1781 | (0.4, 0.9) | 0.1966 | 1.85 |
| ISR | rank-based | 0.1750 | - | - | - |
| ISR (tuned w) | rank-based | 0.1736 | 0.2 | 0.1750 | 0.15 |
| RBC (tuned phi) | rank-based | 0.1719 | 0.9 | 0.1864 | 1.45 |
| RRF (tuned k) | rank-based | 0.1711 | 2 | 0.1902 | 1.91 |
| Learned (GBDT) | learned | 0.1624 | - | - | - |
| CombMAX (minmax) | score-based | 0.1598 | - | - | - |
| Dense only | baseline | 0.1597 | - | - | - |
| CC (raw, no norm) | score-based | 0.1597 | 0.0 | 0.1951 | 3.54 |
| CombSUM (raw, no norm) | score-based | 0.1471 | - | - | - |
| BM25 only | baseline | 0.1438 | - | - | - |
| CombANZ (minmax) | score-based | 0.1394 | - | - | - |

