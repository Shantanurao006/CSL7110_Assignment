# CSL7110 – Assignment 2  
Min-Hashing and Locality Sensitive Hashing  

## Overview

This assignment implements Min-Hashing and Locality Sensitive Hashing (LSH) for document similarity detection and large-scale user similarity computation using the MovieLens 100K dataset.

The implementation covers:

- Construction of character and word k-grams
- Exact Jaccard similarity computation
- MinHash approximation
- LSH using S-curve probability
- MinHash and LSH experiments on MovieLens dataset
- False positive and false negative analysis

---

## Part 1 – k-Grams and Exact Jaccard

For documents D1, D2, D3, and D4:

- Character 2-grams
- Character 3-grams
- Word 2-grams

Exact Jaccard similarity is computed for all 6 document pairs (3 × 6 = 18 values).

---

## Part 2 – MinHash (Documents)

Using character 3-grams, MinHash signatures were generated with:

- t = 20
- t = 60
- t = 150
- t = 300
- t = 600

Approximate Jaccard similarity between D1 and D2 was reported for each t.

Observations include convergence behavior and trade-off between accuracy and computation time.

---

## Part 3 – LSH (Documents)

Using:
- t = 160 hash functions
- r = 8 rows per band
- b = 20 bands
- Threshold τ = 0.7

The S-curve formula was used to estimate probability of each document pair being identified as a candidate pair.

---

## Part 4 – MinHash on MovieLens Dataset

Dataset: MovieLens 100K  
- 943 users  
- 1682 movies  

Steps:
1. Compute exact Jaccard similarity between all user pairs.
2. Identify pairs with similarity ≥ 0.5.
3. Generate MinHash signatures using:
   - 50 hash functions
   - 100 hash functions
   - 200 hash functions
4. Compute false positives and false negatives.
5. Report averages over 5 runs.

---

## Part 5 – LSH on MovieLens Dataset

LSH configurations tested:

- (r = 5, b = 10) for 50 hashes
- (r = 5, b = 20) for 100 hashes
- (r = 5, b = 40) for 200 hashes
- (r = 10, b = 20) for 200 hashes

Thresholds tested:
- 0.6
- 0.8

False positives and false negatives are averaged over 5 runs.

---

## Folder Structure
