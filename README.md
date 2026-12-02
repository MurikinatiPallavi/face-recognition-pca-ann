# Face Recognition System using PCA and ANN

A face recognition system that uses Principal Component Analysis (PCA) for feature extraction and an Artificial Neural Network (MLP classifier) for classification. Built during a 2-month online summer internship through iStudio (April – June 2026).

## How it works
1. **Dataset:** 450 face images, split 60% training and 40% testing.
2. **PCA (eigenfaces):** PCA is implemented manually using the mean-face and surrogate-covariance method described by Turk and Pentland.
3. **Classification:** The projected features are classified with a Multi-Layer Perceptron (`MLPClassifier`).
4. **Imposter test:** The system is also tested on unenrolled faces to check whether it rejects them.

## Results
| Principal components (k) | Accuracy |
|---|---|
| 80 (best) | 71.67% |

![Accuracy vs number of components](accuracy_vs_k.png)
![Eigenfaces](eigenfaces.png)

## Tech stack
Python, NumPy, scikit-learn (MLPClassifier)

## Reference
M. Turk and A. Pentland, "Eigenfaces for Recognition", Journal of Cognitive Neuroscience, 1991.

## Author
Murikinati Pallavi, B.Tech CSE, Sri Padmavathi Mahila Vishvavidyalayam
[LinkedIn](https://www.linkedin.com/in/murikinatipallavi)
