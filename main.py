# ============================================
# PCA + ANN FACE RECOGNITION SYSTEM
# ============================================

# Required Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# ============================================
# IMAGE SIZE
# ============================================

IMG_SIZE = (100, 100)

# ============================================
# DATASET PATH
# ============================================

dataset_path = "dataset/faces"

# ============================================
# LOAD DATASET
# ============================================

images = []
labels = []

label_map = {}
current_label = 0

print("Loading dataset...\n")

# Loop through each person's folder
for person_name in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person_name)

    # Check folder
    if os.path.isdir(person_path):

        label_map[current_label] = person_name

        # Read all images inside folder
        for image_name in os.listdir(person_path):

            image_path = os.path.join(person_path, image_name)

            # Read image in grayscale
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            # Check image loaded properly
            if img is not None:

                # Resize image
                img = cv2.resize(img, IMG_SIZE)

                # Histogram Equalization
                img = cv2.equalizeHist(img)

                # Convert image into vector
                img_vector = img.flatten()

                images.append(img_vector)

                labels.append(current_label)

        current_label += 1

# ============================================
# CHECK IMAGES LOADED
# ============================================

if len(images) == 0:

    print("No images loaded.")
    print("Check dataset path.")
    exit()

# Convert into numpy arrays
X = np.array(images).T
y = np.array(labels)

print("Total images loaded:", len(images))
print("Face database shape:", X.shape)

# ============================================
# STEP 2: MEAN FACE
# ============================================

mean_face = np.mean(X, axis=1).reshape(-1, 1)
mean_face_img = mean_face.reshape(100, 100)

plt.figure(figsize=(5, 5))
plt.imshow(mean_face_img, cmap='gray')
plt.title("Mean Face")
plt.axis("off")
plt.show()


# ============================================
# STEP 3: MEAN NORMALIZATION
# ============================================

A = X - mean_face

# ============================================
# STEP 4: SURROGATE COVARIANCE MATRIX
# ============================================

C = np.dot(A.T, A)

print("Covariance shape:", C.shape)

# ============================================
# STEP 5: EIGEN DECOMPOSITION
# ============================================

eigenvalues, eigenvectors = np.linalg.eigh(C)

# Sort eigenvalues descending
idx = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# ============================================
# FUNCTION TO TRAIN AND TEST FOR EACH k
# ============================================

def evaluate_for_k(k):

    # ========================================
    # STEP 6: SELECT TOP-k EIGENVECTORS
    # ========================================

    Vk = eigenvectors[:, :k]

    # ========================================
    # STEP 7: GENERATE EIGENFACES
    # ========================================

    eigenfaces = np.dot(A, Vk)

    # Normalize eigenfaces
    eigenfaces = eigenfaces / np.linalg.norm(
        eigenfaces,
        axis=0
    )


    # ========================================
    # STEP 8: GENERATE FACE SIGNATURES
    # ========================================

    signatures = np.dot(eigenfaces.T, A)

    signatures = signatures.T

    # ========================================
    # NORMALIZE FEATURES
    # ========================================

    scaler = StandardScaler()

    signatures = scaler.fit_transform(signatures)

    # ========================================
    # TRAIN TEST SPLIT
    # ========================================

    X_train, X_test, y_train, y_test = train_test_split(
        signatures,
        y,
        test_size=0.4,
        random_state=42,
        stratify=y
    )

    # ========================================
    # STEP 9: ANN TRAINING
    # ========================================

    ann = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        max_iter=2000,
        random_state=42
    )

    ann.fit(X_train, y_train)

    # ========================================
    # TESTING
    # ========================================

    predictions = ann.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"k={k}, Accuracy={accuracy:.4f}")

    return accuracy, ann, eigenfaces, scaler

# ============================================
# ============================================
# TEST DIFFERENT k VALUES
# ============================================

k_values = [10, 20, 40, 60, 80, 100, 120, 150]

accuracies = []

best_accuracy = 0
best_k = 0

best_ann = None
best_eigenfaces = None
best_scaler = None

for k in k_values:

    accuracy, ann, eigenfaces, scaler = evaluate_for_k(k)

    accuracies.append(accuracy)

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_k = k

        best_ann = ann
        best_eigenfaces = eigenfaces
        best_scaler = scaler

print("\nBest k:", best_k)
print("Best Accuracy:", best_accuracy)


# ============================================
# DISPLAY BEST EIGENFACES
# ============================================

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.ravel()):

    ax.imshow(
        best_eigenfaces[:, i].reshape(100, 100),
        cmap='gray'
    )

    ax.set_title(f"Eigenface {i + 1}")
    ax.axis("off")

plt.tight_layout()

plt.savefig("eigenfaces.png")

plt.show()


# ============================================
# PLOT ACCURACY VS k
# ============================================

plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    accuracies,
    marker='o',
    linewidth=2
)

plt.xlabel("k value")
plt.ylabel("Accuracy")
plt.title("Accuracy vs k value")

plt.grid(True)
plt.tight_layout()

plt.savefig("accuracy_vs_k.png")

plt.show()


# ============================================
# IMPOSTER DETECTION
# ============================================

print("\n===================================")
print("IMPOSTER DETECTION")
print("===================================\n")

imposter_path = "imposters"

threshold = 0.8

if os.path.exists(imposter_path):

    for image_name in os.listdir(imposter_path):

        path = os.path.join(imposter_path, image_name)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is not None:

            img = cv2.resize(img, IMG_SIZE)

            img = cv2.equalizeHist(img)

            img_vector = img.flatten().reshape(-1, 1)

            test_face = img_vector - mean_face

            omega = np.dot(
                best_eigenfaces.T,
                test_face
            )

            omega = omega.reshape(1, -1)

            omega = best_scaler.transform(omega)

            probabilities = best_ann.predict_proba(omega)

            max_prob = np.max(probabilities)

            if max_prob < threshold:

                print(
                    image_name,
                    " -> Not Enrolled Person"
                )

            else:

                pred = best_ann.predict(omega)

                print(
                    image_name,
                    " -> Recognized as:",
                    label_map[pred[0]]
                )

else:

    print("Imposter folder not found.")

print("Threshold used:", threshold)
print("\nProgram Finished Successfully.")
