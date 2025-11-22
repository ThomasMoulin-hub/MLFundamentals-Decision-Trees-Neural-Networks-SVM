# Machine Learning Labs - Telecom Paris

This repository contains three comprehensive Jupyter notebooks covering fundamental machine learning algorithms and techniques. Each notebook includes theoretical background, implementation from scratch, and practical applications.

## 📚 Contents

1. [Decision Trees and Ensemble Methods](#1-decision-trees-and-ensemble-methods)
2. [Neural Networks for MNIST Classification](#2-neural-networks-for-mnist-classification)
3. [Support Vector Machines (SVM)](#3-support-vector-machines-svm)

---

## 1. Decision Trees and Ensemble Methods

**Notebook:** `TP_DecisionTree_Ensemble_Thomas_Moulin.ipynb`

### Overview
This notebook explores decision trees and ensemble learning methods, with a focus on implementing algorithms from scratch to understand their inner workings.

### Topics Covered

#### Part 1: Stumps (Decision Trees of Depth 1)
- **Custom Implementation**: Build a stump classifier from scratch for 2D binary classification
- **Key Features**:
  - Handles both weighted and unweighted samples
  - Efficient incremental evaluation of partitions (O(ndc) complexity)
  - Gini impurity index for split quality evaluation
  - Support for weighted Gini index computation
  
- **Implementation Details**:
  - `fit()` method: Finds optimal split across features
  - `gini_impurity()` method: Computes weighted Gini index
  - `predict()` method: Classifies new observations

#### Part 2: AdaBoost (Adaptive Boosting)
- **Custom Implementation**: Ensemble learning through boosting
- **Key Components**:
  - Error computation with sample weights
  - Alpha coefficient calculation for weak learner importance
  - Iterative weight updates based on classification errors
  - Ensemble prediction combining multiple weak learners

- **Experiments**:
  - Training on 3 synthetic datasets (linearly separable, moons, circles)
  - Visualization of decision boundaries at each iteration
  - Loss evolution over 20 iterations
  - Comparison with scikit-learn's implementation

### Datasets
Three synthetic binary classification datasets:
1. **Linearly Separable**: Simple 2D classification problem
2. **Make Moons**: Non-linear crescent-shaped data
3. **Make Circles**: Concentric circles classification

### Key Learnings
- Understanding the mechanics of decision tree splitting
- Importance of sample weighting in boosting algorithms
- How weak learners combine to form strong classifiers
- Visualization of ensemble learning progression

---

## 2. Neural Networks for MNIST Classification

**Notebook:** `TP_NN_Student_Thomas_Moulin.ipynb`

### Overview
This notebook provides hands-on experience with neural networks, implementing both a simple classifier from scratch using NumPy and autoencoders using Keras/TensorFlow.

### Topics Covered

#### Part 1: MNIST Classification with NumPy
- **Dataset**: MNIST handwritten digits (60,000 training, 10,000 test images)
- **From-Scratch Implementation**:
  - Linear classification model (784 input → 10 output)
  - Forward propagation
  - Softmax activation with numerical stability (overflow prevention)
  - Gradient computation using Maximum Likelihood Estimation (MLE)
  - Weight updates with L2 regularization
  - Accuracy computation

- **Training Process**:
  - One epoch training (each sample seen once)
  - Learning rate: 0.01
  - L2 regularization with weight decay: 0.0001
  - Performance monitoring at regular intervals

- **Results**: ~83% test accuracy with simple linear classifier

#### Part 2: Autoencoders with Keras
- **Linear Autoencoder**:
  - 2-dimensional latent space
  - Comparison with Principal Component Analysis (PCA)
  - Visualization of learned components
  - Image reconstruction quality assessment

- **High-Capacity Autoencoder**:
  - 50-dimensional latent space
  - Improved reconstruction quality
  - Analysis of latent space capacity

- **Denoising Autoencoder (Bonus)**:
  - Multi-layer architecture with non-linear activations (ReLU)
  - Training to remove random noise from images
  - Practical application of dimensionality reduction

### Key Concepts
- **One-hot encoding** for multi-class classification
- **Softmax function** for probability distribution output
- **Backpropagation** and gradient descent
- **Regularization** techniques (L2)
- **Autoencoders** for unsupervised learning
- **Dimensionality reduction** and feature learning

### Technical Details
- Image preprocessing: normalization (zero mean, unit variance)
- Numerical stability techniques (softmax overflow prevention)
- Comparison of from-scratch vs. framework implementations

---

## 3. Support Vector Machines (SVM)

**Notebook:** `TP_SVM_Thomas_Moulin.ipynb`

### Overview
Comprehensive study of Support Vector Machines, covering both linear and non-linear cases with kernel methods.

### Topics Covered

#### Preliminary Questions
- Theoretical foundations of SVM
- Understanding the optimization problem
- Geometric interpretation of margins

#### Linear SVM
- **Binary Classification**: Separating hyperplanes
- **Soft Margin SVM**: Handling non-separable data with slack variables
- **Regularization Parameter C**: 
  - Effect on margin and misclassification trade-off
  - Hyperparameter tuning

#### Non-Linear SVM
- **Kernel Methods**:
  - Polynomial kernels
  - Radial Basis Function (RBF/Gaussian) kernels
  - Sigmoid kernels
  
- **Kernel Parameters**:
  - Degree for polynomial kernels
  - Gamma (γ) for RBF kernels
  - Impact on decision boundaries

#### Model Selection and Validation
- **Learning Curves**: 
  - Training vs. validation performance
  - Understanding overfitting and underfitting
  - Sample size impact on performance

- **Error vs. Complexity**:
  - Model complexity analysis
  - Bias-variance trade-off
  - Cross-validation strategies

#### Bonus: Face Classification
- Real-world application to face recognition
- High-dimensional data challenges
- Performance evaluation on image data

### Key Learnings
- **Dual Problem**: Understanding the dual formulation of SVM
- **Support Vectors**: Role of support vectors in defining decision boundaries
- **Kernel Trick**: Mapping to high-dimensional spaces without explicit computation
- **Hyperparameter Tuning**: Grid search and cross-validation
- **Model Evaluation**: Learning curves, complexity analysis

### Datasets
- Synthetic datasets for visualization
- Face classification dataset (bonus section)
- Various difficulty levels to test algorithm robustness

---

## 🛠️ Installation and Setup

### Prerequisites
- Python 3.7+
- Jupyter Notebook or JupyterLab

### Required Libraries

```bash
pip install numpy matplotlib scikit-learn pandas tensorflow keras
```

Or install from requirements file:

```bash
pip install -r requirements.txt
```

### Requirements.txt
```
numpy>=1.19.0
matplotlib>=3.3.0
scikit-learn>=0.24.0
pandas>=1.1.0
tensorflow>=2.4.0
keras>=2.4.0
```

---

## 🚀 Running the Notebooks

1. **Clone or download** this repository

2. **Navigate** to the directory:
   ```bash
   cd "TELECOM PARIS/[2] - 2A/SD-TSIA"
   ```

3. **Launch Jupyter**:
   ```bash
   jupyter notebook
   ```

4. **Open** any of the three notebooks:
   - `TP_DecisionTree_Ensemble_Thomas_Moulin.ipynb`
   - `TP_NN_Student_Thomas_Moulin.ipynb`
   - `TP_SVM_Thomas_Moulin.ipynb`

5. **Run cells sequentially** (Shift + Enter) or use "Run All" from the menu

---

## 📊 Key Visualizations

Each notebook includes rich visualizations:

- **Decision Trees**: Decision boundary evolution, loss curves
- **Neural Networks**: Digit images, reconstructed images, learned filters, PCA components
- **SVM**: Support vectors, decision boundaries, kernel effects, learning curves

---

## 🎓 Learning Objectives

By completing these notebooks, you will:

1. ✅ Understand fundamental ML algorithms at a deep level
2. ✅ Implement algorithms from scratch (no black boxes)
3. ✅ Learn to use industry-standard libraries (scikit-learn, TensorFlow, Keras)
4. ✅ Master hyperparameter tuning and model selection
5. ✅ Develop intuition through visualization
6. ✅ Apply theory to practical problems
7. ✅ Compare custom implementations with optimized libraries

---

## 📝 Notes

- **Custom Implementations**: The from-scratch implementations prioritize clarity over efficiency to facilitate learning
- **Comparison**: Each notebook compares custom code with scikit-learn to validate correctness
- **Incremental Learning**: Notebooks build complexity gradually from basic to advanced concepts
- **Practical Focus**: Emphasis on real datasets and practical considerations

---

## 👨‍💻 Author

**Thomas Moulin**  
Telecom Paris - 2nd Year  
SD-TSIA Program

---

*Last Updated: November 2024*

