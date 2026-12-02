
# Iris Classifier Visualization

A machine learning visualization project based on the Iris dataset, using Logistic Regression and Random Forest to explore classification regions, prediction probabilities, and decision boundaries.

## Project Overview

This project implements and visualizes two classifiers on the Iris dataset:

- Logistic Regression
- Random Forest

The project focuses on understanding how trained classifiers make predictions through 2D and 3D visualizations.

## Visual Results

### 1. Model Comparison

Comparison of the prediction regions of Logistic Regression and Random Forest.

![Model Comparison](outputs/B_model_comparison.png)

### 2. Logistic Regression Probability Map

A probability contour visualization showing the model's prediction confidence across the feature space.

![Logistic Regression Probability](outputs/logistic_probability_contours.png)

### 3. Random Forest Probability Map

A probability visualization illustrating how the Random Forest classifier distributes its predictions.

![Random Forest Probability](outputs/random_forest_probability_contours.png)

### 4. 3D Decision Boundary

A 3D visualization of the decision boundary between Versicolor and Virginica.

![3D Decision Boundary](outputs/boundary_3d.png)

### 5. 3D Probability Distribution

A visualization of how the predicted probability changes throughout the three-dimensional feature space.

![3D Probability Distribution](outputs/probability_3d.png)

### 6. Extension: 3D Probability Field and 2D Slice

An extended visualization combining a 3D probability field with a 2D slice to provide another perspective on the classifier's behavior.

![Extension Visualization](outputs/extension_probability_3d_slice.png)

## Dataset and Methodology

The project uses the Iris dataset provided by scikit-learn.

For the 2D classifier comparison:

- Two features are used: petal length and petal width.
- The dataset is divided into training and validation sets using a stratified 70/30 split.
- The training set contains 105 samples, while the validation set contains 45 samples.
- StandardScaler is fitted only on the training data.

For the 3D visualizations:

- The three features are sepal width, petal length, and petal width.
- Only Versicolor and Virginica samples are used.
- The binary Logistic Regression model is fitted using all 100 non-Setosa samples.
- The original feature units are retained without standardization.

## Project Structure

```text
iris-classifier-visualization/
├── main.py
├── tasks.py
├── README.md
├── requirements.txt
└── outputs/
    ├── B_model_comparison.png
    ├── logistic_probability_contours.png
    ├── random_forest_probability_contours.png
    ├── boundary_3d.png
    ├── probability_3d.png
    └── extension_probability_3d_slice.png
```

## Installation

Clone the repository:

```bash
git clone https://github.com/yunchaoJing/iris-classifier-visualization.git
cd iris-classifier-visualization
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Execute the main program:

```bash
python main.py
```

The program trains the classifiers and generates the visualization results in the `outputs/` directory.

## Technologies

- Python
- NumPy
- Matplotlib
- scikit-learn

## Author

Iris Classifier Visualization — Python Programming Project 2.
