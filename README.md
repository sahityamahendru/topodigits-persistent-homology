
# TopoDigits: Persistent Homology for MNIST Shape Classification

TopoDigits is a math inspired machine learning project that uses Topological Data Analysis to classify handwritten MNIST digits based on their shape structure.

Instead of training directly on raw pixel values, this project converts digit images into point clouds, computes persistent homology, extracts topology based features, and trains classifiers to detect whether a digit is looped or non looped.

Current task:

Looped digits: 0, 6, 8, 9  
Non looped digits: 1, 2, 3, 4, 5, 7

The goal is not to beat deep neural networks on MNIST. The goal is to explore whether mathematical shape features, especially loop based topological features, can capture interpretable structure in handwritten digits.

## Project Demo

This project includes a Streamlit app. (app.py)


The app lets the user:

1. Select an MNIST digit by index
2. View the original digit image
3. Convert the digit into a point cloud
4. View the persistence diagram
5. See topology features such as H1 persistence
6. Get a simple looped vs non looped prediction

## Core Idea

A normal MNIST model works like this:

MNIST image
→ raw pixel values
→ machine learning model
→ digit prediction


TopoDigits works differently:


MNIST image
→ binary image
→ point cloud
→ persistent homology
→ topology features
→ machine learning classifier
→ looped or non looped prediction


The project asks a research style question:

Can the shape of a digit, represented through topological features, help us classify whether it contains a meaningful loop?

## Why Topology?

Topology studies shape properties such as connected components, holes, and loops.

In this project:

H0 = connected components
H1 = loops or holes


This matters because digits have different shape structures.

Examples:


0 usually has one strong loop
1 usually has no loop
6 usually has one loop
8 often has two loop regions
9 usually has one loop


Persistent homology does not only ask whether a loop exists. It asks how long that loop persists as the point cloud is gradually connected.

A loop that survives longer is considered more meaningful.

## Dataset

The project uses MNIST through OpenML using scikit learn.

MNIST contains:

70,000 handwritten digit images
Each image is 28 x 28 pixels
Each image has 784 pixel values


Dataset loading code:

```python
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X = mnist.data
y = mnist.target.astype(int)
```

If MNIST download fails on macOS due to SSL certificate issues, run:


Applications → Python 3.x → Install Certificates.command


Then restart the notebook.

## Project Structure


topodigits-persistent-homology/
  app.py

  notebooks/
    01_load_mnist.ipynb
    02_image_to_point_cloud.ipynb
    03_persistent_homology.ipynb
    04_extract_topology_features.ipynb
    05_train_topology_classifier.ipynb

  outputs/
    sample_digit.png
    point_cloud_digit_5.png
    persistence_diagram_digit_5.png
    persistence_diagram_digit_8.png
    topology_features_sample.csv
    topology_features_by_digit_summary.csv
    max_h1_persistence_by_digit.png
    total_h1_persistence_by_digit.png
    logistic_looped_confusion_matrix.png
    random_forest_looped_confusion_matrix.png
    looped_digit_model_comparison.csv

  README.md
  requirements.txt
  .gitignore


## Process Followed

### 1. Loaded MNIST

The first notebook loads MNIST and displays a sample digit.

The first image in MNIST was label 5.

The image is originally stored as 784 pixel values. It is reshaped into a 28 x 28 image for visualization.


784 pixel values → 28 x 28 image


### 2. Converted Image to Binary Image

The grayscale digit image was converted into a binary image using a brightness threshold.

Pixels above the threshold were treated as part of the digit stroke.

Pixels below the threshold were treated as background.


grayscale image → binary stroke image


### 3. Converted Binary Image to Point Cloud

The bright stroke pixels were converted into coordinate points.

Example:


bright pixel at row 5, column 16 → point (5, 16)


For the first digit 5, the point cloud contained 117 points.


digit image → 117 coordinate points


This step is important because persistent homology works on point clouds.

### 4. Computed Persistent Homology

#### H0 and H1 in Simple Terms

In Topological Data Analysis, *homology* is used to describe the shape of data. When an image is converted into a point cloud, homology helps us understand what kind of structure exists in that point cloud.

The two most important types used in this project are *H0* and *H1*.

#### H0: Connected Components

*H0 represents connected components.*

A connected component is a separate group of points.

At the beginning, when persistent homology starts, every point is separate. So if a digit point cloud has 117 points, it initially has 117 H0 components.

As the distance radius increases, nearby points begin to connect. Small groups merge into larger groups. Eventually, the points forming the digit stroke may become one large connected structure.

In simple terms:


H0 tells us how separate points or groups merge into connected shapes.

Example:

A digit stroke made of many pixels starts as many separate points.
As points connect, they form the shape of the digit.


For MNIST digits, H0 helps describe how the digit stroke becomes connected.


##### H1: Loops and Holes

*H1 represents loops or holes.*

A loop appears when points connect in such a way that they form an enclosed space.

This is especially important for digits because some digits naturally contain loops.

Examples:


0 usually has one loop
6 usually has one loop
8 often has two loop regions
9 usually has one loop
1 usually has no loop
7 usually has no loop


In simple terms:


H1 tells us whether the digit shape contains loop like structures or holes.


For this project, H1 is the most important topological feature because the goal is to classify digits as looped or non looped.

#### Persistent Homology

Persistent homology does not just count connected components or loops once. It tracks how these features appear and disappear as the point cloud is gradually connected.

Each topological feature has:


birth = when the feature appears
death = when the feature disappears
persistence = death - birth


A feature with low persistence appears and disappears quickly. It may be noise or a small temporary structure.

A feature with high persistence lasts longer. It is more likely to represent meaningful shape structure.

#### Why H1 Persistence Matters

In this project, *maximum H1 persistence* was especially useful.

It measures the strongest loop structure in a digit.

A digit like 0 usually has a strong loop, so it tends to have high maximum H1 persistence.

A digit like 1 usually has no strong loop, so it tends to have low maximum H1 persistence.

This makes H1 useful for distinguishing looped digits from non looped digits.

#### Risper Application for Homology

Persistent homology was computed using `ripser`.

For the digit 5:

H0 features: 117
H1 features: 61
Maximum H1 persistence: 0.414

Interpretation:

The digit 5 created many small temporary loop like structures, but no strong persistent loop.

Then the same process was tested on digit 8.

For digit 8:

H0 features: 123
H1 features: 72
Maximum H1 persistence: 2.0

Interpretation:

The digit 8 had a stronger loop structure than digit 5.

This confirmed that H1 persistence can capture meaningful loop information.

### 5. Extracted Topology Features

A feature extraction function was created to convert each MNIST image into topology based numerical features.

Extracted features included:


num_points
num_h0_features
num_h1_features
max_h1_persistence
mean_h1_persistence
total_h1_persistence
h1_features_per_point
total_h1_persistence_per_point
max_to_total_h1_ratio

A sample of 500 MNIST images was processed.

The output was saved as:

outputs/topology_features_sample.csv

### 6. Analyzed Topology Patterns by Digit

The average topology features were grouped by digit label.

The clearest feature was:

max_h1_persistence

This feature measures the strongest loop signal in a digit.

Average maximum H1 persistence showed a meaningful pattern:

0, 6, 8, 9 → higher loop persistence
1, 4, 7 → lower loop persistence

This matched the expected shape intuition.

A chart was created:

outputs/max_h1_persistence_by_digit.png


### 7. Critical Verification

The feature `total_h1_persistence` was checked carefully.

It was found to be highly correlated with `num_points`.

num_points vs total_h1_persistence correlation ≈ 0.967

This means total H1 persistence is strongly affected by stroke size and density.

So the project does not claim that total H1 persistence directly equals number of loops.

The better feature is:

max_h1_persistence

because it is less dependent on the number of stroke pixels and more directly captures the strongest loop structure.

### 8. Created Binary Classification Target

A new label was created:
1 = looped digit
0 = non looped digit


Looped digits:
0, 6, 8, 9


Non looped digits:
1, 2, 3, 4, 5, 7


This task directly matches the topology idea.

### 9. Trained Machine Learning Models

Two classifiers were trained using topology features only:

```text
Logistic Regression
Random Forest
```

Train test split:

Training set: 400 samples
Test set: 100 samples

Test labels:

Non looped: 62
Looped: 38

## Results

| Model               | Accuracy | Precision Looped | Recall Looped | F1 Looped |
| ------------------- | -------: | ---------------: | ------------: | --------: |
| Logistic Regression |     0.90 |             0.85 |          0.89 |      0.87 |
| Random Forest       |     0.88 |             0.78 |          0.95 |      0.86 |

## Result Interpretation

Logistic Regression gave the best balanced performance.


Accuracy: 90 percent
Looped F1 score: 0.87

Random Forest achieved higher recall for looped digits.


Looped recall: 0.95


This means Random Forest detected more actual looped digits, but it also produced more false positives.

The confusion matrices show the difference clearly.

Logistic Regression:


Correct non looped: 56
Non looped predicted as looped: 6
Looped predicted as non looped: 4
Correct looped: 34


Random Forest:


Correct non looped: 52
Non looped predicted as looped: 10
Looped predicted as non looped: 2
Correct looped: 36


Conclusion:


Logistic Regression is more balanced.
Random Forest is better if recall for looped digits is the priority.


## Current Status

The current version is complete as a first GitHub project.

It includes:

MNIST loading
Image visualization
Point cloud conversion
Persistent homology computation
Topology feature extraction
Feature analysis by digit
Looped vs non looped classifier
Model comparison
Streamlit frontend demo

This version focuses on binary loop detection, not full 10 digit classification.

## Limitations

This is an exploratory project.

Current limitations:

Only 500 MNIST samples were used for feature extraction
The current classifier predicts looped vs non looped, not all 10 digits
Persistent homology is computationally heavier than raw pixel based methods
The thresholding step affects point cloud quality
Total H1 persistence is influenced by stroke density and number of points
The Streamlit app currently demonstrates topology based loop interpretation, not a fully saved production model pipeline


## Future Improvements

Planned add ons:

Increase sample size to 1000 or 2000 images
Add full 10 digit classification
Compare topology only features against raw pixel baseline
Save and load a trained model using joblib
Add feature importance analysis
Improve H0 lifetime based features
Experiment with different thresholds
Add CNN baseline for comparison
Improve Streamlit app with trained model prediction
Deploy app online



## Main Learning Outcomes

This project helped demonstrate:

```text
How image data can be transformed into point clouds
How persistent homology detects connected components and loops
How topology features can be converted into ML features
How mathematical feature engineering can make ML more interpretable
Why feature verification and correlation checks are important
Why accuracy alone is not enough for model evaluation
```

## Final Summary

TopoDigits shows that persistent homology can extract meaningful shape information from handwritten digits.

The strongest result is that maximum H1 persistence helps distinguish looped digits from non looped digits.

The project is not a replacement for deep learning on MNIST. It is a research style exploration of interpretable mathematical features for machine learning.