from persim import plot_diagrams
from ripser import ripser
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
import os
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


st.set_page_config(
    page_title="TopoDigits",
    page_icon="🔢",
    layout="wide"
)

st.title("TopoDigits: Topological Shape Classifier for MNIST")
st.write(
    "This demo converts a handwritten digit into a point cloud, computes persistent homology, "
    "and uses loop strength to identify whether the digit is looped or non looped."
)


@st.cache_data
def load_mnist():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data
    y = mnist.target.astype(int)
    return X, y


def extract_topology_features(flat_image, threshold=100):
    image = flat_image.reshape(28, 28)
    binary_image = image > threshold
    points = np.argwhere(binary_image)

    if len(points) < 3:
        return image, binary_image, points, None, {
            "num_points": len(points),
            "num_h1_features": 0,
            "max_h1_persistence": 0,
            "mean_h1_persistence": 0,
            "total_h1_persistence": 0
        }

    diagrams = ripser(points, maxdim=1)["dgms"]
    h1 = diagrams[1]

    h1_lifetimes = h1[:, 1] - h1[:, 0]
    finite_h1_lifetimes = h1_lifetimes[np.isfinite(h1_lifetimes)]

    num_h1_features = len(finite_h1_lifetimes)
    max_h1_persistence = np.max(
        finite_h1_lifetimes) if num_h1_features > 0 else 0
    mean_h1_persistence = np.mean(
        finite_h1_lifetimes) if num_h1_features > 0 else 0
    total_h1_persistence = np.sum(
        finite_h1_lifetimes) if num_h1_features > 0 else 0

    features = {
        "num_points": len(points),
        "num_h1_features": num_h1_features,
        "max_h1_persistence": max_h1_persistence,
        "mean_h1_persistence": mean_h1_persistence,
        "total_h1_persistence": total_h1_persistence
    }

    return image, binary_image, points, diagrams, features


X, y = load_mnist()

st.sidebar.header("Choose a digit example")
index = st.sidebar.slider("MNIST image index", 0, 999, 0)
threshold = st.sidebar.slider("Pixel threshold", 50, 200, 100)

image, binary_image, points, diagrams, features = extract_topology_features(
    X[index],
    threshold=threshold
)

actual_label = y[index]

st.subheader(f"Selected MNIST Label: {actual_label}")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("Original Digit")
    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray")
    ax.axis("off")
    st.pyplot(fig)

with col2:
    st.write("Point Cloud")
    fig, ax = plt.subplots()
    ax.scatter(points[:, 1], points[:, 0], s=10)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    st.pyplot(fig)

with col3:
    st.write("Persistence Diagram")
    fig, ax = plt.subplots()
    if diagrams is not None:
        plot_diagrams(diagrams, ax=ax, show=False)
    ax.set_title("Persistence Diagram")
    st.pyplot(fig)

st.subheader("Topology Features")

st.table({
    "Feature": list(features.keys()),
    "Value": [round(float(v), 4) for v in features.values()]
})

max_h1 = features["max_h1_persistence"]

if max_h1 >= 2.0:
    prediction = "Looped"
else:
    prediction = "Non looped"

st.subheader("Rule Based Topology Prediction")
st.write(f"Prediction: *{prediction}*")
st.write(f"Maximum H1 persistence: `{max_h1:.4f}`")

st.info(
    "This demo uses a simple rule based interpretation of loop strength. "
    "The notebook version trains Logistic Regression and Random Forest classifiers "
    "on topology features for a stronger ML version."
)
