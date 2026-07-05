# Face Clustering System

A computer vision project that automatically detects faces from a collection of unorganized images, extracts facial embeddings using FaceNet, and groups images of the same individual into identity clusters.

The system works under varying lighting conditions, face angles, and facial expressions without requiring prior knowledge of the number of people present.

---

## Features

- Detects multiple faces using MTCNN.
- Extracts 512-dimensional face embeddings using FaceNet (InceptionResnetV1).
- Automatically clusters faces based on cosine similarity.
- Supports unknown number of identities.
- Generates confidence scores for every clustered face.
- Creates separate folders for each identity cluster.
- Produces a JSON report summarizing the clustering results.
- Generates contact-sheet montages for visual verification.

---

## Project Structure

```
face-clustering-system/
│
├── dataset/                 # Input images
├── results/                 # Generated output
│
├── src/
│   ├── detector.py
│   ├── embedder.py
│   ├── clustering.py
│   └── visualize.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technologies Used

- Python 3.x
- PyTorch
- facenet-pytorch
- NumPy
- scikit-learn
- Pillow
- tqdm

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/face-clustering-system.git
cd face-clustering-system
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

Place all images inside the **dataset** folder.

Run

```bash
python main.py --input dataset --output results
```

or

```bash
python main.py --input dataset --output results --primary-only
```

---

## Output

After execution the following files are generated:

```
results/

├── report.json
├── clusters/
│     ├── cluster_000/
│     ├── cluster_001/
│     └── cluster_002/
│
└── montages/
      ├── cluster_000.jpg
      ├── cluster_001.jpg
      └── cluster_002.jpg
```

---

## Workflow

```
Input Images
      │
      ▼
Face Detection (MTCNN)
      │
      ▼
Face Embedding (FaceNet)
      │
      ▼
Cosine Distance Calculation
      │
      ▼
Agglomerative Clustering
      │
      ▼
Identity Clusters
      │
      ▼
Confidence Scores & Report Generation
```

---

## Example

Input

```
6 Images
3 Different Individuals
```

Output

```
Cluster 1 → Person A

Cluster 2 → Person B

Cluster 3 → Person C
```

Each detected face receives an identity confidence score between **0–100%**.

---

## Future Improvements

- Support real-time webcam face clustering.
- Improve clustering using graph-based similarity.
- Handle face masks and heavy occlusions.
- Incremental clustering for large datasets.
- Web-based interface.

---

## Author

**Somnath Mondal**

