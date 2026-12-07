# Spotify Artist Network Analysis

Social network analysis and big-data machine learning on Spotify's artist collaboration network. Artists are nodes, and an edge connects two artists who have featured on a track together.

The project combines **PySpark** for scalable data processing and ML with **NetworkX** for graph analytics to answer three questions:

1. Which artists are the most influential in the collaboration network?
2. Can an artist's network position predict their popularity?
3. What natural groups of artists exist?

![Spotify collaboration subgraph](images/network_subgraph.png)

## Dataset

[Spotify Artist Feature Collaboration Network](https://www.kaggle.com/datasets/jfreyberg/spotify-artist-feature-collaboration-network) (Kaggle):

| File | Contents |
|---|---|
| `nodes.csv` | ~156K artists: `spotify_id`, `name`, `followers`, `popularity`, `genres`, `chart_hits` |
| `edges.csv` | ~300K collaborations: `id_0`, `id_1` |

The data isn't included in this repo. Download both files into the `data/` folder.

## Pipeline

| Step | What it does | Tools |
|---|---|---|
| 1. Load & clean | Read CSVs, check missing values, drop nulls and duplicates | PySpark SQL |
| 2. Build graph | Undirected artist graph with node attributes (100K sampled edges) | NetworkX |
| 3. Visualise | Plot a 1,000-artist subgraph | Matplotlib |
| 4. Centrality | Degree, betweenness, closeness, eigenvector and PageRank on a 5,000-artist subgraph | NetworkX |
| 5. Predict popularity | Linear regression on followers + centrality features | PySpark ML (`VectorAssembler`, `LinearRegression`) |
| 6. Cluster artists | K-Means for k = 2…10, best k chosen by silhouette score | PySpark ML (`KMeans`, `ClusteringEvaluator`) |

## Key results

- **Hubs and bridges:** the top artists by degree are Ozuna, Myke Towers, Nicki Minaj, Gucci Mane and Diplo. The top bridges by betweenness include Capo Plaza, Luciano and Uzi, who connect otherwise separate groups of artists. Ozuna and Nicki Minaj also rank highest by PageRank.
- **Popularity regression:** RMSE ≈ 16.8 and R² ≈ 0.25. Network position explains only part of an artist's popularity, so other factors (genre, marketing, chart history) matter.
- **Clustering:** the best silhouette score (≈ 0.99) is at **k = 2**. It separates 29 mega-artists from the other 4,971, because follower counts vary so widely.

## Tech stack

Python · PySpark (Spark SQL, Spark ML) · NetworkX · pandas · Matplotlib · Google Colab

## How to run

**Google Colab (easiest):** open `spotify_artist_network_analysis.ipynb` in Colab and run all cells. It will ask you to upload `nodes.csv` and `edges.csv`.

**Locally:**
```bash
pip install -r requirements.txt   # PySpark also needs Java 8+ installed
# put nodes.csv and edges.csv in data/
jupyter notebook spotify_artist_network_analysis.ipynb
```

## Limitations and next steps

- Centrality is computed on subgraphs (the first 1,000 or 5,000 nodes) to keep runtime low. Many of these nodes are isolated, so values are small. Taking the largest connected component, or using GraphFrames on Spark, would give a fuller picture.
- Scaling features (e.g. log of followers) before K-Means would produce more meaningful clusters than the follower-dominated k = 2 split.
- Community detection (Louvain) and genre analysis are natural extensions.

## Project structure

```
spotify_artist_network_analysis.ipynb   Full analysis with outputs
data/                                   Put nodes.csv and edges.csv here (not tracked)
images/                                 Figures used in this README
requirements.txt
```
