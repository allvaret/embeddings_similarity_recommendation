# Recommendation using Image Similarity

![SigLIP2](https://img.shields.io/badge/Encoder-SigLIP2-blue)
![FAISS](https://img.shields.io/badge/Search-FAISS-orange)
[![Model](https://img.shields.io/badge/🤗-google/siglip2--base--patch16--224-yellow)](https://huggingface.co/google/siglip2-base-patch16-224)

![embedding_rec](./assets/embedding_rec.gif)

Image-based product recommendation using visual embeddings and semantic similarity search. The user selects products they like; the system learns their preference and surfaces visually similar items in real time.

## How it Works

Images are encoded into 768-dimensional vectors using **SigLIP2**. Similarity search runs via **FAISS** (IndexFlatIP = cosine similarity over normalized embeddings). Each round: 5 items retrieved by similarity to the user's preference embedding (running average of selections) + 5 random items across all categories. No item is shown twice.

## Dataset

520 product images — sneakers, pants, watches, t-shirts (~130 each).  
Sneakers are further split by model; other categories are flat.  

## Embedding space

PCA of the SigLIP2 embeddings (PC1 + PC2 ≈ 23% of total variance). The four categories form separated clusters, which is what the category-level Precision@5 relies on. This shows category separability, not fine-grained similarity within a category.  

<img width="80%" alt="PCA representation" src="https://github.com/user-attachments/assets/7feaefaf-d3cf-4eae-8fff-c7e786c36390" />


## Evaluation

Online Precision@5 per click, plotted with matplotlib at end of session.
<img width="80%"  alt="Evaluation" src="https://github.com/user-attachments/assets/8ea93c4d-c7b3-4be3-b597-bc8db26cfaed" />

## Stack

`transformers` · `faiss-cpu` · `gradio` · `torch` · `Pillow` · `pandas` · `matplotlib` · `sklearn` 

## Reference

Inspired by [Tony Assi's product recommendation demo](https://github.com/tonyassi/fashion-recommendation).  

and   

[Hugging Face — Image Similarity Notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/main/examples/image_similarity.ipynb)
