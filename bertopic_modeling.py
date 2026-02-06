import re
import pandas as pd
import numpy as np
import json
import math
import os
import random
import multiprocessing
import traceback
import nltk

from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from joblib import Parallel, delayed
from model2vec import StaticModel

def safe_download(resource):
    try:
        nltk.data.find(resource)
        print(f"NLTK resource already available: {resource}")
    except LookupError:
        print(f"Downloading missing NLTK resource: {resource}")
        nltk.download(resource.split("/")[-1])

safe_download("corpora/stopwords")
safe_download("tokenizers/punkt")

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Dimensionality reduction
from umap import UMAP
from sklearn.decomposition import PCA

# Clustering
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans

# BERTopic
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer

# Indonesian processing
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Evaluation
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

# Visualization
import plotly.express as px
import plotly.graph_objects as go

# Fixed random seed for consistency
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Path configuration for resources
RESOURCES_DIR = "resources"
slang_file = os.path.join(RESOURCES_DIR, "slang_dict.json")
swear_file = os.path.join(RESOURCES_DIR, "swear_words.csv")

# Load all preprocessing resources
def load_resources():
    try:
        with open(slang_file, "r", encoding="utf-8") as f:
            slang_map = json.load(f)
    except FileNotFoundError:
        print(f"Warning: {slang_file} not found. Using empty slang dictionary.")
        slang_map = {}
    
    try:
        swear_df = pd.read_csv(swear_file)
        swear_list = swear_df["swear"].tolist()
    except FileNotFoundError:
        print(f"Warning: {swear_file} not found. No swear word filtering.")
        swear_list = []
    
    stop_words = set(stopwords.words('indonesian'))
    
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    
    return slang_map, swear_list, stop_words, stemmer

# Load resources globally
slang_map, swear_list, stop_words, stemmer = load_resources()

# Text Preprocessing
def clean_text_batch(texts):
    if not texts:
        return [], []

    cleaned_texts = []
    tokenized_texts = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            cleaned_texts.append("")
            tokenized_texts.append([])
            continue

        text = text.lower()
        
        # Remove social media things such as @, #, website links, etc.
        text = re.sub(r'@\w+|#\w+|http\S+|www\S+|https\S+', '', text)

        # Remove emoticons
        text = re.sub(r'[:;][\-]?[)(DPdpvV]', ' ', text)
        
        # Remove special characters
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
        # Clean whitespace
        text = re.sub(r'[\n\r\t]+|\s+', ' ', text).strip()
        
        # Remove repeated characters
        text = re.sub(r'(\w)\1{2,}', r'\1', text)
        
        # Tokenize using NLTK
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if len(word) >= 2]

        # Slang normalization
        tokens = [slang_map.get(word, word) for word in tokens]
        
        # Filter tokens
        tokens = [word for word in tokens 
                 if word not in stop_words 
                 and word not in swear_list]
        
        # Apply stemming and save tokenized text for faster coherence calculation
        if tokens:
            stemmed_text = stemmer.stem(" ".join(tokens))
            stemmed_tokens = stemmed_text.split()
            cleaned_texts.append(" ".join(stemmed_tokens))
            tokenized_texts.append(stemmed_tokens)
        else:
            cleaned_texts.append("")
            tokenized_texts.append([])
            
    return cleaned_texts, tokenized_texts

# Single text cleaning - wrapper for batch function
def clean_text(text):
    cleaned_list, tokenized_list = clean_text_batch([text])
    return cleaned_list[0]

# Data loading with parallel batch cleaning
def load_and_prepare_data(n_jobs=-1):
    cleaned_file = "resources/cleaned_facebook_comments.csv"
    original_file = "resources/total_facebook_comments.csv"
    
    print("Loading data...")
    
    # If cleaned file exists, load it
    if os.path.exists(cleaned_file):
        print(f"Loading pre-cleaned data from {cleaned_file}...")
        try:
            df_cleaned = pd.read_csv(cleaned_file, parse_dates=['comment_timestamp'])
            required_cols = ['cleaned_comment', 'comment_timestamp', 'tokenized_comment']
            if all(col in df_cleaned.columns for col in required_cols):
                mask = (
                    df_cleaned['cleaned_comment'].notna() &
                    (df_cleaned['cleaned_comment'].astype(str).str.strip() != '')
                )
                df_filtered = df_cleaned[mask].copy()
                
                texts = df_filtered['cleaned_comment'].astype(str).tolist()
                timestamps = df_filtered['comment_timestamp'].tolist()
                original_texts = (
                    df_filtered['original_comment'].astype(str).tolist()
                    if 'original_comment' in df_filtered.columns
                    else texts.copy()
                )

                # Load tokenized comments
                tokenized_texts = [json.loads(tok) if isinstance(tok, str) else [] 
                                   for tok in df_filtered['tokenized_comment'].fillna('[]').tolist()]
                print(f"Successfully loaded {len(texts)} pre-cleaned texts with tokenized data.")
                return texts, timestamps, original_texts, tokenized_texts
            else:
                print(f"Warning: Required columns missing from {cleaned_file}. Reprocessing...")
        except Exception as e:
            print(f"Error loading cleaned file: {e}. Reprocessing...")
    
    # Process original data
    if not os.path.exists(original_file):
        raise FileNotFoundError(f"Original data file {original_file} not found!")
    
    df = pd.read_csv(original_file)
    df['comment_timestamp'] = pd.to_datetime(df['comment_timestamp'])
    
    print(f"Loaded {len(df)} original comments. Starting text cleaning...")
    
    # Split into batches
    batch_size = 1000
    batches = [df['user_comment'].iloc[i:i+batch_size].fillna("").tolist()
               for i in range(0, len(df), batch_size)]
    
    # Clean batches in parallel
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(clean_text_batch)(batch) for batch in batches
    )
    
    # Flatten results
    cleaned_comments = [c for cleaned, _ in results for c in cleaned]
    tokenized_comments = [t for _, tokenized in results for t in tokenized]
    
    df['cleaned_comment'] = cleaned_comments
    df['tokenized_comment'] = [json.dumps(toks) for toks in tokenized_comments]
    
    # Filter valid texts
    mask = (
        (df['cleaned_comment'].astype(str).str.strip() != '') &
        df['user_comment'].notna() & 
        df['cleaned_comment'].notna()
    )
    df_filtered = df[mask].copy()
    
    texts = df_filtered['cleaned_comment'].tolist()
    timestamps = df_filtered['comment_timestamp'].tolist()
    original_texts = df_filtered['user_comment'].astype(str).tolist()
    
    # Save cleaned + tokenized
    df_filtered['original_comment'] = df_filtered['user_comment']
    df_to_save = df_filtered[['cleaned_comment', 'comment_timestamp', 'original_comment', 'tokenized_comment']].copy()
    print(f"Saving {len(df_to_save)} cleaned texts to {cleaned_file}...")
    df_to_save.to_csv(cleaned_file, index=False)
    print("Cleaned data saved successfully.")
    
    return texts, timestamps, original_texts, tokenized_comments

def find_optimal_k(embeddings, k_min=5, k_max=None, random_state=SEED, tol=0.1):
    """
    Find optimal k using inertia (elbow method).
    tol = minimum % improvement required to increase k
    """
    n_samples = len(embeddings)

    if n_samples < 10:
        return max(2, min(n_samples // 2, 5))

    if k_max is None:
        k_max = max(10, int(math.sqrt(n_samples)))
    k_max = max(k_max, k_min + 2)

    prev_inertia = None
    best_k = k_min

    for k in range(k_min, min(k_max + 1, n_samples)):
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state, max_iter=100)
        kmeans.fit(embeddings)

        if prev_inertia is not None:
            improvement = (prev_inertia - kmeans.inertia_) / prev_inertia
            if improvement < tol:
                break

        prev_inertia = kmeans.inertia_
        best_k = k

    return best_k

# Universal Embedding Wrapper
class UniversalEmbeddingModel:
    """Universal wrapper for different embedding models."""
    
    def __init__(self, model, model_type="sentence_transformer"):
        self.model = model
        self.model_type = model_type
    
    def encode(self, documents, **kwargs):
        """Encode documents using the underlying model."""
        if self.model_type == "sentence_transformer":
            return self.model.encode(documents, **kwargs)
        elif self.model_type == "static_model":
            if isinstance(documents, str):
                documents = [documents]
            return self.model.encode(documents)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def embed_documents(self, documents, verbose=False):
        """BERTopic compatibility method."""
        return self.encode(documents, show_progress_bar=verbose)
    
    def embed_query(self, query):
        """BERTopic compatibility method for single queries."""
        return self.encode([query])[0]

# Custom Clustering Classes
class BERTopicKMeans:
    """Custom KMeans wrapper that works properly with BERTopic."""
    
    def __init__(self, n_clusters=None, random_state=SEED):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.labels_ = None
    
    def fit(self, embeddings):
        """Fit KMeans clustering."""
        if self.n_clusters is None:
            self.n_clusters = find_optimal_k(embeddings, random_state=self.random_state)
        
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        self.labels_ = kmeans.fit_predict(embeddings)
        return self
    
    def fit_predict(self, embeddings):
        """Fit and predict in one step."""
        return self.fit(embeddings).labels_

# Extract top n words for each topic
def extract_topics_for_coherence(topic_model, top_n=10):
    topics = topic_model.get_topics()
    topic_words = []
    for topic_id, words in topics.items():
        if topic_id == -1:  # skip outliers
            continue
        tokens = [word for word, _ in words[:top_n]]
        if tokens:
            topic_words.append(tokens)
    return topic_words

def calculate_metrics(topic_model, texts, topics, tokenized_texts=None, top_n=10):
    try:
        # Exclude -1 topic as it is an outlier
        topic_info = topic_model.get_topic_info()
        valid_topic_ids = topic_info[topic_info['Topic'] != -1]['Topic'].tolist()
        if not valid_topic_ids:
            return {'coherence': 0.0, 'diversity': 0.0}

        # Build tokenized texts aligned to the topics
        if tokenized_texts and len(tokenized_texts) == len(texts):
            all_tokens = tokenized_texts
        else:
            all_tokens = [t.split() for t in texts]

        # Select only documents assigned to valid topics
        valid_indices = [i for i, t in enumerate(topics) if t in valid_topic_ids]
        valid_text_tokens = [all_tokens[i] for i in valid_indices if i < len(all_tokens) and all_tokens[i]]

        if not valid_text_tokens:
            return {'coherence': 0.0, 'diversity': 0.0}

        # Build dictionary from aligned tokens
        dictionary = Dictionary(valid_text_tokens)

        # Extract topic_words
        topic_words = []
        for topic_id in valid_topic_ids:
            topic_data = topic_model.get_topic(int(topic_id))
            if not topic_data:
                continue
            words = []
            for word, _ in topic_data[:top_n]:
                if not isinstance(word, str):
                    continue
                w = word.strip().lower()
                if not w:
                    continue
                if w in dictionary.token2id:
                    words.append(w)
            if len(words) >= 2:
                topic_words.append(words)

        if not topic_words:
            return {'coherence': 0.0, 'diversity': 0.0}

        # Compute coherence using c_v
        try:
            cm = CoherenceModel(
                topics=topic_words,
                texts=valid_text_tokens,
                dictionary=dictionary,
                coherence='c_v',
                processes=1
            )
            coherence = float(cm.get_coherence())
        except Exception as e:
            print(f"Coherence calculation error: {e}")
            coherence = 0.0

        # Compute diversity using PuW
        word_weights = {}
        total_prob_sum = 0.0
        for topic_id in valid_topic_ids:
            topic_data = topic_model.get_topic(int(topic_id))
            if not topic_data:
                continue
            for word, prob in topic_data[:top_n]:
                if not isinstance(word, str):
                    continue
                w = word.strip().lower()
                if not w:
                    continue
                total_prob_sum += prob
                word_weights[w] = max(word_weights.get(w, 0.0), prob)

        unique_prob_sum = sum(word_weights.values())
        diversity = unique_prob_sum / total_prob_sum if total_prob_sum > 0 else 0.0

        return {'coherence': coherence, 'diversity': diversity}

    except Exception as e:
        print(f"Error in calculate_metrics: {e}")
        traceback.print_exc()
        return {'coherence': 0.0, 'diversity': 0.0}

def evaluate_bertopic_model(topic_model, texts, topics, tokenized_texts):
    try:
        n_topics = len(set(topics) - {-1})

        metrics = calculate_metrics(topic_model, texts, topics, tokenized_texts)
        coherence = metrics["coherence"]
        diversity = metrics["diversity"]

        quality = coherence * diversity if (coherence > 0 and diversity > 0) else 0.0

        return {
            "coherence": coherence,
            "diversity": diversity,
            "quality": quality,
            "n_topics": n_topics,
        }

    except Exception as e:
        print(f"Evaluation error: {e}")
        traceback.print_exc()
        return {
            "coherence": 0.0,
            "diversity": 0.0,
            "quality": 0.0,
            "n_topics": 0
        }

# Visualization Function
def create_visualizations(topic_model, texts, topics, timestamps=None, tokenized_texts=None, output_dir="visualizations"):
    """Create all visualizations for the topic model."""
    os.makedirs(output_dir, exist_ok=True)

    topics_over_time = None
    if timestamps is not None and len(timestamps) == len(texts):
        print("Computing topics over time...")
        try:
            topics_over_time = topic_model.topics_over_time(
                docs=texts,
                timestamps=timestamps,
                nr_bins=30
            )
        except Exception as e:
            print(f"Failed to compute topics over time: {e}")
    
    # 1. Hierarchical Clustering (Dendrogram)
    print("Creating hierarchical clustering...")
    fig = topic_model.visualize_hierarchy()
    fig.write_html(f"{output_dir}/hierarchical_clustering.html")
    
    # 2. Topic Word Scores (Top N words per topic)
    print("Creating topic-word distributions...")
    n_topics = len(topic_model.get_topic_info()) - 1  # Exclude outlier topic
    top_n = min(200, n_topics)
    fig = topic_model.visualize_barchart(top_n_topics=top_n)
    fig.write_html(f"{output_dir}/topic_word_distributions.html")
    
    # 3. Topic Similarity Matrix
    print("Creating similarity matrix...")
    fig = topic_model.visualize_heatmap()
    fig.write_html(f"{output_dir}/topic_similarity_matrix.html")

    # 4. Intertopic Distance Map
    print("Creating intertopic distance map...")
    try:
        fig = topic_model.visualize_topics()
        fig.write_html(f"{output_dir}/intertopic_distance_map.html")
    except Exception as e:
        print(f"Could not create intertopic distance map: {e}")
    
    # 5. Topic Modeling Over Time
    if topics_over_time is not None:
        print("Creating topics over time visualization...")
        fig = topic_model.visualize_topics_over_time(topics_over_time)
        fig.write_html(f"{output_dir}/topics_over_time.html")

    # selected_topics = [3, 24, 42, 45, 55, 74, 81, 130]
    selected_topics = [0, 5, 11, 44]

    # 1. Hierarchical Clustering (Dendrogram)
    print("Creating hierarchical clustering...")
    fig = topic_model.visualize_hierarchy(topics=selected_topics)
    fig.write_html(f"{output_dir}/hierarchical_clustering_selected_topics.html")
    
    # 2. Topic Word Scores (Top N words per topic)
    print("Creating topic-word distributions...")
    fig = topic_model.visualize_barchart(topics=selected_topics)
    fig.write_html(f"{output_dir}/topic_word_distributions_selected_topics.html")
    
    # 3. Topic Similarity Matrix
    print("Creating similarity matrix...")
    similarity_matrix = topic_model.visualize_heatmap(topics=selected_topics)
    similarity_matrix.write_html(f"{output_dir}/topic_similarity_matrix_selected_topics.html")
    
    # 4. Intertopic Distance Map
    print("Creating intertopic distance map...")
    try:
        fig = topic_model.visualize_topics(topics=selected_topics)
        fig.write_html(f"{output_dir}/intertopic_distance_map_selected_topics.html")
    except Exception as e:
        print(f"Could not create intertopic distance map: {e}")
    
    # 5. Topic Modeling Over Time
    if timestamps is not None and len(timestamps) == len(texts):
        print("Creating topics over time visualization...")
        try:
            topics_over_time = topic_model.topics_over_time(
                docs=texts,
                timestamps=timestamps,
                nr_bins=30
            )
            fig = topic_model.visualize_topics_over_time(topics_over_time, topics=selected_topics)
            fig.update_traces(line=dict(width=4))
            fig.update_layout(
                width=1600,
                height=900,
                title=dict(
                    text="<b>Topics Over Time of Selected Topics</b>",
                    font=dict(size=40),
                    x=0.5,
                    y=0.985,
                    xanchor="center",
                    yanchor="top",
                ),
                font=dict(size=22),
                xaxis_title="Time (Months)",
                yaxis_title="Topic Frequency",
                xaxis_title_font=dict(size=32),
                yaxis_title_font=dict(size=32),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.1,
                    xanchor="left",
                    x=0,
                    font=dict(size=24),
                    title_text="Topic ID & Top Words",
                    tracegroupgap=10,
                ),
                margin=dict(l=200, r=120, b=120, t=260)
            )
            fig.write_html(f"{output_dir}/topics_over_time_selected_topics.html")
        except Exception as e:
            print(f"Could not create topics over time visualization: {e}")

    # 5b. Individual Topic Over Time Visualizations
    print("Creating individual topic over time visualizations...")
    try:
        for topic_id in selected_topics:
            # Filter data for one topic
            topic_data = topics_over_time[topics_over_time["Topic"] == topic_id]

            # Create the plot for this topic
            fig_topic = topic_model.visualize_topics_over_time(
                topics_over_time=topic_data,
                topics=[topic_id]
            )

            # Customize layout for better readability
            fig_topic.update_traces(line=dict(width=4))
            fig_topic.update_layout(
                width=1600,
                height=900,
                title=dict(
                    text=f"<b>Topic {topic_id} Over Time</b>",
                    font=dict(size=48),
                    x=0.5,
                    y=0.98,
                    xanchor="center",
                    yanchor="top"
                ),
                font=dict(size=22),
                xaxis_title="Time (Months)",
                yaxis_title="Topic Frequency",
                xaxis_title_font=dict(size=32),
                yaxis_title_font=dict(size=32),
                margin=dict(b=120)
            )

            fig_topic.write_html(f"{output_dir}/topic_{topic_id}_over_time.html")

        print("Individual topic over time visualizations saved.")
    except Exception as e:
        print(f"Could not create individual topic over time visualizations: {e}")
    
    # 6. Topic Evolution Heatmap - Selected Topics
    if timestamps is not None and len(timestamps) == len(texts):
        print("Creating topic evolution heatmap for selected topics...")
        try:
            # Create a pivot table for the heatmap
            topics_over_time_selected = topics_over_time[topics_over_time['Topic'].isin(selected_topics)]
            
            heatmap_data = topics_over_time_selected.pivot(
                index='Topic',
                columns='Timestamp',
                values='Frequency'
            ).fillna(0)
            
            topic_labels = []
            for topic_id in heatmap_data.index:
                topic_words = topic_model.get_topic(int(topic_id))
                if topic_words:
                    top_words = ", ".join([word for word, _ in topic_words[:3]])
                    topic_labels.append(f"Topic {topic_id}: {top_words}")
                else:
                    topic_labels.append(f"Topic {topic_id}")
            
            fig = go.Figure(data=go.Heatmap(
                z=heatmap_data.values,
                x=[str(ts)[:10] for ts in heatmap_data.columns],  # Format timestamps
                y=topic_labels,
                colorscale='Viridis',
                hoverongaps=False,
                colorbar=dict(title="Frequency")
            ))
            
            fig.update_layout(
                title=dict(
                    text="<b>Topic Evolution Heatmap - Selected Topics</b>",
                    font=dict(size=32),
                    x=0.5,
                    xanchor="center"
                ),
                xaxis_title="Time",
                yaxis_title="Topics",
                xaxis_title_font=dict(size=20),
                yaxis_title_font=dict(size=20),
                font=dict(size=14),
                width=1600,
                height=800,
                margin=dict(l=300, r=100, t=100, b=100)
            )
            
            fig.write_html(f"{output_dir}/topic_evolution_heatmap_selected.html")
            print("Topic evolution heatmap (selected topics) saved.")
        except Exception as e:
            print(f"Could not create topic evolution heatmap (selected): {e}")
            traceback.print_exc()
    
    # 7. Topic Evolution Heatmap - Overall (All Topics)
    # if topics_over_time is not None:
    #     print("Creating topic evolution heatmap for all topics...")
    #     try:
    #         # Get all topics over time
    #         all_topics_over_time = topics_over_time.copy()
            
    #         # Filter out outlier topic (-1)
    #         all_topics_over_time = all_topics_over_time[all_topics_over_time['Topic'] != -1]
            
    #         # Pivot the data
    #         heatmap_data_all = all_topics_over_time.pivot(
    #             index='Topic',
    #             columns='Timestamp',
    #             values='Frequency'
    #         ).fillna(0)
            
    #         # Get topic labels (limit to top 3 words for readability)
    #         topic_labels_all = []
    #         for topic_id in heatmap_data_all.index:
    #             topic_words = topic_model.get_topic(int(topic_id))
    #             if topic_words:
    #                 top_words = ", ".join([word for word, _ in topic_words[:3]])
    #                 topic_labels_all.append(f"T{topic_id}: {top_words}")
    #             else:
    #                 topic_labels_all.append(f"Topic {topic_id}")
            
    #         # Create heatmap
    #         fig = go.Figure(data=go.Heatmap(
    #             z=heatmap_data_all.values,
    #             x=[str(ts)[:10] for ts in heatmap_data_all.columns],
    #             y=topic_labels_all,
    #             colorscale='Viridis',
    #             hoverongaps=False,
    #             colorbar=dict(title="Frequency")
    #         ))
            
    #         fig.update_layout(
    #             title=dict(
    #                 text="<b>Topic Evolution Heatmap - All Topics</b>",
    #                 font=dict(size=32),
    #                 x=0.5,
    #                 xanchor="center"
    #             ),
    #             xaxis_title="Time",
    #             yaxis_title="Topics",
    #             xaxis_title_font=dict(size=20),
    #             yaxis_title_font=dict(size=20),
    #             font=dict(size=10),
    #             width=1800,
    #             height=max(1200, len(heatmap_data_all.index) * 20),
    #             margin=dict(l=250, r=100, t=100, b=100)
    #         )
            
    #         fig.write_html(f"{output_dir}/topic_evolution_heatmap_all.html")
    #         print("Topic evolution heatmap (all topics) saved.")
    #     except Exception as e:
    #         print(f"Could not create topic evolution heatmap (all): {e}")
    #         traceback.print_exc()
            

# Single Combination Evaluation
def evaluate_single_combination(combination_data):
    try:
        (combination_id, emb_name, embedding_model, embeddings, dim_name, dim_config, 
         clust_name, clust_config, texts, tokenized_texts) = combination_data
        
        print(f"\n{'='*60}")
        print(f"Combination {combination_id}: {emb_name} + {dim_name} + {clust_name}")
        print(f"{'='*60}")
        
        # Validate inputs
        if embeddings is None or len(embeddings) == 0:
            raise ValueError(f"Invalid embeddings for {emb_name}")
        
        if len(texts) != len(embeddings):
            raise ValueError(f"Mismatch: {len(texts)} texts vs {len(embeddings)} embeddings")
        
        # Configure components
        vectorizer = CountVectorizer(
            ngram_range=(1, 2)
        )
        
        ctfidf_model = ClassTfidfTransformer(
            bm25_weighting=True,
            reduce_frequent_words=True,
        )
        
        representation_model = KeyBERTInspired()
        
        # Use consistent BERTopic pipeline for all methods
        topic_model = BERTopic(
            embedding_model=embedding_model,
            umap_model=dim_config,
            hdbscan_model=clust_config,
            vectorizer_model=vectorizer,
            ctfidf_model=ctfidf_model,
            representation_model=representation_model,
            min_topic_size=20,
            calculate_probabilities=True,
            verbose=False
        )
        
        print(f"Fitting BERTopic with {clust_name} clustering...")
        topics, probs = topic_model.fit_transform(texts, embeddings=embeddings)
        
        # Evaluation
        print("Evaluating results...")
        evaluation = evaluate_bertopic_model(topic_model, texts, topics, tokenized_texts)
        
        # Get the k value used for clustering if KMeans
        k_value = None
        try:
            topic_info = topic_model.get_topic_info()
            if isinstance(topic_info, pd.DataFrame) and not topic_info.empty:
                k_value = int(topic_info.shape[0] - (1 if -1 in topic_info['Topic'].values else 0))
        except Exception:
            k_value = None
            
        # Print the k value if found
        if k_value is not None:
            print(f"Number of clusters (k) used: {k_value}")
        
        result = {
            'combination_id': combination_id,
            'embedding_model': emb_name,
            'dim_reduction': dim_name,
            'clustering': clust_name,
            'n_topics': evaluation['n_topics'],
            'coherence': round(evaluation['coherence'], 6),
            'diversity': round(evaluation['diversity'], 6),
            'quality': round(evaluation['quality'], 6),
        }
        
        print(f"Results: {evaluation['n_topics']} topics, Quality: {evaluation['quality']:.6f}")
        
        return result
        
    except Exception as e:
        print(f"Error in combination {combination_id}: {str(e)}")
        traceback.print_exc()
        
        return {
            'combination_id': combination_id,
            'embedding_model': emb_name if 'emb_name' in locals() else 'unknown',
            'dim_reduction': dim_name if 'dim_name' in locals() else 'unknown',
            'clustering': clust_name if 'clust_name' in locals() else 'unknown',
            'n_topics': 0,
            'coherence': 0.0,
            'diversity': 0.0,
            'quality': 0.0
        }

# Helper: Save / Load Embeddings
def save_embeddings(embeddings_cache, folder="resources/embeddings"):
    os.makedirs(folder, exist_ok=True)
    for name, emb in embeddings_cache.items():
        file_path = os.path.join(folder, f"{name}_embeddings.npy")
        np.save(file_path, emb)
    print(f"Saved embeddings to '{folder}'")

def load_embeddings(folder="resources/embeddings", texts_len=None):
    """Load embeddings if available, else return empty dict."""
    embeddings_cache = {}
    if not os.path.exists(folder):
        return embeddings_cache
    
    for file in os.listdir(folder):
        if file.endswith("_embeddings.npy"):
            name = file.replace("_embeddings.npy", "")
            path = os.path.join(folder, file)
            emb = np.load(path)

            if texts_len is not None and emb.shape[0] != texts_len:
                print(f"Skipping {name}: number of rows ({emb.shape[0]}) != number of texts ({texts_len})")
                continue
            embeddings_cache[name] = emb
            print(f"Loaded embeddings for {name}: {emb.shape}")
    return embeddings_cache

# Main Grid Search
def run_comprehensive_grid_search(texts, tokenized_texts, max_workers=None):
    print("="*80)
    print("BERTOPIC PARAMETER GRID SEARCH")
    print("="*80)
    
    # Create cache folder for Hugging Face models
    MODEL_CACHE_DIR = os.path.join("resources", "hf_models")
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    
    # Embedding models (load once only)
    embedding_models = {}
    
    st_models = {
        "MPNet": "paraphrase-multilingual-mpnet-base-v2",
        "IndoBERT": "firqaaa/indo-sentence-bert-base",
    }
    
    for name, model_name in st_models.items():
        try:
            print(f"Loading {name} model...")
            model = SentenceTransformer(model_name, cache_folder=MODEL_CACHE_DIR)
            embedding_models[name] = UniversalEmbeddingModel(model, "sentence_transformer")
            print(f"✓ {name} loaded")
        except Exception as e:
            print(f"Warning: Could not load {name}: {e}")
    
    # Potion static model
    try:
        potion_model = StaticModel.from_pretrained("minishlab/potion-multilingual-128M")
        embedding_models["Potion"] = UniversalEmbeddingModel(potion_model, "static_model")
    except Exception as e:
        print(f"Warning: Could not load Potion model: {e}")
    
    from itertools import product

    umap_n_components = [5, 10, 15]
    umap_n_neighbors = [5, 10, 15]
    umap_n_dist = [0.0, 0.1]

    dim_reduction_configs = {}

    for nc, nn, nd in product(umap_n_components, umap_n_neighbors, umap_n_dist):
        name = f"UMAP_{nc}_nn{nn}_dist{nd}"
        dim_reduction_configs[name] = UMAP(
            n_components=nc,
            n_neighbors=nn,
            min_dist=nd,
            metric="cosine",
            random_state=SEED
        )

    for nc in [5, 10, 15]:
        dim_reduction_configs[f"PCA_{nc}"] = PCA(n_components=nc, random_state=SEED)

    hdb_min_cluster_sizes = [5, 10, 15]

    clustering_configs = {}

    for min_size in hdb_min_cluster_sizes:
        name = f"HDBScan_{min_size}"
        clustering_configs[name] = HDBSCAN(
            min_cluster_size=min_size,
            metric="euclidean",
            cluster_selection_method="leaf",
            prediction_data=True
        )

    clustering_configs["kmeans"] = BERTopicKMeans()
    
    # Pre-compute or load embeddings
    print("Checking for saved embeddings...")
    embeddings_cache = load_embeddings(texts_len=len(texts))

    for emb_name, model in embedding_models.items():
        if emb_name in embeddings_cache:
            print(f"✓ {emb_name} embeddings already loaded from disk")
            continue

        print(f"Computing embeddings for {emb_name}...")
        raw_embeddings = model.encode(texts, show_progress_bar=True)
        embeddings = normalize(np.asarray(raw_embeddings))
        embeddings_cache[emb_name] = embeddings
        print(f"✓ {emb_name}: {embeddings.shape}")

    # Save embeddings for future runs
    save_embeddings(embeddings_cache)
    
    # Prepare all combinations
    combinations = []
    combination_id = 0
    for emb_name, embeddings in embeddings_cache.items():
        embedding_model = embedding_models[emb_name]
        for dim_name, dim_config in dim_reduction_configs.items():
            for clust_name, clust_config in clustering_configs.items():
                # Skip incompatible combinations
                dim_components = int(dim_name.split('_')[1])
                if embeddings.shape[1] < dim_components:
                    continue
                
                combination_id += 1
                combinations.append((
                    combination_id, emb_name, embedding_model, embeddings,
                    dim_name, dim_config, clust_name, clust_config, texts, tokenized_texts
                ))

    
    print(f"Total combinations to evaluate: {len(combinations)}")
    
    # Run in parallel
    max_workers = min(multiprocessing.cpu_count() - 1, len(combinations))
    print(f"Running {len(combinations)} combinations in parallel using {max_workers} cores...")
    results = Parallel(n_jobs=max_workers, verbose=1)(
        delayed(evaluate_single_combination)(combo) for combo in combinations
    )
    
    return results

# Recreate Model from Parameters
def recreate_model_from_params(emb_name, dim_name, clust_name, n_clusters, embeddings, texts):
    """Recreate a BERTopic model from saved parameters."""
    
    # Load embedding model
    MODEL_CACHE_DIR = os.path.join("resources", "hf_models")
    if emb_name == "MPNet":
        model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2", cache_folder=MODEL_CACHE_DIR)
        embedding_model = UniversalEmbeddingModel(model, "sentence_transformer")
    elif emb_name == "IndoBERT":
        model = SentenceTransformer("firqaaa/indo-sentence-bert-base", cache_folder=MODEL_CACHE_DIR)
        embedding_model = UniversalEmbeddingModel(model, "sentence_transformer")
    elif emb_name == "Potion":
        potion_model = StaticModel.from_pretrained("minishlab/potion-multilingual-128M")
        embedding_model = UniversalEmbeddingModel(potion_model, "static_model")
    else:
        raise ValueError(f"Unknown embedding model: {emb_name}")
    
    # Recreate dimension reduction
    if dim_name.startswith('UMAP'):
        parts = dim_name.split('_')
        nc = int(parts[1])
        nn = int(parts[2][2:])
        dist = float(parts[3][4:])
        dim_config = UMAP(
            n_components=nc,
            n_neighbors=nn,
            min_dist=dist,
            metric="cosine",
            random_state=SEED
        )
    elif dim_name.startswith('PCA'):
        nc = int(dim_name.split('_')[1])
        dim_config = PCA(n_components=nc, random_state=SEED)
    else:
        raise ValueError(f"Unknown dimensionality reduction: {dim_name}")
    
    # Recreate clustering
    if clust_name.startswith('HDBScan'):
        min_size = int(clust_name.split('_')[1])
        clust_config = HDBSCAN(
            min_cluster_size=min_size,
            metric="euclidean",
            cluster_selection_method="leaf",
            prediction_data=True
        )
    elif clust_name == 'kmeans':
        clust_config = BERTopicKMeans(n_clusters=int(n_clusters) if pd.notna(n_clusters) else None)
    else:
        raise ValueError(f"Unknown clustering method: {clust_name}")
    
    # Create the model
    vectorizer = CountVectorizer(ngram_range=(1, 2))
    ctfidf_model = ClassTfidfTransformer(bm25_weighting=True, reduce_frequent_words=True)
    representation_model = KeyBERTInspired()
    
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=dim_config,
        hdbscan_model=clust_config,
        vectorizer_model=vectorizer,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        min_topic_size=20,
        calculate_probabilities=True,
        verbose=False
    )
    
    # Fit the model
    topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)
    
    return topic_model, topics

def main():
    try:
        results_file = "bertopic_parameter_comparison_results.csv"
        
        # Check if results file exists
        if os.path.exists(results_file):
            print(f"Found existing results file: {results_file}")
            print("Loading results and proceeding to visualization...\n")
            
            # Load results
            results_df = pd.read_csv(results_file)
            results_df = results_df.sort_values('quality', ascending=False)
            
            # Get top 5 combinations
            top_5 = results_df.head(5)
            print("Top 5 parameter combinations by quality:")
            print(top_5[['embedding_model', 'dim_reduction', 'clustering', 'quality', 'coherence', 'diversity']])
            print("\n" + "="*80)
            
            # Load data for visualization
            texts, timestamps, original_texts, tokenized_texts = load_and_prepare_data()
            print(f"Processing {len(texts)} valid texts...\n")
            
            # Load embeddings
            embeddings_cache = load_embeddings(texts_len=len(texts))
            
            # Only visualize the n-th best combination
            row = top_5.iloc[4]
            idx = top_5.index[4]
            i = 5
            print(f"\n{'='*80}")
            print(f"PROCESSING ONLY THE N-TH BEST COMBINATION")
            print(f"{'='*80}\n")

            # # Visualize each of the top 5 combinations
            # for i, (idx, row) in enumerate(top_5.iterrows(), 1):

            print(f"\n{'='*80}")
            print(f"VISUALIZING TOP {i} COMBINATION")
            print(f"{'='*80}")
            print(f"Embedding: {row['embedding_model']}")
            print(f"Dim Reduction: {row['dim_reduction']}")
            print(f"Clustering: {row['clustering']}")
            print(f"Quality Score: {row['quality']:.6f}")
            print(f"Coherence: {row['coherence']:.6f}")
            print(f"Diversity: {row['diversity']:.6f}")
            print(f"{'='*80}\n")

            output_dir = f"visualizations/top_{i}"

            emb_name = row['embedding_model']
            if emb_name not in embeddings_cache:
                print(f"Warning: Embeddings for {emb_name} not found. Skipping...")
                # continue
                return

            embeddings = embeddings_cache[emb_name]

            try:
                print("Recreating model...")

                n_clusters = None
                if row['clustering'] == 'kmeans':
                    if 'n_topics' in row and not pd.isna(row['n_topics']):
                        n_clusters = int(row['n_topics'])

                topic_model, topics = recreate_model_from_params(
                    emb_name=row['embedding_model'],
                    dim_name=row['dim_reduction'],
                    clust_name=row['clustering'],
                    n_clusters=n_clusters,
                    embeddings=embeddings,
                    texts=texts
                )

                print(f"Model fitted with {len(set(topics)) - 1} topics\n")

                print(f"Creating visualizations in '{output_dir}'...")
                create_visualizations(
                    topic_model=topic_model,
                    texts=texts,
                    topics=topics,
                    timestamps=timestamps,
                    tokenized_texts=tokenized_texts,
                    output_dir=output_dir
                )

                model_dir = os.path.join(output_dir, 'model')
                topic_model.save(model_dir)

                topic_model.get_topic_info().to_csv(
                    os.path.join(output_dir, 'topic_info.csv'),
                    index=False
                )

                topic_words_data = []
                for topic_id, words in topic_model.get_topics().items():
                    if topic_id == -1:
                        continue
                    for word, prob in words:
                        topic_words_data.append({
                            "topic_id": topic_id,
                            "word": word,
                            "probability": prob
                        })

                pd.DataFrame(topic_words_data).to_csv(
                    os.path.join(output_dir, 'topic_word_probabilities.csv'),
                    index=False
                )

                pd.DataFrame({
                    "original_text": original_texts,
                    "cleaned_text": texts,
                    "topic": topics,
                    "comment_timestamp": timestamps
                }).to_csv(
                    os.path.join(output_dir, 'documents_with_topics.csv'),
                    index=False
                )

                print(f"\n✓ Top {i} visualization completed successfully!")

            except Exception as e:
                print(f"\n✗ Error creating visualization for top {i}: {e}")
                traceback.print_exc()
                # continue
                return

            print("\n" + "="*80)
            print("ALL VISUALIZATIONS COMPLETED")
            print("="*80)
            
            return

        
        # If results file doesn't exist, run the parameter search
        print("No existing results file found. Running parameter search...\n")
        
        # Load data (now returns tokenized_texts as well)
        texts, timestamps, original_texts, tokenized_texts = load_and_prepare_data()
        print(f"Processing {len(texts)} valid texts...")
        
        # Run unbiased grid search
        results = run_comprehensive_grid_search(texts, tokenized_texts)
        
        # Analyze results
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('quality', ascending=False)
        
        # Save results
        results_df.to_csv(results_file, index=False)
        print(f"\nComplete results saved to '{results_file}'")
        print("\nRun the script again to generate visualizations for the top 5 combinations.")
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
