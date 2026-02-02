# Duplicate Document Detection using Python

If you ever worked with text documents, there is a high probability that you've had to deal with duplicate content at some point or the other. The process of manually scanning every document to detect duplicates is a tedious and, often, ineffective one. This presentation focuses on designing a machine learning model that not only identifies similar documents based on their text similarity, but also utilizes the documents' metadata to confirm that a pair of similar documents are indeed duplicates, thus reducing the need for any manual intervention in detecting duplicate documents. The solution is a 2-step process which involves calculating the text similarity between two documents, and subjecting the pair to a classifier for a verdict.

## Project Structure

```
Duplicate-Document-Detection-Meetup-Presentation/
├── README.md                                    # This file
├── requirements.txt                             # Python dependencies
├── Duplicate-Document-Detection-Demo.slides.html # Original presentation
├── src/                                         # Source code
│   ├── __init__.py                             # Package initialization
│   ├── data_loader.py                          # Data loading and preprocessing
│   ├── similarity.py                           # TF-IDF and cosine similarity
│   ├── classifier.py                           # Decision tree classifier
│   └── pipeline.py                             # Complete detection pipeline
├── examples/                                    # Example scripts
│   ├── demo.py                                 # Full demo matching presentation
│   └── quick_start.py                          # Quick start example
└── models/                                      # Saved models directory
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Duplicate-Document-Detection-Meetup-Presentation

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```python
from src import DuplicateDetectionPipeline

# Create pipeline with 87% similarity threshold
pipeline = DuplicateDetectionPipeline(similarity_threshold=0.87)

# Run the complete pipeline
results = pipeline.run_pipeline(corpus_size=11000)

# Access results
print(f"Candidate duplicates: {len(results['candidate_duplicates'])}")
print(f"Predicted duplicates: {len(results['predicted_duplicates'])}")
```

Or run the examples:

```bash
# Full demo
python examples/demo.py

# Quick start
python examples/quick_start.py
```

## A Sneak-peek into the solution:

### Text Similarity - Candidate Duplicates
When a new document enters the workflow, a cosine similarity score is calculated between the new document and every other document in the corpus. Document pairs that have similarity scores greater than a set threshold are filtered as 'Candidate Duplicates'. This filtering means that we are ready to accept that all the pairs that have similarity scores lesser than our set similarity threshold are not duplicates.

### Classifier
These candidate duplicates will now be subjected to a trained classifier which will classify pairs of documents as duplicates based on their metadata features. Our classifier is a decision tree classification model that is trained on labeled duplicate documents and labeled non-duplicate documents, along with their corresponding similarity scores and metadata features like the document lengths, filing dates, document types etc.

### High Similarity Non-Duplicates
The main reason behind using a classifier layer on top of cosine similarity scores is the way in which some press release documents/mandatory disclosures/news articles etc are filed. Documents which need to be filed every month/quarter under a specific format with minor changes in data, cannot be considered as duplicates, although they might have high text similarity.

## Glossary of Terms

| Term | Description |
|------|-------------|
| **Document** | A news article or text document |
| **Corpus** | A collection of documents (news articles) |
| **TF-IDF Score** | A statistic that determines how important a word is to a particular document when compared against several documents in the corpus |
| **Corpus TF-IDF Matrix** | A matrix of TF-IDF scores for every document against every word in the corpus |
| **Cosine Similarity** | A score that measures similarity between two vectors (TF-IDF vectors) by taking the cosine of the angle between those vectors |
| **Similarity Threshold** | A cut off on similarity score (typically 5th percentile of labeled duplicate pairs) |
| **Candidate Duplicates** | Pairs of documents with similarity scores greater than the threshold |
| **Classifier** | A decision tree model trained on labeled pairs with metadata features |
| **High Similarity Non-duplicates** | Pairs with high similarity but filed too far apart (different quarters) |

## Module Documentation

### DataLoader (`src/data_loader.py`)

Handles loading and preprocessing of document data:

```python
from src import DataLoader

loader = DataLoader()
loader.load_20newsgroups()
metadata = loader.create_metadata()
corpus, corpus_keys, test, test_keys = loader.split_corpus_test()
```

### SimilarityCalculator (`src/similarity.py`)

Calculates TF-IDF vectors and cosine similarity:

```python
from src import SimilarityCalculator

calc = SimilarityCalculator()
calc.fit_corpus(corpus)
calc.transform_test(test)
similarity_scores = calc.calculate_similarity(corpus_keys, test_keys)
candidates = calc.filter_candidate_duplicates(similarity_scores, threshold=0.87)
```

### DuplicateClassifier (`src/classifier.py`)

Decision tree classifier for confirming duplicates:

```python
from src import DuplicateClassifier

classifier = DuplicateClassifier()
features = classifier.prepare_features(candidates, metadata, target_names)
features = classifier.encode_groups(features, target_names)
classifier.fit(X_train, y_train)
predictions = classifier.predict(features)
```

### DuplicateDetectionPipeline (`src/pipeline.py`)

Complete end-to-end pipeline:

```python
from src import DuplicateDetectionPipeline

pipeline = DuplicateDetectionPipeline(similarity_threshold=0.87)
results = pipeline.run_pipeline(corpus_size=11000)
```

## Dataset

This project uses the **20 Newsgroups dataset** from scikit-learn for demonstration:
- 11,314 news articles
- 20 different news categories
- ~9,840 unique documents

## Algorithm Details

### Step 1: Text Similarity

1. Build TF-IDF matrix for corpus documents
2. Transform test documents using the same vectorizer
3. Calculate cosine similarity between all test-corpus pairs
4. Filter pairs above similarity threshold (default: 0.87)

### Step 2: Classification

1. Merge document metadata (length, date, group)
2. Calculate derived features:
   - `Same_Group`: Whether documents are in the same category
   - `Length_Difference`: Absolute difference in document lengths
   - `Date_Difference`: Absolute difference in filing dates (days)
3. One-hot encode categorical group features
4. Apply decision tree classifier

### Decision Tree Logic

The classifier learns rules like:
- Similarity > 0.97 AND Date_Difference > 30 days → NOT duplicate
- Otherwise → Duplicate

This handles "High Similarity Non-Duplicates" - documents with similar content filed in different periods.

## License

MIT License
