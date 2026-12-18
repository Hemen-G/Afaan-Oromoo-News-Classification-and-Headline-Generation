# Afaan Oromoo News Classification and Headline Generation

An NLP-based project for automatically classifying Afaan Oromoo news articles and generating meaningful headlines using transformer-based language models.

---

## 📌 1. Project Overview

Afaan Oromoo is one of the major languages spoken in Ethiopia. However, the availability of Natural Language Processing (NLP) resources and language-processing applications remains limited compared to many widely supported languages.

This project aims to develop an NLP system that processes Afaan Oromoo news articles through two main tasks:

1. **News Classification:** Automatically categorizing news articles into predefined categories.
2. **Automatic Headline Generation:** Generating meaningful and relevant headlines based on the content of news articles.

The project uses pretrained transformer-based language models to explore effective approaches to Afaan Oromoo text understanding and generation.

## 🎯 2. Project Objectives

The main objectives of this project are to:

- Collect Afaan Oromoo news articles from different online sources.
- Prepare and preprocess the collected news data.
- Develop structured datasets for classification and headline generation.
- Fine-tune pretrained transformer models for both NLP tasks.
- Evaluate the performance of the developed models.
- Build a web-based application that integrates both functionalities.

## 📰 3. Dataset Collection and Preparation

### 3.1. Data Collection

The dataset was collected using two approaches:

**1. Web Scraping with Scrapy**

Scrapy, a Python web scraping framework, was used to collect Afaan Oromoo news articles from online news platforms.

**2. Hugging Face Datasets**

Additional Afaan Oromoo news data was obtained from publicly available datasets hosted on the Hugging Face platform.

### 3.2. News Sources

The project uses news articles collected from the following sources:

- BBC Afaan Oromoo
- Ethiopian News Agency (ENA)
- Fana Media

### 3.3. Dataset Description

The prepared dataset contains **5,138 Afaan Oromoo news articles**. Each record includes information such as:

- Headline
- Full article text
- News category
- News source

The data was organized into separate datasets according to the requirements of the two NLP tasks.

### 3.4. Dataset Files

| Dataset File | Description | Records |
|---|---|---:|
| `afaan_oromoo_model_dataset.csv` | Main prepared dataset | 5,138 |
| `afaan_oromoo_model_dataset.xlsx` | Excel version of the main dataset | 5,138 |
| `classification.csv` | Dataset for news classification | 4,990 |
| `generation.csv` | Dataset for headline generation | 5,138 |

### 3.5. News Categories

The classification dataset contains five news categories:

- Politics
- Sports
- Technology
- Health
- Business

The categories are approximately balanced, with around 1,000 articles per category.

The entertainment category was excluded from the classification dataset because it contained substantially fewer examples than the other categories.

### 3.6. Dataset Splitting

The classification dataset was divided into three subsets using stratified sampling to maintain the distribution of news categories.

| Dataset | Articles | Percentage |
|---|---:|---:|
| Training | 3,493 | 70% |
| Validation | 748 | 15% |
| Testing | 749 | 15% |
| **Total** | **4,990** | **100%** |

The generation dataset contains 5,138 article–headline pairs and is prepared separately for the headline-generation task.

## 🧹 4. Data Preprocessing

The collected dataset underwent several preprocessing operations to improve text quality and consistency.

The preprocessing activities included:

- Unicode normalization using NFC.
- Removal of URLs and email addresses.
- Cleaning repeated punctuation and unwanted characters.
- Correction of unnecessary whitespace.
- Inspection of missing and empty values.
- Removal of duplicate article content.
- Preparation of separate datasets for classification and headline generation.

The cleaned datasets were stored in CSV and Excel formats for further experimentation.

## 🤖 5. Model Development

The project uses pretrained transformer-based language models to perform the two NLP tasks.

### 5.1. News Classification

**Selected Model: AfriBERTa-large**

AfriBERTa-large was selected as the pretrained language model for Afaan Oromoo news classification.

It is based on the XLM-RoBERTa architecture and provides contextual representations of text.

#### Model Configuration

| Parameter | Value |
|---|---|
| Model | AfriBERTa-large |
| Architecture | XLM-RoBERTa |
| Transformer Layers | 10 |
| Hidden Size | 768 |
| Attention Heads | 6 |
| Vocabulary Size | 70,006 |
| Maximum Position Embeddings | 514 |

#### Handling Long Articles

Some news articles exceed the maximum input length supported by AfriBERTa. To preserve the complete article content, a chunking strategy was implemented.

The strategy includes:

- Maximum content tokens per chunk: 512.
- Special tokens: `<s>` and `</s>`.
- Chunk overlap: None.
- Original article IDs and category labels are preserved.
- Every chunk remains associated with its original article.

The classification dataset contains 4,990 articles, which were divided into 7,077 chunks.

| Dataset | Original Articles | Generated Chunks |
|---|---:|---:|
| Training | 3,493 | 4,953 |
| Validation | 748 | 1,064 |
| Testing | 749 | 1,060 |
| **Total** | **4,990** | **7,077** |

#### Classification Model Architecture

The proposed classification architecture consists of three main components:

**1. AfriBERTa Encoder**

The pretrained AfriBERTa encoder extracts contextual representations from each article chunk.

**2. Attention-Based Chunk Pooling**

An attention mechanism learns the relative importance of different chunks and combines their representations into a single article representation.

This allows the model to consider the contribution of different parts of long articles.

**3. Classification Head**

A classification layer receives the combined article representation and predicts one of the five news categories.

The model produces one final classification prediction per original article, regardless of the number of chunks.

### 5.2. Automatic Headline Generation

**Selected Model: mT5-small**

The headline-generation component aims to generate meaningful and relevant Afaan Oromoo headlines based on the content of news articles.

The prepared generation dataset contains 5,138 article–headline pairs.

The planned development process includes:

- Preparing article–headline input and target pairs.
- Tokenizing article content and target headlines.
- Fine-tuning the pretrained mT5-small model.
- Generating headlines from unseen news articles.
- Evaluating the quality of generated headlines.

The generated headlines will be evaluated using appropriate text-generation metrics, including ROUGE.

## 🛠️ 6. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Scrapy | Web scraping and news data collection |
| Hugging Face Datasets | Obtaining publicly available datasets |
| Pandas | Dataset processing and manipulation |
| NumPy | Numerical operations |
| PyTorch | Deep learning and model training |
| Hugging Face Transformers | Pretrained transformer models |
| AfriBERTa-large | News classification |
| mT5-small | Headline generation |
| Scikit-learn | Dataset splitting and evaluation |
| SentencePiece | Subword tokenization |
| Google Colab | Model development and GPU experiments |
| Streamlit | Planned web application |
| Git and GitHub | Version control and project management |

## 📂 7. Project Structure

The repository is organized as follows. Some folders and files represent planned components that will be added as development progresses.

```text
Afaan-Oromoo-News-Classification-and-Headline-Generation/
│
├── cleaned_dataset/
│   ├── afaan_oromoo_model_dataset.csv
│   ├── afaan_oromoo_model_dataset.xlsx
│   ├── classification.csv
│   └── generation.csv
│
├── data/
│   └── masakhanews_orm/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── notebooks/
│   ├── data_collection.ipynb
│   ├── data_preprocessing.ipynb
│   ├── dataset_preparation.ipynb
│   ├── classification.ipynb
│   └── headline_generation.ipynb
│
├── src/
│   ├── preprocessing/
│   ├── classification/
│   ├── generation/
│   └── evaluation/
│
├── app/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 💻 8. Development Environment and Installation

The project is developed using Python and Google Colab.

The classification experiments use a Tesla T4 GPU with approximately 14.56 GB of GPU memory.

### Requirements

The main Python libraries include:

```bash
pip install torch transformers
pip install pandas numpy scikit-learn
pip install scrapy sentencepiece huggingface_hub
```

Additional dependencies will be included as the headline-generation and web application components are implemented.

## 📊 9. Model Evaluation

The models will be evaluated using appropriate metrics for each NLP task.

### News Classification

The classification model will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Automatic Headline Generation

The headline-generation model will be evaluated using:

- ROUGE-1
- ROUGE-2
- ROUGE-L

The final evaluation will use the held-out test data.

## 📍 10. Project Development Status

The project is currently under development.

| Component | Status |
|---|---|
| Dataset collection | Completed |
| Data cleaning and preprocessing | Completed |
| Classification dataset preparation | Completed |
| Generation dataset preparation | Completed |
| Stratified dataset splitting | Completed |
| AfriBERTa tokenizer evaluation | Completed |
| Article chunking | Completed |
| AfriBERTa encoder loading | Completed |
| Attention-based classification architecture | Implemented |
| Classification model training | Pending |
| Classification model evaluation | Pending |
| Headline-generation model | Planned |
| Headline-generation evaluation | Pending |
| Web application development | Planned |

## 🔮 11. Future Improvements

Future development will focus on:

- Completing fine-tuning of the AfriBERTa classification model.
- Comparing attention-based pooling with mean pooling.
- Improving classification performance through experimentation.
- Implementing and fine-tuning the headline-generation model.
- Evaluating generated headlines.
- Integrating both NLP tasks into one web application.
- Exploring further improvements in Afaan Oromoo NLP.

## 👥 12. Contributors

This project is developed as an academic Natural Language Processing project by Software Engineering students at:

**Adama Science and Technology University (ASTU), Ethiopia.**

## 📄 13. License and Data Usage

A software license has not yet been specified for this repository.

The collected news articles originate from external news publishers and publicly available datasets. Their original ownership and applicable usage terms remain with their respective sources.

Users should consult the original sources and applicable dataset terms before redistributing or using the collected data.

---

**Afaan Oromoo News Classification and Headline Generation**

*Exploring Natural Language Processing for Afaan Oromoo.*
