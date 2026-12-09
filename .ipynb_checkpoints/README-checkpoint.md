# IMDb Sentiment Analysis with RNN

This project classifies IMDb movie reviews as **positive** or **negative** using a PyTorch recurrent neural network (RNN). The workflow is implemented in the Jupyter notebook `RNN_sentimentanalysis.ipynb` and covers data cleaning, feature extraction, model training, and evaluation.

## Overview

Given the text of a movie review, the model predicts whether its sentiment is positive or negative.

| Item | Details |
| --- | --- |
| Task | Binary text classification |
| Dataset | IMDb Dataset of 50K Movie Reviews |
| Input column | `review` |
| Target column | `sentiment` |
| Features | TF-IDF vectors with up to 5,000 terms |
| Model | PyTorch `nn.RNN` + fully connected output layer |
| Train/test split | 80% / 20% (`random_state=42`) |
| Training | 10 epochs, batch size 64, Adam optimizer |
| Recorded test accuracy | **85.70%** |

## Repository structure

```text
.
├── RNN_sentimentanalysis.ipynb   # End-to-end analysis and model training
├── IMDB_Dataset.csv              # Dataset file (download separately)
└── README.md
```

> The dataset is not included in this repository. Place `IMDB_Dataset.csv` in the same directory as the notebook before running it.

## Dataset

The notebook expects a CSV file named `IMDB_Dataset.csv` with the following columns:

| Column | Description | Example |
| --- | --- | --- |
| `review` | Raw text of an IMDb movie review | `"An engaging, well-acted film..."` |
| `sentiment` | Review label | `positive` or `negative` |

The original dataset contains 50,000 reviews. After duplicate reviews are removed, the notebook retains **49,582** rows.

## Requirements

- Python 3.10 or later
- Jupyter Notebook or JupyterLab
- pandas
- NLTK
- scikit-learn
- PyTorch

Install the Python packages with:

```bash
pip install pandas nltk scikit-learn torch jupyter
```

The notebook downloads these NLTK resources on first run:

```python
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
```

## How to run

1. Clone or download this repository.
2. Add `IMDB_Dataset.csv` beside `RNN_sentimentanalysis.ipynb`.
3. Create and activate a Python virtual environment (recommended).
4. Install the dependencies.
5. Start Jupyter:

   ```bash
   jupyter notebook
   ```

6. Open `RNN_sentimentanalysis.ipynb` and run all cells in order.

## Workflow

### 1. Load data and remove duplicates

The dataset is loaded with pandas, then duplicate rows are removed before preprocessing:

```python
df = pd.read_csv("IMDB_Dataset.csv")
df.drop_duplicates(inplace=True)
```

### 2. Clean and normalize review text

Each review passes through the following preprocessing steps:

1. Convert text to lowercase.
2. Remove URLs with a regular expression.
3. Remove punctuation and non-alphanumeric characters.
4. Remove HTML using a regular expression.
5. Tokenize text and remove English stop words.
6. Stem the remaining tokens with `PorterStemmer`.

Example of the transformation:

```text
Original:  "This movie was absolutely wonderful! Visit https://example.com"
Processed: "movi absolut wonder visit"
```

### 3. Encode labels and vectorize reviews

The target labels are converted from text to numeric values with `LabelEncoder`:

```text
negative → 0
positive → 1
```

Reviews are transformed with `TfidfVectorizer(max_features=5000)`. This creates a sparse TF-IDF feature matrix with one numerical feature per vocabulary term, capped at 5,000 terms.

### 4. Split data and prepare PyTorch loaders

The data is split into training and testing subsets:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

The sparse TF-IDF matrices are converted to dense NumPy arrays, then to PyTorch tensors. `TensorDataset` and `DataLoader` provide shuffled mini-batches of 64 samples for training and evaluation.

### 5. Build the model

The model contains:

- An `nn.RNN` layer with an input size of 5,000 and hidden size of 128.
- One recurrent layer (`num_layers=1`).
- A fully connected layer that maps the final hidden state to a single output logit.
- A sigmoid activation applied during training and evaluation to obtain a probability.

```python
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])
```

### 6. Train the model

Training runs for 10 epochs using:

- **Loss:** Binary cross-entropy (`BCELoss`)
- **Optimizer:** Adam with PyTorch default settings
- **Batch size:** 64
- **Activation:** Sigmoid applied to output logits before loss calculation

During each batch, the input tensor is reshaped with `unsqueeze(1)` to add a sequence-length dimension, followed by a standard forward pass, loss calculation, backpropagation, and optimizer update.

### 7. Evaluate performance

The notebook switches the model to evaluation mode, converts output probabilities to labels with a 0.5 threshold, and reports accuracy on the held-out test set.

The included notebook run reports:

```text
acc_score=85.70132096400121
```

Results can vary across runs because the notebook does not set random seeds for the train/test operations beyond the split, model initialization, or data-loader shuffling.

## Important implementation note

Although the project uses an RNN layer, it feeds each 5,000-value TF-IDF feature vector to the network as a sequence of length **one**. This means the model does not learn relationships across word positions, which is the main advantage of an RNN. In this implementation, the recurrent layer effectively acts as a nonlinear transformation of a bag-of-words feature vector.

For a sequence-aware RNN, replace TF-IDF features with token IDs, pad or truncate reviews to a fixed sequence length, and add an `nn.Embedding` layer before the RNN, LSTM, or GRU.

## Limitations and suggested improvements

- Preserve token order by using word-index sequences instead of TF-IDF vectors.
- Use `nn.BCEWithLogitsLoss()` and return raw logits from the model for improved numerical stability.
- Add a validation split and track average loss per epoch rather than the final batch loss only.
- Set seeds for Python, NumPy, and PyTorch to improve reproducibility.
- Use a stratified train/test split to preserve the class balance.
- Save the trained model and vectorizer for inference.
- Consider a GRU, LSTM, or pretrained transformer model for stronger text-classification performance.
- Improve stop-word removal by filtering token lists rather than replacing substrings in the original text.
- Remove HTML before punctuation removal so HTML-tag cleanup remains meaningful.

## License

Add a license appropriate for your intended use, such as the [MIT License](LICENSE).

## Acknowledgments

- IMDb Dataset of 50K Movie Reviews
- [PyTorch](https://pytorch.org/)
- [NLTK](https://www.nltk.org/)
- [scikit-learn](https://scikit-learn.org/)

## Author

Pesarakayala Ashwith Reddy
