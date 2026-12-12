# IMDb Movie Genre Classifier (RNN)

A standalone Streamlit web application that predicts movie genres from plot summaries using a Keras `SimpleRNN` model trained on `imdb_dataset.csv`.

## Screenshot

![Genre Prediction Result](screenshots/app_prediction.png)

## Model Architecture

Trained in `IMDB_RNN_Project.ipynb` with the following pipeline:

- Text normalization: lowercase + strip non-alphabetic characters (`[^a-zA-Z ]`)
- `Tokenizer(num_words=5000)` with `pad_sequences(..., maxlen=200)`
- `Embedding(input_dim=5000, output_dim=64)`
- `SimpleRNN(64)` -> `Dense(32, activation="relu")` -> `Dense(202, activation="softmax")`

> Note: Multi-label genre combinations across 202 unique genre labels make this a challenging classification task (~7.5% exact-match test accuracy across 5 training epochs).

## Project Structure

```text
imdb_rnn_web_app/
├── frontend/
│   ├── app.py                  # Standalone Streamlit interface
│   ├── tokenizer.pkl           # Fitted Keras tokenizer
│   ├── label_encoder.pkl       # Fitted scikit-learn LabelEncoder
│   └── model/
│       └── imdb_rnn_model.keras
├── IMDB_RNN_Project.ipynb      # Training notebook
├── imdb_dataset.csv            # Dataset used for training
├── requirements.txt
└── runtime.txt
```

## Running Locally

```bash
git clone https://github.com/WardaAhad/imdb_rnn_web_app.git
cd imdb_rnn_web_app
pip install -r requirements.txt
streamlit run frontend/app.py
```
