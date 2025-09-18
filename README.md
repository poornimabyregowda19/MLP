# Neural Probabilistic Language Model (NPLM)

This project implements a Neural Probabilistic Language Model (NPLM) using PyTorch, designed for large text corpora. The model predicts the next word in a sequence given a context of previous words, following the approach introduced by Bengio et al.

## Features

- Efficient data processing for large text corpora
- Custom PyTorch Dataset and DataLoader for batching
- Neural network with embedding, hidden, and output layers
- Gradient clipping and learning rate scheduling for stable training
- Model checkpointing

## Project Structure

```
mlp/
├── dataset.py      # Data processing and dataset classes
├── model.py        # Neural network model definition
├── main.py         # Training script
├── requirements.txt
└── README.md
```

## Setup

1. **Create and activate a virtual environment (recommended):**
   ```sh
   uv venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

3. **Download NLTK data (if running for the first time):**
   ```python
   import nltk
   nltk.download('punkt')
   ```

## Usage

To train the model on the corpus:
```sh
python main.py
```

Model checkpoints will be saved every 5 epochs.

## Notes

- The model uses a context window (default: 15 words) for prediction.
- Training data is cached in `processed_data.pkl` for faster subsequent runs.
- Adjust hyperparameters in `main.py` as needed.

## References

- Bengio, Y., Ducharme, R., Vincent, P., & Jauvin,
https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf