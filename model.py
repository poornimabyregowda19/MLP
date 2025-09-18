import torch
import torch.nn as nn

class NeuralProbabilisticLM(nn.Module):
    """
    Enhanced Neural Probabilistic Language Model for larger datasets
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim, context_size, dropout=0.2):
        super(NeuralProbabilisticLM, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.context_size = context_size
        
        # Word embeddings (matrix C in the paper)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # Hidden layer
        self.hidden = nn.Linear(context_size * embedding_dim, hidden_dim)
        
        # Output layer with direct connections
        self.output = nn.Linear(hidden_dim + context_size * embedding_dim, vocab_size)
        
        # Regularization
        self.dropout = nn.Dropout(dropout)
        self.tanh = nn.Tanh()
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        # Initialize embeddings with small random values
        nn.init.uniform_(self.embeddings.weight, -0.1, 0.1)
        # Initialize linear layers
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.output.bias)
    
    def forward(self, context):
        # Get embeddings and flatten
        embeds = self.embeddings(context).view(context.size(0), -1)
        embeds = self.dropout(embeds)
        
        # Hidden layer
        hidden_out = self.tanh(self.hidden(embeds))
        hidden_out = self.dropout(hidden_out)
        
        # Combine embeddings with hidden output (direct connections)
        combined = torch.cat([embeds, hidden_out], dim=1)
        
        # Output layer
        output = self.output(combined)
        return output

