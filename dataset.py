import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import re
import requests
from collections import Counter
from nltk.tokenize import sent_tokenize, word_tokenize



class TextDataset(Dataset):
    """Dataset class for handling large text corpora"""
    
    def __init__(self, contexts, targets):
        self.contexts = torch.tensor(contexts, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)
    
    def __len__(self):
        return len(self.contexts)
    
    def __getitem__(self, idx):
        return self.contexts[idx], self.targets[idx]


