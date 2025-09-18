import torch
import numpy as np
import re
import requests
from collections import Counter
from nltk.tokenize import sent_tokenize, word_tokenize


class LargeCorpusProcessor:
    """Process large text corpora for training"""
    
    def __init__(self, min_word_freq=5, max_vocab_size=50000):
        self.min_word_freq = min_word_freq
        self.max_vocab_size = max_vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0
        
    def download_gutenberg_texts(self):
        """Download sample texts from Project Gutenberg"""
        urls = [
            "https://www.gutenberg.org/files/2701/2701-0.txt",  # Moby Dick
            "https://www.gutenberg.org/files/1342/1342-0.txt",  # Pride and Prejudice  
            "https://www.gutenberg.org/files/11/11-0.txt",      # Alice in Wonderland
            "https://www.gutenberg.org/files/84/84-0.txt",      # Frankenstein
            "https://www.gutenberg.org/files/74/74-0.txt",      # Tom Sawyer
        ]
        
        texts = []
        for i, url in enumerate(urls):
            try:
                print(f"Downloading text {i+1}/5...")
                response = requests.get(url, timeout=30)
                if response.status_code == 200:
                    texts.append(response.text)
                else:
                    print(f"Failed to download {url}")
            except Exception as e:
                print(f"Error downloading {url}: {e}")
        
        return texts
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        # Remove Project Gutenberg headers/footers (rough approach)
        lines = text.split('\n')
        start_idx = 0
        end_idx = len(lines)
        
        for i, line in enumerate(lines):
            if '*** START OF' in line.upper():
                start_idx = i + 1
                break
        
        for i, line in enumerate(lines):
            if '*** END OF' in line.upper():
                end_idx = i
                break
        
        text = '\n'.join(lines[start_idx:end_idx])
        
        # Basic cleaning
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = re.sub(r'[^\w\s\.\,\!\?\;\:]', '', text)  # Keep basic punctuation
        
        return text.lower().strip()
    
    def build_vocabulary(self, texts):
        """Build vocabulary from texts"""
        print("Building vocabulary...")
        word_counts = Counter()
        
        for text in texts:
            sentences = sent_tokenize(text)
            for sentence in sentences:
                words = word_tokenize(sentence)
                word_counts.update(words)
        
        # Filter by frequency and limit vocabulary size
        filtered_words = [word for word, count in word_counts.items() 
                         if count >= self.min_word_freq]
        
        # Sort by frequency and limit size
        sorted_words = sorted(filtered_words, 
                            key=lambda w: word_counts[w], reverse=True)
        vocab = sorted_words[:self.max_vocab_size-2]  # -2 for UNK and PAD
        
        # Add special tokens
        vocab = ['<UNK>', '<PAD>'] + vocab
        
        # Create mappings
        self.word_to_idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self.vocab_size = len(vocab)
        
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Most frequent words: {vocab[2:12]}")  # Skip UNK and PAD
        
        return vocab
    
    def create_training_data(self, texts, context_size):
        """Create training contexts and targets"""
        print("Creating training data...")
        contexts = []
        targets = []
        
        for text in texts:
            sentences = sent_tokenize(text)
            for sentence in sentences:
                words = word_tokenize(sentence)
                if len(words) <= context_size:
                    continue
                
                # Convert words to indices
                word_indices = []
                for word in words:
                    idx = self.word_to_idx.get(word, 0)  # 0 is UNK
                    word_indices.append(idx)
                
                # Create context-target pairs
                for i in range(context_size, len(word_indices)):
                    context = word_indices[i-context_size:i]
                    target = word_indices[i]
                    contexts.append(context)
                    targets.append(target)
        
        print(f"Created {len(contexts)} training examples")
        return np.array(contexts), np.array(targets)