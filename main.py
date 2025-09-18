import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
from collections import Counter, defaultdict
import requests
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
import re
import time
from model import NeuralProbabilisticLM
from processor import LargeCorpusProcessor
from dataset import TextDataset


# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('gutenberg', quiet=True)
except:
    pass


def train_large_model():
    """Train the model on large corpus"""
    
    # Initialize processor
    processor = LargeCorpusProcessor(min_word_freq=10, max_vocab_size=20000)
    
    # Check if we have cached data
    if os.path.exists('processed_data.pkl'):
        print("Loading cached data...")
        with open('processed_data.pkl', 'rb') as f:
            data = pickle.load(f)
            contexts, targets = data['contexts'], data['targets']
            processor.word_to_idx = data['word_to_idx']
            processor.idx_to_word = data['idx_to_word']
            processor.vocab_size = data['vocab_size']
    else:
        # Download and process texts
        print("Downloading texts...")
        raw_texts = processor.download_gutenberg_texts()
        
        if not raw_texts:
            print("No texts downloaded. Using fallback corpus...")
            # Fallback to NLTK corpus if available
            try:
                from nltk.corpus import gutenberg
                raw_texts = [gutenberg.raw(file) for file in gutenberg.fileids()[:5]]
            except:
                # Final fallback - generate synthetic data
                raw_texts = generate_synthetic_corpus()
        
        # Clean texts
        cleaned_texts = [processor.clean_text(text) for text in raw_texts]
        
        # Build vocabulary
        vocab = processor.build_vocabulary(cleaned_texts)
        
        # Create training data
        context_size = 15  # Look at 15 previous words for better long-range dependencies
        contexts, targets = processor.create_training_data(cleaned_texts, context_size)
        
        # Cache processed data
        with open('processed_data.pkl', 'wb') as f:
            pickle.dump({
                'contexts': contexts,
                'targets': targets,
                'word_to_idx': processor.word_to_idx,
                'idx_to_word': processor.idx_to_word,
                'vocab_size': processor.vocab_size
            }, f)
    
    print(f"Total training examples: {len(contexts)}")
    print(f"Vocabulary size: {processor.vocab_size}")
    
    print("contexts shape:", np.array(contexts).shape)
    print("targets shape:", np.array(targets).shape)

    # Model parameters
    embedding_dim = 100
    hidden_dim = 200
    context_size = contexts.shape[1]
    batch_size = 512
    
    # Create model
    model = NeuralProbabilisticLM(
        vocab_size=processor.vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        context_size=context_size,
        dropout=0.3
    )
    
    # Setup training
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Create dataset and dataloader
    dataset = TextDataset(contexts, targets)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    # Optimizer and loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)
    
    # Training loop
    model.train()
    num_epochs = 20
    print_every = len(dataloader) // 4
    
    for epoch in range(num_epochs):
        total_loss = 0
        start_time = time.time()
        
        for batch_idx, (contexts_batch, targets_batch) in enumerate(dataloader):
            contexts_batch = contexts_batch.to(device)
            targets_batch = targets_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(contexts_batch)
            loss = criterion(outputs, targets_batch)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % print_every == 0:
                elapsed = time.time() - start_time
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(dataloader)}, '
                      f'Loss: {loss.item():.4f}, Time: {elapsed:.2f}s')
        
        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}')
        
        # Save model checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab_mappings': {
                    'word_to_idx': processor.word_to_idx,
                    'idx_to_word': processor.idx_to_word
                }
            }, f'model_checkpoint_epoch_{epoch+1}.pth')
    
    return model, processor

def generate_synthetic_corpus():
    """Generate a larger synthetic corpus as fallback"""
    
    templates = [
        "the {animal} is {action} in the {place}",
        "a {animal} was {action} in a {place}",
        "{person} saw the {animal} {action} near the {place}",
        "the {adjective} {animal} {action} quickly through the {place}",
        "{person} found a {adjective} {object} in the {place}",
    ]
    
    animals = ["cat", "dog", "bird", "mouse", "rabbit", "fox", "deer", "bear", "wolf"]
    actions = ["running", "walking", "jumping", "sleeping", "eating", "playing", "hiding"]
    places = ["garden", "forest", "house", "park", "field", "river", "mountain", "cave"]
    people = ["john", "mary", "alice", "bob", "sarah", "david", "emma", "james"]
    adjectives = ["big", "small", "beautiful", "old", "young", "fast", "slow", "happy"]
    objects = ["book", "chair", "table", "car", "bicycle", "phone", "computer", "bag"]
    
    import random
    random.seed(42)
    
    corpus = []
    for _ in range(100000):  # Generate 100k sentences
        template = random.choice(templates)
        sentence = template.format(
            animal=random.choice(animals),
            action=random.choice(actions),
            place=random.choice(places),
            person=random.choice(people),
            adjective=random.choice(adjectives),
            object=random.choice(objects)
        )
        corpus.append(sentence)
    
    return [' '.join(corpus)]

def debug_model_dimensions(model, processor):
    """Debug function to check model dimensions and data compatibility"""
    print("\n" + "="*50)
    print("MODEL DIMENSION DEBUG")
    print("="*50)
    
    print(f"Model context size: {model.context_size}")
    print(f"Model embedding dim: {model.embedding_dim}")
    print(f"Expected input size: {model.context_size * model.embedding_dim}")
    print(f"Vocabulary size: {model.vocab_size}")
    
    # Test with a sample input
    device = next(model.parameters()).device
    sample_context = torch.randint(0, min(100, model.vocab_size), 
                                 (1, model.context_size), device=device)
    
    try:
        with torch.no_grad():
            embeds = model.embeddings(sample_context)
            print(f"Embeddings shape: {embeds.shape}")
            
            embeds_flat = embeds.view(embeds.size(0), -1)
            print(f"Flattened embeddings shape: {embeds_flat.shape}")
            
            hidden_out = model.hidden(embeds_flat)
            print(f"Hidden output shape: {hidden_out.shape}")
            
            print("✓ Model dimensions are consistent")
            
    except Exception as e:
        print(f"✗ Dimension error: {e}")

def evaluate_model(model, processor, num_examples=10):
    """Evaluate the trained model with sophisticated test contexts"""
    model.eval()
    device = next(model.parameters()).device
    
    # First run debug to check dimensions
    debug_model_dimensions(model, processor)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Sophisticated test contexts that benefit from long context
    test_contexts = [
        # Story narrative with character consistency
        ["once", "upon", "a", "time", "there", "lived", "a", "young", "princess", "named", "elizabeth", "who", "was", "known", "for"],
        
        # Technical description with domain-specific language
        ["the", "machine", "learning", "algorithm", "processes", "input", "data", "by", "first", "converting", "words", "into", "numerical", "vector", "representations"],
        
        # Dialogue with speaker attribution
        ["john", "said", "to", "his", "friend", "mary", "that", "he", "would", "meet", "her", "at", "the", "library", "tomorrow"],
        
        # Complex sentence with multiple clauses
        ["the", "old", "oak", "tree", "that", "had", "been", "standing", "in", "the", "village", "square", "for", "over", "hundred"],
        
        # Scientific/academic context
        ["according", "to", "recent", "research", "published", "in", "the", "journal", "of", "computational", "linguistics", "neural", "networks", "can", "effectively"],
        
        # Historical narrative
        ["during", "the", "industrial", "revolution", "in", "the", "nineteenth", "century", "many", "workers", "moved", "from", "rural", "areas", "to"],
        
        # Conditional reasoning
        ["if", "the", "weather", "is", "sunny", "tomorrow", "and", "the", "temperature", "rises", "above", "twenty", "degrees", "celsius", "we"],
        
        # Emotional/psychological context
        ["after", "losing", "his", "job", "thomas", "felt", "devastated", "and", "uncertain", "about", "his", "future", "but", "slowly", "began"],
        
        # Legal/formal language
        ["the", "contract", "stipulates", "that", "all", "parties", "involved", "must", "comply", "with", "the", "terms", "and", "conditions", "as"],
        
        # Medical/healthcare context
        ["the", "patient", "complained", "of", "severe", "headaches", "and", "nausea", "which", "had", "persisted", "for", "several", "days", "leading"],
        
        # Literary/poetic style
        ["beneath", "the", "starlit", "sky", "where", "moonbeams", "dance", "upon", "the", "tranquil", "waters", "of", "the", "ancient", "lake"],
        
        # Business/corporate context
        ["the", "quarterly", "financial", "report", "indicates", "that", "revenue", "has", "increased", "by", "fifteen", "percent", "compared", "to", "last"],
        
        # Educational/instructional
        ["to", "solve", "this", "mathematical", "problem", "students", "should", "first", "identify", "the", "relevant", "variables", "and", "then", "apply"],
        
        # News/journalism style
        ["breaking", "news", "reports", "suggest", "that", "the", "newly", "elected", "mayor", "plans", "to", "implement", "significant", "changes", "to"]
    ]
    
    print(f"Testing with context size: {model.context_size}")
    print(f"Evaluating {len(test_contexts)} diverse contexts...")
    
    successful_tests = 0
    
    for i, context_words in enumerate(test_contexts, 1):
        try:
            # Ensure context fits the model's expected size
            if len(context_words) < model.context_size:
                # Pad with <PAD> tokens if context is too short
                pad_length = model.context_size - len(context_words)
                padded_context = ["<PAD>"] * pad_length + context_words
            elif len(context_words) > model.context_size:
                # Take the last context_size words if too long
                padded_context = context_words[-model.context_size:]
            else:
                padded_context = context_words
            
            # Check if all words are in vocabulary, replace unknown with <UNK>
            context_indices = []
            unknown_count = 0
            for word in padded_context:
                if word in processor.word_to_idx:
                    context_indices.append(processor.word_to_idx[word])
                else:
                    context_indices.append(processor.word_to_idx.get('<UNK>', 0))
                    unknown_count += 1
            
            # Skip if too many unknown words
            if unknown_count > len(padded_context) // 2:
                print(f"\n{i}. Skipping context due to too many unknown words ({unknown_count}/{len(padded_context)})")
                continue
            
            context_tensor = torch.tensor([context_indices], device=device)
            
            with torch.no_grad():
                outputs = model(context_tensor)
                probs = torch.softmax(outputs, dim=1)
                top_probs, top_indices = torch.topk(probs[0], 5)
            
            # Display context type based on content
            context_type = get_context_type(context_words)
            
            print(f"\n{i}. Context Type: {context_type}")
            print(f"   Context: ...{' '.join(context_words[-10:])}")  # Show last 10 words
            print(f"   Unknown words: {unknown_count}/{len(padded_context)}")
            print("   Top predictions:")
            for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
                word = processor.idx_to_word[idx.item()]
                print(f"     {rank}. {word}: {prob.item():.4f}")
            
            successful_tests += 1
            
        except Exception as e:
            print(f"\n{i}. Error processing context: {e}")
            print(f"   Context length: {len(context_words)}")
            continue
    
    print(f"\nSuccessfully evaluated {successful_tests}/{len(test_contexts)} contexts")

def get_context_type(context_words):
    """Classify context type based on content"""
    context_str = ' '.join(context_words).lower()
    
    if any(word in context_str for word in ['princess', 'king', 'castle', 'dragon']):
        return "Fantasy/Fairy Tale"
    elif any(word in context_str for word in ['algorithm', 'data', 'neural', 'computer']):
        return "Technical/ML"
    elif any(word in context_str for word in ['said', 'told', 'asked', 'replied']):
        return "Dialogue/Speech"
    elif any(word in context_str for word in ['research', 'study', 'journal', 'published']):
        return "Academic/Scientific"
    elif any(word in context_str for word in ['contract', 'legal', 'terms', 'comply']):
        return "Legal/Formal"
    elif any(word in context_str for word in ['patient', 'symptoms', 'medical', 'diagnosis']):
        return "Medical/Healthcare"
    elif any(word in context_str for word in ['revenue', 'quarterly', 'business', 'financial']):
        return "Business/Corporate"
    elif any(word in context_str for word in ['century', 'revolution', 'historical', 'ancient']):
        return "Historical"
    elif any(word in context_str for word in ['moonbeams', 'starlit', 'tranquil', 'poetic']):
        return "Literary/Poetic"
    elif any(word in context_str for word in ['breaking', 'news', 'reports', 'mayor']):
        return "News/Journalism"
    elif any(word in context_str for word in ['students', 'solve', 'problem', 'apply']):
        return "Educational"
    elif any(word in context_str for word in ['if', 'then', 'condition', 'weather']):
        return "Conditional/Logical"
    else:
        return "General Narrative"

def analyze_context_benefits(model, processor):
    """Analyze how larger context size benefits different types of predictions"""
    model.eval()
    device = next(model.parameters()).device
    
    print("\n" + "="*60)
    print("CONTEXT SIZE BENEFIT ANALYSIS")
    print("="*60)
    
    # Test cases that specifically benefit from long context
    long_context_tests = [
        {
            "description": "Character Consistency in Narrative",
            "full_context": ["once", "upon", "a", "time", "princess", "elizabeth", "lived", "in", "a", "castle", "she", "was", "known", "for", "her"],
            "expected_domain": ["wisdom", "beauty", "kindness", "intelligence", "courage"]
        },
        {
            "description": "Technical Domain Consistency",
            "full_context": ["machine", "learning", "algorithms", "process", "large", "datasets", "using", "neural", "networks", "to", "extract", "meaningful", "patterns", "and", "make"],
            "expected_domain": ["predictions", "classifications", "inferences", "decisions"]
        },
        {
            "description": "Academic Writing Style",
            "full_context": ["according", "to", "recent", "research", "published", "in", "nature", "scientists", "have", "discovered", "that", "climate", "change", "significantly", "affects"],
            "expected_domain": ["ecosystems", "biodiversity", "temperatures", "weather", "species"]
        },
        {
            "description": "Legal Document Formality",
            "full_context": ["the", "contract", "hereby", "stipulates", "that", "all", "parties", "involved", "shall", "comply", "with", "the", "terms", "and", "conditions"],
            "expected_domain": ["specified", "outlined", "mentioned", "stated", "detailed"]
        },
        {
            "description": "Long-range Subject-Verb Agreement",
            "full_context": ["the", "collection", "of", "books", "that", "were", "donated", "by", "the", "local", "community", "members", "last", "month", "was"],
            "expected_domain": ["catalogued", "organized", "stored", "displayed", "appreciated"]
        }
    ]
    
    for i, test_case in enumerate(long_context_tests, 1):
        print(f"\n{i}. {test_case['description']}")
        context = test_case['full_context']
        
        # Ensure context fits model size
        if len(context) < model.context_size:
            pad_length = model.context_size - len(context)
            padded_context = ["<PAD>"] * pad_length + context
        else:
            padded_context = context[-model.context_size:]
        
        # Check vocabulary coverage
        if all(word in processor.word_to_idx for word in padded_context):
            context_indices = [processor.word_to_idx[word] for word in padded_context]
            context_tensor = torch.tensor([context_indices], device=device)
            
            with torch.no_grad():
                outputs = model(context_tensor)
                probs = torch.softmax(outputs, dim=1)
                top_probs, top_indices = torch.topk(probs[0], 10)
            
            print(f"   Context: ...{' '.join(context[-8:])}")
            print("   Top predictions:")
            
            # Check if expected domain words appear in top predictions
            domain_hits = 0
            for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
                word = processor.idx_to_word[idx.item()]
                is_expected = word in test_case.get('expected_domain', [])
                marker = " ✓" if is_expected else ""
                print(f"     {rank:2}. {word:12} ({prob.item():.4f}){marker}")
                if is_expected:
                    domain_hits += 1
            
            print(f"   Domain relevance: {domain_hits}/10 predictions match expected domain")
        else:
            print("   Skipped due to vocabulary coverage issues")

def compare_context_lengths(model, processor):
    """Compare predictions with different context lengths"""
    model.eval()
    device = next(model.parameters()).device
    
    print("\n" + "="*60)
    print("CONTEXT LENGTH COMPARISON")
    print("="*60)
    
    test_sentence = ["the", "young", "scientist", "who", "had", "been", "working", "on", 
                    "artificial", "intelligence", "research", "for", "many", "years", "finally"]
    
    # Test with different context lengths (simulated by padding)
    context_lengths = [5, 10, 15] if model.context_size >= 15 else [3, 5, model.context_size]
    
    print(f"Test sentence: {' '.join(test_sentence)}")
    print("\nPredictions by context length:")
    
    for ctx_len in context_lengths:
        if ctx_len <= len(test_sentence):
            # Take the last ctx_len words
            context = test_sentence[-ctx_len:]
            
            # Pad to model's expected context size
            if len(context) < model.context_size:
                pad_length = model.context_size - len(context)
                padded_context = ["<PAD>"] * pad_length + context
            else:
                padded_context = context
            
            if all(word in processor.word_to_idx for word in padded_context):
                context_indices = [processor.word_to_idx[word] for word in padded_context]
                context_tensor = torch.tensor([context_indices], device=device)
                
                with torch.no_grad():
                    outputs = model(context_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    top_probs, top_indices = torch.topk(probs[0], 5)
                
                print(f"\nContext length {ctx_len}: ...{' '.join(context)}")
                for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
                    word = processor.idx_to_word[idx.item()]
                    print(f"  {rank}. {word}: {prob.item():.4f}")

if __name__ == "__main__":
    print("Training Neural Probabilistic Language Model on Large Corpus")
    print("=" * 60)
    
    # Train model
    model, processor = train_large_model()
    
    # Comprehensive evaluation  
    evaluate_model(model, processor)
    
    # Analyze benefits of larger context
    analyze_context_benefits(model, processor)
    
    # Compare different context lengths
    compare_context_lengths(model, processor)
    
    print("\nTraining completed! Model saved as checkpoints.")
    print("This model uses a vocabulary of ~20k words and trains on real literature.")
    print(f"Context size: {model.context_size} words for capturing long-range dependencies.")