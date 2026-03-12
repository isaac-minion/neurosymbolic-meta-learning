import torch
import random

def generate_modulo_math_dataset(num_samples=10000, mod_base=12, split_ratio=0.8):
    X = torch.zeros((num_samples, 2), dtype=torch.long)
    Y = torch.zeros((num_samples,), dtype=torch.long)
    
    for i in range(num_samples):
        a = random.randint(0, mod_base - 1)
        b = random.randint(0, mod_base - 1)
        X[i, 0] = a
        X[i, 1] = b
        Y[i] = (a + b) % mod_base
        
    split_idx = int(num_samples * split_ratio)
    return X[:split_idx], Y[:split_idx], X[split_idx:], Y[split_idx:]

def generate_sequence_reversal_dataset(num_samples=10000, seq_len=5, vocab_size=20, split_ratio=0.8):
    X = torch.zeros((num_samples, seq_len), dtype=torch.long)
    Y = torch.zeros((num_samples, seq_len), dtype=torch.long)
    
    for i in range(num_samples):
        seq = [random.randint(0, vocab_size - 1) for _ in range(seq_len)]
        X[i] = torch.tensor(seq)
        Y[i] = torch.tensor(list(reversed(seq)))
        
    split_idx = int(num_samples * split_ratio)
    return X[:split_idx], Y[:split_idx], X[split_idx:], Y[split_idx:]

def generate_bracket_matcher_dataset(num_samples=10000, max_seq_len=8, split_ratio=0.8):
    X = torch.full((num_samples, max_seq_len), 2, dtype=torch.long) # fill with PAD (2)
    Y = torch.zeros((num_samples,), dtype=torch.long)
    
    def is_balanced(seq):
        count = 0
        for char in seq:
            if char == 0: count += 1
            elif char == 1: count -= 1
            if count < 0: return False
        return count == 0

    for i in range(num_samples):
        seq_len = random.choice([2, 4, 6, 8])
        
        if random.random() > 0.5:
            seq = [0] * (seq_len // 2) + [1] * (seq_len // 2)
            random.shuffle(seq)
            while not is_balanced(seq):
                random.shuffle(seq)
        else:
            seq = [random.randint(0, 1) for _ in range(seq_len)]
            
        X[i, :seq_len] = torch.tensor(seq)
        Y[i] = 1 if is_balanced(seq) else 0
        
    split_idx = int(num_samples * split_ratio)
    return X[:split_idx], Y[:split_idx], X[split_idx:], Y[split_idx:]
