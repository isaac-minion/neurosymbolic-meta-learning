import torch
import random

def generate_modulo_math_dataset(num_samples=10000, mod_base=12):
    """
    Expert 1: Modulo Arithmetic (e.g., Clock Math)
    Inputs: [A, B] -> Output: (A + B) % mod_base
    Returns X (inputs), Y (labels)
    """
    X = torch.zeros((num_samples, 2), dtype=torch.long)
    Y = torch.zeros((num_samples,), dtype=torch.long)
    
    for i in range(num_samples):
        a = random.randint(0, mod_base - 1)
        b = random.randint(0, mod_base - 1)
        X[i, 0] = a
        X[i, 1] = b
        Y[i] = (a + b) % mod_base
        
    return X, Y

def generate_sequence_reversal_dataset(num_samples=10000, seq_len=5, vocab_size=20):
    """
    Expert 2: Sequence Reversal (Spatial/Positional Logic)
    Inputs: [a, b, c, d, e] -> Output: [e, d, c, b, a]
    """
    X = torch.zeros((num_samples, seq_len), dtype=torch.long)
    Y = torch.zeros((num_samples, seq_len), dtype=torch.long)
    
    for i in range(num_samples):
        seq = [random.randint(0, vocab_size - 1) for _ in range(seq_len)]
        X[i] = torch.tensor(seq)
        Y[i] = torch.tensor(list(reversed(seq)))
        
    return X, Y

def generate_bracket_matcher_dataset(num_samples=10000, max_seq_len=8):
    """
    Expert 3: Dyck Language (Hierarchical/Tree Logic)
    Inputs: Sequence of brackets. 0 = '(', 1 = ')', 2 = PAD.
    Output: 1 if balanced, 0 if unbalanced.
    """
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
        # Decide length of this sequence (even numbers only)
        seq_len = random.choice([2, 4, 6, 8])
        
        if random.random() > 0.5:
            # Generate perfectly balanced
            seq = [0] * (seq_len // 2) + [1] * (seq_len // 2)
            random.shuffle(seq)
            while not is_balanced(seq):
                random.shuffle(seq)
        else:
            # Generate random (likely unbalanced)
            seq = [random.randint(0, 1) for _ in range(seq_len)]
            
        X[i, :seq_len] = torch.tensor(seq)
        Y[i] = 1 if is_balanced(seq) else 0
        
    return X, Y
