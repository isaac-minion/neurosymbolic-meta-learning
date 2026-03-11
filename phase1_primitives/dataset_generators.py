import torch
import random

def generate_modulo_math_dataset(num_samples=10000, mod_base=12):
    """
    Generates synthetic data for Modular Arithmetic.
    Task: (A + B) % mod_base
    Format: [A, B, A+B%mod_base]
    """
    X = []
    Y = []
    for _ in range(num_samples):
        a = random.randint(0, mod_base - 1)
        b = random.randint(0, mod_base - 1)
        ans = (a + b) % mod_base
        X.append([a, b])
        Y.append(ans)
    
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

def generate_sequence_reversal_dataset(num_samples=10000, seq_len=5, vocab_size=20):
    """
    Generates synthetic data for Spatial Routing (Sequence Reversal).
    Task: Reverse a sequence of integers.
    Format: X = [1, 5, 2, 9, 3], Y = [3, 9, 2, 5, 1]
    """
    X = []
    Y = []
    for _ in range(num_samples):
        seq = [random.randint(0, vocab_size - 1) for _ in range(seq_len)]
        X.append(seq)
        Y.append(list(reversed(seq)))
        
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

def generate_bracket_matcher_dataset(num_samples=10000, max_pairs=4):
    """
    Generates synthetic data for Logic/Hierarchy (Bracket Matching).
    Vocab: 0 for '(', 1 for ')', 2 for PAD
    Task: Output 1 if balanced, 0 if unbalanced.
    Returns: X (padded sequences), Y (0 or 1 labels)
    """
    X = []
    Y = []
    max_len = max_pairs * 2
    
    for _ in range(num_samples):
        # 50% chance of balanced vs unbalanced
        is_balanced = random.choice([True, False])
        
        if is_balanced:
            # Generate a perfectly balanced Dyck path
            seq = []
            open_count = 0
            for _ in range(max_len):
                if open_count == 0:
                    seq.append(0) # Must open
                    open_count += 1
                elif open_count == (max_len - len(seq)):
                    seq.append(1) # Must close out the rest
                    open_count -= 1
                else:
                    if random.choice([True, False]):
                        seq.append(0)
                        open_count += 1
                    else:
                        seq.append(1)
                        open_count -= 1
            Y.append(1)
        else:
            # Generate a purely random path (likely unbalanced)
            seq = [random.choice([0, 1]) for _ in range(max_len)]
            Y.append(0)
            
        X.append(seq)
        
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)
