import torch
import random
from torch.utils.data import Dataset, DataLoader

class ToyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def generate_modulo_math(num_samples=10000, modulo=12):
    """
    Expert 1: Modulo Arithmetic (Clock Math)
    Inputs: [A, B] -> Output: (A + B) % 12
    Vocabulary: 0-11
    """
    data = []
    labels = []
    for _ in range(num_samples):
        a = random.randint(0, modulo - 1)
        b = random.randint(0, modulo - 1)
        data.append([a, b])
        labels.append((a + b) % modulo)
    return ToyDataset(data, labels), modulo

def generate_caesar_cipher(num_samples=10000):
    """
    Expert 2: Caesar Cipher
    Inputs: [Letter_Idx, Shift] -> Output: (Letter_Idx + Shift) % 26
    Vocabulary: 0-25 (letters) + 0-25 (shifts)
    """
    data = []
    labels = []
    for _ in range(num_samples):
        letter = random.randint(0, 25)
        shift = random.randint(0, 25)
        data.append([letter, shift])
        labels.append((letter + shift) % 26)
    return ToyDataset(data, labels), 26

def generate_sequence_reversal(num_samples=10000, seq_len=5, vocab_size=10):
    """
    Expert 3: Sequence Reversal
    Inputs: [n1, n2, n3, n4, n5] -> Output is evaluating the last token of the reversed sequence (n1)
    (We simplify this to just predicting the 1st element of the input sequence to keep the 
    architecture of predicting a single label standard across our experts)
    """
    data = []
    labels = []
    for _ in range(num_samples):
        seq = [random.randint(0, vocab_size - 1) for _ in range(seq_len)]
        data.append(seq)
        labels.append(seq[0]) # The last token of a reversed sequence is the first token
    return ToyDataset(data, labels), vocab_size

def generate_bracket_matcher(num_samples=10000, max_len=8):
    """
    Expert 4: Dyck Language (Bracket Matching)
    Inputs: Sequence of 0s '(' and 1s ')' padded with 2s.
    Output: 1 if balanced, 0 if unbalanced.
    Vocabulary: 0, 1, 2 (padding)
    """
    data = []
    labels = []
    
    def is_balanced(s):
        count = 0
        for char in s:
            if char == 0: count += 1
            elif char == 1: count -= 1
            if count < 0: return False
        return count == 0
        
    for _ in range(num_samples):
        length = random.randint(2, max_len)
        if length % 2 != 0: length += 1 # keep it even
        
        # 50% chance of generating a perfectly balanced string
        if random.random() > 0.5:
            seq = [0] * (length // 2) + [1] * (length // 2)
            random.shuffle(seq)
            # Brute force rejection sampling to ensure it's actually balanced
            while not is_balanced(seq):
                random.shuffle(seq)
        else:
            # 50% chance of random garbage
            seq = [random.randint(0, 1) for _ in range(length)]
            
        label = 1 if is_balanced(seq) else 0
        
        # Pad sequence to max_len with 2s
        seq = seq + [2] * (max_len - len(seq))
        data.append(seq)
        labels.append(label)
        
    return ToyDataset(data, labels), 3
