import torch
import sys
import struct
import numpy as np
import os
from transformers import GPT2Tokenizer

import random

# Fix the sampling issue
# _original_sample = random.sample
# random.sample = lambda population, k, *args, **kwargs: _original_sample(
#     list(population) if not isinstance(population, (list, tuple, range)) else population, 
#     k, *args, **kwargs
# )

from textattack.transformations import WordSwapRandomCharacterDeletion, WordSwapRandomCharacterInsertion, WordSwapRandomCharacterSubstitution, CompositeTransformation
from textattack.constraints.pre_transformation import StopwordModification
from textattack.constraints.pre_transformation.min_word_length import MinWordLength
from textattack.augmentation import Augmenter
from textattack.transformations import WordSwap
from textattack.augmentation.recipes import EasyDataAugmenter

class AAAWordSwap(WordSwap):
    """Transforms an input by replacing any word with 'banana'."""

    # We don't need a constructor, since our class doesn't require any parameters.

    def _get_replacement_words(self, word):
        """Returns 'banana', no matter what 'word' was originally.

        Returns a list with one item, since `_get_replacement_words` is intended to
            return a list of candidate replacement words.
        """
        return ["AAA"]


def _load_tokens_from_bin_range(bin_path, start_token, num_tokens):
    """Load a specific range of tokens from .bin file."""
    print(f"Loading tokens {start_token:,} to {start_token + num_tokens:,} from {bin_path}")
    assert os.path.exists(bin_path), f"Binary file not found: {bin_path}"
    
    idx_path = bin_path.replace('.bin', '.idx')
    assert os.path.exists(idx_path), f"Index file not found: {idx_path}"
    
    # Read index header
    with open(idx_path, 'rb') as f:
        magic = f.read(9)
        version = struct.unpack('<Q', f.read(8))[0]
        dtype_code = ord(f.read(1))
        doc_count = struct.unpack('<Q', f.read(8))[0]
    
    # Determine numpy dtype and bytes per token
    if dtype_code == 1:
        dtype = np.uint8
        bytes_per_token = 1
    elif dtype_code == 2:
        dtype = np.int8
        bytes_per_token = 1
    elif dtype_code == 3:
        dtype = np.int16
        bytes_per_token = 2
    elif dtype_code == 4:
        dtype = np.int32
        bytes_per_token = 4
    elif dtype_code == 5:
        dtype = np.int64
        bytes_per_token = 8
    elif dtype_code == 6:
        dtype = np.float32
        bytes_per_token = 4
    elif dtype_code == 7:
        dtype = np.float64
        bytes_per_token = 8
    elif dtype_code == 8:
        dtype = np.uint16
        bytes_per_token = 2
    else:
        dtype = np.uint16  # Default assumption
        bytes_per_token = 2
    
    # Read only the specified range
    start_byte = start_token * bytes_per_token
    bytes_to_read = num_tokens * bytes_per_token
    
    with open(bin_path, 'rb') as f:
        f.seek(start_byte)  # Jump to the starting position
        data = f.read(bytes_to_read)
        tokens = np.frombuffer(data, dtype=dtype)
        
    print(f"  Loaded {len(tokens):,} tokens from range")
    
    # Convert to torch tensor
    ids = torch.LongTensor(tokens.astype(np.int64))
    return ids


def _load_tokens_from_bin(bin_path, max_tokens=None):
    """Load tokens from .bin file with corresponding .idx file."""
    return _load_tokens_from_bin_range(bin_path, 0, max_tokens)


def _split_tokens(all_tokens, n_train_tokens, n_valid_tokens, n_test_tokens):
    """Split token sequence into train/valid/test sets."""
    total_available = len(all_tokens)
    
    print(f"  Splitting {total_available:,} tokens:")
    print(f"    Train: {n_train_tokens:,}")
    print(f"    Valid: {n_valid_tokens:,}")  
    print(f"    Test: {n_test_tokens:,}")
    
    # Split the data sequentially
    train_data = all_tokens[:n_train_tokens]
    valid_data = all_tokens[n_train_tokens:n_train_tokens + n_valid_tokens]
    test_data = all_tokens[n_train_tokens + n_valid_tokens:n_train_tokens + n_valid_tokens + n_test_tokens]
    
    print(f"  Actual splits - Train: {len(train_data):,}, Valid: {len(valid_data):,}, Test: {len(test_data):,}")
    
    return train_data, valid_data, test_data


class GPT2Corpus:
    def __init__(self, bin_path=None, tokens_data=None, is_attacked_dataset=False, n_train_tokens=8_000_000_000, n_valid_tokens=80_000_000, n_test_tokens=80_000_000, env_params=None):
        """
        Initialize corpus with GPT2 tokenizer and sequential split from .bin file or pre-loaded tokens.
        
        Args:
            bin_path: Path to the .bin file (if loading from file)
            tokens_data: Pre-loaded token data (if already loaded)
            n_train_tokens: Number of tokens for training set (default 8B)
            n_valid_tokens: Number of tokens for validation set (default 80M)
            n_test_tokens: Number of tokens for test set (default 80M)
            env_params: Dict with distributed training params ('rank', 'world_size', 'distributed')
        """
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        
        # Calculate total tokens needed globally
        total_global_tokens = n_train_tokens + n_valid_tokens + n_test_tokens
        
        if tokens_data is not None:
            # Use pre-loaded tokens
            all_tokens = tokens_data
            print(f"Using pre-loaded {len(all_tokens):,} tokens")
        elif bin_path is not None:
            # Handle distributed loading
            if env_params and env_params.get("distributed", False):
                world_size = env_params["world_size"]
                rank = env_params["rank"]
                
                # Calculate tokens per rank
                tokens_per_rank = total_global_tokens // world_size
                start_token = rank * tokens_per_rank
                
                # Handle remainder tokens for the last rank
                if rank == world_size - 1:
                    tokens_to_load = total_global_tokens - start_token
                else:
                    tokens_to_load = tokens_per_rank
                
                print(f"Rank {rank}/{world_size}: Loading {tokens_to_load:,} tokens starting from {start_token:,}")
                
                # Load only this rank's portion
                all_tokens = _load_tokens_from_bin_range(bin_path, start_token, tokens_to_load)
                
                # Adjust split sizes proportionally for this rank
                proportion = tokens_to_load / total_global_tokens
                rank_train_tokens = int(n_train_tokens * proportion)
                rank_valid_tokens = int(n_valid_tokens * proportion)
                rank_test_tokens = tokens_to_load - rank_train_tokens - rank_valid_tokens
                
                # Ensure we don't exceed available tokens
                if rank_test_tokens < 0:
                    rank_test_tokens = 0
                    if rank_train_tokens + rank_valid_tokens > tokens_to_load:
                        rank_valid_tokens = tokens_to_load - rank_train_tokens
                        if rank_valid_tokens < 0:
                            rank_valid_tokens = 0
                            rank_train_tokens = tokens_to_load
                
                print(f"Rank {rank} adjusted splits - Train: {rank_train_tokens:,}, Valid: {rank_valid_tokens:,}, Test: {rank_test_tokens:,}")
                
                # Use adjusted token counts for this rank
                n_train_tokens = rank_train_tokens
                n_valid_tokens = rank_valid_tokens
                n_test_tokens = rank_test_tokens
            else:
                # Non-distributed: load all tokens as before
                all_tokens = _load_tokens_from_bin(bin_path, max_tokens=total_global_tokens)
        else:
            raise ValueError("Either bin_path or tokens_data must be provided")
        
        # Split into train/valid/test
        self.train, self.valid, self.test = _split_tokens(
            all_tokens, n_train_tokens, n_valid_tokens, n_test_tokens
        )
        
        self.is_attacked_dataset = is_attacked_dataset
        if is_attacked_dataset:
            transformation = AAAWordSwap()
            constraints = [StopwordModification()]
            # initiate augmenter
            augmenter = Augmenter(
                transformation=transformation,
                constraints=constraints,
                pct_words_to_swap=0.015,
                transformations_per_example=1,
                # fast_augment=True,
            )
        
            processed_chunks = []
            from tqdm import tqdm
            for idx in tqdm(range(0, len(self.test), 100)):
                line = self.decode(self.test[idx:idx+100])
                processed_chunk = augmenter.augment(line)[0]
                processed_chunk = torch.tensor(self.encode(processed_chunk))
                processed_chunks.append(processed_chunk)
        
            valid_tokens_aug = torch.cat(processed_chunks, dim=0)
            torch.save(valid_tokens_aug, 'cache_test_c4_aug.pt')
            return
        
        print(f"GPT2 Corpus initialized with vocab size: {self.vocab_size:,}")

    @property
    def vocab_size(self):
        return self.tokenizer.vocab_size

    def decode(self, token_ids, skip_special_tokens=True):
        """Decode token IDs back to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    def encode(self, text, skip_special_tokens=True):
        """Encode token IDs back to text."""
        return self.tokenizer.encode(text)


def _batchify(data_tensor, batch_size):
    """Reshape data tensor into batches."""
    nb_batches = data_tensor.size(0) // batch_size
    # Trim away some tokens to make whole batches
    data_tensor = data_tensor.narrow(0, 0, nb_batches * batch_size)
    data_tensor = data_tensor.view(batch_size, -1).contiguous()
    return data_tensor


def _get_train_val_test_data(corpus, batch_size):
    """Get batchified train, validation, and test data."""
    return [
        _batchify(corpus.train, batch_size),
        _batchify(corpus.valid, batch_size),
        _batchify(corpus.test, batch_size),
    ]


def get_train_val_test_data(data_params, env_params, batch_size, device):
    """
    Main function to get train/val/test data with GPT2 tokenizer from single .bin file.
    
    Args:
        data_params: Dict with 'data_path', 'data_file', and optionally 
                    'n_train_tokens', 'n_valid_tokens', 'n_test_tokens'
        env_params: Dict with distributed training params ('rank', 'world_size', 'distributed')
        batch_size: Batch size for training
        device: Target device (cuda/cpu)
    
    Returns:
        Tuple of (train_data, val_data, test_data) tensors
    """
    # Extract token counts with defaults
    n_train_tokens = data_params.get('n_train_tokens', 8_000_000_000)  # 8B
    n_valid_tokens = data_params.get('n_valid_tokens', 80_000_000)     # 80M
    n_test_tokens = data_params.get('n_test_tokens', 80_000_000)       # 80M
    
    # Build corpus directly from bin file with distributed support
    bin_path = os.path.join(data_params['data_path'], data_params['data_file'])
    corpus = GPT2Corpus(
        bin_path=bin_path, 
        n_train_tokens=n_train_tokens, 
        n_valid_tokens=n_valid_tokens, 
        n_test_tokens=n_test_tokens,
        env_params=env_params
    )
    
    # Update vocab size in data_params
    data_params["vocab_size"] = corpus.vocab_size
    
    # Get batchified data
    train_data, val_data, test_data = _get_train_val_test_data(
        corpus=corpus, batch_size=batch_size
    )
    
    return train_data, val_data, test_data


def quick_test_gpt2_corpus(data_file, env_params=None):
    """Quick test function to verify .bin file loading."""
    if env_params and env_params.get("distributed"):
        print(f"Testing distributed GPT2 corpus loading from: {data_file}")
        print(f"Rank: {env_params['rank']}, World size: {env_params['world_size']}")
    else:
        print(f"Testing GPT2 corpus loading from: {data_file}")
    
    try:
        # Test with smaller token counts
        corpus = GPT2Corpus(
            bin_path=data_file, 
            n_train_tokens=1_000_000,   # 1M for testing
            n_valid_tokens=100_000,     # 100K for testing  
            n_test_tokens=100_000,      # 100K for testing
            env_params=env_params
        )
        
        # Show some sample text from each split
        for split_name, split_data in [("train", corpus.train), ("valid", corpus.valid), ("test", corpus.test)]:
            if len(split_data) > 0:
                sample_tokens = split_data[:50]
                sample_text = corpus.decode(sample_tokens.tolist())
                print(f"{split_name.capitalize()} sample: {repr(sample_text[:200])}")
        
        print("✓ GPT2 corpus test completed!")
        return corpus
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return None
    
def attack_gpt2_corpus(data_file, env_params=None):
    """Quick test function to verify .bin file loading."""
    if env_params and env_params.get("distributed"):
        print(f"Testing distributed GPT2 corpus loading from: {data_file}")
        print(f"Rank: {env_params['rank']}, World size: {env_params['world_size']}")
    else:
        print(f"Testing GPT2 corpus loading from: {data_file}")
    
    try:
        # Test with smaller token counts
        corpus = GPT2Corpus(
            bin_path=data_file, 
            is_attacked_dataset=True,
            env_params=env_params
        )
        
        # Show some sample text from each split
        for split_name, split_data in [("train", corpus.train), ("valid", corpus.valid), ("test", corpus.test)]:
            if len(split_data) > 0:
                sample_tokens = split_data[:50]
                sample_text = corpus.decode(sample_tokens.tolist())
                print(f"{split_name.capitalize()} sample: {repr(sample_text[:200])}")
        
        print("✓ GPT2 corpus test completed!")
        return corpus
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return None


if __name__ == "__main__":
    if len(sys.argv) not in [2, 4]:
        print("Usage: python gpt2_corpus_loader.py <path_to_data_file> [rank] [world_size]")
        print("  Will split sequentially: 8B train + 80M valid + 80M test tokens")
        print("  If rank and world_size provided, will test distributed loading")
        sys.exit(1)
    
    data_file = sys.argv[1]
    if not data_file.endswith('.bin'):
        data_file += '.bin'
    
    env_params = None
    if len(sys.argv) == 4:
        rank = int(sys.argv[2])
        world_size = int(sys.argv[3])
        env_params = {
            "distributed": True,
            "rank": rank,
            "world_size": world_size
        }
    
    attack_gpt2_corpus(data_file, env_params)
