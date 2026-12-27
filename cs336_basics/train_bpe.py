import os
import regex as re
import multiprocessing as mp
from cs336_basics.pretokenization_example import find_chunk_boundaries
import time
from functools import partial
import collections
import heapq

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
path = 'data/sample.txt'
delimiters = ['<|endoftext|>']


class compObj:
    def __init__(self, freq, pair, vocab):
        self.freq = freq
        self.p1, self.p2 = pair
        self.vocab = vocab

    def __lt__(self, other):
        if self.freq == other.freq:
            return (self.vocab[self.p1], self.vocab[self.p2]) > (other.vocab[other.p1], other.vocab[other.p2])
        return self.freq > other.freq


def compute_pretoken(start, end, pattern, path):
    word_counter = collections.Counter()
    with open(path, 'rb') as f:
        f.seek(start)
        chunk = f.read(end-start).decode('utf-8', errors='ignore')
        chunked_list = re.split(pattern, chunk)
        for split_str in chunked_list:
            pretoken = [tuple(i.group().encode('utf-8')) for i in re.finditer(PAT, split_str)]
            counter = collections.Counter(pretoken)
            word_counter+=counter
        
    return word_counter
            
def train(input_path:str| os.PathLike, vocab_size:int, special_tokens: list[str]):

    pat = "|".join(re.escape(tok) for tok in special_tokens)
    vocab = {i: bytes([i]) for i in range(256)}
    for s_token in special_tokens:
        vocab[len(vocab)] = s_token.encode('utf-8')

    word_freq = collections.Counter()
    words = []
    word_index = []
    pair_counter = collections.defaultdict(int)
    pair_word_idx_inverted = collections.defaultdict(set)
    num_processes = os.cpu_count() or 4

    with open(input_path, 'rb') as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    with mp.Pool() as pool:
        # explore imap here for optim
        for out in pool.starmap(partial(compute_pretoken, pattern = pat, path=input_path),zip(boundaries[:-1],boundaries[1:])):
            word_freq+=out

    for idx, (k,v) in enumerate(word_freq.items()):
        words.append((k,v))
        word_index.append(idx)
        for p1,p2 in zip(k[:-1],k[1:]):
            pair_counter[(p1,p2)]+=v
            pair_word_idx_inverted[(p1,p2)].add(idx)
        
    pair_count_heap = [compObj(v, k, vocab) for k,v in pair_counter.items()]
    heapq.heapify(pair_count_heap)

    merges:list[tuple[bytes, bytes]] = []

    while len(vocab) < vocab_size and len(pair_count_heap) > 0:
        out_elem = heapq.heappop(pair_count_heap)
        max_pair = (out_elem.p1, out_elem.p2)
        if out_elem.freq == pair_counter.get(max_pair, 0) and  pair_counter[max_pair] > 0:
            new_idx = len(vocab)
            vocab[new_idx] = vocab[max_pair[0]]+vocab[max_pair[1]]
            merged = (vocab[max_pair[0]],vocab[max_pair[1]])
            merges.append(merged)
            word_indexes = pair_word_idx_inverted.pop(max_pair)
            delta = collections.defaultdict(int)
            for idx in word_indexes:
                word, freq = words[idx]
                new_word = []
                s,e = 0,0
                while s<=e and e < len(word)-1:
                    if (word[e], word[e+1]) == max_pair:
                        new_word += list(word[s:e]) + [new_idx]
                        e+=2
                        s = e
                    else:
                        e+=1

                if e == len(word)-1:
                    new_word+=list(word[s:len(word)])

                new_word = tuple(new_word)
                
                if new_word == word:
                    continue
                for w1,w2 in zip(word[:-1], word[1:]):
                    delta[(w1,w2)]-=freq
                for w1,w2 in zip(new_word[:-1], new_word[1:]):
                    delta[(w1,w2)]+=freq
                    pair_word_idx_inverted[(w1,w2)].add(idx)

                words[idx] = (new_word, freq)
            for k,v in delta.items():
                if v == 0:
                    continue
                pair_counter[k]+=v
                if pair_counter[k] <=0:
                    del pair_counter[k]
                else:
                    heapq.heappush(pair_count_heap, compObj(pair_counter[k], k, vocab))

    return (vocab, merges)


            
if __name__ == "__main__":

    vocab, merges = train(path, 500, delimiters)

    




