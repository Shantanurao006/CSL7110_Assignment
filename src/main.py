def read_document(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Clean text
    text = text.lower()
    text = text.replace('\n', ' ')   # replace newline with space
    text = text.replace('\r', ' ')   # handle Windows carriage return
    
    return text


def char_kgrams(text, k):
    kgrams = set()
    
    for i in range(len(text) - k + 1):
        gram = text[i:i+k]
        
        # ensure exact length
        if len(gram) == k:
            kgrams.add(gram)
        
    return kgrams

def word_kgrams(text, k):
    words = text.split()
    kgrams = set()
    
    for i in range(len(words) - k + 1):
        gram = " ".join(words[i:i+k])
        kgrams.add(gram)
        
    return kgrams

def jaccard_similarity(set1, set2):
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union

import random


def build_shingle_index(shingle_sets):
    all_shingles = set()
    
    for s in shingle_sets.values():
        all_shingles.update(s)
    
    shingle_list = list(all_shingles)
    shingle_to_id = {shingle: idx for idx, shingle in enumerate(shingle_list)}
    
    return shingle_to_id

def minhash_signature(shingle_set, shingle_to_id, hash_functions):
    next_prime = 10007
    signature = []

    for a, b in hash_functions:
        min_hash = float('inf')

        for shingle in shingle_set:
            shingle_id = shingle_to_id[shingle]
            hash_val = (a * shingle_id + b) % next_prime

            if hash_val < min_hash:
                min_hash = hash_val

        signature.append(min_hash)

    return signature

def signature_similarity(sig1, sig2):
    matches = 0
    
    for i in range(len(sig1)):
        if sig1[i] == sig2[i]:
            matches += 1
    
    return matches / len(sig1)

def lsh_probability(s, r, b):
    return 1 - (1 - s**r)**b

def load_movielens_data(path):
    user_movies = {}

    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            user_id = int(parts[0])
            movie_id = int(parts[1])

            if user_id not in user_movies:
                user_movies[user_id] = set()

            user_movies[user_id].add(movie_id)

    return user_movies

if __name__ == "__main__":
    # ---------------------------
    # Read all documents
    # ---------------------------
    docs = {
        "D1": read_document("../data/D1.txt"),
        "D2": read_document("../data/D2.txt"),
        "D3": read_document("../data/D3.txt"),
        "D4": read_document("../data/D4.txt")
    }

    # Generate k-grams
    char2 = {}
    char3 = {}
    word2 = {}

    for name, text in docs.items():
        char2[name] = char_kgrams(text, 2)
        char3[name] = char_kgrams(text, 3)
        word2[name] = word_kgrams(text, 2)

    # ---------------------------
    # Part 1
    # ---------------------------
    pairs = [("D1", "D2"), ("D1", "D3"), ("D1", "D4"),
             ("D2", "D3"), ("D2", "D4"), ("D3", "D4")]

    print("\n===== EXACT JACCARD SIMILARITIES =====\n")

    for d1, d2 in pairs:
        j_char2 = jaccard_similarity(char2[d1], char2[d2])
        j_char3 = jaccard_similarity(char3[d1], char3[d2])
        j_word2 = jaccard_similarity(word2[d1], word2[d2])

        print(f"{d1} vs {d2}:")
        print(f"  Character 2-gram: {j_char2:.4f}")
        print(f"  Character 3-gram: {j_char3:.4f}")
        print(f"  Word 2-gram:      {j_word2:.4f}")
        print()

    # ---------------------------
    # Part 2
    # ---------------------------
    print("===== MINHASH APPROXIMATION (Character 3-grams, D1 vs D2) =====\n")

    shingle_to_id = build_shingle_index(char3)

    t_values = [20, 60, 150, 300, 600]

    random.seed(42)

    for t in t_values:
        next_prime = 10007
        hash_functions = []

        for _ in range(t):
            a = random.randint(1, next_prime - 1)
            b = random.randint(0, next_prime - 1)
            hash_functions.append((a, b))

        sig1 = minhash_signature(char3["D1"], shingle_to_id, hash_functions)
        sig2 = minhash_signature(char3["D2"], shingle_to_id, hash_functions)

        approx_sim = signature_similarity(sig1, sig2)
        print(f"t = {t:<3}  ->  Estimated Jaccard = {approx_sim:.4f}")

    # ---------------------------
    # Part 3
    # ---------------------------
    print("\n===== LSH PROBABILITY ESTIMATION (Character 3-grams) =====\n")

    r = 8
    b = 20

    for d1, d2 in pairs:
        s = jaccard_similarity(char3[d1], char3[d2])
        prob = lsh_probability(s, r, b)

        print(f"{d1} vs {d2}:")
        print(f"  Exact similarity (3-gram): {s:.4f}")
        print(f"  Probability of becoming candidate: {prob:.4f}")
        print()

    # ---------------------------
    # Part 4 – MovieLens
    # ---------------------------
    print("\n===== PART 4: MOVIELENS EXACT JACCARD =====\n")

    movielens_path = "../data/ml-100k/u.data"
    user_movies = load_movielens_data(movielens_path)

    users = list(user_movies.keys())
    similar_pairs = []

    for i in range(len(users)):
        for j in range(i + 1, len(users)):
            u1 = users[i]
            u2 = users[j]

            sim = jaccard_similarity(user_movies[u1], user_movies[u2])

            if sim >= 0.5:
                similar_pairs.append((u1, u2, sim))

    print(f"Total user pairs with similarity ≥ 0.5: {len(similar_pairs)}")