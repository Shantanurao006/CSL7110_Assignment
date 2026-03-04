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

def compute_user_minhash_signatures(user_movies, num_hashes):
    users = list(user_movies.keys())
    
    # Build universal movie ID mapping
    all_movies = set()
    for movies in user_movies.values():
        all_movies.update(movies)

    movie_list = list(all_movies)
    movie_to_id = {movie: idx for idx, movie in enumerate(movie_list)}

    next_prime = 10007

    # Generate hash functions
    hash_functions = []
    for _ in range(num_hashes):
        a = random.randint(1, next_prime - 1)
        b = random.randint(0, next_prime - 1)
        hash_functions.append((a, b))

    user_signatures = {}

    for user in users:
        signature = []

        for a, b in hash_functions:
            min_hash = float('inf')

            for movie in user_movies[user]:
                movie_id = movie_to_id[movie]
                hash_val = (a * movie_id + b) % next_prime

                if hash_val < min_hash:
                    min_hash = hash_val

            signature.append(min_hash)

        user_signatures[user] = signature

    return user_signatures


def evaluate_minhash(user_signatures, exact_pairs_set, threshold=0.5):
    users = list(user_signatures.keys())
    estimated_pairs = set()

    for i in range(len(users)):
        for j in range(i + 1, len(users)):
            u1 = users[i]
            u2 = users[j]

            sim = signature_similarity(user_signatures[u1], user_signatures[u2])

            if sim >= threshold:
                estimated_pairs.add((u1, u2))

    false_positives = len(estimated_pairs - exact_pairs_set)
    false_negatives = len(exact_pairs_set - estimated_pairs)

    return false_positives, false_negatives

def lsh_candidates(user_signatures, r, b):
    from collections import defaultdict
    
    users = list(user_signatures.keys())
    candidates = set()
    
    for band in range(b):
        buckets = defaultdict(list)
        
        for user in users:
            signature = user_signatures[user]
            
            start = band * r
            end = start + r
            
            band_tuple = tuple(signature[start:end])
            buckets[band_tuple].append(user)
        
        for bucket_users in buckets.values():
            if len(bucket_users) > 1:
                for i in range(len(bucket_users)):
                    for j in range(i + 1, len(bucket_users)):
                        u1 = bucket_users[i]
                        u2 = bucket_users[j]
                        if u1 < u2:
                            candidates.add((u1, u2))
                        else:
                            candidates.add((u2, u1))
    
    return candidates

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
    exact_pairs_set = set()

    for i in range(len(users)):
        for j in range(i + 1, len(users)):
            u1 = users[i]
            u2 = users[j]

            sim = jaccard_similarity(user_movies[u1], user_movies[u2])

            if sim >= 0.5:
                exact_pairs_set.add((u1, u2))

    print(f"Total user pairs with similarity ≥ 0.5: {len(exact_pairs_set)}")

    

    # ---------------------------
# Part 4 – MinHash on MovieLens
# ---------------------------
print("\n===== MOVIELENS MINHASH EXPERIMENT =====\n")

hash_values = [50, 100, 200]

for num_hashes in hash_values:
    fp_total = 0
    fn_total = 0

    print(f"\nTesting with {num_hashes} hash functions")

    for run in range(5):
        random.seed(run)

        user_signatures = compute_user_minhash_signatures(user_movies, num_hashes)
        fp, fn = evaluate_minhash(user_signatures, exact_pairs_set)

        fp_total += fp
        fn_total += fn

    print(f"Average False Positives: {fp_total / 5}")
    print(f"Average False Negatives: {fn_total / 5}")


# ---------------------------
# Part 5 – LSH on MovieLens
# ---------------------------
print("\n===== MOVIELENS LSH EXPERIMENT =====\n")

lsh_configs = [
    (5, 10),
    (5, 20),
    (5, 40),
    (10, 20)
]

thresholds = [0.6, 0.8]

for r, b in lsh_configs:
    t = r * b

    print(f"\nTesting LSH with r={r}, b={b}, total hashes={t}")

    for threshold in thresholds:
        fp_total = 0
        fn_total = 0

        for run in range(5):
            random.seed(run)

            user_signatures = compute_user_minhash_signatures(user_movies, t)
            candidates = lsh_candidates(user_signatures, r, b)

            estimated_pairs = set()

            for u1, u2 in candidates:
                sim = signature_similarity(user_signatures[u1], user_signatures[u2])
                if sim >= threshold:
                    estimated_pairs.add((u1, u2))

            false_positives = len(estimated_pairs - exact_pairs_set)
            false_negatives = len(exact_pairs_set - estimated_pairs)

            fp_total += false_positives
            fn_total += false_negatives

        print(f"Threshold {threshold}:")
        print(f"  Avg False Positives: {fp_total / 5}")
        print(f"  Avg False Negatives: {fn_total / 5}")