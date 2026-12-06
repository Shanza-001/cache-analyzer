import csv

from src import trace as T


def standard_traces():
    return {
        "matmul ijk": list(T.gen_matmul(32, "ijk")),
        "matmul ikj": list(T.gen_matmul(32, "ikj")),
        "quicksort": list(T.gen_quicksort()),
        "linked list": list(T.gen_linked_list()),
        "binary search": list(T.gen_binary_search()),
        "loop 6KB": list(T.gen_loop(6 * 1024, 6)),
        "random 32KB": list(T.gen_random(100000, footprint=32 * 1024)),
    }

def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)