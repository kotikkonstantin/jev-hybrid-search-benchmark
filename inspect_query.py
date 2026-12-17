"""Inspect labeled positives and competing top results locally using the BEIR archive."""

from argparse import ArgumentParser

from bench import verify
from ranking import OUT, rank, read
from retrieval import labels, texts


def inspect(split, qid):
    choice = verify()
    gold = labels(split)[qid]
    ids = read(OUT / f"{split}-pool.jsonl")[qid]["ids"]
    ce = read(OUT / f"{split}-cross.jsonl")[qid]["scores"]
    jev = read(OUT / f"{split}-{choice['prompt']}.jsonl")[qid]["scores"]
    corpus = texts("corpus")
    print(texts("queries")[qid])
    c = rank(ids, ce)
    j = rank(ids, jev)
    print("Hybrid | CE | Jev | P(yes) | label | passage")
    for d in dict.fromkeys([ids[0], c[0], j[0], *sorted(gold)]):
        if d in ids:
            i = ids.index(d)
            print(
                i + 1,
                c.index(d) + 1,
                j.index(d) + 1,
                jev[i],
                int(d in gold),
                d,
                sep=" | ",
            )
        else:
            print("Outside the candidate pool", d)
        print(" ".join(corpus[d].split())[:480])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("qid")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    inspect(args.split, args.qid)
