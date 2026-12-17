"""One request per query, with a separate Noul question for each passage."""

import asyncio
import os
from time import perf_counter

from typesafe_sdk import AsyncTypeSafeClient, Noul, RetryPolicy

from ranking import OUT, P, append, read
from retrieval import labels, texts


def questions(passages, prompt):
    return {
        f"p{i}": Noul(instructions={"passage": text, "question": P["prompts"][prompt]})
        for i, text in enumerate(passages)
    }


def unpack(result, count):
    if result.model != P["model"] or len(result.answers) != count:
        raise ValueError("Wrong model or incomplete response")
    values = [result.answers[f"p{i}"].noul for i in range(count)]
    if not all(0 <= v <= 1 for v in values) or not result.usage.input_tokens:
        raise ValueError("Invalid probability or missing usage")
    return values, result.usage.input_tokens


async def run(split, prompt):
    if not os.getenv("TYPESAFE_API_KEY"):
        raise RuntimeError("Set TYPESAFE_API_KEY")
    path = OUT / f"{split}-{prompt}.jsonl"
    seen = read(path)
    pools = read(OUT / f"{split}-pool.jsonl")
    if pools.keys() != labels(split).keys():
        raise ValueError("Missing queries")
    corpus = texts("corpus")
    queries = texts("queries")
    lock = asyncio.Semaphore(P["concurrency"])
    async with AsyncTypeSafeClient(
        base_url="https://api.typesafe.ai",
        model=P["model"],
        timeout=60,
        retry=RetryPolicy(max_retries=3),
    ) as client:

        async def one(q):
            async with lock:
                start = perf_counter()
                passages = [corpus[d] for d in pools[q]["ids"]]
                result = await client.system_one(
                    state={"query": queries[q]}, questions=questions(passages, prompt)
                )
                scores, tokens = unpack(result, len(passages))
                ms = (perf_counter() - start) * 1000
                append(
                    path,
                    dict(
                        qid=q, scores=scores, ms=ms, tokens=tokens, model=result.model
                    ),
                )
                seen[q] = True
                if len(seen) % 50 == 0:
                    print(split, prompt, len(seen), flush=True)

        todo = [q for q in pools if q not in seen]
        if todo:
            await one(todo[0])
            await asyncio.gather(*(one(q) for q in todo[1:]))
