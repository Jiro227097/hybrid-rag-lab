# When a correct citation gives an incomplete answer

[Explore the demo](https://jiro227097.github.io/Jiro227097/?lang=en#rag) · [日本語デモ](https://jiro227097.github.io/Jiro227097/?lang=ja#rag)

> Amber Plus / How long to challenge a bill and cancel an order?

The system quotes a real clause from the synthetic handbook. “Billing disputes must be submitted within 22 days of invoice receipt.” The citation, `Amber-Plus-r2#7`, checks out. The answer misses the **16-hour** cancellation deadline in `Amber-Plus-r2#3`.

That failure happened in all 12 two-part cases. This small, offline, extractive RAG experiment asks how chunk boundaries, retrieval, reranking and abstention affect a commercial policy desk. It can quote **one** clause per question. A two-part question needs two sources, so a partial answer counts as an error. I would keep these cases in review until both obligations can be checked.

**正しい条文を引いても、質問の半分しか答えていない。** 架空の販売店契約48通を使い、検索から回答保留までを検証しました。条文単位での検索では、キーワードとベクトルの順位を統合すると120件中115件で正しい条文が先頭に来ました。再順位付けすると108件に低下。二つの期限を聞かれた12件はすべて片方しか答えられず、誤答に数えています。

## Reproduce the study

Use a fresh Python 3.12 environment. NumPy is the only dependency. The corpus, training pairs and weights are produced locally. No pretrained model, network call or API key is needed after installation.

```bash
git clone https://github.com/Jiro227097/hybrid-rag-lab.git
cd hybrid-rag-lab
python -m pip install numpy==2.3.5
python -m unittest -v
python rag.py --out results
python rag.py --ask "Amber Plus / At what subtotal does freight become free?"
```

Use a new output directory each time. Check `results/metrics.json` for scores, `trace.json` for each test question, top three candidates, answer, citation, gold ID and scores, and `sources.json` for the text of every accessible clause. The example above should return **27 credits** before tax, from `Amber-Plus-r2#1`.

The benchmark always uses the partner view on July 1, 2026. `--as-of YYYY-MM-DD` changes only the lookup for `--ask`. It leaves model training, threshold selection, exported files and benchmark results at that fixed snapshot. Historical lookups do not measure out-of-time generalization.

## Where the right clause landed

A hit requires the complete gold clause in the retrieved chunk. Each row uses the same 120 single-clause questions. MRR@10 averages reciprocal rank over those questions, with zero credit outside the first ten results.

| Boundaries | Retrieval | First / 120 | Top five / 120 | MRR@10 |
| --- | --- | ---: | ---: | ---: |
| 32-word windows | BM25 | 49 | 103 | 0.5722 |
| 32-word windows | Dense | 81 | 102 | 0.7504 |
| 32-word windows | Reciprocal rank fusion | 75 | 104 | 0.7322 |
| 32-word windows | Fusion + reranker | 94 | 102 | 0.8147 |
| Whole clauses | BM25 | 72 | 113 | 0.7700 |
| Whole clauses | Dense | 108 | 120 | 0.9354 |
| Whole clauses | Reciprocal rank fusion | **115** | 120 | **0.9792** |
| Whole clauses | Fusion + reranker | 108 | 120 | 0.9500 |

Sliding windows overlap by six words. Only 104 of 120 answers survive intact in at least one window. Both strategies repeat the market and tier on each chunk. The reranker was trained on clauses and reused unchanged for windows. Its effect differs sharply between the two representations. Windows are evaluated for retrieval only.

## When to answer

The answer path uses **whole clauses and the learned reranker**. It returns a verbatim sentence and source ID, or abstains. A query must identify one market and tier matching the retrieved contract. A threshold selected on development questions rewards a correct answer with +1, charges 4 for a wrong answer and assigns zero to abstention. Ties favor fewer mistakes, then a higher threshold. The resulting score cutoff of 0.15 is specific to this model. Its scores are uncalibrated.

| Held-out questions | Correct | Wrong | Abstained | Utility |
| --- | ---: | ---: | ---: | ---: |
| No score cutoff | 108 | 72 | 0 | −180 |
| Development cutoff | 96 | 12 | 72 | +48 |

Of 120 answerable questions, 96 received the right quote and 24 went unanswered. Of 60 questions outside the single-clause contract, 48 were correctly deferred. Those covered restricted terms, retired rules, future releases and missing information. The 12 compound questions above account for the remaining errors. Simply validating that the returned text matches the citation would miss all twelve.

## What is trained

1. [corpus.py](corpus.py) constructs three versions of each agreement and shuffles clause order. Access and effective dates are applied **before** chunking and scoring. The partner index contains 480 visible clauses. Dates are inclusive at the start and exclusive at the end. Role filtering simulates access rules. There is no authentication service.
2. [rag.py](rag.py) trains a 48-dimensional tied dual encoder from scratch. Both towers apply a shared projection to token counts and normalize the embeddings. Cross entropy over all training passages encourages the labeled clause to outrank the others. The vocabulary is fit on training text only. The encoder uses 80 Adam steps, temperature 0.07 and seed 91.
3. BM25 and the encoder each contribute up to 60 ranks to reciprocal rank fusion with constant 20. The reranker rescores ten fused candidates with regularized logistic regression. Features include contract agreement, term overlap, BM25 and cosine similarity both with and without scope words. Two-fold cross-fitting mines candidates using encoders trained on different agreements. A final encoder uses all training agreements.
4. [test_rag.py](test_rag.py) checks split boundaries, role visibility, version changes, gradient arithmetic, corrupted quotations, incomplete predictions, ambiguous scope, non-finite scores and the regression snapshot.

## How far the result travels

The split holds out market–tier combinations and query phrasings. It contains 24 training contracts (720 questions), 12 development contracts (180) and 12 test contracts (180). Every individual market and tier appears during training. The test set repeats **15 distinct question phrasings** across 12 contracts. The policy prose also shares templates. The 180 rows are correlated. The same compound-question mistake repeated across contracts is a single systematic failure.

The study uses fictional English policies and exact contract names. It tests retrieval and extractive answer selection on a known domain. It cannot establish performance on real correspondence, multilingual queries, paraphrase generation or a production access-control system. The separate follow-up below scores whether every requested deadline has its own supporting clause.

## Can splitting a question recover both clauses?

Run `python evidence_sets.py` to reproduce a separate challenge on the same twelve test contracts. It uses [20 new question templates](challenge.py) and the existing development threshold. A simple parser splits on punctuation and conjunctions, carries the contract name into each part, and requires one distinct verified quote per part. The comparator defers when that parser sees multiple parts. The answer key is used only in scoring. Any missing or extra clause makes the issued answer wrong.

| Method | Complete | Wrong or incomplete | Held for review |
| --- | ---: | ---: | ---: |
| Original single quote | 55 | 121 | 64 |
| Defer detected compounds | 24 | 10 | 206 |
| Split and require all parts | 72 | 10 | 158 |

The split method covered both facts in 48 of 120 two-clause questions. It withheld all 48 answers where one fact was unavailable. It also dropped from 55 to 24 complete answers on 72 single-clause questions. Even “between dispatch and arrival” can trigger an unnecessary split. All ten residual errors came from the same comparison template. This is an exploratory follow-up after seeing the original error, with shared policy templates. A rollout would need genuinely new contracts, questions and error costs.

[GitHub Actions](https://github.com/Jiro227097/hybrid-rag-lab/actions/workflows/benchmark.yml) reruns both studies and preserves the traces and counterexamples for 30 days.

This project was built with AI assistance for the synthetic cases, model implementation, tests, analysis and writing.
