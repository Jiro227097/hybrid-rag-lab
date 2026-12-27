# When a correct citation gives an incomplete answer

[Explore the demo](https://jiro227097.github.io/Jiro227097/?lang=en#rag) · [日本語デモ](https://jiro227097.github.io/Jiro227097/?lang=ja#rag)

**A partner asks what cancellation costs. The model finds a 16-hour window.** The quote is verbatim and the ranking score is 0.874. The handbook never states a fee. The default lookup now withholds that answer.

**「キャンセル料はいくら？」に「確定後16時間以内」と返していた。** 引用先は正しくても、料金の根拠はありません。検索順位を変えず、質問が求める情報と条文にある数値の種類を照合しました。既知の追加120問で誤答は56件から0件に減り、元の回答可能な120問では96件の正答を維持しました。追加問題は修正に使った10表現を12契約で繰り返しています。未知の質問での精度は別に測る必要があります。

## What changed after the first review

[grounding.py](grounding.py) defines a small English rule set for ten handbook fields. The default `--ask` path checks the requested topic and measurement against the actual sentence and verifies the source ID, contract, partner role and effective date. It can return a single exact quote or defer. It never synthesizes missing details. The original retrieval and scoring models are unchanged.

| Same candidates, different decision | Correct on 120 supported | Wrong on 60 outside scope | Wrong on 120 additional probes |
| --- | ---: | ---: | ---: |
| Original score cutoff 0.15 | 96 | 12 | 56 |
| Score cutoff 0.90 | 12 | 0 | 24 |
| 0.15 + field check (default lookup) | 96 | 0 | 0 |

The 60 include restricted, retired, future, missing and two-clause requests. The 120 probes ask for an unavailable attribute of a familiar topic. They include cancellation fees, carton weight and carrier identity. The field check was designed after inspecting failures. Treat these numbers as regression checks. The rules can reject unfamiliar valid wording and miss unrecognized compound questions. This is an offline extractive pipeline with a limited vocabulary and explicit English patterns. It makes no generative LLM call.

### Separate check on new wording

A separate evaluator wrote 20 new phrasings without reading the field rules. Ten ask about supported facts and ten ask for missing information. Both policies saw the same candidates. The threshold and rules stayed fixed. [The test](test_rag.py) reconstructs each answer key from the visible contract text.

| New phrasing group | Policy | Correct quotes | Wrong quotes | Held |
| --- | --- | ---: | ---: | ---: |
| Supported | Score only | 94 | 0 | 26 |
| Supported | Field check | 94 | 0 | 26 |
| Missing | Score only | 0 | 60 | 60 |
| Missing | Field check | 0 | 0 | 120 |

**別に作成した20表現でも追試。** 判定基準を固定したまま、根拠がない質問への誤答は60件から0件に減り、根拠がある質問の正答は94件を維持。残る26件は回答を保留しました。12契約は元のテストと共通で、未知の契約や新しい業種への汎用性は測っていません。

These results cover new wording on the same twelve synthetic contracts. The 240 rows share templates. This suite is now a regression test. A second challenge followed.

### A later failure · a deadline for what?

“When will I receive my refund after I cancel a wholesale order?” still returned the 16-hour cancellation window under the first field check. The ranker scored it 0.858. The handbook gives no refund date. Both questions need a time, but the clock starts and stops on different events.

I added an action check, then tried six separately written pairs of timing questions on the same 12 contracts. The writer saw the handbook rules only. Each pair asks about a stated deadline and a related event with no deadline. Even that first timing check mistook a warranty period for the deadline to register a part. The same mistake repeated on all 12 contracts.

| Timing check at 0.15 | Correct of 72 supported | Wrong of 72 unsupported |
| --- | ---: | ---: |
| Score only | 48 | 47 |
| Original field check | 36 | 35 |
| First timing rule, before seeing the pairs | 36 | 12 |
| Revised rule, replay after inspection | 48 | 0 |

**The last row is a regression result.** The revised parser covers standard shipment arrival and defers registration or activation requests. Twenty-four answerable questions still receive no quote. The middle rows record development observations. The first and last rows are executable in [the paired test](test_rag.py). It holds the ranker and threshold fixed. Exact event recognition in free text remains an open problem for these rules.

```bash
python -m unittest test_rag.StudyTests.test_adjacent_events_on_identical_contracts
python rag.py --ask "Amber Plus / When will I receive my refund after I cancel a wholesale order?"
```


## Reproduce the study

Use a fresh Python 3.12 environment. NumPy is the only dependency. The corpus, training pairs and weights are produced locally. No pretrained model, network call or API key is needed after installation.

```bash
git clone https://github.com/Jiro227097/hybrid-rag-lab.git
cd hybrid-rag-lab
python -m pip install numpy==2.3.5
python -m unittest -v
python rag.py --out results
python rag.py --ask "Amber Plus / What does it cost to cancel a wholesale order?"
python rag.py --ask "Amber Plus / At what subtotal does freight become free?"
python rag.py --ask "Amber Plus / At what subtotal does freight become free on 2026-01-01?"
```

The first question defers with `unsupported_request`. The next two return **27 credits** from `Amber-Plus-r2#1` and **10 credits** from `Amber-Plus-r1#12`. Supply an ISO date in the question or use `--as-of YYYY-MM-DD` with `--ask`. Conflicting dates, multiple embedded dates, invalid ISO dates and dates without a visible version produce no quote. Use this format for dates. The parser cannot reliably interpret arbitrary natural-language dates.

The default snapshot is July 1, 2026. A different date affects only the source lookup. It does not retrain the model, recalibrate the score or change the benchmark. Historical lookups cannot demonstrate out-of-time generalization.

Use a new output directory each run. `results/metrics.json` includes the comparison under `attribute_check`. `attribute_trace.json` contains all 300 probes with three decisions per row, the evidence check and reasons for holding a quote. `trace.json` retains the original 180-case score-only trace. `sources.json` stores the accessible clause text. The low-level `answer()` function remains the score-only baseline for reproducibility. Use `ask()` for interactive lookups.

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

## Original score-only baseline

The baseline uses **whole clauses and the learned reranker**. It returns a verbatim sentence and source ID, or abstains. A query must identify one market and tier matching the retrieved contract. A threshold selected on development questions rewards a correct answer with +1, charges 4 for a wrong answer and assigns zero to abstention. Ties favor fewer mistakes, then a higher threshold. The resulting score cutoff of 0.15 is specific to this model. Its scores are uncalibrated.

| Held-out questions | Correct | Wrong | Abstained | Utility |
| --- | ---: | ---: | ---: | ---: |
| No score cutoff | 108 | 72 | 0 | −180 |
| Development cutoff | 96 | 12 | 72 | +48 |

Of 120 answerable questions, 96 received the right quote and 24 went unanswered. Of 60 questions outside the single-clause contract, 48 were correctly deferred. Those covered restricted terms, retired rules, future releases and missing information. Each of the 12 compound questions produced an incomplete answer. For example, “How long to challenge a bill and cancel an order?” in Amber Plus returned the 22-day dispute window in `Amber-Plus-r2#7`. It missed the 16-hour cancellation deadline in `Amber-Plus-r2#3`. The default checked lookup defers this request.

## What is trained

1. [corpus.py](corpus.py) constructs three versions of each agreement and shuffles clause order. Access and effective dates are applied **before** chunking and scoring. The partner index contains 480 visible clauses. Dates are inclusive at the start and exclusive at the end. Role filtering simulates access rules. There is no authentication service.
2. [rag.py](rag.py) trains a 48-dimensional tied dual encoder from scratch. Both towers apply a shared projection to token counts and normalize the embeddings. Cross entropy over all training passages encourages the labeled clause to outrank the others. The vocabulary is fit on training text only. The encoder uses 80 Adam steps, temperature 0.07 and seed 91.
3. BM25 and the encoder each contribute up to 60 ranks to reciprocal rank fusion with constant 20. The reranker rescores ten fused candidates with regularized logistic regression. Features include contract agreement, term overlap, BM25 and cosine similarity both with and without scope words. Two-fold cross-fitting mines candidates using encoders trained on different agreements. A final encoder uses all training agreements.
4. [test_rag.py](test_rag.py) checks split boundaries, role visibility, version changes, gradient arithmetic, corrupted quotations, incomplete predictions, ambiguous scope, non-finite scores and the regression snapshot.

## How far the result travels

The split holds out market–tier combinations and query phrasings. It contains 24 training contracts (720 questions), 12 development contracts (180) and 12 test contracts (180). Every individual market and tier appears during training. The test set repeats **15 distinct question phrasings** across 12 contracts. The policy prose also shares templates. The 180 rows are correlated. The same compound-question mistake repeated across contracts is a single systematic failure.

The study uses fictional English policies and exact contract names. It tests retrieval and extractive answer selection on a known domain. It cannot establish performance on real correspondence, multilingual queries, paraphrase generation or a production access-control system. The separate follow-up below scores whether every requested deadline has its own supporting clause.

## Separate experiment with compound questions

Run `python evidence_sets.py` to compare three variants of the original score-only baseline on the same twelve test contracts. These are historical comparators and do not use the new field check. It uses [20 new question templates](challenge.py) and the existing development threshold. A simple parser splits on punctuation and conjunctions, carries the contract name into each part, and requires one distinct verified quote per part. The comparator defers when that parser sees multiple parts. The answer key is used only in scoring. Any missing or extra clause makes the issued answer wrong.

| Method | Complete | Wrong or incomplete | Held for review |
| --- | ---: | ---: | ---: |
| Original single quote | 55 | 121 | 64 |
| Defer detected compounds | 24 | 10 | 206 |
| Split and require all parts | 72 | 10 | 158 |

The split method covered both facts in 48 of 120 two-clause questions. It withheld all 48 answers where one fact was unavailable. It also dropped from 55 to 24 complete answers on 72 single-clause questions. Even “between dispatch and arrival” can trigger an unnecessary split. All ten residual errors came from the same comparison template. This is an exploratory follow-up after seeing the original error, with shared policy templates. A rollout would need genuinely new contracts, questions and error costs.

[GitHub Actions](https://github.com/Jiro227097/hybrid-rag-lab/actions/workflows/benchmark.yml) reruns both studies and preserves the traces and counterexamples for 30 days.

This project was built with AI assistance for the synthetic cases, model implementation, tests, analysis and writing.
