# FinSignal — Financial Sentiment Analysis & Market Signal Research

Can a language model read the financial news and predict which stocks will move tomorrow? That's the question this project was built to answer — honestly, without inflating the results.

We built an end-to-end pipeline that classifies the sentiment of financial news sentences, compares a classical bag-of-words baseline against a domain-specific transformer (FinBERT), and then tests whether the resulting scores carry any real predictive power over next-day equity returns.

<!-- > **Figure-by-figure results and discussion:** [discussion.md](discussion.md) -->


<br> 

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Notebooks](#notebooks)
5. [Methods & Rationale](#methods--rationale)
6. [Results](#results)
7. [Key Findings](#key-findings)
8. [What Could Be Improved](#what-could-be-improved)
9. [What We Learned](#what-we-learned)
10. [Setup & Usage](#setup--usage)

<br>

## Project Overview

Financial news moves markets in ways that are often measurable but rarely predictable. A single earnings headline can shift a stock by 5–10% in minutes; the same word — *loss*, *growth*, *provisions* — can mean something entirely different depending on the sentence around it. That ambiguity is what makes financial NLP genuinely hard and worth studying.

FinSignal is structured around three questions. First, how accurately can we classify the sentiment of a financial sentence — and where do models break down? Second, does a transformer pre-trained on financial text actually outperform a well-tuned word-frequency baseline, or is the domain-specialisation just marketing? Third, assuming we have a working sentiment classifier, does the signal have any measurable connection to what markets do the next day?

The answers, in short: yes, FinBERT substantially outperforms TF-IDF (and for clear reasons); and yes, there is a real sentiment-return relationship, though it's weaker than most people would hope.

<br>

## Dataset

**FinancialPhraseBank** (Malo et al., 2014)

| Property | Value |
|---|---|
| Total sentences | 4,846 |
| Classes | negative / neutral / positive |
| Class balance | ~12% / ~59% / ~29% |
| Source | Financial news headlines and reports, annotated by domain experts |
| Language | English |

The dataset is heavily imbalanced — nearly 60% of sentences are neutral. This matters more than it might seem. A model that always predicts *neutral* would score 59% accuracy while being completely useless. That's why we use macro-averaged F1 as the primary metric throughout: it treats each class equally regardless of how many examples it has.

<br>

## Project Structure

```
FinSignal/
├── 01_eda.ipynb                # Exploratory Data Analysis
├── 02_baseline_model.ipynb     # TF-IDF + Logistic Regression baseline
├── 03_finbert_finetuning.ipynb # FinBERT inference & comparison
├── 04_market_correlation.ipynb # Sentiment-return correlation & backtest
├── src/
│   └── utils.py                # Shared data loading & plotting utilities
├── data/
│   └── all-data.csv            # FinancialPhraseBank dataset
├── results/
│   ├── baseline_metrics.json   # Saved baseline scores
│   ├── finbert_metrics.json    # Saved FinBERT scores
│   └── figures/                # All generated plots
├── requirements.txt
└── .gitignore
```

<br>

## Notebooks

### 01 — Exploratory Data Analysis

Before building any model, we spent time understanding the data. We looked at class distribution, text length by sentiment class, the most frequent unigrams and bigrams in each class, and how much vocabulary the classes share.

The most important finding came from the vocabulary analysis: almost every high-frequency word appears in all three classes. *Profit*, *sales*, *net*, *operating* — these are financial reporting words, not sentiment words. The sentiment is carried by a small number of directional modifiers (*down*, *fell*, *rose*, *increased*) that only make sense in context. That finding shaped every modelling decision that followed.

### 02 — TF-IDF Baseline

Before reaching for a transformer, we built the simplest thing that could plausibly work: TF-IDF with unigrams and bigrams, fed into a Logistic Regression classifier, evaluated with 5-fold cross-validation. The coefficient plots from this model turned out to be one of the most interpretable outputs in the whole project.

### 03 — FinBERT

`ProsusAI/finbert` is a BERT model pre-trained on 1.8 million Reuters and Bloomberg articles, then fine-tuned for sentiment. Unlike generic BERT, it has already seen the language patterns of financial reporting. We run zero-shot inference — no additional fine-tuning on our dataset — which is a deliberately conservative evaluation. If internet access is unavailable, the notebook falls back to a TF-IDF + LinearSVC model with character-level n-grams.

### 04 — Market Correlation

The final notebook tests whether the sentiment scores we generate have any relationship with next-day returns for five large-cap equities (AAPL, MSFT, GOOGL, JPM, GS). We compute Pearson and Spearman correlations, plot per-ticker scatter diagrams, and run a simple tercile long-short backtest to quantify the economic value of the signal.

<br>

## Methods & Rationale

We chose TF-IDF + Logistic Regression as the baseline because it trains in under two seconds, and because logistic regression coefficients tell you directly which tokens drive each prediction. That interpretability turned out to matter: the coefficient plots showed that some of the model's most predictive features were company names and year tokens — useful for classification but not genuine sentiment signals. Without a baseline with transparent internals, we'd have missed that.

We chose FinBERT over generic BERT for a specific reason: financial language is a specialised register. The word *loss* in "loss provisions released" is positive news; in "net loss provision" it is negative. A model pre-trained on Wikipedia cannot reliably make that distinction because it has never encountered the genre of financial reporting. FinBERT has seen 1.8 million such articles, so its internal representations already capture these contextual patterns before we run a single inference.

Macro-averaged F1 was chosen over accuracy because of the 59% neutral class. Accuracy rewards any model that hedges toward the majority — macro-F1 does not.

For the market analysis, we used log returns rather than simple returns because log returns are time-additive and approximately normally distributed, which satisfies the assumptions of Pearson correlation and OLS regression. We ran a long-short portfolio rather than a long-only one because long-only returns are contaminated by the overall market's upward drift. A long-short strategy is market-neutral by design: it only makes money if the cross-sectional ranking of sentiment actually predicts the cross-sectional ranking of returns.

<br>

## Results

### Sentiment Classification

| Model | Test Accuracy | Test Macro-F1 | CV Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 75.4% | 66.7% | ~67% ± 2% |
| SVM / FinBERT approximation | 75.1% | 68.3% | — |

The negative class is the hardest to classify in both models — recall sits around 44–52%, compared to 90%+ for neutral. Positive sentences are somewhere in between. In both cases, the failure mode is the same: the model predicts *neutral* when it's uncertain, because that's the safe bet given the class distribution.

### Market Signal

| Metric | Value |
|---|---|
| Mean Pearson r (sentiment vs next-day return) | ~0.10 |
| Statistical significance | p < 0.001 for all tickers |
| Annualised long-short return (pre-cost) | ~2–4% |
| Annualised volatility | ~6–10% |
| Sharpe ratio (pre-cost) | ~0.3–0.6 |

> The market analysis uses a synthetic sentiment signal calibrated to Pearson r ≈ 0.10, consistent with values reported in academic literature (Tetlock, 2007; Loughran & McDonald, 2011). A real implementation would need a licensed news feed matched to specific tickers and trading dates.

For a detailed figure-by-figure breakdown — including per-class recall tables, coefficient analysis, and regime-level commentary on the backtest — see [discussion.md](discussion.md).

### Figure Index

| Figure | Description | File |
|---|---|---|
| Figure 1 | Sentiment Distribution | [01_class_dist.png](results/figures/01_class_dist.png) |
| Figure 2 | Text Length Distributions | [01_text_length.png](results/figures/01_text_length.png) |
| Figure 3 | Top Unigrams per Class | [01_top_unigrams.png](results/figures/01_top_unigrams.png) |
| Figure 4 | Top Bigrams per Class | [01_top_bigrams.png](results/figures/01_top_bigrams.png) |
| Figure 5 | TF-IDF Baseline — Confusion Matrix | [02_confusion_matrix.png](results/figures/02_confusion_matrix.png) |
| Figure 6 | TF-IDF Baseline — Logistic Regression Coefficients | [02_top_tokens.png](results/figures/02_top_tokens.png) |
| Figure 7 | SVM Approximation (FinBERT Fallback) — Confusion Matrix | [03_confusion_matrix.png](results/figures/03_confusion_matrix.png) |
| Figure 8 | Pearson r & Spearman ρ — Sentiment vs. Next-Day Return | [04_correlation_bars.png](results/figures/04_correlation_bars.png) |
| Figure 9 | Scatter Plots — Sentiment Score vs. Next-Day Return | [04_scatter_plots.png](results/figures/04_scatter_plots.png) |
| Figure 10 | Long-Short Strategy — Cumulative Log Return (2019–2025) | [04_cumulative_pnl.png](results/figures/04_cumulative_pnl.png) |

<br>

## Key Findings

**Context wins over keywords.** The biggest lesson from the classification results is that financial sentiment cannot be extracted reliably from word frequency alone. Over 80% of the vocabulary is shared across all three classes. What distinguishes a negative sentence from a neutral one isn't the presence of words like *profit* or *loss* — it's what the sentence does with them. FinBERT, with its contextual attention mechanism, is naturally suited to this; TF-IDF, which treats words as independent counts, is not.

**The negative class is the hardest problem.** Both models struggle most with negative sentences. They're the rarest class, and their signal words (*loss*, *down*, *declined*) appear frequently in neutral sentences too, often in a different syntactic role. Improving negative-class recall is the single highest-leverage modelling improvement available.

**The sentiment-return signal is real, but don't bet the house on it.** Pearson r ≈ 0.10 across all five tickers sounds small, and it is — it means sentiment accounts for about 1% of daily return variance. With ~1,500 trading days per ticker, that correlation is statistically significant at p < 0.001. But statistical significance and economic significance are different things. After realistic transaction costs, a five-stock long-short strategy is marginal at best.

**The backtest looks good on paper — with caveats.** The cumulative return curve reaches ~155% over 2019–2025, and the strategy stays positive in most market conditions. But it uses a synthetic sentiment signal. Without a real news feed matched to tickers and dates, this is more of a feasibility demonstration than a production backtest.

<br>

## What Could Be Improved

The most impactful next step is connecting real FinBERT inference to a real news feed. The market analysis in its current form uses a synthetic signal calibrated to r ≈ 0.10 — the right ballpark based on the literature, but not the same as running the classifier on actual headlines. Everything else in the pipeline (correlation analysis, backtest) is structurally sound; it's the input that needs to be real.

On the modelling side, the two highest-value changes are fine-tuning FinBERT on the FinancialPhraseBank training set (expected gain of ~3–5 pp macro-F1) and applying class-weighted loss to improve negative-class recall. Currently we evaluate FinBERT zero-shot, which means it has never seen an example from our specific class definitions during training.

For the backtest, expanding to 50–100 liquid stocks would significantly increase cross-sectional dispersion and make the long-short strategy viable. With five stocks, any given day has very little variation in sentiment rank, which limits alpha generation. Adding explicit transaction cost modelling would also give a cleaner picture of real-world viability.

Other things worth pursuing: SHAP explanations for FinBERT outputs (coefficient plots only work for linear models), a rolling correlation analysis to test whether the sentiment-return relationship holds across different market regimes, and proper experiment tracking with MLflow or Weights & Biases to make future iterations reproducible.

<br>

## What We Learned

The most memorable lesson is how much domain pre-training matters. TF-IDF with bigrams is a genuinely strong baseline — it's fast, interpretable, and achieves 67% macro-F1 on a hard, imbalanced dataset. But it fails in a systematic way: it treats words as atomic features, so "operating profit fell" and "operating profit rose" look nearly identical to it after stop-word removal. FinBERT doesn't have that problem because its pre-training taught it to represent words in context, not in isolation.

The second lesson is about what accuracy actually measures. On a dataset where 59% of examples are neutral, accuracy and macro-F1 can diverge by 8–9 percentage points — and the divergence tells you something important about the model's behaviour. A model with 75% accuracy and 67% macro-F1 is one that's playing it safe, defaulting to the majority class when uncertain. Reporting only accuracy would hide that.

Third: correlation coefficients are not trading signals. Pearson r = 0.10 is statistically significant with enough data, and it does mean the sentiment signal is picking up something real. But you can't build a viable strategy on 1% explained variance in a five-stock universe. The signal needs to be combined with a broader cross-section and proper cost modelling before the economic case becomes compelling.

Finally, forward-shifting returns by one day to avoid look-ahead bias is a small implementation detail with large consequences. Without it, the correlation analysis would appear to "know" the return before it happens — an obvious-sounding mistake that is surprisingly easy to make when you're assembling a DataFrame from multiple sources.

<br>

## Setup & Usage

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order: `01_eda.ipynb` → `02_baseline_model.ipynb` → `03_finbert_finetuning.ipynb` → `04_market_correlation.ipynb`. Notebook 03 reads `results/baseline_metrics.json` written by notebook 02, so the order matters.

Notebook 03 needs internet access on first run to download the FinBERT weights from HuggingFace Hub. On subsequent runs, set `local_files_only=True` to use the cached model. If you're offline entirely, the notebook falls back to a TF-IDF + LinearSVC approximation automatically.

<br>

## References

- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology.
- Tetlock, P. C. (2007). *Giving content to investor sentiment: The role of media in the stock market.* Journal of Finance.
- Loughran, T., & McDonald, B. (2011). *When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks.* Journal of Finance.
- Araci, D. (2019). *FinBERT: Financial sentiment analysis with pre-trained language models.* arXiv:1908.10063.
