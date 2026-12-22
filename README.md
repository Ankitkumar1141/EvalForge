# AI Model Evaluation & Comparison Automation

An automated n8n workflow that generates a shared benchmark dataset, evaluates five large language models on identical test cases, scores and calibrates responses with structured AI evaluation, ranks model performance, and produces visual comparison charts.

## Overview

### Problem Statement
Comparing large language models manually across ad-hoc prompts is inconsistent, time-consuming, and difficult to reproduce. Different prompts, formatting variations, and subjective impressions make it hard to tell how models actually compare across multiple task types and difficulty levels.

### Objectives
- Automate end-to-end multi-model benchmarking inside a single visual workflow.
- Evaluate every candidate model against the exact same generated test cases and reference criteria.
- Replace ad-hoc inspection with structured 0–4 scoring and separate evaluation confidence metrics.
- Automatically aggregate metrics, rank models, and output both tabular summaries and comparison charts.

## Key Features

- **Automated Benchmark Generation:** Generates 10 structured test cases per run across six task categories (`Coding`, `Mathematics`, `Logical reasoning`, `General knowledge`, `Natural language understanding`, and `Creative writing`) and three difficulty tiers (`beginner`, `intermediate`, `advanced`), validated via JSON Schema.
- **Multi-Model Evaluation:** Distributes the same 10 test cases in parallel to five LLM providers/models (Groq, Google Gemini, Anthropic Claude, DeepSeek, and OpenAI), collecting 50 responses per run.
- **Structured AI-Based Scoring:** Evaluates every response against the question, reference answer, and expected criteria using TypeSafe AI on a 0–4 `answer_quality` rubric.
- **Confidence Measurement:** Captures the evaluator's `confidence` score separately from answer quality for each response and aggregates average confidence per model.
- **Automatic Model Ranking:** Computes per-model averages in JavaScript, sorts models by average score, and produces a ranked comparison table.
- **Visual Comparison:** Generates average score and average confidence comparison charts using QuickChart alongside the final ranked table.

## Architecture

The workflow runs on a manual trigger and processes 50 model evaluations (10 test cases × 5 models) through a unified evaluation and aggregation pipeline:

```mermaid
flowchart TD
    A["Manual Trigger: Execute Workflow"] --> B["Benchmark Generator: Groq (openai/gpt-oss-120b) + Structured Output Parser"]
    B --> C["Split Out: 10 Test Cases"]

    C --> M1["Groq (openai/gpt-oss-20b)"]
    C --> M2["Google Gemini (models/gemini-4-hydrogen)"]
    C --> M3["Anthropic (claude-sonnet-5-5)"]
    C --> M4["DeepSeek (deepseek-v4.1-flash-1017)"]
    C --> M5["OpenAI (gpt-5.2)"]

    M1 --> N["Normalize Fields & Model Labels"]
    M2 --> N
    M3 --> N
    M4 --> N
    M5 --> N

    N --> D["Merge: 50 Total Responses"]
    D --> E["TypeSafe AI Evaluator (jev-latest): Score (0-4) & Confidence"]
    E --> F["JavaScript Aggregation & Ranking"]

    F --> O1["QuickChart: Average Score"]
    F --> O2["QuickChart: Average Confidence"]
    F --> O3["Final Model Comparison Table"]
```

For a detailed node-by-node breakdown, see [docs/architecture.md](docs/architecture.md).

## Technology Stack

| Technology | Role in Workflow |
|---|---|
| **n8n** | Workflow orchestration, parallel model branching, field normalization, merging, and JavaScript aggregation |
| **Groq** | Benchmark test-case generation (`openai/gpt-oss-120b` with structured JSON output) and one of the five evaluated models (`openai/gpt-oss-20b`) |
| **OpenAI** | Evaluated model target (`gpt-5.2`) |
| **Anthropic** | Evaluated model target (`claude-sonnet-5-5` / Claude Sonnet) |
| **Google Gemini** | Evaluated model target (`models/gemini-4-hydrogen` / Gemini Hydrogen) |
| **DeepSeek** | Evaluated model target (`deepseek-v4.1-flash-1017` / DeepSeek V4.1 Flash) |
| **TypeSafe AI** | Structured response evaluation (`jev-latest`), returning `answer_quality` scores (0–4) and evaluation `confidence` |
| **QuickChart** | Automated generation of average score and average confidence comparison charts |

## Verified Benchmark Results

The table below reflects the verified output from a completed benchmark run across all five models:

| Rank | Model | Average Score (/4) | Confidence | Tests |
|---:|---|---:|---:|---:|
| 1 | Claude Sonnet | 3.63 | 0.80 | 10 |
| 2 | Gemini Hydrogen | 3.15 | 0.76 | 10 |
| 3 | GPT-5.2 | 3.10 | 0.72 | 10 |
| 4 | Groq | 3.07 | 0.77 | 10 |
| 5 | DeepSeek V4.1 Flash | 3.03 | 0.76 | 10 |

Structured exports of these results are available in [results/benchmark-results.json](results/benchmark-results.json) and [results/benchmark-results.csv](results/benchmark-results.csv).

**Key notes on interpreting these results:**
- Each model was evaluated using the same 10 benchmark tasks generated for that run.
- The average score is displayed on a 4-point scale (`0` to `4`).
- Evaluation confidence is presented separately from the quality score.
- These results represent a single benchmark run, not a universal ranking of model capabilities.
- Results may vary depending on generated prompts, model versions, and evaluation conditions.

## Evaluation Methodology

1. **Benchmark Test Generation:** On manual trigger, Groq (`openai/gpt-oss-120b`) paired with n8n's `Structured Output Parser` generates exactly 10 unique questions across six categories and three difficulty levels, each containing `task_category`, `test_prompt`, `difficulty`, `expected_criteria`, and `expected_answer`.
2. **Shared Test Cases Across Models:** The `Split Out` node emits the 10 items to all five LLM branches in parallel so every model answers the identical set of 10 questions (50 responses total).
3. **Response Evaluation:** After `Merge` combines all 50 responses, `TypeSafe AI` (`jev-latest`) compares each `model_answer` against the `question`, `expected_answer`, and `expected_criteria`, assigning an integer `answer_quality` score (`0` = completely incorrect/irrelevant to `4` = fully correct and satisfies expected criteria) along with a `confidence` value.
4. **Score Aggregation:** A JavaScript `Code` node sums scores per `model_name` and calculates `average_score` rounded to two decimal places.
5. **Confidence Aggregation:** The same node sums evaluation `confidence` per model and calculates `average_confidence` rounded to two decimal places.
6. **Ranking Methodology:** Models are sorted in descending order of `average_score` and assigned `rank` values `1` through `5`.

For full details on the rubric, schema, and prompt structure, see [docs/evaluation-methodology.md](docs/evaluation-methodology.md).

## Screenshots

- **Workflow Overview**  
  ![Workflow Overview](screenshots/workflow-overview.png)
- **Model Score Comparison**  
  ![Model Score Comparison](screenshots/model-comparison.png)
- **Evaluation Confidence Comparison**  
  ![Evaluation Confidence Comparison](screenshots/confidence-comparison.png)

## Installation and Setup

1. Ensure you have an n8n instance with LangChain nodes (`@n8n/n8n-nodes-langchain`) and the community node `@typesafe-ai/n8n-nodes-typesafe-ai` installed.
2. Import [workflow/ai-model-evaluation.json](workflow/ai-model-evaluation.json) via **Import from File...** in the n8n editor.
3. Configure your own credentials in n8n for:
   - Groq (`groqApi`)
   - OpenAI (`openAiApi`)
   - Anthropic (`anthropicApi`)
   - Google Gemini (`googlePalmApi`)
   - DeepSeek (`deepSeekApi`)
   - TypeSafe AI (`typeSafeAiApi`)
4. Click **Execute workflow** on the manual trigger node to run all 50 evaluations and inspect the outputs from `Final Model Commparison` and the two `QuickChart` nodes.

For full step-by-step instructions, see [docs/setup-guide.md](docs/setup-guide.md).

## Repository Structure

```text
ai-model-evaluation-automation/
├── README.md
├── LICENSE
├── .gitignore
├── workflow/
│   └── ai-model-evaluation.json
├── results/
│   ├── benchmark-results.json
│   └── benchmark-results.csv
├── docs/
│   ├── architecture.md
│   ├── evaluation-methodology.md
│   └── setup-guide.md
└── screenshots/
    ├── workflow-overview.png
    ├── model-comparison.png
    └── confidence-comparison.png
```

## Project Limitations

- **Small Benchmark Dataset:** Each run evaluates only 10 dynamically generated test cases across 6 categories, which is too small for statistically definitive model comparisons.
- **Dependence on Evaluator Judgment:** Quality scores and confidence values rely on a single AI evaluator (`TypeSafe AI / jev-latest`) and reference answers generated by `openai/gpt-oss-120b`.
- **Model and Provider Version Changes:** Provider-hosted models and underlying inference behavior evolve over time, so historical scores only reflect the model versions active during that run.
- **Run-to-Run Variation:** Because test cases are generated fresh on each manual execution (and LLM outputs are non-deterministic), scores can vary between runs.
- **Need for Larger Benchmarks:** Larger, fixed, and domain-stratified benchmark suites are needed to draw reliable conclusions about subtle capability differences.

## Future Improvements (Planned)

The following extensions are **not yet implemented** and are planned for future iterations:

- Expanding the benchmark suite beyond 10 test cases and supporting fixed/curated benchmark datasets (e.g., stored in JSON/CSV or Google Sheets) for longitudinal comparisons across runs.
- Logging per-test-case scores, category breakdowns, and latency/cost metrics alongside aggregate averages.
- Standardizing the prompt template across all five model branches (aligning the Groq branch wording with the other four branches) and keeping `expected_criteria` as a structured array through normalization.
- Adding multi-judge evaluation or human-in-the-loop spot checks to reduce single-evaluator bias.
- Exporting run summaries automatically to persistent storage or notifications on scheduled runs.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
