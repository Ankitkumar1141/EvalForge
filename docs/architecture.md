# Workflow Architecture

This document describes the node-level architecture and data flow of [ai-model-evaluation.json](../workflow/ai-model-evaluation.json) in n8n.

## High-Level Data Flow

```mermaid
flowchart TD
    T["Manual Trigger: When clicking Execute workflow"] --> G["Basic LLM Chain (Benchmark Generator)"]
    GM["Groq Chat Model (openai/gpt-oss-120b)"] -.-> G
    SP["Structured Output Parser (10 test cases)"] -.-> G

    G --> SO["Split Out (output.test_cases -> 10 items)"]

    SO --> C1["Groq Basic LLM Chain1"]
    SO --> C2["Gemini Basic LLM Chain2"]
    SO --> C3["Claude Basic LLM Chain3"]
    SO --> C4["Deepseek Basic LLM Chain4"]
    SO --> C5["OpenAI Basic LLM Chain5"]

    M1["Groq Chat Model1 (openai/gpt-oss-20b)"] -.-> C1
    M2["Google Gemini Chat Model (models/gemini-4-hydrogen)"] -.-> C2
    M3["Anthropic Chat Model (claude-sonnet-5-5)"] -.-> C3
    M4["DeepSeek Chat Model (deepseek-v4.1-flash-1017)"] -.-> C4
    M5["OpenAI Chat Model (gpt-5.2)"] -.-> C5

    C1 --> E0["Edit Fields (model_name: Groq)"]
    C2 --> E1["Edit Fields1 (model_name: Gemini Hydrogen)"]
    C3 --> E2["Edit Fields2 (model_name: Claude Sonnet)"]
    C4 --> E3["Edit Fields3 (model_name: DeepSeek V4.1 Flash)"]
    C5 --> E4["Edit Fields4 (model_name: GPT-5.2)"]

    E0 --> MG["Merge (5 inputs -> 50 items)"]
    E1 --> MG
    E2 --> MG
    E3 --> MG
    E4 --> MG

    MG --> TS["TypeSafe AI Evaluator (jev-latest)"]
    TS --> JS["Code in JavaScript (Aggregate & Rank)"]

    JS --> QC1["QuickChart1 (Average Coonfidence)"]
    JS --> QC2["QuickChart2 (Average Score)"]
    JS --> FC["Final Model Commparison (Code Node)"]
```

## Stage-by-Stage Breakdown

### 1. Trigger & Benchmark Generation
- **Trigger (`When clicking ‘Execute workflow’`)**: `n8n-nodes-base.manualTrigger` initiates an on-demand benchmark run.
- **Generator (`Basic LLM Chain`)**: `@n8n/n8n-nodes-langchain.chainLlm` (with `retryOnFail: true`, `waitBetweenTries: 1000` ms) sends a structured prompt to **Groq Chat Model** (`openai/gpt-oss-120b`).
- **Schema Enforcement (`Structured Output Parser`)**: `@n8n/n8n-nodes-langchain.outputParserStructured` validates that the generator returns an `output.test_cases` array containing `minItems: 10` and `maxItems: 10`, where each item contains:
  - `task_category` (string)
  - `test_prompt` (string)
  - `difficulty` (string)
  - `expected_criteria` (array of strings)
  - `expected_answer` (string)

### 2. Fan-Out Across Five Model Branches
- **Splitter (`Split Out`)**: `n8n-nodes-base.splitOut` expands `output.test_cases` into 10 individual workflow items.
- Each of the 10 items is routed in parallel to five `@n8n/n8n-nodes-langchain.chainLlm` branches:

| Branch | Chain Node | Model Node | Configured Model ID | Normalized `model_name` |
|---|---|---|---|---|
| Groq | `Groq Basic LLM Chain1` | `Groq Chat Model1` (`lmChatGroq`) | `openai/gpt-oss-20b` | `Groq` |
| Gemini | `Gemini Basic LLM Chain2` | `Google Gemini Chat Model` (`lmChatGoogleGemini`) | `models/gemini-4-hydrogen` | `Gemini Hydrogen` |
| Claude | `Claude Basic LLM Chain3` | `Anthropic Chat Model` (`lmChatAnthropic`) | `claude-sonnet-5-5` | `Claude Sonnet` |
| DeepSeek | `Deepseek Basic LLM Chain4` | `DeepSeek Chat Model` (`lmChatDeepSeek`) | `deepseek-v4.1-flash-1017` | `DeepSeek V4.1 Flash` |
| OpenAI | `OpenAI Basic LLM Chain5` | `OpenAI Chat Model` (`lmChatOpenAi`) | `gpt-5.2` | `GPT-5.2` |

### 3. Response Normalization & Merging
- Each model chain feeds into an `n8n-nodes-base.set` node (`Edit Fields`, `Edit Fields1`, `Edit Fields2`, `Edit Fields3`, `Edit Fields4`) with `includeOtherFields: true`.
- Each Set node attaches:
  - `model_name` (human-readable model label)
  - `test_prompt` (from `$('Split Out').item.json.test_prompt`)
  - `expected_answer` (from `$('Split Out').item.json.expected_answer`)
  - `expected_criteria` (from `$('Split Out').item.json.expected_criteria`)
  - `text` (model response; explicitly mapped on `Edit Fields1`–`Edit Fields4` and passed through by `includeOtherFields` on `Edit Fields`)
- **Merge (`Merge`)**: `n8n-nodes-base.merge` configured with `numberInputs: 5` collects all 50 items (10 test cases × 5 models) into a single stream.

### 4. Structured Evaluation (`TypeSafe AI`)
- **Evaluator (`TypeSafe AI`)**: `@typesafe-ai/n8n-nodes-typesafe-ai.typeSafeAi` (`jev-latest`) evaluates each of the 50 items independently.
- It serializes `{ question, expected_answer, expected_criteria, model, model_answer }` into `stateText` and scores `answer_quality` on a 5-level rubric (0–4), returning both `answers.answer_quality.score` and `answers.answer_quality.confidence`.

### 5. Aggregation, Ranking & Visualization
- **Aggregator (`Code in JavaScript`)**: `n8n-nodes-base.code` iterates over all 50 evaluated items, groups totals by `model_name`, computes `average_score` and `average_confidence` rounded to 2 decimal places (`toFixed(2)`), sorts descending by `average_score`, and assigns `rank` (`1` through `5`).
- The ranked 5-item summary fans out to three terminal nodes:
  1. **`QuickChart1 (Average Coonfidence)`**: `n8n-nodes-base.quickChart` plotting `model_name` vs. `average_confidence`.
  2. **`QuickChart2(Average Score)`**: `n8n-nodes-base.quickChart` plotting `model_name` vs. `average_score` as a `1000×500` PNG (`white` background, `devicePixelRatio: 2`).
  3. **`Final Model Commparison`**: `n8n-nodes-base.code` formatting the final tabular output with columns `Rank`, `Model`, `Average Score (/4)`, `Evaluation Confidence`, and `Tests Evaluated`.
