# Setup Guide

Follow these steps to import and run the AI Model Evaluation & Comparison Automation workflow in your own n8n instance.

## Prerequisites

1. **n8n Instance**: A running n8n instance (Cloud or self-hosted) that supports LangChain AI nodes (`@n8n/n8n-nodes-langchain`).
2. **TypeSafe AI Community Node**: Install `@typesafe-ai/n8n-nodes-typesafe-ai` in your n8n instance (via **Settings → Community Nodes** in self-hosted n8n, or ensure it is available in your environment).
3. **API Access / Credentials** for all six services used by the workflow:
   - **Groq** (used for benchmark test-case generation and the Groq evaluation branch)
   - **OpenAI** (GPT-5.2 evaluation branch)
   - **Anthropic** (Claude Sonnet evaluation branch)
   - **Google Gemini** (`googlePalmApi` / Gemini Hydrogen evaluation branch)
   - **DeepSeek** (DeepSeek V4.1 Flash evaluation branch)
   - **TypeSafe AI** (`typeSafeAiApi` for structured evaluation)
4. **Outbound Network Access**: Required for the LLM provider APIs, TypeSafe AI, and QuickChart (`n8n-nodes-base.quickChart`).

> **Note on Credentials:** All credential IDs and instance metadata have been stripped from [workflow/ai-model-evaluation.json](../workflow/ai-model-evaluation.json). Some nodes in the exported template retain `"__aiGatewayManaged": true` from the original environment; if you are using your own API keys in self-hosted n8n, simply select or create your own provider credentials on each node.

## Step 1: Import the Workflow

1. Download or clone this repository.
2. Open your n8n editor UI.
3. Create a new workflow, open the top-right menu (`...`), and select **Import from File...**.
4. Choose [workflow/ai-model-evaluation.json](../workflow/ai-model-evaluation.json).

## Step 2: Configure Credentials

Open each of the following nodes and bind valid credentials (never commit real API keys into the repository):

| Node Name | Credential Type | Notes |
|---|---|---|
| `Groq Chat Model` | `groqApi` | Uses `openai/gpt-oss-120b` to generate the 10 test cases |
| `Groq Chat Model1` | `groqApi` | Uses `openai/gpt-oss-20b` for the Groq benchmark branch |
| `Google Gemini Chat Model` | `googlePalmApi` | Configured for `models/gemini-4-hydrogen` |
| `Anthropic Chat Model` | `anthropicApi` | Configured for `claude-sonnet-5-5` |
| `DeepSeek Chat Model` | `deepSeekApi` | Configured for `deepseek-v4.1-flash-1017` |
| `OpenAI Chat Model` | `openAiApi` | Configured for `gpt-5.2` |
| `TypeSafe AI` | `typeSafeAiApi` | Configured for `jev-latest` |

> **Tip:** If your account or region does not have access to one of the exact model IDs configured in the workflow, update the model selector in that node to an equivalent available model before running.

## Step 3: Run the Benchmark

1. Click **Execute workflow** on the `When clicking ‘Execute workflow’` manual trigger node.
2. Wait for all stages to complete:
   - `Basic LLM Chain` generates 10 test cases.
   - `Split Out` fans out 10 items across the 5 model branches (50 total generations).
   - `Merge` collects all 50 responses.
   - `TypeSafe AI` evaluates each of the 50 responses.
   - `Code in JavaScript` computes rankings and averages.
3. Inspect the outputs:
   - **`Final Model Commparison`**: Ranked JSON/table summary (`Rank`, `Model`, `Average Score (/4)`, `Evaluation Confidence`, `Tests Evaluated`).
   - **`QuickChart2(Average Score)`**: Binary PNG chart comparing average scores across models.
   - **`QuickChart1 (Average Coonfidence)`**: Chart comparing average evaluation confidence across models.

## Optional: Pinning Test Cases for Repeatable Comparisons

Because `Basic LLM Chain` generates a fresh set of 10 questions on every run, you can pin the output of `Split Out` inside the n8n editor if you want to re-run the exact same 10 questions across different model versions or prompt iterations.
