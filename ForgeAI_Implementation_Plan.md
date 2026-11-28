# ForgeAI --- Implementation Plan & Submission Checklist

**Assignment:** OceanAI --- Jr. GenAI Engineer Campus Recruitment\
**Project:** The Agent That Builds Agents\
**Goal:** Build a hosted Streamlit application that accepts an unseen
brief and document folder, generates a working agent, evaluates it,
improves it for up to three iterations, and reports honestly on its
quality.

------------------------------------------------------------------------

## 1. Definition of Done

ForgeAI is ready for review when all of the following are true:

-   [ ] A user can open the deployed Streamlit application.
-   [ ] A user can provide a one-paragraph brief and upload a document
    folder.
-   [ ] The application inspects the documents and asks no more than
    five clarifying questions.
-   [ ] It produces a structured requirements document.
-   [ ] It flags requested capabilities that the uploaded documents
    cannot support.
-   [ ] It generates a declarative agent definition containing a system
    prompt, retrieval configuration, selected tools, and output
    contract.
-   [ ] It automatically generates at least 20 evaluation cases from the
    documents.
-   [ ] The evaluation set includes answerable, out-of-scope/refusal,
    and edge-case questions.
-   [ ] It runs the generated agent against the evaluation set and
    scores each case.
-   [ ] It classifies failures as retrieval miss, prompt defect,
    hallucination, or wrong refusal.
-   [ ] It applies targeted fixes and reruns evaluation, with no more
    than three optimization iterations.
-   [ ] It records every change, reason, addressed failures, and
    before/after scores.
-   [ ] It produces an honest final report, including remaining failures
    and their likely causes.
-   [ ] A generic chat runner can load and run a generated agent
    definition.
-   [ ] Two complete, deliberately different demonstrations are
    committed with their artifacts.
-   [ ] The application can process a new brief and document set without
    code changes specific to that brief.
-   [ ] The repository includes setup and deployment instructions,
    prompts, tests, and sample data.

The assignment requires all nine core requirements. UI and hosting are
optional bonus features, but this plan includes Streamlit hosting.

------------------------------------------------------------------------

## 2. Recommended Technology Choices

Keep the implementation simple and deployable.

  -----------------------------------------------------------------------
  Area                                Choice
  ----------------------------------- -----------------------------------
  Language                            Python

  Web application                     Streamlit

  Model API                           Gemini API, using a model available
                                      to the account

  Configuration/secrets               `python-dotenv` locally; Streamlit
                                      Secrets when hosted

  PDF text extraction                 PyMuPDF

  CSV handling                        pandas

  Retrieval                           ChromaDB or a lightweight
                                      in-memory/vector retrieval
                                      implementation

  Evaluation                          Deterministic Python checks plus an
                                      LLM judge

  Artifacts                           JSON, Markdown, and downloadable
                                      ZIP

  Version control                     Git and GitHub

  Hosting                             Streamlit Community Cloud
  -----------------------------------------------------------------------

Do not make the application depend on a local model being available on
the hosting server. Use API inference for generation. A local judge may
be added only if it is practical; it is not required.

**Cost control:** Use public or synthetic demo documents, save generated
evaluation sets, avoid regenerating them during every rerun, and enforce
a maximum of three optimizer iterations. Check the current model/API
limits before deployment; free-tier availability and quotas can change.

------------------------------------------------------------------------

## 3. Application Architecture

Implement ForgeAI as a sequence of explicit stages. Each stage should
accept structured inputs and return structured outputs.

``` text
Streamlit UI
    |
    v
Brief + uploaded documents
    |
    v
Document ingestion and inspection
    |
    v
Intake interviewer (0–5 questions)
    |
    v
Structured requirements
    |
    v
Groundability guard
    |
    v
Agent generator
    |
    v
Generated agent definition
    |
    +--------------------------+
    |                          |
    v                          v
Generated evaluation set    Generic chat runner
    |                          |
    v                          |
Judge / per-case scoring <-----+
    |
    v
Failure classification
    |
    v
Targeted optimizer (max 3 iterations)
    |
    v
Final agent + scorecards + honest report
    |
    v
Download artifacts / ZIP
```

The generated agent must use the same runtime interface during
evaluation and interactive chat. Do not create a separate,
special-purpose evaluation implementation that behaves differently from
the chat runner.

------------------------------------------------------------------------

## 4. Repository Structure

Use this structure as the initial target. Add files only when they have
a clear responsibility.

``` text
ForgeAI/
├── streamlit_app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   ├── document_processor.py
│   ├── retrieval.py
│   ├── intake.py
│   ├── groundability.py
│   ├── agent_generator.py
│   ├── eval_generator.py
│   ├── agent_runtime.py
│   ├── judge.py
│   ├── failure_classifier.py
│   ├── optimizer.py
│   ├── report.py
│   └── tools/
│       ├── __init__.py
│       ├── registry.py
│       ├── csv_lookup.py
│       ├── calculator.py
│       ├── public_api.py
│       └── current_date.py
├── prompts/
│   ├── intake.md
│   ├── requirements.md
│   ├── agent_generation.md
│   ├── eval_generation.md
│   ├── judge.md
│   └── optimizer.md
├── tests/
│   ├── test_document_processor.py
│   ├── test_groundability.py
│   ├── test_agent_runtime.py
│   ├── test_eval_schema.py
│   └── test_optimizer_limits.py
├── data/
│   ├── hr_assistant/
│   │   ├── documents/
│   │   └── synthesis_prompt.md
│   └── procurement_assistant/
│       ├── documents/
│       └── synthesis_prompt.md
└── runs/
    ├── hr_assistant/
    └── procurement_assistant/
```

Generated run artifacts should be committed for the two demos. Do not
commit API keys, private user uploads, or temporary files.

------------------------------------------------------------------------

## 5. Data Contracts

Use JSON schemas or equivalent validation for all important stage
outputs. Validate model responses before passing them to another stage.
If a response is invalid, retry with a bounded repair prompt; do not
silently accept malformed output.

### 5.1 Requirements document

Include:

-   `brief`
-   `audience`
-   `scope`
-   `tone`
-   `must_answer_topics`
-   `must_refuse_topics`
-   `unsupported_requests`
-   `available_sources`
-   `required_tools`
-   `output_requirements`
-   `clarifications`
-   `open_questions`

The interviewer must ask at most five questions total. Questions should
resolve meaningful ambiguity, not ask for information already evident in
the brief or documents.

### 5.2 Agent definition

Include:

-   `agent_name`
-   `purpose`
-   `system_prompt`
-   `retrieval`: chunk size, overlap, top-k, and any other settings
    actually used
-   `tool_names`: names selected from the registered tools only
-   `output_contract`: required response fields or formatting rules
-   `refusal_policy`
-   `source_citation_policy`
-   `version`

The definition must be declarative and serializable. The runtime must
load it without code changes for each generated agent.

### 5.3 Evaluation case

Each case should include:

-   `case_id`
-   `category`: answerable, refusal, or edge_case
-   `question`
-   `expected_facts`
-   `expected_sources`: document name and page/row/section when
    available
-   `should_refuse`
-   `reason`
-   Optional `notes` for ambiguity or multi-document reasoning

Generate at least 20 cases per demo. Ensure the set contains all three
required categories; choose a documented distribution, for example 12
answerable, 4 refusal, and 4 edge cases. Do not claim a case is grounded
if the source does not support its expected facts.

### 5.4 Evaluation result

For each case, record:

-   `case_id`
-   `agent_answer`
-   `retrieved_sources`
-   `grounded`
-   `facts_correct`
-   `refusal_correct`
-   `passed`
-   `failure_category` when failed
-   `judge_explanation`

Use deterministic checks wherever possible, such as verifying cited
source identifiers or required facts. Use an LLM judge for semantic
comparisons, but do not rely on one unguarded judge score.

### 5.5 Iteration log

For each iteration, record:

-   iteration number (1--3)
-   failing case IDs
-   failure categories and counts
-   targeted change
-   why the change was selected
-   cases expected to improve
-   score before
-   score after
-   regressions, if any
-   decision to continue or stop

------------------------------------------------------------------------

## 6. Core Requirement Implementation

### Requirement 1 --- Intake interviewer

1.  Read the brief.
2.  Inspect document names, extracted text, and coverage summaries.
3.  Identify ambiguities that materially affect the agent.
4.  Ask no more than five questions.
5.  Accept answers and produce the requirements document.
6.  Preserve unanswered questions as explicit assumptions or open
    questions.

### Requirement 2 --- Groundability guard

1.  Compare each must-answer topic and requested capability against the
    uploaded evidence.
2.  Mark each as supported, partially supported, or unsupported.
3.  Identify missing information before agent generation.
4.  Add unsupported requests to the requirements output.
5.  Configure the generated agent to state when evidence is insufficient
    rather than inventing an answer.

Do not treat a topic as supported merely because it appears in the
brief.

### Requirement 3 --- Agent generator

Generate the complete agent definition from the validated requirements
and document inventory.

-   Use only registered tools.
-   Attach only tools justified by the brief.
-   Produce explicit retrieval and citation behavior.
-   Define refusal behavior for unsupported or out-of-scope questions.
-   Validate the generated definition before saving it.

### Requirement 4 --- Evaluation generator

1.  Generate at least 20 cases from the source documents.
2.  Include answerable questions with expected facts and sources.
3.  Include questions that must be refused.
4.  Include edge cases, such as ambiguous wording or answers requiring
    two documents.
5.  Validate that expected facts are supported by the documents.
6.  Save the generation prompt and the generated cases.
7.  Save the evaluation set so later iterations reuse it rather than
    regenerate it.

The evaluation set must be generated, not manually written. Human review
may verify quality, but must not replace generation.

### Requirement 5 --- Judge

Score every case for:

-   Grounding in retrieved/source evidence
-   Correctness against expected facts
-   Correct refusal behavior
-   Overall pass/fail

Defend against LLM-judge weaknesses:

-   Use deterministic checks alongside the LLM judge.
-   Keep the expected facts and source evidence visible to the judge.
-   Avoid asking the judge to reward verbosity.
-   Where practical, compare answer and reference in more than one
    ordering or use a fixed rubric.
-   Log the judge's explanation and the evidence used.
-   Do not equate confident wording with correctness.

### Requirement 6 --- Critic--optimizer loop

Run no more than three optimization iterations.

For each failed case:

1.  Classify the failure as retrieval miss, prompt defect,
    hallucination, or wrong refusal.
2.  Identify the likely cause using retrieved chunks, expected facts,
    and answer.
3.  Propose a narrow change.
4.  Apply only the relevant change.
5.  Rerun the evaluation set.
6.  Record score changes and regressions.

Stop when all tests pass, the iteration limit is reached, or another
iteration is not improving results. Never claim a fix worked without
rerunning evaluation.

### Requirement 7 --- Honest reporting

The report must include:

-   Brief and document set summary
-   Final agent definition or a reference to it
-   Number of evaluation cases and category breakdown
-   Initial score and score after each iteration
-   Per-case results
-   Failure categories and examples
-   Changes made and their measured impact
-   Remaining failures and likely reasons
-   Limitations and unsupported requests

Do not fabricate scores or report 100% unless every required check
actually passed.

### Requirement 8 --- Runnable product

Build one generic runtime that:

1.  Loads an agent definition.
2.  Loads or indexes that run's documents.
3.  Retrieves relevant evidence.
4.  Applies the generated system prompt and output contract.
5.  Invokes only the tools listed in the definition.
6.  Returns an answer with source information where available.

The Streamlit chat runner and evaluator must call this same runtime.

### Requirement 9 --- Two full demonstrations

Run the factory end to end on two different scenarios and commit all
artifacts.

**Demo A: HR policy assistant** - Use two or three public or synthetic
HR policy documents. - Include topics such as leave, attendance, or
benefits only if the documents actually cover them. - Save the
document-generation prompt if documents are synthetic.

**Demo B: Ship-spares procurement assistant** - Use a parts catalogue
CSV and supplier documents. - Include cases requiring CSV lookup and
cases requiring information from multiple sources. - Save the
document-generation prompt if documents are synthetic.

For both demos, commit requirements, agent definition, generated
evaluation set, iteration logs, scorecards, and final report.

------------------------------------------------------------------------

## 7. Tool Registry

Implement 3--4 tools, as required by the assignment. Suggested registry:

  -----------------------------------------------------------------------
  Tool                    Purpose                 Example use
  ----------------------- ----------------------- -----------------------
  CSV lookup              Search structured       Procurement assistant
                          catalogue rows          

  Calculator              Perform arithmetic      Quantity or cost
                                                  calculations

  Public HTTP API         Retrieve a public data  Only when the brief
                          point                   needs it

  Current date            Return current date     Time-sensitive policy
                                                  interpretation, if
                                                  needed
  -----------------------------------------------------------------------

Each tool should have a name, description, input schema, and
implementation. The generator must select from this registry, not invent
tool names.

Test that an HR agent does not receive an irrelevant weather/API tool.

------------------------------------------------------------------------

## 8. Streamlit UI

Implement the interface in `streamlit_app.py` with clear stages.

### Page sections

1.  **Create run**
    -   Brief text area
    -   Multiple document upload
    -   Start button
2.  **Intake**
    -   Show up to five clarifying questions
    -   Input for answers
    -   Continue button
3.  **Requirements**
    -   Display structured requirements
    -   Display supported/partially supported/unsupported topics
    -   Allow review before generation
4.  **Agent generation**
    -   Show generation status
    -   Display/download agent definition
5.  **Evaluation**
    -   Show generated case count and categories
    -   Run evaluation button
    -   Display per-case results and aggregate score
6.  **Optimization**
    -   Show iteration number, diagnosed failures, and proposed targeted
        change
    -   Run next iteration button
    -   Enforce maximum of three iterations
7.  **Final report**
    -   Show final scorecard and remaining failures
    -   Download artifacts as JSON/Markdown/ZIP
8.  **Chat with generated agent**
    -   Load the generated definition
    -   Chat using the same runtime used by evaluation

### Streamlit implementation rules

-   Use `st.session_state` for workflow state.
-   Use caching only for reusable, safe resources such as model clients
    or immutable demo indexes.
-   Do not cache user-specific private uploads across users.
-   Do not regenerate expensive artifacts on every rerun.
-   Handle missing API keys and API errors with clear messages.
-   Put secrets in Streamlit Secrets in deployment, and `.env` locally.
-   Keep temporary uploads in temporary directories and clean them up.
-   Provide downloadable artifacts so the run can be preserved even if
    the hosted instance restarts.

------------------------------------------------------------------------

## 9. Hosting and Deployment

Target: Streamlit Community Cloud.

Before deployment:

-   [ ] App runs locally using `streamlit run streamlit_app.py`.
-   [ ] `requirements.txt` contains all runtime dependencies.
-   [ ] No absolute local file paths are required.
-   [ ] API key is read from environment/secrets, never hardcoded.
-   [ ] `.env` is ignored by Git.
-   [ ] The app can start without demo files being present in a
    developer-specific location.
-   [ ] Upload size and processing time are handled with clear
    limits/messages.
-   [ ] Generated artifacts can be downloaded.
-   [ ] A fresh clone can be set up using the README.

Deployment steps:

1.  Push the repository to GitHub.
2.  Create/select the Streamlit Community Cloud app.
3.  Choose the repository, branch, and `streamlit_app.py`.
4.  Add the required API key under the app's Secrets settings.
5.  Deploy.
6.  Test the deployed app using a demo run.
7.  Test a new brief and document set.
8.  Record the public app URL in the README.

Do not assume hosted local storage is permanent. Treat uploaded
documents and generated files as temporary unless explicitly persisted
elsewhere. Hosting is a bonus feature in the assignment, not a
substitute for committing demo artifacts.

------------------------------------------------------------------------

## 10. Build Order and Milestones

Complete these milestones in order. Do not start the next milestone
until the current one has a working test.

### Milestone 1 --- Repository and deployment skeleton

-   Create repository and virtual environment.
-   Create `streamlit_app.py`.
-   Add requirements and secret handling.
-   Display a basic Streamlit page.
-   Deploy the skeleton and verify the public URL.

**Acceptance:** The hosted page loads successfully and does not expose
secrets.

### Milestone 2 --- Document ingestion

-   Accept PDF and CSV uploads.
-   Extract text and metadata.
-   Split text into chunks while retaining source/page information.
-   Display a document inventory and extraction preview.

**Acceptance:** A sample upload produces traceable chunks with correct
source metadata.

### Milestone 3 --- Intake and requirements

-   Implement the interviewer prompt.
-   Enforce five-question maximum.
-   Validate requirements JSON.
-   Add groundability status for requested topics.

**Acceptance:** The app produces a valid requirements document and flags
unsupported topics.

### Milestone 4 --- Agent generator and runtime

-   Define the agent JSON schema.
-   Generate definitions.
-   Implement retrieval and tool selection.
-   Build generic runtime and chat interface.

**Acceptance:** A generated agent answers a source-supported question
and identifies its evidence.

### Milestone 5 --- Evaluation generation and judge

-   Generate at least 20 cases.
-   Validate source support.
-   Implement per-case judge results and scorecard.

**Acceptance:** All required case categories are present and every case
receives a result.

### Milestone 6 --- Optimizer

-   Implement failure categories.
-   Apply targeted changes.
-   Log changes and before/after results.
-   Enforce three-iteration maximum.

**Acceptance:** A deliberately introduced failure is diagnosed,
targeted, and reevaluated; logs show the actual score change.

### Milestone 7 --- Two demonstrations

-   Prepare HR and procurement datasets.
-   Run the complete pipeline on both.
-   Inspect generated artifacts.
-   Commit complete run artifacts.

**Acceptance:** Both runs are reproducible from committed inputs and
documented outputs.

### Milestone 8 --- Final hardening

-   Test malformed model output and API errors.
-   Test unsupported questions and wrong refusals.
-   Test empty/large uploads and missing files.
-   Test fresh deployment.
-   Complete README and demo instructions.

**Acceptance:** A reviewer can deploy or run the project from the README
and use it with an unseen brief.

------------------------------------------------------------------------

## 11. Optional Stretch Goals --- Only After Core Completion

Choose stretch goals only after all nine requirements work:

-   Prompt tournament: generate two or three prompts and select using
    evaluation results.
-   Budget enforcement: track tokens/latency and stop when iterations no
    longer help.
-   Human checkpoint: let the requester approve/edit requirements.
-   Human baseline: compare one factory-generated agent with a manually
    written agent.
-   Regression mode: rerun an existing evaluation set after documents
    change.
-   UI and hosting: Streamlit UI and free-tier deployment.

Do not sacrifice core reliability to add these.

------------------------------------------------------------------------

## 12. Final Submission Checklist

### Code and documentation

-   [ ] Source code committed.
-   [ ] `requirements.txt` committed.
-   [ ] README includes setup, configuration, local run, deployment, and
    demo instructions.
-   [ ] All generation prompts committed.
-   [ ] Tests committed and runnable.
-   [ ] No API keys or confidential documents committed.

### Demo artifacts --- both runs

-   [ ] Input brief.
-   [ ] Source documents and/or CSV.
-   [ ] Document synthesis prompt, if applicable.
-   [ ] Requirements document.
-   [ ] Agent definition.
-   [ ] Generated evaluation set (20+ cases).
-   [ ] Per-case evaluation results.
-   [ ] Iteration logs.
-   [ ] Scorecards.
-   [ ] Final honest report.

### Review readiness

-   [ ] Public Streamlit URL works.
-   [ ] Application accepts a new brief and documents.
-   [ ] No brief-specific code changes are required.
-   [ ] Tool selection is appropriate.
-   [ ] Maximum five intake questions is enforced.
-   [ ] Maximum three optimization iterations is enforced.
-   [ ] Generated agent runs in the generic chat runner.
-   [ ] Remaining failures are visible and explained.

------------------------------------------------------------------------

## 13. Source of Requirements

The mandatory requirements and review expectations in this plan are
taken from the OceanAI assignment PDF. The specific technology stack,
repository layout, data contracts, implementation order, and deployment
approach are engineering recommendations for building a maintainable,
hostable solution.

**Guiding principle:** Build a factory that can demonstrate its work and
admit its limitations---not a demo that merely looks successful.
