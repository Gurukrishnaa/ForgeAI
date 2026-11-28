# ForgeAI — The Agent That Builds Agents

ForgeAI is a Streamlit application that accepts a one-paragraph brief and a folder of documents, interviews the user for clarifications, checks groundability, generates a declarative agent, builds and runs an evaluation suite, optimizes for up to 3 iterations, and produces an honest quality report.

## Local Setup

1. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Configure your local environment:
   ```powershell
   copy .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env`.

4. Run the Streamlit app:
   ```powershell
   streamlit run streamlit_app.py
   ```

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Connect the repository in Streamlit Community Cloud with `streamlit_app.py` as the main file.
3. Add `GEMINI_API_KEY` under **App Settings → Secrets**.
