# AI-Powered Chatbot - LangChain

A conversational chatbot built with LangChain, an OpenAI chat model, and a
Streamlit interface. The notebook and automated tests include an offline path,
so you can validate the application without an API key or paid model call.

## Project files

- `project.ipynb` - assignment notebook: problem, architecture, implementation,
  offline evaluation, optional live call, and conclusions.
- `app.py` - interactive Streamlit deployment.
- `chatbot.py` - shared LangChain logic, prompt, and conversation handling.
- `tests/test_chatbot.py` - deterministic tests that use a fake model.
- `report.pdf` - project overview, architecture, workflow, evaluation, captured
  app screenshot, limitations, and future improvements.
- `app_screenshot.png` - screenshot captured from the locally running Streamlit
  interface (no live model response is shown).
- `generate_report.py` - standard-library script to regenerate the PDF.
- `requirements.txt` - Python dependencies.

## Setup

Use Python 3.10 or later. From this folder, create and activate a virtual
environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In VS Code, open `project.ipynb`, choose **Select Kernel**, and select the
project `.venv` Python environment. If it is not listed, run
`python -m ipykernel install --user --name genai-chatbot --display-name "Python (GenAI Chatbot)"`
from the activated environment, then select **Python (GenAI Chatbot)**.

Copy `.env.example` to `.env` and replace the placeholder with your own API key.
Keep `.env` private; it is excluded by `.gitignore`. The model defaults to
`gpt-4o-mini`; set `OPENAI_MODEL` in `.env` to select another model supported by
your account.

## Run the application

```powershell
streamlit run app.py
```

Open the local address printed by Streamlit. The app keeps conversation history
in the current Streamlit session, includes up to eight earlier turns in a model
request, and offers a clear-conversation button. A valid API key and network
access to the provider are needed for live responses. Model/API failures are
shown in the interface.

## Notebook and tests

Open `project.ipynb` in Jupyter or VS Code and run its cells from top to bottom.
The evaluation cell uses a fake model, so it does not make a network request.
The optional live-call cell runs only when `OPENAI_API_KEY` is configured.

Run the offline unit tests:

```powershell
python -m unittest discover -s tests -v
```

## Regenerate report and ZIP

Regenerate the report using only the Python standard library:

```powershell
python generate_report.py
```

From the parent folder, create the submission archive:

```powershell
Compress-Archive -Path .\Final project\* -DestinationPath .\Final_Capstone_Project.zip -Force
```

Do not include `.env` or any real API key in the submission archive. The report
includes a screenshot of the running interface; it does not claim a live model
response or substitute a fabricated answer for one.

## Design and limitations

The app sends user prompts and selected recent chat turns to the configured
OpenAI model. It does not retrieve external documents or guarantee factual
accuracy. Keep secrets and sensitive personal data out of prompts. The
deterministic test suite checks prompt construction, history limits, blank input,
and empty model responses without pretending to evaluate a live model's factual
quality.
