\# AI-Powered Customer Support Agent



An intelligent customer support agent built with Python and Large Language Models (LLMs). It understands customer requests, makes decisions, uses tools, maintains conversation context, and handles sensitive actions through confirmation-based workflows.



\## Key Features



\- \*\*LLM Integration:\*\* Gemini as the primary model with Groq fallback.

\- \*\*Intent Classification:\*\* Classifies customer requests into categories such as order status, complaints, refunds, and cancellations.

\- \*\*Tool Calling:\*\* Executes dedicated tools to retrieve order information and process customer requests.

\- \*\*Conversation Memory:\*\* Maintains customer context and conversation history.

\- \*\*RAG Knowledge Base:\*\* Uses a knowledge base to support customer responses with relevant information.

\- \*\*Guardrails:\*\* Applies validation and safety checks to agent decisions.

\- \*\*Human Confirmation:\*\* Requires explicit customer confirmation before sensitive actions.

\- \*\*Evaluation:\*\* Includes an evaluation framework to measure agent performance.

\- \*\*Streamlit Interface:\*\* Provides an interactive customer support experience with authentication.



\## Architecture



The agent follows a structured workflow:



1\. Receive a customer message.

2\. Classify the customer's intent.

3\. Retrieve relevant context and memory.

4\. Decide whether to respond, ask for information, or call a tool.

5\. Validate the decision using guardrails.

6\. Execute approved actions when appropriate.

7\. Return the response and maintain conversation context.



\## Tech Stack



\- Python

\- Google Gemini

\- Groq

\- Pydantic

\- Streamlit

\- SQLite

\- Retrieval-Augmented Generation (RAG)

\- Git \& GitHub



\## Project Structure



```text

agentic-ai-customer-support-agent/

├── app.py

├── main.py

├── auth\_service.py

├── data\_service.py

├── memory\_service.py

├── planning\_service.py

├── execution\_service.py

├── guardrails.py

├── evaluation.py

├── evaluation\_results.json

├── inspect\_data.py

├── knowledge\_base/

│   └── customer\_support\_faq.txt

├── pages/

│   └── evaluation\_dashboard.py

├── test\_gemini.py

├── test\_groq.py

├── test\_tool.py

├── test\_reliability.py

├── .gitignore

└── README.md

```



\## Evaluation Results



The current evaluation run achieved:



| Metric | Result |

|---|---:|

| Test Cases | 7 |

| Passed | 7 |

| Failed | 0 |

| Overall Success Rate | 100% |

| Classification Accuracy | 100% |

| Decision Accuracy | 100% |

| Tool Selection Accuracy | 100% |



\*Results represent the current evaluation test suite, not a guarantee of production performance.\*



\## Setup



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/agentic-ai-customer-support-agent.git

cd agentic-ai-customer-support-agent

```



\### 2. Create and activate a virtual environment



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



Install the required packages used by the project:



```powershell

pip install streamlit google-genai groq pydantic pandas

```



\### 4. Configure API Keys



Set your API keys as environment variables in PowerShell:



```powershell

$env:GEMINI\_API\_KEY = Read-Host "Paste your Gemini API Key"

$env:GROQ\_API\_KEY = Read-Host "Paste your Groq API Key"

```



Never commit real API keys or `.env` files to GitHub.



\### 5. Run the application



```powershell

python -m streamlit run app.py

```



\## Dataset



This project uses the Brazilian E-Commerce Public Dataset by Olist for demonstration and testing.



The dataset is not included in this repository. Add the required CSV files to a local `dataset/` directory before running features that depend on order data.



\## Security Notes



\- API keys are loaded from environment variables.

\- Passwords are securely hashed.

\- Sensitive customer actions require explicit confirmation.

\- Local databases and customer datasets are excluded from version control.



\## Disclaimer



This is an educational and portfolio project demonstrating Agentic AI concepts. It is not a production customer support system, and its sample policies and evaluation results are for demonstration purposes only.



\## Author



Developed as a hands-on project focused on Agentic AI, LLM-powered workflows, tool calling, memory, RAG, and backend engineering.

