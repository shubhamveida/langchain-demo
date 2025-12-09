import os

# --- LOG SUPPRESSION ---
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

import json
import random
import pandas as pd
import yfinance as yf
from pathlib import Path
from dotenv import load_dotenv

# --- RICH FORMATTING ---
from rich import print
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt
from rich.markdown import Markdown

# --- GEMINI & LANGCHAIN ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# 1. Setup & Config
load_dotenv()
console = Console()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found. Please set it in your environment or .env file.")

def llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        max_retries=2,
    )

# 2. Data Loading (READ ONLY)
DATA = Path("data/sample_alerts.json")
REPORTS_DIR = Path("reports")  # New: Directory for reports

def load_data():
    if not DATA.exists():
        console.print(Panel(
            f"[bold red]File not found: {DATA}[/bold red]\n\n"
            "Please create the 'data' folder and 'sample_alerts.json' file \n"
            "using the provided JSON content before running this script.",
            title="Configuration Error",
            border_style="red"
        ))
        exit(1)
    
    try:
        return json.load(open(DATA, "r", encoding="utf-8"))
    except json.JSONDecodeError:
        console.print(f"[bold red]Error:[/bold red] The file {DATA} contains invalid JSON.")
        exit(1)

# 3. Enrichment Helpers
def get_market_data(ticker: str):
    try:
        if not ticker or ticker == "N/A": 
            return {"ticker": ticker, "info": "no market data required"}
        t = yf.Ticker(ticker)
        hist = t.history(period="5d", progress=False)
        if len(hist) >= 2:
            last_close = float(hist["Close"].iloc[-1])
            prev_close = float(hist["Close"].iloc[-2])
            change = (last_close - prev_close) / prev_close * 100
            return {"ticker": ticker, "last_close": last_close, "day_change_pct": round(change, 2)}
        return {"ticker": ticker, "info": "insufficient history"}
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}

def get_transaction_history(account_id: str, n=5):
    rng = random.Random(hash(account_id) & 0xFFFFFFFF)
    return [{
        "txn_id": f"TXN-{account_id}-{i}",
        "amount": round(rng.uniform(50, 50000), 2),
        "currency": "USD",
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "category": rng.choice(["transfer", "withdrawal", "trade", "deposit"])
    } for i in range(n)]

def get_customer_risk_profile(account_id: str):
    return {
        "account_id": account_id,
        "risk_tier": random.choice(["low", "medium", "high"]),
        "kye_age_days": random.randint(30, 1200)
    }

def enrich(alert):
    with console.status("[bold green]Enriching data (Market, KYC, History)..."):
        return {
            "market": get_market_data(alert.get("ticker", "")),
            "recent_txns": get_transaction_history(alert["account_id"]),
            "kyc": get_customer_risk_profile(alert["account_id"]),
        }

# 4. Triage & Workflow Logic
class TriageDecision(BaseModel):
    severity: str = Field(description="low|medium|high")
    rationale: str
    recommended_action: str = Field(description="freeze|escalate|monitor|notify")

TRIAGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a senior financial crime analyst. Be concise and compliant."),
    ("human", "Given alert JSON and enrichments, assess severity and propose an action.\n"
              "Return strict JSON with keys: severity, rationale, recommended_action.\n"
              "Alert: {alert_json}\nEnrichment: {enrich_json}"),
])

def decide_and_act(alert, triage: TriageDecision):
    if triage.recommended_action == "freeze":
        return {"event": "freeze_account", "status": "simulated", "reason": triage.rationale}
    elif triage.recommended_action == "escalate":
        if request_human_approval(triage.rationale):
            return {"event": "escalate_case", "queue": "Level2-Compliance", "status": "simulated"}
        return {"event": "escalate_rejected", "status": "closed"}
    else:
        return {"event": "monitor", "status": "active"}

def request_human_approval(summary: str) -> bool:
    console.print(Panel(summary, title="[bold yellow]Human Approval Required[/bold yellow]", border_style="yellow"))
    console.print("[italic]>> Auto-approving for demo purposes...[/italic]")
    return True

# 5. Execution Logic & Report Saving
def save_report(alert_id, content):
    """Saves the markdown report to the reports directory."""
    if not REPORTS_DIR.exists():
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    file_path = REPORTS_DIR / f"{alert_id}_Report.md"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return file_path

def process_alert_id(alert_id, all_alerts):
    alert = next((a for a in all_alerts if a["alert_id"] == alert_id), None)
    
    if not alert:
        console.print(f"[bold red]Error:[/bold red] Alert ID {alert_id} not found.")
        return

    console.print(f"\n[bold blue]Processing {alert['alert_id']} | {alert['customer_name']}...[/bold blue]")
    
    # 1. Enrich
    enrich_payload = enrich(alert)

    # 2. Triage
    with console.status("[bold blue]Consulting Gemini Analyst..."):
        chain = TRIAGE_PROMPT | llm().with_structured_output(TriageDecision)
        triage_result: TriageDecision = chain.invoke({
            "alert_json": json.dumps(alert, ensure_ascii=False),
            "enrich_json": json.dumps(enrich_payload, ensure_ascii=False),
        })

    # Display Triage Result
    color = "red" if triage_result.severity == "high" else "yellow" if triage_result.severity == "medium" else "green"
    
    console.print(Panel(
        f"[bold]Rationale:[/bold] {triage_result.rationale}\n\n"
        f"[bold]Recommended Action:[/bold] {triage_result.recommended_action.upper()}",
        title=f"Gemini Analysis | Severity: [{color}]{triage_result.severity.upper()}[/{color}]",
        border_style=color
    ))

    # 3. Act
    action = decide_and_act(alert, triage_result)
    console.print(f"[bold]System Action Taken:[/bold] {action['event']} ({action['status']})")

    # 4. Post-Mortem
    with console.status("[bold purple]Generating Post-Mortem Documentation..."):
        post_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a compliance documentation assistant."),
            ("human", "Draft a professional post-mortem for this alert case. Use Markdown headers and bullet points.\nAlert: {alert}\nTriage: {triage}\nAction: {action}"),
        ])
        post_chain = post_prompt | llm()
        post_response = post_chain.invoke({
            "alert": json.dumps(alert, ensure_ascii=False),
            "triage": json.dumps(triage_result.model_dump(), ensure_ascii=False),
            "action": json.dumps(action, ensure_ascii=False),
        })

    # Display and Save
    console.print(Panel(Markdown(post_response.content), title="Final Case Report", border_style="white"))
    
    # --- New Save Logic ---
    saved_path = save_report(alert['alert_id'], post_response.content)
    console.print(f"\n[bold green]✔ Report successfully saved to: {saved_path}[/bold green]")
    console.print("\n" + "="*50 + "\n")

def display_menu(alerts):
    table = Table(title="Pending Financial Alerts", show_header=True, header_style="bold magenta")
    table.add_column("Alert ID", style="cyan", no_wrap=True)
    table.add_column("Customer", style="white")
    table.add_column("Trigger", style="yellow")
    table.add_column("Amount", justify="right", style="green")

    for a in alerts[:20]: 
        table.add_row(
            a["alert_id"], 
            a["customer_name"], 
            a["trigger"], 
            f"${a['txn_amount']:,.2f}"
        )
    
    console.print(table)
    if len(alerts) > 20:
        console.print(f"[italic]...and {len(alerts)-20} more[/italic]")

# Main Loop
if __name__ == "__main__":
    alerts_data = load_data()
    console.print(f"[bold green]Successfully loaded {len(alerts_data)} alerts.[/bold green]")
    
    while True:
        display_menu(alerts_data)
        
        user_input = Prompt.ask("\n[bold]Enter Alert ID to process (or 'exit')[/bold]").strip()
        
        if user_input.lower() == 'exit':
            console.print("[bold red]Exiting system. Goodbye![/bold red]")
            break
        
        process_alert_id(user_input, alerts_data)
        
        Prompt.ask("[italic]Press Enter to continue...[/italic]")