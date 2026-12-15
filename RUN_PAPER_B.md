# Running the Paper B language-model experiments (on your computer)

1. Unzip, then in a terminal inside the folder:
       pip install -r requirements.txt anthropic
2. Set your Anthropic API key (never paste it into a chat):
       export ANTHROPIC_API_KEY=...        (Windows PowerShell: $env:ANTHROPIC_API_KEY="...")
3. Start small: one seed with the smaller model, then check cost:
       python run_agent.py --agent llm --model claude-haiku-5-5 --seeds 0
       python run_agent.py --summarize      # see mean_input_tokens / mean_output_tokens
4. If the cost is acceptable, run the full set:
       python run_agent.py --agent llm --model claude-haiku-5-5  --seeds 0 1 2
       python run_agent.py --agent llm --model claude-sonnet-5-5 --seeds 0 1 2
   Runs resume automatically if interrupted.
5. Send back the folder results/agent_runs (it contains no keys), and I will write the results section.
