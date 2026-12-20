# Scripts-for-NUSIF

Standalone Python tools (backtester, portfolio analyzer, risk parity, risk simulator, Fama-French factors, options pricer, ETF analyzer, ML signals, screener). Data from Yahoo Finance (yfinance) and the Ken French library.

- Each script runs on its own: `python <script>.py`. Keep them independent, no shared package.

## Rules for every session
- Commits use the repo owner identity: `git config user.name Askaaarrr` and `git config user.email 253550642+Askaaarrr@users.noreply.github.com`. No Co-Authored-By, Claude-Session or "Generated with Claude" lines. A hook in `.claude/settings.json` blocks such commits.
- README and docs: first person, plain English, no AI copywriting phrases, no emoji, no em dashes. Keep existing info blocks unless the owner agrees to remove them.
- State only real data sources (Yahoo Finance, company filings).

## Subagents (.claude/agents)
- data-fetcher: prices/fundamentals to CSV. fact-checker: verify numbers before publishing. code-reviewer: read-only review before commits.
