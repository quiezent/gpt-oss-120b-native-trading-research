# Code

A snapshot of Trader Training's code as of 26 December 2026 (the commit of 25 December, after December's run). It runs on Windows with Python 3.11, against IB Gateway (paper port) through the TWS Gateway Owner's broker framework. That framework is not included here; `trader.py`'s `PaperWorld` and the research tools call it. Market data, news, checkpoints and run logs are not included.

| File | What it does |
|---|---|
| `live.py` | The live loop: 07:30 data refresh, looks every 30 minutes from 09:00 to 15:30 ET, fill syncs, the 16:15 record |
| `agent.py` | One look: gpt-oss on Tinker with native tool calls, or Claude through the Claude CLI |
| `tools.py`, `mcp_server.py` | The research tools and `submit`, the same for every model (MCP for Claude) |
| `paper.py` | Splits the paper account into sleeves by order reference; cash, positions and costs per sleeve |
| `trader.py` | Prompts, the market table and order parsing, shared by simulation and the paper account |
| `sim.py`, `simgw.py` | Daily-bar market simulator, and a point-in-time stand-in for the gateway |
| `reward.py` | The training reward (see the [training report](../reports/2026-10-18-training-rl1-to-rl3.md)) |
| `train.py`, `train2.py`, `sft2.py`, `eval2.py` | rl1; rl2 and rl3; the rejection-sampling SFT test; paired evaluation |
| `forecast.py`, `ml.py`, `ml_eval.py`, `ml_research/` | The ML forecast tool, and every model we tested for it (see the [ML report](../reports/2026-10-19-ml-forecast-tool.md)) |
| `p1.py`, `nav_runner.py`, `analyze_nav.py`, `tsla_counterfactual.py` | Our 14 October re-test of Codex's NAV4 and NAV9 |
| `train4.py`, `intrasim.py`, `replay4.py`, `eval4.py`, `parity4.py` | The intraday simulator, the rl4/rl5 trainer, and the replay, evaluation and parity checks that judge it (rl6 and rl6b were trained from a later branch of these files) |
| `week_read.py`, `risk_split.py`, `rates.py`, `dividends.py` | The weekly live comparison, the risk split per sleeve, the rates line in every sleeve's state, and dividends in the sleeve books |
| `forecast3.py`, `ml3_validate.py`, `warm_outside.py`, `broad_fetch.py` | ML3 (the overnight-gap band) and its validation, the morning warm-up of names outside the 523, and the broad-universe daily-bar fetch |
| `forecast4.py`, `forecast5.py` | ML4 and ML5: the shorter tool text, the book line, outside-stock earnings dates and ML5.4's take-profit window lines |
| `leftovers.py`, `text_since.py` | What a finished run's sleeves still hold and their working orders, listed and wound up in one sitting; the model text changed since a given commit |
| `month_final.py`, `widen_fetch.py` | December's end-of-month result at the official close (it sends, cancels and books nothing), and the daily update of 40 outside names' prices |
| `lists/` | Stock universes, industries and the ETF list |

API keys are read from environment variables (`ml_research/keys.py`); none are in the code. No open-source licence has been chosen yet, so ask before reusing the code.
