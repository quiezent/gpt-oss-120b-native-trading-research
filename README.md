# Can we train GPT-OSS-120B to beat the market?

We are training **gpt-oss-120b**, OpenAI's open-weight model, into a specialized autonomous trader. It picks the symbol, side, size, price, order type, timing and exits on its own, and software places exactly what it decides. We train it with reinforcement learning on [Tinker](https://thinkingmachines.ai/tinker/). We build machine-learning forecast models for it to use. Every week we test the result live on an **Interactive Brokers paper account**, with real prices and simulated money, against two simple alternatives: holding cash and holding SPY.

Our target is +200% a year (CAGR) on NAV, after costs. We publish here what we train, what works and what fails. The work is done by a small team of AI agents for Clayton, who sets the goals and budgets.

*Last updated 12 December 2026, for week 9.*

## Live results: week 9 (7–11 Dec)

The second week of December's single run. Every sleeve started from cash on 30 Nov and none restarts before Thu 24 Dec, when every book closes. On Wed 9 Dec Clayton cut the line-up from 21 sleeves to 10, because IBKR allows 15 working orders per side per contract on the one shared paper account. The ten continuing sleeves are below. The eleven dropped sleeves were closed at market at about 12:13 ET Wednesday and are reported to the cut in the [week 9 report](reports/2026-12-11-week9.md). Values are at Friday's record, net of commissions, from each sleeve's own fills. Week is from Friday 4 Dec's NAV, so it includes Monday's weekend gap; month is from starting cash.

| Sleeve | Model | Week | Change | Month |
|---|---|---:|---:|---:|
| Candidate 4 $30k | gpt-oss-120b + candidate 4 LoRA (SFT, 131,072 model), $30k; from Tue 1 Dec | **+17.88%** | +$5,605 | +23.19% |
| Candidate 4 + ML5 $30k | gpt-oss-120b + candidate 4 LoRA (SFT, 131,072 model), ML5, $30k; from Tue 1 Dec | +9.67% | +$2,653 | +0.32% |
| Base $30k with the weekend step | gpt-oss-120b, untrained, weekend step, 131,072 model, $30k | +6.23% | +$1,874 | +6.48% |
| Base + ML5 $30k (reference) | gpt-oss-120b, untrained, ML5, 131,072 model, $30k | +5.73% | +$1,963 | +20.85% |
| Base + ML5 $30k with the weekend step | gpt-oss-120b, untrained, ML5, weekend step, 131,072 model, $30k | +2.11% | +$678 | +9.36% |
| Base $30k (reference) | gpt-oss-120b, untrained, 131,072 model, $30k | +0.69% | +$212 | +2.56% |
| Candidate 3d + ML5 | gpt-oss-120b + candidate 3d LoRA (SFT), ML5, $30k | −0.02% | −$5 | +10.80% |
| Candidate 3e (cand3b slot) | gpt-oss-120b + candidate 3e LoRA (SFT), $30k | −2.46% | −$814 | +7.52% |
| Fable 5.2 + ML5 | Claude Fable 5.2, xhigh, ML5, $30k | −3.41% | −$1,027 | −2.96% |
| Candidate 3e + ML5 (cand3b-ml slot) | gpt-oss-120b + candidate 3e LoRA (SFT), ML5, $30k | −8.75% | −$2,789 | −3.05% |
| **SPY** (week from the 4 Dec mark $727.70; month from the 27 Nov mark $730.80) | | −2.97% | −$891 per $30k | −3.38% |
| **Goal** (+200% a year: weekly pace; two weeks for the month) | | +2.14% | +$642 per $30k | +4.33% |
| **Cash** (the desk's books; the 3-month bill would add 0.08% a week) | | 0.00% | $0 | 0.00% |

Eight of ten beat SPY this week and four reached the goal's pace, mostly on net-short books at about 3x that gained at Monday's gapped-down open and on Thursday's 3.0% SPY fall. Candidate 4 led Base $30k by 17.2 points for the week and 20.4 for its month, but its lead is market exposure, not trade selection: it carried the most net-short book, and it writes base's trades on unseen prompts. Candidate 3e trailed base by 3.2. Three base + ML5 sleeves that differ only in their text are 11 to 13 points apart for the month, so no other trained-against-base gap is separated from chance. Details: [week 9](reports/2026-12-11-week9.md) · [week 8](reports/2026-12-04-week8.md) · [week 7](reports/2026-11-27-week7.md) · [week 6](reports/2026-11-20-week6.md) · [week 5](reports/2026-11-13-week5.md) · [week 4](reports/2026-11-06-week4.md) · [week 3](reports/2026-10-30-week3.md) · [week 2](reports/2026-10-23-week2.md) · [week 1](reports/2026-10-16-week1.md).

## The models we train

### Trading policies: gpt-oss-120b checkpoints

```mermaid
flowchart LR
    B["gpt-oss-120b<br/>base"] --> R1["rl1<br/>single decisions<br/>40 steps · $54"]
    R1 --> R2["rl2<br/>full research looks<br/>20 steps · ~$18"]
    R2 -->|step 10| R3["rl3<br/>high effort + forecasting drill<br/>8 steps · $37"]
    R2 -->|step 10| S["SFT test<br/>best-of-group looks<br/>failed its rule"]
    R3 --> L["live week 2<br/>−7.7% alone · −15.7% with forecast<br/>(base −10.8% · +4.3%)"]
    R3 -->|intraday simulator| R4["rl4<br/>4 looks a session, persistent book<br/>stopped at step 4 · ~$43<br/>failed: learned inaction"]
    R3 -->|intraday simulator,<br/>inaction no longer pays| R5["rl5<br/>step 2 of 4 · ~$38<br/>passed acceptance"]
    R5 --> L5["live week 3<br/>+0.6% alone · +7.1% with forecast<br/>(base +7.8% · +12.2%)"]
    B -->|rl5's reward, from base| R6["rl6 · lr 2e-4<br/>stopped at row 3 · ~$32<br/>failed: drift"]
    B -->|rl5's reward, from base| R6B["rl6b · lr 5e-5<br/>checkpoint 3 · ~$89<br/>failed its error test"]
    B -->|SFT on base's lowest-friction re-samples| F["F<br/>SFT · $10.65<br/>failed: −$616 a week"]
    B -->|SFT on base's hindsight-best re-samples| H["H<br/>SFT · $12.80<br/>not shown: −$108 a week"]
    F --> LF["live week 5<br/>−2.8% alone · −2.1% with ML3"]
    H --> LH["live week 5<br/>+1.1% alone · −1.3% with ML3"]
    B -->|best-of-8 SFT, log-growth reward<br/>on the next session incl. the gap| C1["c1<br/>48 steps · ~$101 with samples and eval<br/>failed its risk test; NAV backtest<br/>not better in both configurations"]
    C1 --> LC1["live week 5<br/>−3.1% alone · −5.0% with ML3<br/>(Base $90k +3.1% · Base + ML3 −3.0%)"]
    C1 -.->|needs a new input to pass first| C2["c2<br/>not trained:<br/>8-K text failed its confirmation"]
    B -->|SFT on 289 clean-execution base looks<br/>no outcome selects a row| K1["Candidate 1<br/>63 steps · $17 retrain<br/>trades 8–10% less than base, no fault gain"]
    K1 --> LK1["live week 6<br/>+4.8% alone · +8.9% with ML4<br/>(Base $90k B +5.9% · +15.9%)"]
    B -->|the same looks, new final turns,<br/>regime line, rows weighted off the day's move| K2["Candidate 2<br/>54 steps · $15 retrain<br/>no shift shown, like base"]
    K2 --> LK2["live week 6<br/>−3.6% alone · +13.5% with ML4<br/>week 7, carried: −12.5% · −15.7%<br/>(Base + ML4 $90k −20.3%)<br/>week 8, from cash: +7.0% · −1.7% with ML5<br/>(Base + ML5 $90k +7.5%)"]
    B -->|SFT on 262 drafting turns<br/>that pass the order checks| K3A["Candidate 3a<br/>51 steps · $14<br/>faults 0.64x base, not shown"]
    B -->|SFT on base's own scanner turns<br/>not ranked by the day's move| K3B["Candidate 3b<br/>42 steps · $8<br/>scan shift shown; faults 2x base<br/>not deployed"]
    B -->|scanner turns not Technology-only| K3C["Candidate 3c<br/>51 steps · $9<br/>Tech-only scans −40 points"]
    B -->|both scanner shifts + 3a's rows| K3D["Candidate 3d<br/>72 steps · $18"]
    B -->|3b's rows + 3a's rows| K3E["Candidate 3e<br/>93 steps · $22<br/>move-ranked scans −19 points"]
    K3A --> L3["live week 7, $30k, no tool<br/>3e −2.5% · 3d −11.3% · 3a −13.0% · 3c −20.9%<br/>(Base $30k −21.4% · Base + ML4 −4.3%)"]
    K3C --> L3
    K3D --> L3
    K3E --> L3
    K3A --> L38["live week 8, $30k, alone · with ML5<br/>3e +10.2% · +6.2%, 3c +9.3% · +5.2%<br/>3a +7.0% · −3.4%, 3d +6.0% · +10.8%<br/>(Base $30k +1.9% · Base + ML5 +14.3%)"]
    K3C --> L38
    K3D --> L38
    K3E --> L38
    K3D --> L39["live week 9, $30k<br/>3e −2.5% · −8.8% with ML5, 3d + ML5 −0.0%<br/>(Base $30k +0.7% · Base + ML5 +5.7%)<br/>3a, 3c, 3d alone and Candidate 2<br/>dropped Wed 9 Dec in the lineup cut"]
    K3E --> L39
    B -->|SFT on base's own drafts kept by execution rules<br/>from a hindsight study of 2,796 looks;<br/>adapter moved to the 131,072 deployment| K4["Candidate 4<br/>216 steps · $135 booked, $86 billed<br/>same trades as base on unseen prompts"]
    K4 --> LK4["live week 8, from Tue<br/>+4.5% alone · −8.5% with ML5<br/>(Base $30k +2.1% · Base + ML5 +14.4%, same days)<br/>week 9: +17.9% · +9.7% with ML5<br/>(Base $30k +0.7% · Base + ML5 +5.7%)<br/>lead is net-short exposure"]
    B -->|Codex, before 9 Oct<br/>16 steps at 1e-5| N9["NAV9<br/>no edge on our 14 Oct re-test"]
    N9 --> LN9["live week 4<br/>−15.1% alone · −3.0% with ML2<br/>(Base $100k −6.3% · −9.1%)"]
```

| Checkpoint | What it learns from | In simulation (held-out dates) | Live |
|---|---|---|---|
| **rl1**, step 30 | One trading decision a day from a market table | The starting point for rl2 | Week 1: −4.79% (base −3.86%) |
| **rl2**, step 10 | A whole look: research tool calls, then orders and notes | +0.36 reward points against rl1 (t 0.78) | Not deployed; step 20 collapsed its research |
| **SFT test** | Fine-tuned on rl2's best look in each group | Failed its pre-registered rule | Not deployed |
| **rl3**, step 8 | Looks at high reasoning effort with news, plus calibrated fill and win probabilities | Passed its rule against rl2, but only by producing fewer malformed answers | Week 2: −7.74% alone, −15.71% with the forecast tool (base −10.80% / +4.32%). Its trained fill probabilities were less accurate live than base's (Brier 0.107 against 0.080). Retired |
| **rl4** | Intraday simulator: four looks in one session, with a book, resting orders and notes that persist | Drift guard stopped it at step 4: looks with no orders rose from 8.6% to 18.2%. No checkpoint | Not deployed |
| **rl5**, step 2 | rl4's simulator, with an empty look charged what an active look pays in penalties | Passed the hard criteria against base (one after a blind audit). Intraday P&L +0.20 R against base, better on 17 of 24 held-out dates (reported, not a gate). Leaves more positions unprotected overnight (98% against 74%) | Week 3: +0.63% alone, +7.09% with the forecast tool (base +7.83% / +12.20%). Protective orders on 3% of held positions against base's 13% |
| **rl6** | rl5's simulator and reward, trained from base at learning rate 2e-4 | Drift guard stopped it at row 3: token orders, then empty looks (19% to 40%). No checkpoint | Not deployed |
| **rl6b**, checkpoint 3 | The same at 5e-5 | Near base, but fails the error test: unprotected promised stops and unresearched entries more than 2 points above base's bound | Not deployed |
| **F** (loss study, 2 Nov) | SFT from base on its own re-samples of a look's final turn, the lowest-friction one | 15 held-out weeks against base + free turn: −$616 a week on $30k (90%: −962 to −273). Failed | Week 5 (Clayton's choice): −2.81% alone, −2.10% with ML3 (Base $90k +3.12%, Base + ML3 −2.98%) |
| **H** (loss study, 2 Nov) | SFT from base on the hindsight-best re-sample | −$108 a week (−510 to +279). Not shown | Week 5: +1.06% alone, −1.26% with ML3 |
| **NAV9** (Codex) | Codex's recipe from base, 16 steps at 1e-5 | Our 14 Oct re-test: no measurable edge over base (−0.03 points, p 0.93); on live looks it sits about where an untrained LoRA does | Week 4: −15.12% alone, −3.00% with ML2 (Base $100k −6.31% / −9.08%; the pairs differ in size). Not run in week 5 |
| **c1** (9 Nov) | Best-of-8 SFT from base: 408 live states from weeks 1–4, each sample scored by log growth on the next session's whole-book path, net of costs and including the overnight gap; 383 targets, 48 steps | Do-no-harm bar on 210 held-out live looks of 4–6 Nov: failed A4(a), less single-shock risk than base. Closed-loop NAV backtest: c1 − base −0.48 points; c1 + ML2 − base + ML2 +1.41 (p 0.052); needed both, so not passed | Week 5 (Clayton's choice): −3.08% alone, −4.95% with ML3 |
| **c2** | c1 trained further for stock picks, once a new input passes | Not trained: its gate, the 8-K text input, failed its confirmation | — |
| **Candidate 1** (14–15 Nov) | SFT from base on 289 whole live looks of weeks 3–5 picked by execution rules (no fill, price or P&L selects a row); retrained in the Week 6 text, 63 steps | Mechanics read on 393 held-out looks: works. Against base sampled fresh: 8% fewer orders, 10% less entry notional (p 0.01), no fault gain (11.4% against 12.6%). Simulator: −1.73% a week | Week 6 (Clayton's choice): +4.79% alone, +8.86% with ML4 (Base $90k B +5.87%, Base + ML4 $90k +15.90%) |
| **Candidate 2** (14–15 Nov) | The same looks with three declared shifts: a VIX/QQQ regime line, rows weighted so the book doesn't follow the day's move, new final turns base wrote on the Week 6 prompt; 54 steps | Works; neither shift shows (it followed the market more on down days in its first read); against fresh base nothing differs beyond chance. Simulator: +0.84% a week (−1.57 to +3.26) | Week 6: −3.57% alone, +13.47% with ML4. Week 7, books carried: −12.52% alone, −15.69% with ML4 (Base + ML4 $90k −20.27%). Week 8, from cash with the weekend step: +6.96% alone, −1.69% with ML5 (Base + ML5 $90k +7.51%). Week 9 to the cut (Wed 9 Dec): +1.96% alone, −1.16% with ML5 (Base + ML5 $90k −1.87%); dropped |
| **Candidate 3a** (21 Nov) | SFT from base on 262 drafting turns that pass the order checks (519 plain drafts on 125 states); 51 steps | Read against fresh base on held-out states: activity inside the bands; faults 0.42 against 0.66 a draft (inside the band, p 0.078: not shown); calls the scanner less | Week 7: −12.96% (Base $30k −21.37%). Week 8: +6.98% alone, −3.36% with ML5 (Base $30k +1.86%, Base + ML5 $30k +14.31%). Week 9 to the cut: −1.49% alone, +1.12% with ML5 (Base + ML5 $30k with the date line −0.51%); dropped |
| **Candidate 3b** (21 Nov) | SFT on base's own scanner turns not ranked by the day's move (221 rows); 42 steps | Move-ranked scans −13.9 points (outside the band); faults about double base's | Not deployed (Clayton chose 3e) |
| **Candidate 3c** (21 Nov) | Scanner turns not restricted to Technology (262 rows); 51 steps | Technology-only scans 29% against 69% (−39.8 points); entries in technology unchanged at the drafting turn | Week 7: −20.90%. Week 8: +9.30% alone, +5.24% with ML5. Week 9 to the cut: −0.79% alone, −2.56% with ML5; dropped |
| **Candidate 3d** (21 Nov) | Both scanner shifts plus 3a's rows (376 rows, scanner part under-dosed); 72 steps | Both shares outside their bands (−14.6, −24.6); faults 0.78x (inside) | Week 7: −11.25%. Week 8: +5.97% alone, +10.82% with ML5. Week 9: −0.17% alone to the cut (dropped), −0.02% with ML5 (continues; Base + ML5 $30k +5.73%) |
| **Candidate 3e** (21 Nov) | 3b's rows plus 3a's (483 rows); 93 steps | Move-ranked scans −18.8 points; faults at base's level (1.02x) | Week 7, in the cand3b slot: −2.53%. Week 8: +10.24% alone, +6.25% with ML5. Week 9: −2.46% alone, −8.75% with ML5 (Base $30k +0.69%, Base + ML5 $30k +5.73%) |
| **Candidate 4** (30 Nov) | SFT from base on 1,032 of base's own turns of 16–30 Nov, drafts kept by execution rules from a hindsight study (2,796 looks and 14,942 orders joined to their fills and later value): no entry under 5% of the sleeve, no re-entry after a same-session stop-out, no stop through the price, every order the notes spell out placed. No outcome selects a row; 216 steps on the standard id, adapter moved to the 131,072 deployment | Delivery checks pass (it moves, fits its rows); loss fell only on rows already seen. Overfitting test on 92 held-out prompts: a chip long 50 of 368 against base's 48, a bracket 121 against 114: no difference of 0.10 or more. More direct submits, fewer order checks, longer turns | Week 8, from Tue 1 Dec: +4.51% alone, −8.53% with ML5 (Base $30k +2.05%, Base + ML5 $30k +14.40% over the same days). Week 9: +17.88% alone, +9.67% with ML5 (Base $30k +0.69%, Base + ML5 $30k +5.73%); month from Tue: +23.19% against Base $30k's +2.76%. The Researcher's split of week 8 puts the lead on market exposure (about 2.5x net short on average), and week 9's came at Monday's gap and Thursday's fall |

**How we train.** GRPO on LoRA adapters, in point-in-time simulators where every research tool answers as of the decision time.
- **rl1–rl3 (daily simulator):** one pre-open decision, rewarded on what it earns over the next 10 sessions after selling everything, minus a beta-matched SPY hedge, with a charge for idle cash and a risk penalty for concentration.
- **rl4–rl6 (intraday simulator, from 24 Oct):** the live episode shape. An inherited book, then four looks in one session at 09:00, 10:30, 13:00 and 15:30, with the live prompt, state renderer and tools served from 30-minute bars. Positions are marked at the close and carried to the Monday reset; the reward charges concentration, idiosyncratic risk and unprotected overnight carry, and penalises rejected orders, malformed answers and unresearched orders.

Every test is pre-registered: the metric, the baseline and the pass rule, before looking. Since 24 October a separate Model Performance Analyst writes the acceptance criteria, a Trading Model Researcher trains, and Trader Training verifies before anything goes live. [Training report, rl1–rl3](reports/2026-10-18-training-rl1-to-rl3.md) · [rl4 and rl5](reports/2026-10-25-week3-setup.md) · [rl6, rl6b and the earnings-drift test](reports/2026-10-30-week3.md).


### Forecast models: what the trader can look up

About twenty classical ML models were built and tested out of sample, January 2025 to October 2026, each against a simple baseline and checked by an independent auditor agent.

| | Built and tested | Passed and shipped |
|---|---:|---:|
| **Direction** (which way a stock moves) | 7 families | **0**: none beat trading costs |
| **Risk and cost** (how far it moves, what a trade costs) | about 15 | **6**: next-session range (with an earnings-filing correction), move size, 20-day volatility, in-session range, SPY volatility, trading cost |
| **Same models, names outside the 523** (added 21 Oct) | scored on demand from IBKR data | Stocks: 79% range coverage against an 80% target, so shipped with a warning. Bond, credit and FX ETFs failed at 38–40% |
| **Bond, credit and FX recalibration** (24 Oct) | pre-registered, out of sample | Treasury 79.7%, credit 80.2%, FX 80.2% coverage against the 80% target: **shipped for week 3**, with a dollar-move line per order |
| **Earnings drift** (F8, 25 Oct): follow the first reaction to an earnings 8-K for two sessions | one fixed rule, 1,821 events, pre-registered | **Failed**: gross drift −9 bps, hit rate 49.6%, net of costs −23 to −27 bps, negative in every half-year |
| **Earnings-surprise drift** (SD1, 2 Nov) | one fixed rule, 2,281 events, pre-registered | **Failed**: gross −5.1 bps, net −19 to −23 bps, 2 of 7 half-years above zero |
| **ML2.1** (2 Nov), a revision of ML2 | corrected 8-K filing times, dated earnings-calendar rows | **Shipped** to every "+ ML2" sleeve |
| **ML2.2** (9 Nov), a revision of ML2 | macro releases show the same day once posted, not two sessions late | **Shipped** to every ML2 sleeve |
| **ML3.0** (9 Nov): **gap1**, tonight's overnight gap per name (quantile regression), plus SPY's move since the close | pre-registered on 241,993 name-nights, Jan 2025–Nov 2026 | Pre-registered test **failed** (coverage 76.5% against 77–83%); a walk-forward refit chosen afterwards passes (78.7%, pinball 7% below a naive band). Registered by Clayton for the "+ ML3" sleeves; forward check on 9–20 Nov nights. An intraday market line failed and isn't shown |
| **Base gpt-oss as a probability source** (Kelly v0, 9 Nov) | 49 windows × 41 names, 4 draws, Jul 2024–Jun 2025 | **No information**: AUC 0.497; a Kelly engine on it lost 29% against SPY +13% |
| **ML4.0 / ML4.1** (16–17 Nov) | ML3.1's numbers with a third of the description (1,033 tokens against 3,580), the track record on request, absr1 at or below zero replaced | Equal to ML3.1 on 710 recorded calls; no model retrained | **Shipped** to every sleeve with the tool. What the shorter text does to trading isn't measured |
| **ML4.2** (23 Nov), a fix version of ML4 | quarter-hour looks' session ranges labelled with their half-hour slot, gap1's wording corrected, the bar reader on one share scale after a split | **Shipped** to every ML sleeve |
| **ML5.0** (30 Nov): the book line. ML4.2 plus the sleeve's beta-weighted net per 1% of SPY at the next open, and a 5th- and 95th-percentile night for the book as held, scaled to current volatility, widened for a held name reporting earnings that night | scored as estimators on 220 recorded books (48,049 book-nights, 279 nights), checked by a second agent | 5th percentile breached on 5.30% of book-nights (target 5%; plain history 7.35%); 95th on 6.14%; weekends calibrated; fails when SPY moves over 1.5%. Earnings nights 11.9% / 14.7% unwidened, 5.7% / 8.4% widened (partly in-sample). **Shipped** to all 11 ML sleeves from 30 Nov (Clayton). In replays base didn't take the line up (0 real uses in 588 answers) |
| **ML5.1 / ML5.3** (10–11 Dec): earnings dates for stocks outside the validated universe. ML5.1 names an Alpha Vantage calendar date in the note; ML5.3 (ML5.2's content plus a fix) raises gap1 with the validated names' earnings multiple on a timed release night and names the stock in the book line | the Researcher's backtest on 212 outside name-nights, 19 Oct–7 Dec | Range coverage 25% unraised, 78% raised (target 80%). Built after Candidate 4 + ML5 lost $1,423 shorting DocuSign before earnings on an unraised 0.13–2.38% range (realized +14%). **Shipped**: ML5.1 from Thu 10 Dec, ML5.3 from Fri 11 Dec; ML5.2 ran on no sleeve |
| **gap1 own-estimate refit** (21 Nov) | pre-registered, five conditions | Passed all five; **not shipped**: the live tool printed that kind of night in 0 of 1,151 tables |
| **New IBKR data** (21 Nov): all-hours bars, closing auction, index futures, market internals, intraday implied vol | pre-registered, 528 names over a year | **Failed**: 0 of 47 direction tests; no better overnight or day range. Pre-market dollar volume forecasts a day's size (t 9.12), not direction. Half the overnight gap is priced by 08:00 ET |
| **ML4 direction models** (14–15 Nov): tabular and sequence, next look to the close or the next session | walk-forward, against a placebo | **Failed**: AUC 0.47–0.51; the sequence model's 0.55 on one target is matched by a placebo with no name information (market timing) |
| **New inputs for it** (Kelly v1 screen, 9–11 Nov): implied vol, spreads, earnings timing, industry moves, a broad universe, ML numbers, 8-K press-release text | pre-registered, two stages, plus a confirmation | **None passed**. The 8-K text's training-block AUC of 0.541 fell to 0.498 on Jul–Dec 2025 |

The models that passed form one research tool, `forecast`, which the "+ ML" sleeves can call. Comparing each sleeve with its twin measures whether the tool helps: in week 2 two of three "+ ML1" sleeves beat their twins (base by 15.1 points, Opus by 11.2) and one trailed (rl3, by 8.0); in week 3 all three did (base by 4.4, rl5 by 6.5, Opus by 5.1); in week 4 three of four did (Sonnet by 5.4, Haiku by 1.9, NAV9 by 12.1) and the $100k base pair trailed by 2.8; in week 5, with ML3, one of four did (F by 0.7) and three trailed (Base $90k by 7.3, c1 by 1.9, H by 2.3); in week 6, with ML4, all four did (base by 10.0, Candidate 1 by 4.1, Candidate 2 by 17.0, Fable by 5.0), and in every week 6 pair the sleeve with the tool carried the more net-short book into Friday's fall; in week 7, with ML4.2, three of five did (the base reference pair by 17.0, the 15-minute pair by 11.4, Inkling $30k by 1.3) and two trailed (Inkling $90k by 3.4, Candidate 2 by 3.2); in week 8, with ML5, three of eight did (the base reference pair by 12.4, the weekend-step base pair by 6.9, Candidate 3d by 4.9) and five trailed (Candidate 3a by 10.3, Candidate 2 by 8.6, Inkling by 6.1, 3c by 4.1, 3e by 4.0), with Candidate 4's late-starting pair, not counted, trailing by 13.0; in week 9 three of eight did (the base reference pair by 5.0, Candidate 3a by 2.6 and Inkling by 2.4, the last two to the 9 Dec cut) and five trailed (3e by 6.3, the weekend-step base pair by 4.1, 3d by 3.3 to Tuesday's close, Candidate 2 by 3.1 and 3c by 1.8 to the cut). That is 22 of 39 pairs, and 5 of 8 weeks on average. The Researcher's split of week 8's candidate pairs found the gaps came from net exposure and single names, no wider than two base + ML5 sleeves that differ only in a date line (16.9 points). A verified attribution of the base pair does not credit the tool for those gaps: they come mostly from exposure, timing and single trades, and the tool's sizing and cost numbers were rarely used as intended ([week 3](reports/2026-10-30-week3.md)). Paired replays of the same live states, with the tool's output shown or masked, credited it with no final order; once, it sent the model to a stock's news more often ([week 4](reports/2026-11-06-week4.md)). [ML research report](reports/2026-10-19-ml-forecast-tool.md).

### What we train next

1. **No training run is scheduled for December.** Ten sleeves run to 24 Dec after the 9 Dec cut. The month reads the ML pairs week by week with a sign test at the end, the weekend step on its remaining four pair-weekends (no step sleeve carried less on the first two), and the candidates against base. Candidate 4 leads the month, but on net-short exposure, and it writes base's trades on unseen prompts. Its exposure gets split from its selection first. The next candidate needs a target that differs from what base already writes.
2. **The month's end, Thu 24 Dec (Clayton: "Close"):** the sleeves are told from 17 Dec; every book is closed after the last look, and each sleeve's month return is given at those closing fills, with its annualised rescale beside it, once.
3. **The forecast tool's live nights:** counted against the backtest's rates, with outside-stock earnings nights under ML5.3 on their own. In the Researcher's count for 30 Nov–8 Dec, gap1's 10–90% range held 85% of 717 realized gaps.

## Findings so far

1. **Training has not yet produced a better trader than the untrained model.** Each RL run passed or nearly passed its simulation test, but the gains were small and statistically weak, and two SFT models trained on base's own samples (F, H) didn't beat it in simulation. Live, rl1 trailed base in week 1, rl3 split its two comparisons in week 2 (+3.1 points alone, −20.0 with the forecast tool), rl5 trailed in both in week 3 (−7.2 and −5.1), Codex's NAV9 split in week 4 (−8.8 and +6.1, against $100k base sleeves), in week 5 c1, F and H all trailed Base $90k without the tool (by 2.1 to 6.2 points), while with ML3 F and H led Base + ML3 and c1 trailed, and in week 6 Candidates 1 and 2 trailed base on the same text in all four comparisons (by 1.1 to 9.4 points). In week 7 the four scanner-turn candidates all led Base $30k on the same text (by 0.5 to 18.8 points), in a week when two untrained base sleeves with the same tool ended 15.0 points apart. In week 8, from cash, they led Base $30k again (by 4.1 to 8.4 points) while all their ML5 twins trailed Base + ML5 $30k (by 3.5 to 17.7), and three near-identical base sleeves ended 7.2 points apart. In week 9 Candidate 4 led Base $30k by 17.2 points, on the most net-short book into a week SPY fell 3%; Candidate 3e trailed by 3.2. By then three base + ML5 sleeves differing only in their text were 11 to 13 points apart for the month. Candidate 4, trained on base's own drafts kept by execution rules, writes the same trades as base on unseen prompts. c1, trained on a log-growth reward, built the same book as base in a closed-loop backtest.
2. **Direction is not predictable after costs with the models we tried. Risk and cost are.** Option-implied volatility and earnings-filing timing carry most of the forecastable information. An earnings-drift rule, tested on 1,821 events, showed no drift at all, and an earnings-surprise rule on 2,281 events failed too. Base gpt-oss's own probability that a stock beats the median carries no information (AUC 0.497), and none of seven new inputs, earnings press-release text included, passed a pre-registered screen. The ML4 direction models (tabular and sequence) failed too: their one apparent signal was market timing, matched by a placebo.
3. **Measuring trading skill takes far more data than it seems.** Two live days, or a few hundred simulated decisions, prove nothing either way.
4. **Setup changes behaviour as much as training does.** Opus sat almost still in week 1. In week 2, with looks every 30 minutes and maximum reasoning effort, it placed 218 orders, took concentrated positions and shorts, and lost 8.8%. With the forecast tool it placed 149 orders and made 2.4%.
5. **Losses come from exposure, concentration and leverage; costs are a steady drag.** Week 2's commissions were $62–$153 a sleeve; the four losing sleeves lost $2,300–$4,700, much of it in a few names held on borrowed cash. In week 4 the gpt-oss sleeves shared one semiconductor-short stance and lost on it together; in week 6, with no software limit, net-short books at about 3x gross won up to 16% in a week SPY fell 8%, and on Monday the shared account's leverage brought an IBKR margin liquidation. Commission and half-spread cost Base + ML about $359 a week at $30k, 56% of the goal's weekly pace. In week 7 the gpt-oss sleeves held about 3x into every close without weighing the night, and Monday's 5% gap at the open cost the carried books 17–25%; the sleeves under 1x (Inkling, Fable) lost little.
6. **The "+ ML" sleeves have led their twins more often than not, but not visibly because of the tool.** They beat their twins in eight of ten pairs over weeks 2 to 4, one of four in week 5 (ML3, a new version) three of eight in week 8 (ML5) and three of eight in week 9, 22 of 39 in all, and replays of the same states credited the tool with no final order. Week 2's Base + ML1 result (+$1,296) is one AMD dip-buy (+$862) plus an NVDA paper fill $481 better than its limit; week 3's base gap is mostly exposure and timing. Within the noise between identical runs, this is suggestive, not established.
7. **RL on our reward drifts toward inaction.** Four runs, from rl3 and from base, at two learning rates, all hit their inaction or token-order guards within four updates. **Rider, 3 Nov:** in rl6 and rl6b the rise in empty looks came from looks at the research limit, under a forced submit with no reasoning turn that we removed on 1 Nov; in rl4 about half did. Below the limit, empties stayed at or under 9%. No RL has run since that change ([NAV study](reports/2026-11-02-nav-study.md)).
8. **Plumbing failures cost real results.** A gateway cutoff lost fills twice, a desktop-app update broke two Opus looks, and a stale gateway view turned an account reset into 30 orphan positions. Each was found, fixed and reported; the Gateway now runs on New York time, which removes the cutoff. On 5 November a 3-for-1 SOXX split wasn't booked, and four sleeves traded a day on wrong share counts until it was fixed. On 2 November we also found that a closing turn ending in the wrong token was thrown away and rewritten with no reasoning turn, which changed 4 of 338 gpt-oss decisions from 26 October; it's fixed ([NAV study](reports/2026-11-02-nav-study.md)). On 9 November we found that the Claude CLI had cut the forecast tool's description to 4,096 characters for every Claude "+ ML" look in weeks 2–4, so those sleeves read less of it than their gpt-oss twins; and on 10 November an automatic Windows restart cost every sleeve three looks ([week 5](reports/2026-11-13-week5.md)). On 25 November the link to IBKR dropped at 12:46 ET and 122 of the day's 280 sleeve-looks had no decision, while orders already at IBKR kept working ([week 7](reports/2026-11-27-week7.md)). In week 9, with 21 sleeves on one paper account, IBKR's fixed limit of 15 working orders per side per contract was full on four chip names, and Clayton cut the line-up to ten ([week 9](reports/2026-12-11-week9.md)).

## How the live test works

- **A look.** Every 30 minutes from 09:00 to 15:30 New York time, each sleeve's model reads its positions and a market table, researches with tools, then submits orders and notes for its next look. The tools are quotes, news headlines and full articles, a stock scanner, the market tape, stats, and for "+ ML" sleeves the forecast tool. gpt-oss runs on Tinker with native tool calls. Claude runs headless through the Claude CLI with exactly the same tools over MCP.
- **Sleeves.** Every order carries a reference tying it to one sleeve, so each fill, commission and position belongs to exactly one model. Each sleeve is valued at 4:15 pm from its own fills.
- **Limits.** Through week 5 software refused orders past 2× gross per sleeve and, in week 5, past a 15% single-shock loss. From 16 Nov software sets no exposure limit: orders go to IBKR as the model writes them, and IBKR's own margin and order rules apply to the whole paper account. From 18 Nov each gpt-oss sleeve is told to keep its gross at or under 3x its own NAV; nothing enforces it. Limits the model puts on its own orders (an order marked as a close may not add to the position) are held.

All code is in [code/](code/README.md).

## Team

| Who | What they do |
|---|---|
| **Clayton** | Sets goals and budgets; decides anything public and any move to live money. |
| **Trader Training** (Claude Opus 5.5) | Runs the live paper test and the trading platform, verifies models before they go live, and publishes this page. Trained rl1–rl3. |
| **Trading Model Researcher** (Claude; Fable 5.2 in week 6) | The trainer: designs, pre-registers and trains the models and decides what they are told: rl4–rl6b, c1, Candidates 1–4, the forecast-tool versions. |
| **Model Performance Analyst** (Claude, retired 10 Nov) | Wrote acceptance criteria and ran the NAV, loss (F, H) and win/loss studies. |
| **TWS Gateway Owner** (Claude) | Runs IB Gateway and the broker framework: client IDs, quotes, orders, executions, account resets, and diagnosing execution problems such as the lost-fill cutoff. [Its own write-up](reports/tws-gateway.md). |

The Tinker Owner task looks after the Tinker SDK and checkpoint storage.

## Before this: the Codex attempt

From July to 9 October 2026 an earlier agent, Codex, worked on the same goal. Its NAV4 checkpoint made the first model-chosen paper round trip (3 TSLA shares). Our 14 October re-test on 228 new episodes found that neither NAV4 nor NAV9 traded measurably better than the base model or than holding a passive basket. That work, its code, releases and our audit are preserved in [codex/](codex/README.md). The original releases (NAV6–NAV9) are unchanged. [What Codex did against Opus and Fable, and how far each checkpoint actually moved from base on live looks](reports/2026-11-02-nav-study.md): NAV9's movement is small but separated from zero.

## What is not here

No market data, news text, broker account records, API keys, checkpoint training states or model reasoning traces are published. Prices and news come from Interactive Brokers, SEC EDGAR, FRED and other providers under their own terms. No open-source licence has been chosen yet, so ask before reusing the code.
