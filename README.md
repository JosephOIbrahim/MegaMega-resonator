<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/wordmark-dark.svg">
    <img src="assets/readme/wordmark.svg" alt="MegaMega" width="413">
  </picture>
</p>

# Can an AI improve its answer by looking at it again?

MegaMega is an experiment. It lets a model revise its work over several rounds, then checks whether that beats keeping the best of five tries.

<br>

<a href="#01-dry-run"><img src="assets/readme/try-the-dry-run.svg" alt="Try the dry run" height="64"></a>

<sub>v0.1.0 · Needs Python 3.12 or newer. The dry run is free and needs no key.</sub>

<br>

> [!NOTE]
> **There is no answer yet.** The first test was too easy, so it couldn't show a gain. [Where it stands](#03-status)

<br>

| Go to | When you want to |
|:---|:---|
| **[01 Dry run](#01-dry-run)** | Run it for free |
| **[02 How it works](#02-how-it-works)** | Understand the test |
| **[03 Status](#03-status)** | See what is known so far |
| **[04 Real run](#04-real-run)** | Run it with a real model |
| **[05 Reference](#05-reference)** | Read the plan and the history |

<img src="assets/readme/section-1.svg" alt="Section 1 of 5" width="100%" height="80">

## 01 Dry run

```bash
git clone https://github.com/JosephOIbrahim/MegaMega-resonator.git
cd MegaMega-resonator
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,cloud]"
python -m resonator.run
```

<br>

On Windows, the activate line is `.venv\Scripts\activate`.

<br>

**You should see `VERDICT: INVALID`.** That's correct. The stand-in model ignores instructions on purpose, and this proves the test catches it.

<img src="assets/readme/section-2.svg" alt="Section 2 of 5" width="100%" height="80">

## 02 How it works

```mermaid
flowchart TD
    accTitle: How one task is tested
    accDescr: You start a run. MegaMega makes a puzzle that can be solved, the model answers and adds to its answer over several rounds, and plain code scores it. You get a verdict.
    A["You start<br/>a run"] --> B["Puzzle<br/>made"]
    B --> C["Model<br/>answers"]
    C --> D["Model adds<br/>to it"]
    D --> E["Code<br/>scores it"]
    E --> F["You get<br/>a verdict"]
    classDef default fill:#CFCFCF,stroke:#0A0A0A,stroke-width:1.5px,color:#0A0A0A
    classDef software fill:#FF7759,stroke:#0A0A0A,stroke-width:2.5px,color:#0A0A0A
    class B,C,D,E software
    linkStyle default stroke:#808080,stroke-width:2px
```

<sub>Orange is MegaMega. Gray is you.</sub>

<br>

**Three ways are compared.** Best of five tries, revising with a checker's help, and revising alone.

**No AI does the scoring.** Plain code counts how many rules each answer meets.

**A bad run is thrown out.** If the model rewrites everything, returns broken output or gets cut off too often, the numbers don't count.

<img src="assets/readme/section-3.svg" alt="Section 3 of 5" width="100%" height="80">

## 03 Status

| Step | State |
|:---|:---|
| **Puzzles, scoring and the three-way test** | Built |
| **Checks that a run is valid** | Built |
| **Harder puzzles** | In progress. The new rules are in, and the difficulty still needs tuning |
| **Real runs and a verdict** | Next |

<br>

**What the first live run showed.** In May 2026, Claude Haiku 4.5 scored a perfect 1.000 on the first four tasks with best of five. That left no room to improve, so the run was stopped after about 2 cents.

<img src="assets/readme/section-4.svg" alt="Section 4 of 5" width="100%" height="80">

## 04 Real run

A real run needs an API key and costs money.

- **Cost:** about $0.10 to $0.20 for 50 tasks on Claude Haiku 5.5, at November 2026 prices.
- **Limit:** it stops at 900 calls.
- **Your key:** read from your environment, and never saved.

<br>

**Check the difficulty first,** so you don't pay for a test that is too easy. The real run doesn't take the harder setting from the command line yet. To use it, change `constraints_per_slot` in `resonator/config.py`.

**[Follow the run guide](RUN.md)**

<img src="assets/readme/section-5.svg" alt="Section 5 of 5" width="100%" height="80">

## 05 Reference

| Page | What it holds |
|:---|:---|
| **[Full guide](docs/guide.md)** | The theory, the rules and every folder |
| **[Run guide](RUN.md)** | Keys, cost and how to read a verdict |
| **[Plan](PLAN.md)** | Each step to a verdict |
| **[Next](NEXT.md)** | What to do now |
| **[Earlier idea](docs/archive/interferometer-plan.md)** | The first design, kept for history |

<br>

### License

**There is no license file, so default copyright applies.**
