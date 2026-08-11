# The Symbolic Line Grammar

*A reference for the language the specialist reads and the harness executes.*

---

## The one idea

Every applicant is a **case file** in a fixed shape, and every decision
is a short sequence of **steps** that move the file toward a verdict.
The language that expresses both is deliberately split into two layers:

| Layer | What it is | Who owns it | Can it change? |
| ----- | ---------- | ----------- | -------------- |
| **Skeleton** | short codes (`th.ln.dti`) and step verbs (`APPLY … TO …`) | the harness | fixed — it *is* the policy |
| **Surface** | the plain-language note beside each code (*"debt-to-income is within the limit"*) | the renderer | freely re-wordable |

The 124M model reads the whole file but only needs the **skeleton** to
choose the next step; the **surface** is there for auditors and can be
re-phrased without changing a single decision. This separation is why
the same trained specialist survives unseen wording (it keys on the
codes, not the prose) and why no figure can be fabricated — the
skeleton contains no computable numbers, only named bands.

---

## Anatomy of a case file

A case file is rendered as labelled sections, one item per line, as
`code :: note`:

```text
STATE @DOCKET_3
ADOPTED                       ← the basis the file rests on
  ax.ln.pre :: decision anchored to the declared-earnings basis
DERIVED                       ← what has been confirmed so far
  th.ln.id  :: the borrower's identity is verified
  th.ln.inc :: the borrower's income is verified
TOOLS                         ← the checks the specialist may run next
  t.ln.income, t.ln.credit, t.ln.stmt, t.ln.dti
OBJECTIONS                    ← discrepancies found in the basis
  none
KNOCKOUTS                     ← hard-floor breaches (force a decline)
  none
TASK next move
```

Each section is a set of items the file currently holds:

| Section | Holds | Grows when |
| ------- | ----- | ---------- |
| `ADOPTED` | the **basis** in force (e.g. the declared-earnings basis) | a basis is adopted or replaced |
| `DERIVED` | **confirmed findings** — income verified, DTI within limit, … | a check confirms a new finding |
| `TOOLS` | the **checks** the specialist may run next | fixed per case |
| `OBJECTIONS` | **discrepancies** in the current basis (curable — fixable by re-basing) | an audit surfaces a discrepancy |
| `KNOCKOUTS` | **hard-floor breaches** — unwaivable, force a decline | a policy check fails hard |
| `LATENTS` / `ANOMALIES` | context not yet acted on | — |

`KNOCKOUTS` appears only when the case's rulebook defines hard floors;
an approve-only rulebook renders exactly as before it existed.

---

## The code vocabulary

Every code is `<prefix>.<domain>.<name>`. The **prefix** tells you what
kind of item it is — this is the whole type system:

| Prefix | Kind (plain) | Loan examples |
| ------ | ------------ | ------------- |
| `ax.` | a **basis** the file rests on | `ax.ln.pre` declared basis · `ax.ln.ver` verified basis · `ax.ln.declined` decline verdict |
| `th.` | a **confirmed finding** the harness has established | `th.ln.inc` income verified · `th.ln.dbt` obligations tallied · `th.ln.dti` DTI within limit · `th.ln.terms` terms issued |
| `t.` | a **check** the specialist may run | `t.ln.income` verify income · `t.ln.stmt` bank-statement audit · `t.ln.dti` DTI check |
| `d.` | a **discrepancy** — a curable contradiction in the basis | `d.ln.doc` document discrepancy · `d.ln.dti` stated-vs-verified conflict |
| `k.` | a **knockout** — an *unwaivable* hard-floor breach | `k.ln.dti` DTI over the hard floor · `k.ln.ltv` LTV over program cap |
| `an.` | a **flag** — noted context | — |

Numbers appear **only inside notes as fixed labels** — the file number
(`docket 307`) and the named policy threshold (*"the 43 limit"*). They
are labels, never quantities the model computes.

---

## The steps

The harness lists the **allowed** steps at each state; the model ranks
them; the harness runs the top choice and verifies it. Six verbs cover
everything:

| Step | Syntax | Meaning |
| ---- | ------ | ------- |
| **Run a check** | `APPLY <check> TO <item>` | verify income, compute a band, run the statement audit |
| **Admit** | `ADOPT <finding>` | promote a finding into force (e.g. admit the file for decision) |
| **Audit** | `AUDIT <item>` | surface a hidden discrepancy in the basis |
| **Re-base** | `DROP <old> CONSERVE <codes…> => ADOPT <new>` | evidence-based revision: drop a contradicted basis, **keep every confirmed finding**, adopt the corrected basis |
| **Decline** | `DECLINE CITING <k-codes…>` | final refusal, citing the exact outstanding knockouts |
| **Halt** | `HALT` | no productive step / done |

Every step returns an **outcome** the audit log records:

| Outcome | Means |
| ------- | ----- |
| `=> NEW <finding>` | the step confirmed a new finding; the file advanced |
| `=> NOTHING` | the step was inert or not allowed; file unchanged (a rejected proposal, still logged) |
| `=> CONFLICT <d>` / `=> DEFECT <d>` | an audit surfaced a discrepancy into `OBJECTIONS` |
| `=> KNOCKOUT <k>` | a policy check failed hard; the breach enters `KNOCKOUTS` |
| `=> DECLINED` | done: the file adopts the decline verdict |

---

## Why a model at all — why not just write the rules as a program?

A fair question, because for *this* demo rulebook a plain if/else
program would reach the same verdict. The answer is that **the program
already does own the verdict — the model owns something else.**

- **The rules keep the decision correct.** The harness enumerates only
  legal steps, verifies every one, and gates approval on zero
  outstanding knockouts. Correctness does not depend on the model at
  all — a random policy with no model reached **zero wrong verdicts**
  in the 20,000-application test (it just stalled a lot).

- **The model keeps *finding* the decision fast.** At each state there
  are dozens of legal steps and only a few productive ones. The model
  ranks the right next step, so the file reaches a verdict in **~2
  steps instead of ~16** (measured, same test). A hand-coded program
  can do this too — by someone writing out every branch.

- **The model is what stays cheap to change.** The demo rulebook is
  small enough to hand-code. Real credit policy is not: many products,
  frequent rate-card and guideline changes, document-discrepancy
  handling, exceptions. Every one is a branch a programmer must write
  *and re-verify* on each change. The model **learns the branching from
  examples**, so a policy change is "regenerate data + retrain"
  (measured: ~5 minutes, then re-gated) instead of "re-code and
  re-audit the decision tree."

And the catch that makes a *learned* component safe here: **the model
only proposes; the verifier disposes.** A hand-coded heuristic that is
wrong ships a wrong decision. A model that is wrong just costs a retry —
the deterministic harness still blocks any out-of-policy outcome. The
red-team confirmed this: under stress the model degrades **by stalling,
never by deciding wrong**.

> **In one line:** the rules (program) keep the decision correct; the
> model keeps finding it fast and cheap to change; the verifier lets
> the model be imperfect without ever being unsafe.

---

## Reading a trace end-to-end

A rejected applicant — every arrow a harness-verified step:

```text
APPLY t.ln.income TO ax.ln.pre  => NEW th.ln.inc      verify income
APPLY t.ln.credit TO th.ln.inc  => NEW th.ln.dbt      tally obligations
APPLY t.ln.stmt   TO ax.ln.pre  => KNOCKOUT k.ln.dti  DTI over the hard floor
DECLINE CITING k.ln.dti         => DECLINED           refuse; reason = DTI
HALT
```

Read purely from the codes: verify → tally → the statement audit trips
a knockout → the only allowed ending is a decline citing that knockout.
The note beside each code could be re-worded into plain English,
legalese, or another language entirely and **the four steps would not
change** — because the specialist, and the policy, live in the codes.

*See the two full worked examples (approve vs. reject) in the
[project README](../README.md#two-worked-examples-approve-vs-reject),
and the paper's §3 for the state-machine diagram.*
