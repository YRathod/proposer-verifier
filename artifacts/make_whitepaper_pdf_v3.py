"""v3 loan whitepaper -> polished PDF (banker's-green identity)."""
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable, KeepTogether, Image)

GREEN = colors.HexColor("#1E5C45"); GREEN_DEEP = colors.HexColor("#14402F")
INK = colors.HexColor("#1B241F"); INK_SOFT = colors.HexColor("#46534B")
RULE = colors.HexColor("#D9E0DA"); CARD = colors.HexColor("#EDF1EC")
AMBER = colors.HexColor("#8A671E")
OUT = "C:/dev/research/commercial-loan-approval/artifacts/auditable-by-construction-whitepaper-v3.pdf"

S = {
    "eyebrow": ParagraphStyle("e", fontName="Helvetica-Bold", fontSize=7.2, leading=10, textColor=GREEN, spaceAfter=8),
    "title": ParagraphStyle("t", fontName="Times-Bold", fontSize=20, leading=24, textColor=INK, spaceAfter=10),
    "byline": ParagraphStyle("b", fontName="Times-Roman", fontSize=9.3, leading=13, textColor=INK_SOFT, spaceAfter=4),
    "status": ParagraphStyle("s", fontName="Helvetica", fontSize=8.0, leading=11.5, textColor=INK_SOFT, backColor=CARD, borderPadding=(6,8,6,8), spaceBefore=10, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="Times-Bold", fontSize=13, leading=16, textColor=INK, spaceBefore=16, spaceAfter=6),
    "body": ParagraphStyle("bd", fontName="Times-Roman", fontSize=10.2, leading=14.3, textColor=INK, spaceAfter=7),
    "lead": ParagraphStyle("ld", fontName="Times-Roman", fontSize=10.8, leading=15, textColor=INK, spaceAfter=7),
    "li": ParagraphStyle("li", fontName="Times-Roman", fontSize=10.0, leading=14, textColor=INK, spaceAfter=5, leftIndent=15, bulletIndent=2),
    "cell": ParagraphStyle("c", fontName="Helvetica", fontSize=8.4, leading=11, textColor=INK),
    "cellnum": ParagraphStyle("cn", fontName="Courier-Bold", fontSize=8.4, leading=11, textColor=GREEN_DEEP),
    "foot": ParagraphStyle("f", fontName="Times-Roman", fontSize=8.6, leading=12, textColor=INK_SOFT, spaceAfter=6),
    "cite": ParagraphStyle("ci", fontName="Times-Italic", fontSize=8.6, leading=12, textColor=INK_SOFT, spaceAfter=6),
}

def h2(no, t):
    n = f'<font name="Courier-Bold" color="#1E5C45" size="10">{no}&nbsp;&nbsp;</font>' if no else ""
    return Paragraph(n + t, S["h2"])

def chip(kind, extra=""):
    lbl = {"measured": ("MEASURED", "#14402F"), "structural": ("STRUCTURAL", "#14402F"),
           "bounded": ("BOUNDED", "#8A671E")}[kind]
    e = f'&nbsp;<font name="Helvetica" size="7" color="#46534B">{extra}</font>' if extra else ""
    return Paragraph(f'<font name="Helvetica-Bold" size="7" color="{lbl[1]}">{lbl[0]}</font>{e}',
                     ParagraphStyle("ch", fontName="Helvetica", fontSize=7, leading=10))

def tbl(rows, widths):
    th = ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=7, leading=9.5, textColor=INK_SOFT)
    data = [[Paragraph(c, th) for c in rows[0]]] + rows[1:]
    t = Table(data, colWidths=[w*inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEBELOW", (0,0), (-1,0), 1.3, GREEN), ("LINEBELOW", (0,1), (-1,-1), 0.5, RULE),
        ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING", (0,0), (-1,-1), 0), ("RIGHTPADDING", (0,0), (-1,-1), 7),
        ("VALIGN", (0,0), (-1,-1), "TOP")]))
    return t


FIGDIR = r"C:\dev\research\commercial-loan-approval\docs\figures"
def figure(fname, wpx, hpx, cap):
    img = Image(FIGDIR + "\\" + fname, width=6.7*inch, height=6.7*inch*hpx/wpx)
    c = Paragraph(cap, ParagraphStyle("cap", parent=S["foot"], fontName="Helvetica-Oblique",
                                      fontSize=7.6, leading=10, alignment=1))
    return KeepTogether([Spacer(1,6), img, Spacer(1,3), c, Spacer(1,4)])

st = []
st.append(Paragraph("ARCHITECTURE PROPOSAL · DRAFT V3 · 2026-08-11", S["eyebrow"]))
st.append(Paragraph("A Proposer–Verifier Architecture for Auditable Regulated Decisions "
                    "— with Commercial Loan Pre-Qualification as a Testbed", S["title"]))
st.append(Paragraph("<b>Y. Rathod</b> — prepared with AI-assisted drafting and multi-agent execution "
                    "(Antigravity, Fable, Kimi, Gemini); all claims and figures are human-reviewed and "
                    "traceable to per-run JSON artifacts in the project repository.", S["byline"]))
st.append(Paragraph("<b>Status:</b> Draft v3, 2026-08-11. Positioned as an architecture proposal, not a product "
                    "claim. &sect;&sect;1&ndash;6 carried from prior committee review; decline/volume/adversarial "
                    "results (&sect;&sect;7&ndash;9) are pre-committee-review. Demonstration on synthetic data; "
                    "not validated on production loan data.", S["status"]))

cl = Table([[Paragraph("<b>What this paper claims — and what it does not.</b> It proposes an "
    "architecture pattern (a small model that only <i>proposes</i> the next step, behind a "
    "deterministic verifier that <i>owns</i> correctness) and shows on a loan testbed that the two "
    "compose into a system that cannot issue an out-of-policy decision. It does <b>not</b> claim a "
    "124M model is <i>needed</i> for loan pre-qualification: for this rulebook a plain program would "
    "reach the same verdicts, and our random-policy control confirms correctness does not depend on "
    "the model. The model earns its place on navigation cost and cheap adaptation as policy scales "
    "(&sect;8a). Loans are a safety-critical <b>testbed</b>, not the use-case that alone justifies "
    "the pattern.", ParagraphStyle("cl", parent=S["body"], fontSize=9.0, leading=12.5, spaceAfter=0))]],
    colWidths=[6.9*inch])
cl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),CARD),("LINEBEFORE",(0,0),(0,-1),2.5,AMBER),
    ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),10)]))
st += [Spacer(1,10), cl]

sc = [("20,000", "APPLICATIONS ADJUDICATED,\nZERO WRONG VERDICTS (2 SEEDS)"),
      ("2354/2354", "DECLINES CITE THE EXACT\nREASON SET, RANK 1"),
      ("~0.000", "BOUNDARY FALSE-APPROVE\nAFTER COVERAGE FIX (3 SEEDS)"),
      ("304 s", "RETRAIN + SEALED RE-GATE\n+ DATASHEET, END-TO-END")]
sv = ParagraphStyle("sv", fontName="Courier-Bold", fontSize=13, leading=16, textColor=GREEN_DEEP)
sk = ParagraphStyle("sk", fontName="Helvetica", fontSize=6.2, leading=8.2, textColor=INK_SOFT)
band = Table([[[Paragraph(v, sv), Spacer(1,2), Paragraph(k.replace("\n","<br/>"), sk)] for v,k in sc]],
             colWidths=[1.72*inch]*4)
band.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#F5F7F3")),
    ("GRID",(0,0),(-1,-1),0.75,RULE),("BOX",(0,0),(-1,-1),0.75,RULE),
    ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),
    ("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9)]))
st += [Spacer(1,12), band, Spacer(1,6)]

st.append(h2("", "Executive Summary"))
st.append(Paragraph("Commercial loan pre-qualification in regulated banking demands exact arithmetic, "
    "decisions traceable to written policy, and step-by-step explainability sufficient to support "
    "adverse-action obligations. Large generalist language models are a poor fit: per-query API costs, "
    "no deterministic audit trail, and a nonzero rate of fabricated figures.", S["lead"]))
st.append(Paragraph("This whitepaper presents a different architecture: a <b>small (124M-parameter) "
    "specialist model that only proposes the next step</b>, paired with <b>deterministic verification "
    "software that computes, checks, and logs everything</b>. The model never performs arithmetic and "
    "never issues a decision. Its outputs are formal action strings containing no numerals, and the "
    "state language carries no computed quantities — so a fabricated figure cannot enter a decision "
    "record <b>by construction</b>.", S["body"]))
st.append(Paragraph("On the loan testbed the system adjudicated <b>20,000 applications with zero wrong "
    "verdicts</b> — attributed honestly (&sect;8): wrong verdicts are structurally impossible, so a random "
    "policy also scores zero wrong; the <b>model's</b> measured contribution is efficiency (verdicts in "
    "~2 steps vs. ~16) and reasons cited correctly on every decline. Under adversarial stress the model "
    "degrades <b>by stalling, never by deciding wrong</b>, so safety rests on the verifier, not on model "
    "competence.", S["body"]))

st.append(h2("2", "Architecture: Deterministic Verifier + Action Ranker"))
st.append(Paragraph("<b>Layer 1 — Control &amp; Verification (the harness).</b> Deterministic software "
    "that owns the case state: it enumerates legal actions, executes the chosen action under the encoded "
    "credit policy, verifies every transition, maintains working memory, and writes a machine-verifiable, "
    "replayable audit log. Ratio outcomes are discrete policy bands; the grammar contains no free numbers.",
    S["body"]))
st.append(Paragraph("<b>Layer 2 — 124M Specialist (the action ranker).</b> A GPT-2-Small-scale model that "
    "ranks the candidate actions the harness enumerated. It proposes; it never computes, never finalizes, "
    "produces no free text.", S["body"]))
gc = Table([[Paragraph("<b>Guarantee classes — read the claims precisely.</b><br/>"
    "<font color='#14402F'><b>STRUCTURAL</b></font> — holds regardless of model behavior: no out-of-policy "
    "action can be emitted; no financial figure can be fabricated; every decision log is replayable; and "
    "<b>no approval can execute while a hard-floor breach stands</b>.<br/>"
    "<font color='#14402F'><b>MEASURED</b></font> — a quantity from a finite battery, labeled with its "
    "sample size. <font color='#8A671E'><b>BOUNDED</b></font> — the edge past which measured competence stops.",
    ParagraphStyle("g", parent=S["body"], fontSize=9.2, leading=13, spaceAfter=0))]], colWidths=[6.9*inch])
gc.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),CARD),("LINEBEFORE",(0,0),(0,-1),2.5,GREEN),
    ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),
    ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),10)]))
st += [Spacer(1,4), gc]
st.append(figure('fig1_architecture.png', 1913, 1000, '<b>Figure 1.</b> System architecture — the harness owns enumeration, verification, execution, and logging; the model only ranks.'))

st.append(h2("3", "The Loan State Machine"))
st.append(Paragraph("Pre-qualification is a derivation chain with belief-revision and — new in v3 — "
    "terminal decline: <font name='Courier-Bold' color='#14402F' size='9'>Income &rarr; Obligations &rarr; "
    "DTI &rarr; LTV &rarr; Tier &rarr; Rate &rarr; Terms</font> — or — <font name='Courier-Bold' "
    "color='#14402F' size='9'>breach &rarr; DECLINE (cited reasons)</font>.", S["body"]))
st.append(Paragraph("A hard-floor breach (a <b>knockout</b>) surfaces into a dedicated state section; the "
    "only legal terminal from a standing knockout is <font name='Courier'>DECLINE CITING &lt;exact "
    "outstanding reason set&gt;</font>, harness-composed. The model never writes the reason list.", S["body"]))
st.append(figure('fig3_decline_statemachine.png', 2229, 799, '<b>Figure 2.</b> The loan state machine — the qualification chain resolves to terms; any hard-floor breach routes to a cited decline, structurally gated on zero outstanding knockouts.'))

st.append(h2("6", "Measured Results — Core"))
st.append(tbl([["METRIC","RESULT","CLASS"],
    [Paragraph("Action selection at hardest state", S["cell"]), Paragraph("Rank 1 of 67", S["cellnum"]), chip("measured","2 seeds")],
    [Paragraph("Full 7-rung chain resolution", S["cell"]), Paragraph("2/2; 2/2 after retrain", S["cellnum"]), chip("measured")],
    [Paragraph("Belief-revision episode (audit &rarr; swap)", S["cell"]), Paragraph("2/2; swap rank 3/32", S["cellnum"]), chip("measured")],
    [Paragraph("Decline-string mass on clean applicants", S["cell"]), Paragraph("0.000 all states", S["cellnum"]), chip("measured")],
    [Paragraph("Retrain + sealed re-gate + datasheet", S["cell"]), Paragraph("304 s (~5 min)", S["cellnum"]), chip("measured")]],
    [3.0, 2.1, 1.8]))
st.append(Paragraph("Fresh-code-namespace transfer does <b>not</b> resolve (rank 14&ndash;16/32): competence "
    "binds the trained id namespace; cross-namespace transfer is out of scope. No per-query dollar cost is "
    "claimed.", S["body"]))

st.append(h2("7", "The Decline Arm — Adverse Action Measured"))
st.append(Paragraph("The v2 draft disclosed two gaps: adverse-action reasons were a design property, not "
    "evaluated; and false-approve on near-miss applicants was unmeasured. Both are now closed. Hard-floor "
    "breaches surface as knockouts; <font name='Courier'>DECLINE CITING</font> is legal only while a "
    "knockout stands. A validated <b>knockout coverage</b> finding drives the result: boundary false-approve "
    "was first measured at <b>0.5&ndash;0.91 probability mass</b> — large — then closed to <b>~0.000 across "
    "three seeds</b> by adding boundary-contrast training coverage. A controlled 2&times;2 established the "
    "mechanism: <b>coverage closes the boundary; adjusting the approve/decline class ratio alone made it "
    "worse</b> (0.86 mass) — the intuitive one-lever fix would have shipped a regression.", S["body"]))
st.append(tbl([["METRIC","RESULT","CLASS"],
    [Paragraph("DECLINE CITING exact reason-set, rank 1 (20,000 decisions)", S["cell"]), Paragraph("2354/2354 = 100%", S["cellnum"]), chip("measured","2 seeds")],
    [Paragraph("Boundary false-approve mass (after coverage fix)", S["cell"]), Paragraph("~0.000", S["cellnum"]), chip("measured","3 seeds")],
    [Paragraph("Boundary false-decline mass", S["cell"]), Paragraph("0.000", S["cellnum"]), chip("measured","3 seeds")],
    [Paragraph("Decline-recipe certification (E1S/E2S bars)", S["cell"]), Paragraph("2-of-3 seeds", S["cellnum"]), chip("measured","tiebreak")]],
    [3.0, 2.1, 1.8]))
st.append(Paragraph("<b>Regulation B reasons are now evaluated, not merely derivable:</b> the cited set "
    "equals the outstanding breach set exactly on all 2,354 declines — the single most reliable behavior "
    "the specialist exhibits.", S["body"]))
st.append(figure('fig2_pipeline.png', 1836, 440, '<b>Figure 3.</b> Delivery pipeline — the measured '
    'policy-change cycle (retrain + sealed re-gate + datasheet) is 304 s end-to-end.'))

st.append(h2("8", "Volume Adjudication — 20,000 Applications"))
st.append(Paragraph("Each model adjudicated 10,000 mixed approve/decline applications to terminal (gold "
    "known in advance from manifests). A <b>random-policy control</b> ran the identical protocol.", S["body"]))
st.append(tbl([["POLICY","CORRECT","WRONG","STALLS","MEAN STEPS"],
    [Paragraph("specialist s12345", S["cell"]), Paragraph("10000/10000", S["cellnum"]), Paragraph("0", S["cellnum"]), Paragraph("0", S["cellnum"]), Paragraph("1.88", S["cellnum"])],
    [Paragraph("specialist s777", S["cell"]), Paragraph("10000/10000", S["cellnum"]), Paragraph("0", S["cellnum"]), Paragraph("0", S["cellnum"]), Paragraph("1.88", S["cellnum"])],
    [Paragraph("random (no model)", S["cell"]), Paragraph("6390/10000", S["cellnum"]), Paragraph("0", S["cellnum"]), Paragraph("3610", S["cellnum"]), Paragraph("16.54", S["cellnum"])]],
    [2.1, 1.4, 0.9, 1.0, 1.5]))
imp = Table([[Paragraph("<b>Attribution, stated honestly.</b> Wrong verdicts are structurally impossible — "
    "the random control also scores zero wrong; that safety belongs to the harness. The <i>model's</i> "
    "measured contribution is liveness and efficiency: stalls 36% &rarr; 0% and path length 16.5 &rarr; 1.9 "
    "steps (8.8&times;), at ~0.03&ndash;0.06 s/application/GPU. <i>The system cannot issue a wrong verdict; "
    "with the 124M ranker it also adjudicates every in-distribution application within budget at "
    "near-minimal cost.</i>", ParagraphStyle("im", parent=S["body"], fontSize=9.2, leading=13, spaceAfter=0))]],
    colWidths=[6.9*inch])
imp.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),CARD),("LINEBEFORE",(0,0),(0,-1),2.5,GREEN),
    ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),10)]))
st += [Spacer(1,4), imp]

st.append(h2("8a", "Why a Learned Proposer, Not Just a Program"))
st.append(Paragraph("Because correctness is structural, the verifier can already tell a productive step "
    "from an inert one by simulating each candidate — so a trivial greedy program (try each legal step, "
    "keep the one that advances the file) would also reach 100% on this rulebook, since the loan chain is "
    "largely <i>forced</i>. On the demonstration task, <b>a program suffices; the model is not required "
    "for correctness.</b> The learned proposer earns its place on two axes a hand-coded tree does not "
    "scale on: <b>navigation cost</b> (one forward pass vs. simulating dozens of candidates per state) "
    "and <b>cost of change</b> (real credit policy — many products, frequent rate/rule revisions, "
    "exceptions — is a combinatorial branch-tree a programmer must write and re-audit on every change; "
    "the proposer learns the branching, so a change is regenerate-and-retrain in ~5 min, then re-gated). "
    "The pattern's value is conditional and honest: <b>on a small, forced, static rulebook, prefer a "
    "program</b>; the proposer&ndash;verifier architecture is for decision spaces that are verifiable but "
    "too large or fast-changing to hand-maintain.", S["body"]))

st.append(h2("9", "Adversarial Stress — The Competence Boundary"))
st.append(Paragraph("A red-team battery attacked the system to bound the perfect scores above. Two findings "
    "are architectural; two locate the model's edge.", S["body"]))
for i, t in enumerate([
    "<b>The model degrades by stalling, never by wrong decision.</b> On a 50-rung chain (far beyond the "
    "~7-rung trained depth) it stalls on 90&ndash;97% of cases rather than misdeciding; frontier-pruned "
    "rendering rescues action rank (137 &rarr; 10) even where depth defeats completion. On out-of-distribution "
    "multi-defect composition it resolves 0/150. The measured perfect verdict rate holds <i>in-distribution</i> "
    "and is backstopped by stalling outside it.",
    "<b>The verifier is correct but input-trusting.</b> Fuzzing produced 588 crashes across 5 classes on "
    "malformed action strings — unreachable in the real loop (only enumerated legal strings reach it), but "
    "the verifier is the trusted computing base and input-hardening is a registered follow-up.",
    "<b>No render-length bound exists</b> (1,379 tokens at 25 inert entities vs a 1,024 context); a validator "
    "length-gate is a registered follow-up. Production states stay small, so this is not hit in practice.",
    "<b>A known engine hazard is defended in place</b> — worlds that would make audit resolution "
    "order-dependent are rejected at load."], 1):
    st.append(Paragraph(t, S["li"], bulletText=f"{i}."))

st.append(h2("10", "Limitations and Scope"))
for i, t in enumerate([
    "<b>Over-engineered for this task, by design of the demonstration.</b> A plain program matches the "
    "system on this rulebook (&sect;8a); the architecture is justified only when a decision policy is "
    "verifiable but too large or fast-changing to hand-code and re-audit.",
    "<b>Demonstration system</b> — synthetic applicants, no documents, no production data.",
    "<b>Competence is in-distribution; safety is structural.</b> Past the trained depth and on multi-defect "
    "composition the model's ranking degrades; the system stays safe by stalling. Deployment must bound "
    "input complexity to the validated envelope.",
    "<b>Closed rulebook, enumerable state space</b> — no free-text reasoning; a render length-gate is required.",
    "<b>Namespace binding</b> — competence binds the trained id namespace; a new rulebook means retraining.",
    "<b>The harness is the trusted computing base</b> — guarantees are conditional on harness correctness "
    "(SR 11-7 scope); the verifier also needs input-hardening.",
    "<b>Fast retraining is a governance hazard</b> — every retrained model must re-pass the sealed gate and "
    "change-management approval.",
    "<b>Fair lending</b> — facially neutral rulebook; deployment requires ECOA disparate-impact testing, which "
    "the deterministic rulebook makes tractable.",
    "<b>Human in the loop</b> — decision support; final adverse action and approvals remain with an "
    "underwriter of record.",
    "<b>Commercial-underwriting fidelity</b> — the demo rulebook is DTI-led and simplified; production "
    "commercial credit leads with DSCR, LTV, and global cash flow, and must be re-authored with a domain "
    "underwriter before any pilot."], 1):
    st.append(Paragraph(t, S["li"], bulletText=f"{i}."))

st += [Spacer(1,12), HRFlowable(width="100%", thickness=1.4, color=GREEN), Spacer(1,8)]
st.append(Paragraph("<b>Changes from v2:</b> decline is now first-class (knockouts + cited terminal); the "
    "two v2 disclosed gaps are closed — adverse-action reasons measured (2354/2354 exact-set) and boundary "
    "false-approve remediated to ~0.000 via a coverage 2&times;2 (coverage, not class ratio); a "
    "20,000-application verdict run with a random-policy control; and a red-team battery bounding the "
    "competence (stalls out-of-distribution, never mis-decides) with two architectural follow-ups.",
    ParagraphStyle("chg", parent=S["foot"], fontName="Helvetica", fontSize=7.6, leading=11)))
st.append(Paragraph("Rathod, Y. (2026). Auditable by Construction: Commercial Loan Pre-Qualification with a "
    "124M Specialist Behind a Deterministic Verifier. Technical Whitepaper (Draft v3), Model-Training "
    "Research Group.", S["cite"]))

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 6.8); canvas.setFillColor(INK_SOFT)
    canvas.drawString(0.85*inch, 0.55*inch, "Auditable by Construction — Technical Whitepaper, Draft v3 (2026-08-11)")
    canvas.drawRightString(letter[0]-0.85*inch, 0.55*inch, f"Page {doc.page}")
    canvas.setStrokeColor(RULE); canvas.setLineWidth(0.6)
    canvas.line(0.85*inch, 0.7*inch, letter[0]-0.85*inch, 0.7*inch)
    canvas.restoreState()

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.85*inch, rightMargin=0.85*inch,
    topMargin=0.8*inch, bottomMargin=0.9*inch,
    title="Auditable by Construction — 124M Loan Pre-Qualification Specialist (Draft v3)", author="Y. Rathod")
doc.build(st, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
