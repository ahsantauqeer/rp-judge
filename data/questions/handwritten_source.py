"""TEST questions (LLM-written from the 8 test papers, span-verified), compiled to handwritten.jsonl.

Each answerable question lists the exact supporting sentence(s) from the paper. `build()` checks every
span against the indexed test chunks, derives the evidence pages from where the span actually occurs,
and refuses to write the file if any span is missing. Unanswerable questions were checked by grepping
the paper for their key terms. These questions double as ResearchPilot's v0.2 gold set.

Run:  python data/questions/handwritten_source.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

COR, FB = "2504.01883.pdf", "2604.06647.pdf"  # RAG: CoRAG, Feedback Adaptation (PatchRAG)
NF, LA = "2504.15933.pdf", "2512.17720.pdf"  # PEFT: LoRA of Neural Fields, LaLoRA
BAQ, OJ = "2506.05664.pdf", "2602.08376.pdf"  # quantization: BAQ, OJBKQ
PS, TH = "2505.11040.pdf", "2605.23081.pdf"  # attention: pre-scoring, ThriftAttention


def F(qid, question, paper, spans, answer):  # factual: every span must be visible
    return {"id": qid, "question": question, "type": "factual", "answerable": True, "paper": paper,
            "spans": spans, "expected_answer": answer}


def M(qid, question, parts, answer, qtype="multi_part"):  # parts: [(text, paper, [spans])]
    return {"id": qid, "question": question, "type": qtype, "answerable": True, "parts": parts,
            "expected_answer": answer}


def U(qid, question, paper, absent_terms):  # unanswerable; absent_terms were grepped and not found
    return {"id": qid, "question": question, "type": "unanswerable", "answerable": False, "paper": paper,
            "absent_terms": absent_terms, "expected_answer": ""}


QUESTIONS = [
    # ---------------------------------------------------------------- CoRAG
    F("t-cor-01", "In CoRAG, which models are used as the retriever and as the reader?", COR,
      ["CoRAG is instantiated with Contriever (Izacard et al., 2021) as the retriever and a pretrained T5 "
       "base model with Fusion-in-Decoder"], "Contriever retriever; T5-base Fusion-in-Decoder reader"),
    M("t-cor-02", "Across how many clients is the CRAB benchmark distributed, and how many test QA pairs does it contain?",
      [("number of clients", COR, ["dev splits distributed across 8 clients"]),
       ("number of test QA pairs", COR, ["test QA pairs (3600 pairs) are evenly split among clients"])],
      "8 clients; 3600 test QA pairs"),
    F("t-cor-03", "How much does CoRAG improve over RAG (Local) on CRAB in the 16-shot setting?", COR,
      ["10.5% improvement over RAG (Local) at 64-shot, which increases to 33.8% at 16-shot"], "33.8%"),
    F("t-cor-04", "How does the CoRAG paper define hard-negative passages?", COR,
      ["hard negatives (ranked 6-50)"], "BM25-retrieved passages ranked 6-50"),
    F("t-cor-05", "What exact match score does CoRAG reach with the SPLIT passage store?", COR,
      ["CoRAG 33.011 30.444 30.944 40.056"], "40.056 EM"),
    F("t-cor-06", "According to the CoRAG paper, how do hard negatives and irrelevant passages in the training "
                  "store affect performance?", COR,
      ["including hard negatives during training generally decreases performance, while irrelevant passages "
       "tend to improve performance"], "hard negatives hurt; irrelevant passages help"),
    F("t-cor-07", "How many passages does CoRAG retrieve per query, and to what length is the input truncated?", COR,
      ["we retrieve the top 40 passages and truncate the concatenation of the query and the retrieved passages "
       "to a maximum of 384 tokens"], "top 40 passages; 384 tokens"),
    F("t-cor-08", "Which optimizer and batch size were used to train CoRAG?", COR,
      ["We employ the AdamW optimizer with a batch size of 64"], "AdamW, batch size 64"),
    M("t-cor-09", "Which closed-book baseline does CoRAG compare against, and how much does CoRAG improve over "
                  "RAG (Local) at 64-shot?",
      [("the closed-book baseline", COR, ["We compare its performance against flan-t5-base"]),
       ("the 64-shot improvement", COR, ["10.5% improvement over RAG (Local) at 64-shot"])],
      "flan-t5-base; 10.5%"),
    U("t-cor-10", "What exact match score does CoRAG achieve on TriviaQA?", COR, ["TriviaQA"]),
    U("t-cor-11", "What differential privacy budget (epsilon) does CoRAG guarantee for each client?", COR,
      ["differential privacy", "epsilon"]),
    # ---------------------------------------------------------------- Feedback Adaptation / PatchRAG
    F("t-fb-01", "What two evaluation axes does the Feedback Adaptation paper propose for RAG systems?", FB,
      ["correction lag, which captures the delay between feedback provision and behavioral change",
       "post-feedback performance, which measures reliability on semantically related queries after feedback"],
      "correction lag and post-feedback performance"),
    F("t-fb-02", "What is PatchRAG, and does it require retraining?", FB,
      [["a minimal inference-time instantiation that incorporates feedback without retraining",
        "enabling immediate behavioral updates without retraining"]],
      "an inference-time method that incorporates feedback without retraining"),
    F("t-fb-03", "How is correction lag defined in the Feedback Adaptation paper?", FB,
      ["correction lag is defined as the elapsed time until the system consistently produces corrected outputs"],
      "elapsed time until outputs consistently reflect the feedback"),
    F("t-fb-04", "How does feedback adaptation differ from supervised learning, continual learning and model editing?", FB,
      ["which focus on aggregate performance, retention of past knowledge , or targeted parameter updates, respectively"],
      "those focus on aggregate performance, retention, or targeted parameter updates"),
    F("t-fb-05", "How does PatchRAG incorporate feedback at inference time?", FB,
      ["incorporates feedback at inference time by storing and retrieving feedback patches"],
      "by storing and retrieving feedback patches"),
    F("t-fb-06", "What trade-off do training-based approaches show under the feedback adaptation metrics?", FB,
      ["training-based approaches exhibit a trade-off between delayed correction and reliable adaptation"],
      "delayed correction vs reliable adaptation"),
    M("t-fb-07", "What does post-feedback performance measure, and why is correction lag orthogonal to accuracy?",
      [("what post-feedback performance measures", FB,
        ["measures a system's accuracy on queries that are semantically consistent"]),
       ("why correction lag is orthogonal to accuracy", FB,
        ["Correction lag is therefore orthogonal to accuracy"])],
      "accuracy on semantically consistent queries after feedback; two systems can match accuracy but differ in lag"),
    F("t-fb-08", "On which QA benchmarks is feedback adaptation evaluated?", FB,
      ["three standard open-domain QA benchmarks: Natural Questions (NQ)"], "NQ, TriviaQA and HotpotQA"),
    U("t-fb-09", "How much GPU memory does PatchRAG's feedback patch store require?", FB, ["GPU memory"]),
    # ---------------------------------------------------------------- LoRA of Neural Fields
    F("t-nf-01", "Which tasks were used to validate LoRA for neural fields?", NF,
      ["experiments in image filtering, geometry editing, video compression, and energy-based editing"],
      "image filtering, geometry editing, video compression, energy-based editing"),
    F("t-nf-02", "How many fewer parameters than full fine-tuning does the neural-field LoRA approach use?", NF,
      ["fewer parameters than for full finetuning, our approach achieves visually faithful reconstructions"],
      "7-8x fewer"),
    F("t-nf-03", "What is the key insight behind applying LoRA to neural fields?", NF,
      ["correspond to small shifts in the underlying data distribution"],
      "typical updates correspond to small shifts in the data distribution"),
    F("t-nf-04", "How does LoRA for neural fields differ from earlier LoRA uses in visual computing such as style transfer?",
      NF, ["we apply LoRA to instance-specific neural fields"], "it adapts small instance-specific neural fields"),
    F("t-nf-05", "In the image-variation comparison, what PSNR do full fine-tuning and LoRA reach?", NF,
      ["FT: PSNR=42.12", "LoRA: PSNR=41.31"], "FT 42.12 (340k params) vs LoRA 41.31 (46k params)"),
    F("t-nf-06", "What did the motivating experiment find about the fine-tuned weight difference of image neural fields?",
      NF, ["approximates the true update with little error"], "a low-rank factorization approximates it well"),
    U("t-nf-07", "What PSNR does LoRA for neural fields achieve on the Kodak image dataset?", NF, ["Kodak"]),
    # ---------------------------------------------------------------- LaLoRA
    F("t-la-01", "What is LaLoRA?", LA,
      ["LaLoRA, a weight-space regularization technique that applies a Laplace approximation to Low-Rank Adaptation"],
      "a Laplace-approximation regularizer for LoRA"),
    F("t-la-02", "Which model and task were used to evaluate LaLoRA?", LA,
      ["finetuning a Llama model for mathematical reasoning"], "a Llama model fine-tuned for math reasoning"),
    F("t-la-03", "Which curvature approximations does LaLoRA investigate?", LA,
      ["a computationally efficient diagonal approximation, (ii) a block-diagonal K-FAC version"],
      "diagonal, block-diagonal K-FAC, block tri-diagonal K-FAC"),
    F("t-la-04", "How does LaLoRA treat parameters with low uncertainty?", LA,
      ["parameters with low uncertainty (high curvature) are critical to the source task"],
      "they are critical to the source task, so changes are penalized"),
    F("t-la-05", "How is forgetting quantified in the LaLoRA paper?", LA,
      ["forgetting as the drop in source-domain accuracy"], "drop in source-domain accuracy"),
    M("t-la-06", "What trade-off does LaLoRA's regularization strength control, and does LaLoRA need the original "
                 "pre-training data?",
      [("what the regularization strength controls", LA,
        ["a direct, controllable trade-off between prioritizing target-domain learning and source-domain preservation"]),
       ("whether original pre-training data is needed", LA,
        ["LaLoRA is effective even when using only minimal surrogate data to estimate the source-domain curvature"])],
      "learning vs forgetting; no, minimal surrogate data suffices"),
    U("t-la-07", "How does LaLoRA perform on the HumanEval coding benchmark?", LA, ["HumanEval"]),
    # ---------------------------------------------------------------- BAQ
    F("t-baq-01", "How much lower perplexity than GPTQ does BAQ achieve at the same bitwidth?", BAQ,
      ["achieving up to 56× lower perplexity at the same bitwidth"], "up to 56x lower"),
    F("t-baq-02", "What principle does BAQ's optimal bit allocation satisfy?", BAQ,
      ["satisfies an equal-loss principle, where each component/block contributes equally to the overall "
       "quantization loss"], "the equal-loss principle"),
    F("t-baq-03", "What range of model sizes was BAQ evaluated on?", BAQ,
      ["language models ranging from 125M to 30B parameters"], "125M to 30B"),
    F("t-baq-04", "Which quantization setting does BAQ focus on?", BAQ,
      ["Our work focuses on the weight-only PTQ setting"], "weight-only post-training quantization"),
    F("t-baq-05", "How does BAQ decide quantization bitwidths?", BAQ,
      ["allocating quantization bitwidths based on sensitivity metrics derived from a Hessian proxy"],
      "from Hessian-proxy sensitivity metrics via convex optimization"),
    F("t-baq-06", "How can BAQ be integrated into existing frameworks such as GPTQ?", BAQ,
      ["by replacing their bit allocation module with our efficient solution"], "by replacing their bit allocation module"),
    U("t-baq-07", "What MMLU accuracy does BAQ reach on Llama models at 3 bits?", BAQ, ["MMLU", "Llama"]),
    # ---------------------------------------------------------------- OJBKQ
    F("t-oj-01", "What kind of problem does OJBKQ solve in each layer?", OJ,
      ["integer least squares (BILS) problem in each layer, which is NP-hard"],
      "a box-constrained integer least squares problem (NP-hard)"),
    F("t-oj-02", "Which bit-widths and group size does OJBKQ target?", OJ,
      ["4-bit and 3-bit settings (e.g., group size 128)"], "4-bit and 3-bit, group size 128"),
    F("t-oj-03", "How does OJBKQ choose among its K+1 candidate solutions for a column?", OJ,
      ["we select the one which has the minimum residual, referred to as the best Babai-Klein point"],
      "the minimum-residual candidate (best Babai-Klein point)"),
    F("t-oj-04", "What does Joint Target Alignment (JTA) do in OJBKQ?", OJ,
      ["JTA interpolates between two fundamental alignment targets"],
      "interpolates between runtime-quantized and full-precision targets"),
    F("t-oj-05", "Does OJBKQ compute a matrix inverse the way GPTQ does?", OJ,
      ["unlike GPTQ, no inverse of a matrix is computed"], "no"),
    F("t-oj-06", "What interpretation of standard solvers such as GPTQ does OJBKQ build on?", OJ,
      ["standard solvers (e.g., GPTQ) admit a lattice-decoding interpretation"],
      "a lattice-decoding (Babai) interpretation"),
    U("t-oj-07", "How many GPU hours does OJBKQ need to quantize a 70B-parameter model?", OJ, ["70B", "hours"]),
    # ---------------------------------------------------------------- Pre-scoring
    F("t-ps-01", "How much does pre-scoring reduce perplexity on ChatGLM with 131k-token contexts?", PS,
      ["perplexity decreases from 12.0 to 9.5 under a fixed interaction budget"], "from 12.0 to 9.5"),
    F("t-ps-02", "Which scoring method works better for pre-scoring under identical key budgets?", PS,
      ["Clustering-based scoring consistently outperforms leverage-based selection under identical key budgets"],
      "clustering-based scoring"),
    F("t-ps-03", "Which approximate attention method is pre-scoring integrated with?", PS,
      ["Integrated with HyperAttention, pre-scoring substantially improves approximation quality"], "HyperAttention"),
    F("t-ps-04", "How does pre-scoring differ from token pruning?", PS,
      ["We do not shorten the sequence or discard representations"],
      "it keeps all tokens and only biases which interactions are evaluated"),
    F("t-ps-05", "How does HyperAttention reduce computation, according to the pre-scoring paper?", PS,
      ["reduces the computational burden using approximate matrix product and locality sensitive hashing"],
      "approximate matrix products and LSH"),
    F("t-ps-06", "What happens when pre-scoring replaces self-attention in Vision Transformers?", PS,
      ["replacing selfattention in Vision Transformers preserves most of the baseline accuracy"],
      "most baseline accuracy is preserved"),
    U("t-ps-07", "What speedup does pre-scoring achieve on an NVIDIA H100 GPU?", PS, ["H100"]),
    # ---------------------------------------------------------------- ThriftAttention
    F("t-th-01", "What share of the FP4-to-FP16 performance gap does ThriftAttention recover with a 5% FP16 block budget?",
      TH, ["ThriftAttention recovers on average 89.1% of the FP4"], "89.1%"),
    F("t-th-02", "How does ThriftAttention decide which blocks are computed in FP16?", TH,
      ["The top-k highest-scoring blocks are selected for FP16 precision"],
      "a heuristic scores block pairs and the top-k go to FP16"),
    F("t-th-03", "On which benchmarks was ThriftAttention evaluated?", TH,
      ["We evaluate ThriftAttention on LongBench-v1, HELMET, RULER, and PG-19"], "LongBench-v1, HELMET, RULER, PG-19"),
    F("t-th-04", "How much does ThriftAttention reduce end-to-end inference latency?", TH,
      ["ThriftAttention reduces inference latency by up to 2× at long contexts"], "up to 2x"),
    F("t-th-05", "What fraction of KV blocks must sparsity methods drop to match FP4 latency?", TH,
      ["sparsity approaches must drop at least 75% of KV blocks to match FP4 latency"], "at least 75%"),
    F("t-th-06", "Does ThriftAttention require training?", TH,
      ["a training-free mixed-precision attention mechanism"], "no, it is training-free"),
    M("t-th-07", "How does ThriftAttention merge its FP16 and FP4 results, and how much of the gap does a 25% FP16 "
                 "budget recover?",
      [("how results are merged", TH, ["combined via online softmax into a single output"]),
       ("recovery at a 25% budget", TH, ["This increases to 91.8% and 92.4% recovery at 10% and 25% respectively"])],
      "online softmax; 92.4%"),
    U("t-th-08", "How does ThriftAttention perform on AMD MI300 GPUs?", TH, ["MI300", "AMD"]),
    # ---------------------------------------------------------------- cross-paper comparisons (same topic)
    M("t-cmp-01", "How do CoRAG and PatchRAG differ in whether they train a model to improve the RAG system?",
      [("CoRAG", COR, ["jointly train a shared model using a collaborative passage store"]),
       ("PatchRAG", FB, ["incorporates feedback without retraining"])],
      "CoRAG trains a shared model collaboratively; PatchRAG adapts without retraining", "comparison"),
    M("t-cmp-02", "How do LaLoRA and LoRA for neural fields differ in the problem they apply LoRA to?",
      [("LaLoRA", LA, ["catastrophic forgetting of the model's prior domain knowledge"]),
       ("LoRA for neural fields", NF, ["We propose a parameter-efficient strategy for updating neural fields using "
                                       "low-rank adaptations"])],
      "LaLoRA mitigates forgetting in LLM fine-tuning; the other encodes small updates to neural fields", "comparison"),
    M("t-cmp-03", "How do BAQ and OJBKQ differ in which part of post-training quantization they improve?",
      [("BAQ", BAQ, ["allocating quantization bitwidths based on sensitivity metrics derived from a Hessian proxy"]),
       ("OJBKQ", OJ, ["formulates weight quantization as a joint optimization problem over activations and weights"])],
      "BAQ optimizes bit allocation; OJBKQ improves the rounding solver and candidate objective", "comparison"),
    M("t-cmp-04", "How do pre-scoring and ThriftAttention differ in how they make attention cheaper?",
      [("pre-scoring", PS, ["restricts computation to this prioritized subset"]),
       ("ThriftAttention", TH, ["computes the most important block interactions in FP16 and the remainder in FP4"])],
      "pre-scoring restricts which keys are attended; ThriftAttention lowers precision for unimportant blocks",
      "comparison"),
]


def build() -> None:
    from rpjudge.config import get_config
    from rpjudge.spans import alternatives, contains, found_in

    cfg = get_config()
    chunks = [json.loads(line) for line in open(cfg.data / "chunks" / "test.jsonl", encoding="utf-8")]
    by_paper: dict[str, list[dict]] = {}
    for c in chunks:
        by_paper.setdefault(c["filename"], []).append(c)

    errors, out = [], []

    added = []

    def harden(paper: str, item):
        """Add a shorter alternative when a chunk boundary can cut the span's first words."""
        alts = alternatives(item)
        for span in list(alts):
            words = span.split()
            for k in (1, 2):
                core = " ".join(words[k:])
                if len(words) - k < 6 or core in alts:
                    continue
                cut = [c for c in by_paper.get(paper, []) if contains(c["text"], core) and not contains(c["text"], span)]
                if cut:
                    alts.append(core)
                    added.append(f"{paper}: + {core!r}")
                    break
        return alts[0] if len(alts) == 1 else alts

    def pages_for(paper: str, item) -> list[int]:
        for a in alternatives(item):
            if not any(contains(c["text"], a) for c in by_paper.get(paper, [])):
                errors.append(f"{paper}: span not found: {a!r}")
        return sorted({c["page"] for c in by_paper.get(paper, []) if found_in(c["text"], item)})

    for q in QUESTIONS:
        rec = {k: v for k, v in q.items() if k not in ("paper", "spans", "parts", "absent_terms")}
        rec.update(split="test", doc_split="test", source="llm-written")
        if q["type"] == "unanswerable":
            full = " ".join(c["text"] for c in by_paper[q["paper"]])
            for term in q["absent_terms"]:
                if contains(full, term):
                    errors.append(f"{q['id']}: 'unanswerable' but the paper mentions {term!r}")
            rec.update(evidence=[], required_spans=[], parts=[], absent_terms=q["absent_terms"])
        elif "parts" in q:
            parts, evidence = [], []
            for text, paper, spans in q["parts"]:
                spans = [harden(paper, s) for s in spans]
                ev = [{"filename": paper, "page": p} for s in spans for p in pages_for(paper, s)[:1]]
                parts.append({"text": text, "evidence": ev, "spans": spans})
                evidence += [e for e in ev if e not in evidence]
            rec.update(parts=parts, evidence=evidence, required_spans=[])
        else:
            ev = []
            q = {**q, "spans": [harden(q["paper"], s) for s in q["spans"]]}
            for s in q["spans"]:
                ev += [{"filename": q["paper"], "page": p} for p in pages_for(q["paper"], s)[:1]]
            rec.update(required_spans=q["spans"], parts=[], evidence=[e for i, e in enumerate(ev) if e not in ev[:i]])
        out.append(rec)
    if errors:
        print("\n".join(errors))
        sys.exit(f"{len(errors)} problems; nothing written")
    path = cfg.data / "questions" / "handwritten.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter

    print(f"{len(out)} test questions written to {path}: {dict(Counter(r['type'] for r in out))}")
    print(f"{len(added)} boundary-safe alternatives added:", *added, sep="\n  ")


if __name__ == "__main__":
    build()
