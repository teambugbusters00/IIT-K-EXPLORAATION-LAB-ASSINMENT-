"""Local contextual semantic role classifier and evidence-linked meeting minutes.

The preferred encoder is a frozen pretrained MiniLM ONNX model, with a trainable
nonlinear bottleneck residual adapter and classification head. If unavailable,
the same adapter architecture can be trained on local contextual hashed-feature
embeddings; that fallback is not pretrained fine-tuning.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import normalize

LABELS = (
    "OTHER", "FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION",
    "DOCUMENT_STATUS", "ACTION_ITEM", "DECISION", "RECOMMENDATION",
    "OPEN_QUESTION", "RISK", "SCHEDULED_EVENT", "DEADLINE",
)
LABEL_ID = {x: i for i, x in enumerate(LABELS)}
MATTER_ALIASES = {"a": "matter-a", "client_a": "matter-a", "matter-a": "matter-a",
                  "b": "matter-b", "client_b": "matter-b", "matter-b": "matter-b"}


def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def require_client_a(matter: str):
    """Authorize before reading any private transcript or cached prediction."""
    if MATTER_ALIASES.get(str(matter).lower()) != "matter-a":
        raise PermissionError("No meeting transcript is authorized for this matter.")


def softmax(x):
    z = x - x.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


class FrozenMiniLM:
    """Mean-pool token embeddings from a CPU-compatible quantized ONNX encoder."""
    name = "sentence-transformers/all-MiniLM-L6-v2; frozen ONNX pretrained encoder"

    def __init__(self, encoder_dir):
        # Optional local dependency directory for environments without ONNX Runtime.
        deps = os.environ.get("VAIDH_MEETING_DEPS")
        if deps and deps not in sys.path:
            sys.path.insert(0, deps)
        from tokenizers import Tokenizer
        import onnxruntime as ort
        self.directory = Path(encoder_dir)
        self.tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("VAIDH_ONNX_THREADS", "3"))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.directory / "model.onnx"),
                                            sess_options=opts, providers=["CPUExecutionProvider"])
        self.inputs = {x.name for x in self.session.get_inputs()}

    def encode(self, texts, batch_size=48):
        chunks = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i:i + batch_size])
            ids = np.asarray([e.ids for e in enc], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask,
                      "token_type_ids": np.asarray([e.type_ids for e in enc], dtype=np.int64)}
            raw = self.session.run(None, {k: v for k, v in inputs.items() if k in self.inputs})[0]
            if raw.ndim == 3:
                em = (raw * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True).clip(1)
            else:
                em = raw
            chunks.append(normalize(em.astype(np.float32)))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def transform(self, rows):
        current = [r["text"] for r in rows]
        context = [r["context"] for r in rows]
        # Deduplicate equal text inputs without sharing any cross-client serving cache.
        unique = list(dict.fromkeys(current + context))
        em = self.encode(unique)
        index = {s: i for i, s in enumerate(unique)}
        return np.hstack((em[[index[x] for x in current]],
                          em[[index[x] for x in context]])).astype(np.float32)


class LocalHashEncoder:
    """Deterministic contextual lexical fallback, not a pretrained language model."""
    name = "local word/character hashed features; NOT pretrained fine-tuning"

    def __init__(self):
        self.word = HashingVectorizer(n_features=3072, alternate_sign=False,
                                      ngram_range=(1, 2), lowercase=True,
                                      dtype=np.float32, norm="l2",
                                      token_pattern=r"(?u)\b\w+\b")
        self.char = HashingVectorizer(n_features=2048, alternate_sign=False,
                                      analyzer="char_wb", ngram_range=(3, 4),
                                      dtype=np.float32, norm="l2")

    def transform(self, rows):
        # Target span and surrounding text receive distinct feature channels.
        targets = [r["text"] for r in rows]
        context = [r["context"] for r in rows]
        # Float dense matrices keep numpy adapter simple; matrices stay local.
        return np.hstack((self.word.transform(targets).toarray(),
                          self.char.transform(targets).toarray(),
                          0.5 * self.word.transform(context).toarray())).astype(np.float32)


class AdapterHead:
    """Two-layer adapter on encoder features, with residual classification path.

    Both baseline and trained checkpoints use the same seeded initial weights,
    embedding map and nonlinear bottleneck. The encoder stays frozen.
    """
    def __init__(self, n, bottleneck=48, seed=19):
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((n, bottleneck)) / np.sqrt(n)).astype(np.float32)
        self.b1 = np.zeros(bottleneck, np.float32)
        self.w2 = (rng.standard_normal((bottleneck, len(LABELS))) / np.sqrt(bottleneck)).astype(np.float32)
        self.b2 = np.zeros(len(LABELS), np.float32)
        self.skip = (rng.standard_normal((n, len(LABELS))) / np.sqrt(n)).astype(np.float32)

    def predict_proba(self, x):
        h = np.tanh(x @ self.w1 + self.b1)
        return softmax(h @ self.w2 + x @ self.skip + self.b2)

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def fit(self, x, y, xv, yv, epochs=40, lr=.006, batch_size=96):
        rng = np.random.default_rng(2026)
        params = [self.w1, self.b1, self.w2, self.b2, self.skip]
        m = [np.zeros_like(z) for z in params]
        v = [np.zeros_like(z) for z in params]
        # Balance frequent/rare roles using training labels only.
        counts = np.bincount(y, minlength=len(LABELS))
        weights = np.sqrt(len(y) / (len(LABELS) * counts.clip(1))).astype(np.float32)
        best, best_state, logs = -1., None, []
        t = 0
        for epoch in range(epochs):
            order = rng.permutation(len(y))
            loss_sum = 0.
            for pos in range(0, len(y), batch_size):
                idx = order[pos:pos + batch_size]
                xx, yy = x[idx], y[idx]
                hh = np.tanh(xx @ self.w1 + self.b1)
                prob = softmax(hh @ self.w2 + xx @ self.skip + self.b2)
                ww = weights[yy]
                loss_sum += float(-(np.log(prob[np.arange(len(yy)), yy].clip(1e-12)) * ww).sum())
                grad = prob.copy()
                grad[np.arange(len(yy)), yy] -= 1
                grad *= ww[:, None] / ww.sum()
                dh = (grad @ self.w2.T) * (1 - hh * hh)
                grads = [xx.T @ dh + 1e-4 * self.w1, dh.sum(axis=0),
                         hh.T @ grad + 1e-4 * self.w2, grad.sum(axis=0),
                         xx.T @ grad + 1e-4 * self.skip]
                t += 1
                for p, mm, vv, gg in zip(params, m, v, grads):
                    mm *= .9; mm += .1 * gg
                    vv *= .999; vv += .001 * gg * gg
                    p -= lr * (mm / (1 - .9 ** t)) / (np.sqrt(vv / (1 - .999 ** t)) + 1e-8)
            score = float(f1_score(yv, self.predict(xv), labels=list(range(len(LABELS))),
                                   average="macro", zero_division=0))
            logs.append({"epoch": epoch + 1, "weighted_train_loss": loss_sum / len(y),
                         "dev_macro_f1": score})
            if score > best:
                best = score
                best_state = [p.copy() for p in params]
        for p, saved in zip(params, best_state):
            p[:] = saved
        return logs


def role_report(y, pred):
    report = classification_report(y, pred, labels=list(range(len(LABELS))),
                                   target_names=list(LABELS), output_dict=True, zero_division=0)
    return {"macro_f1": float(report["macro avg"]["f1-score"]),
            "span_count": len(y), "per_class": {role: {
                "precision": float(report[role]["precision"]), "recall": float(report[role]["recall"]),
                "f1": float(report[role]["f1-score"]), "reference_count": int(report[role]["support"]),
            } for role in LABELS}}


class MeetingClassifier:
    def __init__(self, root, artifacts_dir=None, encoder_dir=None):
        self.root = Path(root)
        self.base = self.root / "data" / "meetings"
        self.artifacts = Path(artifacts_dir or os.environ.get("VAIDH_MEETING_ARTIFACTS", "artifacts/meetings"))
        self.encoder_dir = encoder_dir or os.environ.get("VAIDH_MEETING_ENCODER_DIR")
        self.encoder = None
        self.head = None
        self.manifest = {r["document_id"]: r for r in jsonl(self.base / "meeting_manifest.jsonl")}

    def _read_meeting(self, meeting):
        path = (self.root / meeting["source_file"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Meeting path escaped data root")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meeting["source_sha256"]:
            raise ValueError("Transcript checksum mismatch")
        return raw.decode("utf-8")

    def _rows(self, meeting, transcript):
        result = []
        for s in meeting["spans"]:
            start, end = s["offset_start"], s["offset_end"]
            phrase = transcript[start:end]
            if phrase != s["text"] or not 0 <= start < end <= len(transcript):
                raise ValueError("Invalid supplied source offsets")
            # Distinct target/context channels; no gold label, split, annotation origin or IDs as model input.
            surrounding = transcript[max(0, start - 180):start] + " [TARGET] " + phrase + " [/TARGET] " + transcript[end:end + 180]
            # IDs trimmed from surrounding turn headers; speaker names come from actual transcript.
            surrounding = re.sub(r"\[M\d+\]", "", surrounding)
            result.append({"meeting_id": meeting["meeting_id"], "source_file": meeting["source_file"],
                           "span_id": s["span_id"], "turn_id": s["turn_id"], "speaker": s["speaker"],
                           "start": start, "end": end, "text": phrase, "context": surrounding,
                           "label": s["label"]})
        return result

    def _load_split(self, split):
        meetings = list(jsonl(self.base / (split + ".jsonl")))
        rows = []
        for m in meetings:
            if m["split"] != split:
                raise ValueError("Split mismatch")
            rows.extend(self._rows(m, self._read_meeting(m)))
        return meetings, rows

    def train(self, epochs=36, prefer_pretrained=True):
        self.artifacts.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        splits = {n: self._load_split(n) for n in ("train", "dev", "public_eval")}
        expected = {"train": (80, 3893), "dev": (10, 316), "public_eval": (10, 337)}
        for n, (meetings, rows) in splits.items():
            if (len(meetings), len(rows)) != expected[n]:
                raise ValueError(f"Unexpected {n} counts")
        ids = {n: {m["meeting_id"] for m in v[0]} for n, v in splits.items()}
        if any(ids[a] & ids[b] for a, b in [("train", "dev"), ("train", "public_eval"), ("dev", "public_eval")]):
            raise ValueError("Meeting leakage")
        if "matter-a-meeting" in ids["train"] or "matter-a-meeting" in ids["dev"]:
            raise ValueError("Client A entered training or validation")
        fallback_reason = None
        if prefer_pretrained and self.encoder_dir:
            try:
                self.encoder = FrozenMiniLM(self.encoder_dir)
            except Exception as exc:
                fallback_reason = f"Pretrained encoder unavailable: {type(exc).__name__}"
                self.encoder = LocalHashEncoder()
        else:
            fallback_reason = "No local pretrained encoder configured"
            self.encoder = LocalHashEncoder()
        backend = "pretrained_adapter" if isinstance(self.encoder, FrozenMiniLM) else "local_hash_fallback"
        # Fit adapter exclusively on training split; defer evaluation encoding until selection.
        x = self.encoder.transform(splits["train"][1])
        xv = self.encoder.transform(splits["dev"][1])
        y, yv = [np.array([LABEL_ID[r["label"]] for r in splits[n][1]]) for n in ("train", "dev")]
        self.head = AdapterHead(x.shape[1])
        import copy
        initial = copy.deepcopy(self.head)
        logs = self.head.fit(x, y, xv, yv, epochs=epochs)
        selected = max(logs, key=lambda r: r["dev_macro_f1"])
        xt = self.encoder.transform(splits["public_eval"][1])
        yt = np.array([LABEL_ID[r["label"]] for r in splits["public_eval"][1]])
        base_pred, final_pred = initial.predict(xt), self.head.predict(xt)
        metrics = {"encoder": self.encoder.name, "backend": backend,
                   "pretrained_adapter_trained": backend == "pretrained_adapter",
                   "fallback_reason": fallback_reason,
                   "architecture": "frozen feature encoder + tanh bottleneck adapter (48) + residual 12-class head",
                   "initial_baseline": "same untrained seeded random adapter/head",
                   "trained": role_report(yt, final_pred), "initial": role_report(yt, base_pred),
                   "selected_epoch": selected["epoch"], "selected_dev_macro_f1": selected["dev_macro_f1"],
                   "splits": {n: {"meetings": len(v[0]), "spans": len(v[1])} for n, v in splits.items()},
                   "seconds": round(time.perf_counter() - t0, 3),
                   "label_order": list(LABELS),
                   "limitations": ["Fictional assessment data; no real-world/legal authority.",
                       "Source speaker assertions are not proven facts; minutes are model-generated extracts.",
                       "Recurring synthetic templates may overestimate generalization.",
                       "Public evaluation labels are used for scoring only."],
                   "context": "Target and ±180 Unicode characters in separate channels; turn IDs removed.",
                   "trained_weight_policy": "Train adapter/head; pretrained encoder frozen."}
        if backend != "pretrained_adapter":
            metrics["limitations"].append("Fallback is a trained lexical model, NOT pretrained fine-tuning.")
        joblib.dump({"head": self.head, "backend": backend, "encoder_dir": str(self.encoder_dir or ""),
                     "feature_size": x.shape[1], "labels": LABELS}, self.artifacts / "meeting_model.joblib")
        joblib.dump({"head": initial, "backend": backend, "labels": LABELS}, self.artifacts / "initial_model.joblib")
        write_json(self.artifacts / "meeting_metrics.json", metrics)
        write_json(self.artifacts / "training_log.json", logs)
        # Keep these scoped local artifacts private; no transcript text is copied.
        with (self.artifacts / "public_eval_predictions.jsonl").open("w", encoding="utf-8") as f:
            for row, a, b in zip(splits["public_eval"][1], base_pred, final_pred):
                out = {k: row[k] for k in ("meeting_id", "source_file", "span_id", "start", "end")}
                out.update({"reference": row["label"], "initial": LABELS[int(a)], "trained": LABELS[int(b)]})
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        return metrics

    def ensure_trained(self):
        if self.head is not None:
            return
        file = self.artifacts / "meeting_model.joblib"
        if not file.exists():
            raise RuntimeError("Meeting model unavailable. Run scripts/train_meetings.py locally.")
        obj = joblib.load(file)
        if tuple(obj["labels"]) != LABELS:
            raise RuntimeError("Checkpoint label schema mismatch")
        encoder = FrozenMiniLM(self.encoder_dir or obj["encoder_dir"]) if obj["backend"] == "pretrained_adapter" else LocalHashEncoder()
        self.encoder = encoder
        self.head = obj["head"]

    def evaluate(self):
        file = self.artifacts / "meeting_metrics.json"
        if not file.exists():
            raise RuntimeError("Meeting model evaluation has not been run.")
        return json.loads(file.read_text(encoding="utf-8"))

    def _client_meeting(self, matter):
        require_client_a(matter)
        matches = [m for m in jsonl(self.base / "public_eval.jsonl")
                   if m["meeting_id"] == "matter-a-meeting"]
        if len(matches) != 1:
            raise RuntimeError("Expected exactly one permitted Client A meeting")
        m = matches[0]
        record = self.manifest.get(m["meeting_id"], {})
        if record.get("matter_id") != "matter-a":
            raise PermissionError("Manifest does not authorize this meeting")
        return m

    def source(self, matter, meeting_id, start, end):
        m = self._client_meeting(matter)
        if meeting_id != m["meeting_id"]:
            raise PermissionError("Source belongs to a different meeting")
        transcript = self._read_meeting(m)
        if not 0 <= start < end <= len(transcript):
            raise ValueError("Invalid citation offsets")
        return transcript[start:end]

    def predict_client(self, matter="matter-a"):
        # Authorization happens before model load, source access or cache use.
        m = self._client_meeting(matter)
        source = self._read_meeting(m)
        self.ensure_trained()
        rows = self._rows(m, source)
        probabilities = self.head.predict_proba(self.encoder.transform(rows))
        predictions = []
        for row, probs in zip(rows, probabilities):
            p = {k: row[k] for k in ("meeting_id", "source_file", "span_id", "turn_id", "speaker", "start", "end", "text")}
            p.update({"role": LABELS[int(np.argmax(probs))], "confidence": float(probs.max())})
            predictions.append(p)
        return {"meeting_id": m["meeting_id"], "source_file": m["source_file"],
                "source_text": source, "predictions": predictions, "minutes": build_minutes(predictions),
                "notice": "Model-generated notes; inspect original cited text. Party assertions remain unverified."}


def build_minutes(predictions):
    """Extractive minutes; retain quotes and conservative action status/metadata.

    No reference labels or expected scenario answers are consumed.
    """
    sections = {k: [] for k in ("facts", "decisions", "actions", "documents", "risks", "events",
                               "deadlines", "recommendations", "open_questions", "legal_notes")}
    mapping = {"FACT":"facts", "LEGAL_REFERENCE":"legal_notes", "LEGAL_INTERPRETATION":"legal_notes",
               "DOCUMENT_STATUS":"documents", "DECISION":"decisions", "RECOMMENDATION":"recommendations",
               "OPEN_QUESTION":"open_questions", "RISK":"risks", "SCHEDULED_EVENT":"events", "DEADLINE":"deadlines"}
    speakers = {p["speaker"] for p in predictions}
    def evidence(p):
        return {"meeting_id": p["meeting_id"], "source_file": p["source_file"],
                "span_id": p["span_id"], "turn_id": p["turn_id"], "speaker": p["speaker"],
                "start": p["start"], "end": p["end"], "text": p["text"], "confidence": p["confidence"]}
    def explicit_noncommitment(text):
        return bool(re.search(r"\b(?:could we|shall we|what if|might we|maybe|suggest|proposal|tentative|not a commitment|no one is authori[sz]ed|not agreed to)\b", text, re.I))
    def significant(text):
        return set(re.findall(r"\b[a-z]{4,}\b", text.lower())) - {"will","would","this","that","have","been","need","from","with","shall","what","please","send","agreed","action","decision","draft","until"}
    for i, p in enumerate(predictions):
        role, text = p["role"], p["text"]
        if role in mapping:
            ev = evidence(p)
            # Historical date claims are not actual delivery deadlines. Keep the
            # raw prediction separately and flag the conservative minutes decision.
            if role == "DEADLINE" and re.search(r"\b(?:puts|states|said|paid|received|occurred|happened)\b", text, re.I) and not re.search(r"\b(?:by|before|due|deadline|no later than)\b", text, re.I):
                ev["note"] = "Historical/attributed date — do not treat as delivery deadline. Model role was DEADLINE."
                sections["facts"].append(ev)
            else:
                sections[mapping[role]].append(ev)
        if role != "ACTION_ITEM":
            continue
        entry = evidence(p)
        owner = "not stated"
        # Never assume chair owns a collective request or that recipient owns a task.
        if re.search(r"\b(?:I\s*(?:will|shall|can commit)|I'll|I accept)\b", text, re.I):
            owner = p["speaker"]
        else:
            for name in sorted(speakers):
                if re.match(rf"\s*{re.escape(name)}\s*,\s*(?:please|will you|can you)", text, re.I):
                    owner = name
                    break
        deadline = "not stated"
        deadline_source = None
        # Associate only a deadline prediction in the immediately following same turn.
        if i + 1 < len(predictions):
            q = predictions[i + 1]
            if q["role"] == "DEADLINE" and q["turn_id"] == p["turn_id"] and q["start"] - p["end"] < 12:
                deadline = q["text"]; deadline_source = evidence(q)
        attached = re.search(r"\bby\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\b", text, re.I)
        if attached:
            deadline = attached.group(0); deadline_source = evidence(p)
        # A classifier can mislabel a factual statement as ACTION_ITEM. An
        # unassigned request is still shown, but it is never an active task
        # without an explicit commitment, named direction or clear assignment cue.
        clear_action = bool(re.search(r"\b(?:will|shall|accept|must|need someone|assigned|agreed to|commit)\b", text, re.I) or owner != "not stated")
        status = "pending model prediction" if clear_action else "needs review — no explicit assignment/commitment"
        if explicit_noncommitment(text):
            status = "suggestion only — not active"
        if re.search(r"\b(?:if|after|once|when)\b", text, re.I):
            status = "conditional or pending confirmation" if status.startswith("pending") else status
        # Detect later explicit noncommitment/revision/cancellation related to same action.
        related_words = significant(text)
        for later in predictions[i+1:]:
            if later["role"] != "DECISION":
                continue
            if not re.search(r"\b(?:not agreed|cancel|defer|not authori[sz]ed|no longer|do not|hold|keep .*review|revised)\b", later["text"], re.I):
                continue
            shared = related_words & significant(later["text"])
            if len(shared) >= 2:
                status = "revised/deferred/cancelled — inspect decision"
                entry["status_source"] = evidence(later)
        entry.update({"owner": owner, "deadline": deadline, "deadline_source": deadline_source, "status": status})
        sections["actions"].append(entry)
    return sections
