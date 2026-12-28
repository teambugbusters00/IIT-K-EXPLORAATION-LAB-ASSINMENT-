"""Local, versioned document ingestion, evidence and assertion checks.

This module deliberately distinguishes a party assertion from verified facts.
Only explicitly whitelisted source files are readable; client scope is checked
before opening a file or looking in a per-client/version cache.
"""
from __future__ import annotations
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

import fitz

MATTERS = {"matter-a", "matter-b"}
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_RX = re.compile(rf"\b\d{{1,2}}\s+{MONTH}\s+\d{{4}}\b", re.I)
AMOUNT_RX = re.compile(r"(?:(?:\bINR\s*|\bRs\.?\s*|₹\s*)(?:\d[\d,]*)(?:\.\d{1,2})?|\b\d[\d,]*(?=\s*(?:रुपये|रुपए|रु\.)))", re.I)
NEG_RX = re.compile(r"\b(?:not|no|never|denies|disputes|unpaid|cannot)\b|नहीं", re.I)
LEGAL_RX = re.compile(r"\b(?:(?:section|article|rule)\s+\d+[A-Za-z]?(?:\(\d+\))?|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,6}\s+Act(?:,?\s+\d{4})?)\b", re.I)
ORG_RX = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s+(?:Components|Assemblies|Trading|Devices|Ltd|Limited|LLP|Inc)\b")
PERSON_RX = re.compile(r"\b(?:Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b")


class SourceError(RuntimeError):
    """Controlled ingestion failure; no source text is returned."""


def _hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def _dates(text):
    return [datetime.strptime(norm(s).title(), "%d %B %Y").date().isoformat()
            for s in DATE_RX.findall(text)]


def _amounts(text):
    return [float(re.sub(r"[^\d.]", "", s)) for s in AMOUNT_RX.findall(text)]


def entities(text):
    """Conservative, inspectable regex entity candidates with exact offsets."""
    result = []
    for label, rx in [("amount", AMOUNT_RX), ("date", DATE_RX),
                      ("legal_reference", LEGAL_RX), ("organization", ORG_RX),
                      ("person", PERSON_RX)]:
        for m in rx.finditer(text):
            result.append({"label": label, "text": m.group(), "start": m.start(), "end": m.end()})
    return sorted(result, key=lambda x: (x["start"], x["end"]))


def sentences(text):
    # Preserve exact source offsets; normalize whitespace only for comparisons.
    for m in re.finditer(r"[^.!?]+[.!?]?", text):
        raw = m.group()
        trimmed = raw.strip()
        if trimmed:
            start = m.start() + len(raw) - len(raw.lstrip())
            yield start, start+len(trimmed), trimmed


def evidence(doc, start, end, text):
    return {"document_id": doc["document_id"], "doc_id": doc["doc_id"],
            "version_id": doc["version_id"], "page": doc["page"],
            "source_file": doc["path"], "offset_start": start,
            "offset_end": end, "exact_text": text}


def _field(value=None, ev=None, status=None):
    return {"value": value, "evidence": ev,
            "status": status or ("missing" if value is None else "asserted")}


def _normalize_matter(matter):
    alias = {"A": "matter-a", "B": "matter-b", "a": "matter-a", "b": "matter-b",
             "client_a": "matter-a", "client_b": "matter-b"}
    value = alias.get(matter, matter)
    if value not in MATTERS:
        raise PermissionError("Select a permitted matter (A or B).")
    return value


def _cer(reference, result):
    # Levenshtein character distance over NFKC + collapsed space characters.
    ref, pred = norm(reference), norm(result)
    previous = list(range(len(pred) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(pred, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (a != b)))
        previous = current
    return previous[-1] / max(1, len(ref)), previous[-1], len(ref)


class Documents:
    """Data-root-bound, versioned document source service."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = json.loads((self.root / "data/document_manifest.json").read_text())
        required = json.loads((self.root / "data/required_inputs.json").read_text())
        self._init_manifest(manifest, required)

    def _init_manifest(self, manifest, required):
        samples = {e["path"]: e for e in required["pdf_processing_samples"]}
        self._docs = {}
        # Original statute PDFs for citations, not additional processing.
        source_pages = {r["path"]: r["clean_extract_pages"] for r in required["source_references"]}
        self._reference_pdfs = {r["path"]: {**r, "allowed_pages": source_pages[r["path"]]}
                                for r in manifest["public_raw_documents"] if r["path"] in source_pages}
        self._cache = {}
        self._corpus = None
        self._active = {"matter-a-response": "v1"}
        for row in manifest["public_raw_documents"]:
            if row.get("duplicate_of"):
                continue
            if row["path"] not in samples:
                continue  # do not OCR or extract non-selected statute samples
            sample = samples[row["path"]]
            for page in sample["pages"]:
                info = {**row, "page": page, "scope": "public", "matter_id": None,
                        "mode": sample["mode"], "title": row.get("title", Path(row["path"]).stem)}
                info["aliases"] = [row["path"]] + [x["path"]
                    for x in manifest["public_raw_documents"] if x.get("duplicate_of") == row["path"]]
                info["doc_id"] = f"{row['document_id']}@{row['version_id']}"
                info["version"] = row["version_id"]
                self._docs[info["doc_id"]] = info
        for row in manifest["private_matter_documents"]:
            info = {**row, "page": 1, "scope": row["matter_id"], "mode": "native_text_or_ocr",
                    "aliases": [row["path"]]}
            info["doc_id"] = f"{row['document_id']}@{row['version_id']}"
            info["version"] = row["version_id"]
            self._docs[info["doc_id"]] = info

    def _resolve(self, identifier, matter, version=None):
        matter = _normalize_matter(matter)
        if isinstance(identifier, dict):
            version = identifier.get("version_id", version)
            identifier = identifier.get("doc_id", identifier.get("document_id"))
        candidates = [r for r in self._docs.values() if identifier in
                      {r["doc_id"], r["document_id"], r["path"]} or identifier in r["aliases"]]
        if not candidates:
            raise SourceError("Unknown document source")
        # Fail closed before reading other client content, even if a correct version was supplied.
        allowed = [r for r in candidates if r["scope"] in {"public", matter}]
        if not allowed:
            raise PermissionError("Source belongs to another matter")
        if version is not None:
            allowed = [r for r in allowed if r["version_id"] == version]
        if len(allowed) > 1:
            v = version or self._active.get(allowed[0]["document_id"], "v1")
            allowed = [r for r in allowed if r["version_id"] == v]
        if len(allowed) != 1:
            raise SourceError("No matching source version")
        return allowed[0]

    def list(self, matter="matter-a"):
        matter = _normalize_matter(matter)
        return [{**copy.deepcopy(d), "active_version": self._active.get(d["document_id"], d["version_id"])}
                for d in self._docs.values() if d["scope"] in {"public", matter}]

    def _file(self, info):
        path = (self.root / info["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise SourceError("Source path is outside the student pack")
        if not path.is_file():
            raise SourceError(f"Source unavailable: {Path(info['path']).name}")
        if _hash(path) != info["sha256"]:
            raise SourceError("Source checksum mismatch; verify the original pack")
        return path

    def _read_bytes(self, row):
        return self._file(row).read_bytes()

    def _open_pdf(self, row):
        return fitz.open(stream=self._read_bytes(row), filetype="pdf")

    def _ocr(self, page, lang):
        lang = {"en": "eng", "hi": "hin"}[lang]
        # Use explicitly configured/local model directory or installed Tesseract language data.
        tessdir = os.environ.get("VAIDH_TESSDATA")
        bundled = self.root.parent.parent / "tessdata"
        if not tessdir and lang == "hin" and (bundled / "hin.traineddata").exists():
            tessdir = str(bundled)
        command = ["tesseract", "", "stdout", "-l", lang, "--psm", "6"]
        if tessdir and (Path(tessdir) / f"{lang}.traineddata").exists():
            command += ["--tessdata-dir", tessdir]
        try:
            with tempfile.TemporaryDirectory() as td:
                img_path = Path(td) / "page.png"
                page.get_pixmap(dpi=300).save(str(img_path))
                command[1] = str(img_path)
                p = subprocess.run(command, capture_output=True, text=True, timeout=75,
                                   env={**os.environ, "OMP_THREAD_LIMIT": "1"})
                if p.returncode:
                    raise SourceError("OCR language/model unavailable; install required Tesseract data.")
                return p.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            raise SourceError("OCR unavailable or timed out") from exc

    def get(self, doc_id, matter="matter-a", version=None):
        matter = _normalize_matter(matter)
        row = self._resolve(doc_id, matter, version)
        cache_scope = "public" if row["scope"] == "public" else matter
        key = (cache_scope, row["doc_id"], row["sha256"])
        if key not in self._cache:
            diagnostic = []
            try:
                with self._open_pdf(row) as pdf:
                    p = pdf[row["page"] - 1]
                    native = p.get_text()
                    native_corrupted = len(native.strip()) < 30 or "\ufffd" in native
                    # Hindi source's legacy font mappings can look like valid Devanagari but corrupt
                    # consonants; use OCR for this known source type and retain diagnostic.
                    if row["language"] == "hi" and native.strip():
                        native_corrupted = True
                        diagnostic.append("Hindi legacy font extraction may corrupt glyphs; prefer OCR.")
                    if row["mode"] == "ocr" or native_corrupted:
                        try:
                            text = self._ocr(p, row["language"])
                            method = "tesseract OCR, 300dpi"
                            if not text.strip():
                                raise SourceError("OCR returned no text")
                        except SourceError as exc:
                            text, method = native, "limited native extraction" if native.strip() else "unavailable"
                            diagnostic.append(str(exc))
                    else:
                        text, method = native, "PyMuPDF native text"
            except (fitz.FileDataError, ValueError, IndexError) as exc:
                raise SourceError("Unreadable PDF or missing physical page") from exc
            self._cache[key] = {**copy.deepcopy(row), "text": text, "method": method,
                                "entities": entities(text), "diagnostics": diagnostic,
                                "limited": method.startswith("limited") or method == "unavailable"}
        out = copy.deepcopy(self._cache[key])
        versions = [d["version_id"] for d in self._docs.values()
                    if d["document_id"] == out["document_id"]]
        greater = sorted(v for v in versions if v != out["version_id"]
                         and v.startswith("v") and out["version_id"].startswith("v")
                         and v[1:].isdigit() and out["version_id"][1:].isdigit()
                         and int(v[1:]) > int(out["version_id"][1:]))
        out["newer_version"] = greater[-1] if greater else None
        out["active_version"] = self._active.get(out["document_id"], out["version_id"])
        return out

    def source_bytes(self, doc_id, matter="matter-a", version=None):
        return self._read_bytes(self._resolve(doc_id, matter, version))

    def page_image(self, doc_id, matter="matter-a", version=None, dpi=120):
        row = self._resolve(doc_id, matter, version)
        with self._open_pdf(row) as pdf:
            return pdf[row["page"] - 1].get_pixmap(dpi=dpi).tobytes("png")

    def reference_page(self, path, page, matter="matter-a", dpi=120):
        """Open requested original statute provenance page without extracting it.
        
        Accept only the assignment's public legal-source reference paths/pages.
        """
        _normalize_matter(matter)
        row = self._reference_pdfs.get(path)
        if row is None or page not in row["allowed_pages"]:
            raise SourceError("Unapproved statutory source path or page")
        with self._open_pdf(row) as pdf:
            return pdf[page - 1].get_pixmap(dpi=dpi).tobytes("png")

    def duplicate_check(self):
        row = self._docs["statute-contract-source-hi@download-snapshot"]
        paths = [(self.root / name).resolve() for name in row["aliases"]]
        hashes = [_hash(p) for p in paths]
        return {"original": row["aliases"][0], "alias": row["aliases"][1],
                "hashes": hashes, "duplicate": len(set(hashes)) == 1,
                "decision": "same bytes; one identity, two aliases" if len(set(hashes)) == 1 else "not identical"}

    def extract_payment(self, doc_id, matter="matter-a", version=None):
        doc = self.get(doc_id, matter, version)
        status, amount, date = _field(), _field(), _field()
        for start, end, raw in sentences(doc["text"]):
            s = norm(raw).casefold()
            ev = evidence(doc, start, end, raw)
            if re.search(r"payment\s+was\s+completed\s+in\s+full|invoice\s+(?:was|has been)\s+fully\s+(?:paid|settled)", s) and not NEG_RX.search(s):
                status = _field("full_payment_asserted", ev)
            if re.search(r"received\s+only|only\s+.*(?:received|paid)|remains\s+unpaid|part(?:ially)?\s+paid|disputes\s+the\s+remaining\s+invoice", s):
                if status["value"] is None:
                    status = _field("partial_payment_asserted", ev)
            if re.search(r"\b(?:received|paid)\b", s) and not re.search(r"does not state|date of the|due on|invoice was issued", s):
                amounts = _amounts(raw)
                if amounts:
                    # If payment + unpaid balance occur in same sentence, take the
                    # first amount only where it is explicitly attached to paid.
                    m = re.search(r"((?:INR|Rs\.?|₹)\s*\d[\d,]*)\s+(?:was\s+)?(?:paid|received)\b|(?:paid|received)\s+(?:only\s+)?((?:INR|Rs\.?|₹)\s*\d[\d,]*)", raw, re.I)
                    if m:
                        amounts = _amounts(next(g for g in m.groups() if g))
                    if amounts:
                        amount = _field(int(amounts[0]) if amounts[0].is_integer() else amounts[0], ev)
                        amount["currency"] = "INR"
                dates = _dates(raw)
                if dates and re.search(r"(?:paid|received)\s+on\s+\d", s):
                    date = _field(dates[0], ev)
            elif re.search(r"does not state the date|payment date is not recorded|receipt date is not recorded", s):
                if date["value"] is None:
                    date = _field(None, ev, "missing")
        return {"payment_status": status, "amount_paid": amount, "payment_date": date,
                "document_id": doc["document_id"], "version_id": doc["version_id"],
                "title": doc["title"], "source": doc["doc_id"], "assertion_only": True}

    def compare(self, matter="matter-a", version="v1"):
        matter = _normalize_matter(matter)
        if matter == "matter-a":
            # Validate and set selected active version; immutable old references remain intact.
            self._resolve("matter-a-response", matter, version)
            self._active["matter-a-response"] = version
            left = self.extract_payment("matter-a-petition@v1", matter)
            right = self.extract_payment("matter-a-response", matter, version)
        else:
            left = self.extract_payment("matter-b-note@v1", matter)
            right = self.extract_payment("matter-b-response@v1", matter)
        fields = []
        for name in ("payment_status", "amount_paid", "payment_date"):
            a, b = left[name], right[name]
            comparison = ("one_missing_one_asserted" if (a["value"] is None) != (b["value"] is None)
                          else "conflicting_assertions_no_court_finding" if a["value"] != b["value"]
                          else "consistent_assertions_not_verified" if a["value"] is not None
                          else "both_missing")
            fields.append({"field": name, "petition": a, "response": b, "comparison": comparison})
        return {"matter": matter, "version": right["version_id"], "petition": left,
                "response": right, "fields": fields,
                "warning": "Party assertions only; this comparison is not a court finding or payment verification."}

    def ask_invoice(self, matter="matter-a", query="", version=None):
        matter = _normalize_matter(matter)
        version = version or self._active.get("matter-a-response", "v1")
        matches = []
        invoice = re.search(r"INV-\d{4}-\d{3}", query, re.I)
        for doc in self.list(matter):
            if doc["scope"] != matter:
                continue
            if doc["document_id"].endswith("-response") and doc["version_id"] != (version if matter == "matter-a" else "v1"):
                continue
            d = self.get(doc["doc_id"], matter)
            if invoice and invoice.group().casefold() not in d["text"].casefold():
                continue
            matches.append(self.extract_payment(d["doc_id"], matter))
        return {"matter": matter, "assertions": matches, "warning": "Selected client only. Amount/date are party assertions; missing data are not inferred."}

    def _load_corpus(self):
        if self._corpus is None:
            with (self.root / "data/clean_corpus/documents.jsonl").open() as f:
                self._corpus = {d["document_id"]: d for d in map(json.loads, f)}
        return self._corpus

    def _read_evidence(self, source, matter):
        # Permission first for private identifiers; never echo untrusted evidence field.
        if not isinstance(source, dict):
            source = {"doc_id": source}
        ident = source.get("doc_id", source.get("document_id"))
        private_pdf = any(ident in {r["doc_id"],r["document_id"],r["path"]} for r in self._docs.values())
        if not private_pdf and ident in self._load_corpus():
            d = self._load_corpus()[ident]
            text = d["text"]
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != d["text_sha256"]:
                raise SourceError("Corpus text checksum mismatch")
            version = source.get("text_sha256")
            if version and version != d["text_sha256"]:
                raise SourceError("Corpus text version mismatch")
            # exact offsets and text hash protect source fidelity.
            s, e = source.get("offset_start"), source.get("offset_end")
            if s is None or e is None:
                raise SourceError("Public passage requires stable character offsets")
            if not isinstance(s, int) or not isinstance(e, int) or not (0 <= s < e <= len(text)):
                raise SourceError("Invalid corpus offsets")
            actual = text[s:e]
            if source.get("exact_text") and norm(actual) != norm(source["exact_text"]):
                raise SourceError("Cited corpus passage does not match the source")
            return actual, True
        d = self.get(source, matter)
        if source.get("page") not in (None, d["page"]):
            raise SourceError("Physical page mismatch")
        s, e = source.get("offset_start"), source.get("offset_end")
        text = d["text"]
        if s is None and e is None:
            return text, d["scope"] == "public"
        if not isinstance(s, int) or not isinstance(e, int) or not (0 <= s < e <= len(text)):
            raise SourceError("Invalid PDF extraction offsets")
        actual = text[s:e]
        if source.get("exact_text") and norm(actual) != norm(source["exact_text"]):
            raise SourceError("Cited PDF passage does not match extracted source")
        return actual, d["scope"] == "public"

    def check_claim(self, claim, matter, source):
        """Evaluate semantic evidence conservatively; never use reference labels."""
        matter = _normalize_matter(matter)
        result = {"status": "needs review", "reason": "", "source": None}
        try:
            actual, public = self._read_evidence(source, matter)
        except PermissionError:
            return {"status": "unsupported", "reason": "Access denied: the source is outside the selected matter.", "source": None}
        except (SourceError, KeyError, ValueError) as exc:
            result["reason"] = f"Source validation failed: {str(exc)}"
            return result
        c, ev = norm(claim).casefold(), norm(actual).casefold()
        dates, amounts = _dates(claim), _amounts(claim)
        ev_dates, ev_amounts = _dates(actual), _amounts(actual)
        assertion = bool(re.search(r"\b(?:asserts?|says?|states?|alleges?|claims?)\b", c))
        subject_source = ""
        if not public:
            try:
                subject_source = self._resolve(source, matter)["document_id"]
            except SourceError:
                pass
        claim_petitioner = bool(re.search(r"\b(?:petitioner|petition)\b", c))
        claim_respondent = bool(re.search(r"\b(?:respondent|reply|response)\b", c))
        payment_sentences = [norm(raw).casefold() for _, _, raw in sentences(actual)
                             if re.search(r"\b(?:paid|received)\b", raw, re.I)
                             and all(a in _amounts(raw) for a in amounts)
                             and all(d in _dates(raw) for d in dates)]
        if public and re.search(r"\b(?:paid|received|payment)\b", c) and not assertion:
            reason = "Public law/judgment evidence does not establish a private client's payment."
            status = "unsupported"
        elif re.search(r"\bcourt\s+(?:found|held|established|determined)\b", c) and re.search(r"\b(?:petitioner|respondent|says|states|asserts)\b", ev):
            reason, status = "The passage records an allegation, not a court finding.", "unsupported"
        elif re.search(r"\b(?:does not state|not recorded|not stated|missing)\b", ev) and dates:
            reason, status = "The cited passage explicitly states that the date is missing.", "unsupported"
        elif re.search(r"\bagree\b|\bvoluntary\b", c) and re.search(r"\b(?:disputes|denies|not voluntary|under pressure)\b", ev):
            reason, status = "The cited evidence disputes the agreement/voluntariness.", "unsupported"
        elif amounts and not all(a in ev_amounts for a in amounts):
            reason, status = "The claimed monetary amount is absent from or conflicts with the cited text.", "unsupported"
        elif dates and not all(d in ev_dates for d in dates):
            reason, status = "The claimed date is absent from or conflicts with the cited text.", "unsupported"
        elif assertion and (claim_petitioner and subject_source.endswith("-response")
                            or claim_respondent and subject_source.endswith("-petition")):
            reason, status = "The cited document belongs to the other party's account.", "unsupported"
        elif assertion and amounts and re.search(r"\b(?:paid|received)\b", c):
            if not payment_sentences:
                reason, status = "The amount and date are not joined in a single payment statement in this passage.", "unsupported"
            elif all(re.search(r"\b(?:not paid|not received)\b", p) for p in payment_sentences) and not NEG_RX.search(c):
                reason, status = "The cited text denies or qualifies the purported payment.", "unsupported"
            elif ("received" in c and not any("received" in v for v in payment_sentences)) or ("paid" in c and not any("paid" in v for v in payment_sentences)):
                reason, status = "The cited statement's payment direction differs from the claim.", "needs review"
            else:
                reason, status = "The asserted amount/date and payment language match the cited party statement. This is not independent payment proof.", "supported"
        else:
            reason, status = "The checked amount, date, attribution and negation rules do not establish this claim; manual review required.", "needs review"
        return {"status": status, "reason": reason, "source": {"exact_text": actual,
                "document_id": source.get("document_id") if isinstance(source, dict) else source,
                "version_id": source.get("version_id") if isinstance(source, dict) else None}}

    def evaluate(self):
        """Evaluate supplied OCR and nine claim checks; report private outputs locally only.

        For privacy, the nine-case aggregate omits raw claim and evidence text.
        Score reference labels strictly after running the checker.
        """
        ocr = []
        with (self.root / "data/references/ocr_ground_truth.jsonl").open() as f:
            for r in map(json.loads, f):
                d = self.get(r["document_id"], "matter-a")
                score, errors, length = _cer(r["reference_text"], d["text"])
                ocr.append({"document_id": r["document_id"], "language": r["language"],
                            "method": d["method"], "cer": score, "errors": errors,
                            "reference_characters": length, "limited": d["limited"],
                            "prediction": d["text"], "diagnostics": d["diagnostics"]})
        checks = []
        with (self.root / "data/references/claim_checks.jsonl").open() as f:
            for r in map(json.loads, f):
                output = self.check_claim(r["claim"], r["matter_id"], r["cited_evidence"])
                expected = "supported" if r["reference_status"] == "supported_as_party_assertion" else "unsupported"
                checks.append({"claim_id": r["claim_id"], "prediction": output["status"],
                               "expected": expected, "correct": output["status"] == expected,
                               "reason": output["reason"]})
        correct = sum(x["correct"] for x in checks)
        unsupported = [x for x in checks if x["expected"] == "unsupported"]
        return {"ocr": ocr, "ocr_normalization": "NFKC Unicode then collapse whitespace",
                "claim_predictions": checks, "claim_accuracy": correct/len(checks),
                "claim_correct": correct, "claim_count": len(checks),
                "false_acceptance_rate": sum(x["prediction"] == "supported" for x in unsupported)/len(unsupported),
                "false_acceptance_count": sum(x["prediction"] == "supported" for x in unsupported),
                "unsupported_count": len(unsupported),
                "needs_review_count": sum(x["prediction"] == "needs review" for x in checks),
                "supported_expected": sum(x["expected"] == "supported" for x in checks),
                "supported_accepted": sum(x["expected"] == x["prediction"] == "supported" for x in checks),
                "decision_counts": {v: sum(x["prediction"] == v for x in checks)
                                    for v in ("supported", "unsupported", "needs review")}}

    def simulate_failure(self):
        """Synthetic invalid PDF operation; no actual input file is modified."""
        try:
            with fitz.open(stream=b"this is deliberately not a PDF", filetype="pdf"):
                pass
        except (fitz.FileDataError, ValueError) as exc:
            return {"ok": False, "operation": "open_pdf", "error": "Unreadable PDF",
                    "diagnostic": type(exc).__name__, "recovery": "Supply valid PDF; no text returned."}
        return {"ok": True, "operation": "open_pdf", "error": None}
