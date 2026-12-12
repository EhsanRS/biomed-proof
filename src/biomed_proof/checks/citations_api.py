"""Metadata-only bibliographic verification against CrossRef and PubMed (NCBI E-utilities).

Privacy guarantee: ONLY reference strings (title/author/DOI from the bibliography) are sent
to CrossRef/PubMed — never the unpublished manuscript text. Controlled by an explicit toggle.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from typing import Any

import httpx
from rapidfuzz import fuzz

from biomed_proof.models import (
    CitationVerification,
    Finding,
    FindingCategory,
    ReferenceEntry,
    Severity,
    VerificationStatus,
)

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

USER_AGENT = "biomed-proof/0.1.0 (https://github.com/EhsanRS/biomed-proof)"


def _clean_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _fold_ascii(text: str) -> str:
    """Fold Unicode accents/diacritics (e.g. Jaźwińska -> jazwinska) for robust author matching."""
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _expand_page_range(page_range: str) -> str:
    """Expand PubMed abbreviated ranges like '1184-91' -> '1184-1191' so equivalent ranges match."""
    m = re.match(r"^(\d+)[–-](\d+)$", (page_range or "").strip())
    if not m:
        return (page_range or "").strip()
    start, end = m.group(1), m.group(2)
    if len(end) < len(start):
        end = start[: len(start) - len(end)] + end
    return f"{start}-{end}"


async def _query_crossref(
    client: httpx.AsyncClient,
    ref: ReferenceEntry,
) -> dict[str, Any] | None:
    headers = {"User-Agent": USER_AGENT}
    try:
        if ref.doi:
            resp = await client.get(f"{CROSSREF_WORKS_URL}/{ref.doi}", headers=headers, timeout=12.0)
            if resp.status_code == 200:
                return resp.json().get("message")
        # Fallback bibliographic query (strips line artifacts)
        query = re.sub(r"\s+", " ", ref.raw_text)[:260]
        resp = await client.get(
            CROSSREF_WORKS_URL,
            params={"query.bibliographic": query, "rows": 2},
            headers=headers,
            timeout=12.0,
        )
        if resp.status_code == 200:
            items = resp.json().get("message", {}).get("items", [])
            if items:
                return items[0]
    except Exception:
        return None
    return None


async def _query_pubmed(
    client: httpx.AsyncClient,
    ref: ReferenceEntry,
) -> dict[str, Any] | None:
    try:
        if ref.doi:
            term = f"{ref.doi}[DOI]"
        else:
            # Build compact query: first author + year + 6 content words from title region
            words = re.findall(r"[A-Za-z]{4,}", ref.raw_text)
            key_words = [w for w in words if w.lower() not in {"from", "with", "that", "this", "into", "using"}][:6]
            parts = []
            if ref.first_author:
                parts.append(f"{ref.first_author.split(',')[0]}[Author]")
            if ref.year:
                parts.append(f"{ref.year[:4]}[PDAT]")
            if key_words:
                parts.append(" ".join(key_words[:4]))
            term = " AND ".join(parts) if parts else ref.raw_text[:120]

        r_search = await client.get(
            PUBMED_ESEARCH_URL,
            params={"db": "pubmed", "term": term, "retmode": "json", "retmax": 2},
            timeout=12.0,
        )
        if r_search.status_code != 200:
            return None
        id_list = r_search.json().get("esearchresult", {}).get("idlist", [])
        if not id_list:
            return None
        pmid = id_list[0]
        r_sum = await client.get(
            PUBMED_ESUMMARY_URL,
            params={"db": "pubmed", "id": pmid, "retmode": "json"},
            timeout=12.0,
        )
        if r_sum.status_code != 200:
            return None
        rec = r_sum.json().get("result", {}).get(pmid)
        if rec:
            rec["_pmid"] = pmid
            return rec
    except Exception:
        return None
    return None


def _evaluate_match(
    ref: ReferenceEntry,
    cr: dict[str, Any] | None,
    pm: dict[str, Any] | None,
) -> CitationVerification:
    matched_title = ""
    matched_year = ""
    matched_journal = ""
    matched_pages = ""
    matched_doi = ref.doi
    matched_pmid: str | None = None
    matched_authors: list[str] = []
    matched_abstract = ""
    source: str = "none"

    if cr:
        source = "crossref"
        titles = cr.get("title") or []
        matched_title = _clean_html(titles[0]) if titles else ""
        matched_doi = cr.get("DOI") or matched_doi
        containers = cr.get("container-title") or []
        matched_journal = containers[0] if containers else (cr.get("institution", [{}])[0].get("name", "") if cr.get("institution") else "")
        if cr.get("type") == "posted-content" and not matched_journal:
            matched_journal = cr.get("publisher", "Preprint")
        matched_pages = cr.get("page") or cr.get("article-number") or ""
        matched_abstract = _clean_html(cr.get("abstract") or "")
        # Extract year
        for key in ("published-print", "published-online", "issued", "created"):
            parts = cr.get(key, {}).get("date-parts", [[]])
            if parts and parts[0] and parts[0][0]:
                matched_year = str(parts[0][0])
                break
        for a in (cr.get("author") or [])[:12]:
            fam = a.get("family", "")
            giv = a.get("given", "")
            if fam:
                matched_authors.append(f"{fam}, {giv}".strip(", "))

    if pm:
        matched_pmid = pm.get("_pmid")
        source = "both" if cr else "pubmed"
        if not matched_title:
            matched_title = (pm.get("title") or "").rstrip(".")
        if not matched_year:
            m_y = re.search(r"(19|20)\d{2}", str(pm.get("pubdate", "")))
            if m_y:
                matched_year = m_y.group(0)
        if not matched_journal:
            matched_journal = pm.get("fulljournalname") or pm.get("source") or ""
        if not matched_pages:
            matched_pages = pm.get("pages") or ""
        if not matched_authors:
            matched_authors = [a.get("name", "") for a in (pm.get("authors") or [])[:12] if a.get("name")]

    if not matched_title:
        return CitationVerification(
            ref_id=ref.ref_id,
            raw_text=ref.raw_text,
            status="not_found",
            source="none",
            confidence=0.0,
        )

    # Compute title overlap confidence against the raw reference text
    title_score = fuzz.partial_ratio(matched_title.lower(), ref.raw_text.lower()) / 100.0
    if title_score < 0.65 and not (ref.doi and matched_doi and ref.doi.lower() == matched_doi.lower()):
        return CitationVerification(
            ref_id=ref.ref_id,
            raw_text=ref.raw_text,
            status="not_found",
            source="none",
            confidence=round(title_score, 3),
        )

    discrepancies: list[str] = []

    # 1. Year mismatch
    ref_year_num = ref.year[:4] if ref.year else ""
    if ref_year_num and matched_year and ref_year_num != matched_year:
        discrepancies.append(f"Year listed as {ref_year_num}, but CrossRef/PubMed record is {matched_year}.")

    # 2. First author & co-author surname check
    if matched_authors and ref.first_author:
        api_first_surname = matched_authors[0].split(",")[0].split()[0].lower()
        ref_first_low = ref.first_author.lower()
        if api_first_surname and api_first_surname not in ref_first_low and fuzz.ratio(api_first_surname, ref_first_low) < 70:
            discrepancies.append(
                f"First author listed as '{ref.first_author}', while matched record has '{matched_authors[0]}'."
            )
        # Co-author surname verification when the reference lists explicit co-authors before (YYYY)
        m_auth_block = re.match(r"^(.{12,260}?)\s*\((?:19|20)\d{2}", ref.raw_text)
        if m_auth_block and len(matched_authors) >= 2 and title_score >= 0.78:
            auth_block = m_auth_block.group(1)
            auth_low = _fold_ascii(auth_block)
            # Only verify co-authors listed explicitly (not truncated after 1st author via "et al.")
            if not re.match(r"^[^,]+,\s*[A-Z.\s]+et\s+al\.", auth_block, re.I):
                expected_co = [
                    a.split(",")[0].strip()
                    for a in matched_authors[1:4]
                    if a.split(",")[0].strip() and len(a.split(",")[0].strip()) >= 3
                ]
                missing_co = [
                    s for s in expected_co
                    if _fold_ascii(s) not in auth_low and fuzz.partial_ratio(_fold_ascii(s), auth_low) < 80
                ]
                # Require strong evidence: either >=2 expected co-authors missing or a non-et-al list missing a co-author
                if len(missing_co) >= 2 or (missing_co and "et al" not in auth_low):
                    discrepancies.append(
                        f"Author list may not match publisher record (expected {', '.join(matched_authors[:4])})."
                    )

    # 3. Preprint vs Journal mismatch (e.g., bioRxiv cited as Bioinformatics)
    # Note: Cold Spring Harbor journals like Genome Research (10.1101/gr.*) share the 10.1101 prefix,
    # and eLife Reviewed Preprints have type == 'posted-content' with journal 'eLife' — only flag true
    # bioRxiv/medRxiv preprints!
    is_biorxiv_doi = bool(matched_doi and re.match(r"^10\.1101/\d", matched_doi))
    is_preprint_record = bool(
        is_biorxiv_doi
        or ("biorxiv" in matched_journal.lower() or "medrxiv" in matched_journal.lower())
        or (
            cr
            and cr.get("type") == "posted-content"
            and "elife" not in matched_journal.lower()
            and "cold spring harbor" in str(cr.get("publisher", "")).lower()
        )
    )
    if is_preprint_record and "biorxiv" not in ref.raw_text.lower() and "medrxiv" not in ref.raw_text.lower():
        discrepancies.append(
            f"Matched DOI ({matched_doi}) is a preprint (bioRxiv/medRxiv), but the reference entry does not list it as a preprint."
        )

    # 4. Page / e-locator check (when both have explicit page ranges; normalize PubMed short ranges like 1184-91)
    if matched_pages and "-" in matched_pages:
        expanded_pages = _expand_page_range(matched_pages)
        candidates = {
            matched_pages,
            matched_pages.replace("-", "–"),
            expanded_pages,
            expanded_pages.replace("-", "–"),
        }
        if not any(c in ref.raw_text for c in candidates):
            start_pg = matched_pages.split("-")[0]
            if start_pg in ref.raw_text:
                discrepancies.append(
                    f"Page/e-locator may differ from publisher metadata ('{expanded_pages}')."
                )

    status = "discrepancy" if discrepancies else "matched"
    return CitationVerification(
        ref_id=ref.ref_id,
        raw_text=ref.raw_text,
        status=status,
        source=source,  # type: ignore[arg-type]
        matched_doi=matched_doi,
        matched_pmid=matched_pmid,
        matched_title=matched_title,
        matched_authors=matched_authors,
        matched_year=matched_year,
        matched_journal=matched_journal,
        matched_pages=matched_pages,
        matched_abstract=matched_abstract[:1200],
        discrepancies=discrepancies,
        confidence=round(title_score, 3),
    )


async def _verify_all_async(
    references: list[ReferenceEntry],
    max_refs: int = 140,
    concurrency: int = 5,
) -> list[CitationVerification]:
    sem = asyncio.Semaphore(concurrency)
    results: list[CitationVerification] = []

    async with httpx.AsyncClient(follow_redirects=True) as client:
        async def _one(ref: ReferenceEntry) -> CitationVerification:
            async with sem:
                cr, pm = await asyncio.gather(
                    _query_crossref(client, ref),
                    _query_pubmed(client, ref),
                )
                # Polite rate-limiting for NCBI E-utilities (3 req/sec without API key)
                await asyncio.sleep(0.35)
                return _evaluate_match(ref, cr, pm)

        tasks = [_one(r) for r in references[:max_refs]]
        results = list(await asyncio.gather(*tasks))

    return results


def verify_references_online(
    references: list[ReferenceEntry],
    max_refs: int = 140,
) -> tuple[list[CitationVerification], list[Finding]]:
    """Verify bibliography entries against CrossRef and PubMed (metadata-only).

    Returns (citation_verifications, findings_for_discrepancies).
    """
    if not references:
        return [], []

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Safe bridge when called from inside an async server (e.g., Gradio)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            verifications = pool.submit(
                lambda: asyncio.run(_verify_all_async(references, max_refs=max_refs))
            ).result()
    else:
        verifications = asyncio.run(_verify_all_async(references, max_refs=max_refs))

    ref_by_id = {r.ref_id: r for r in references}
    findings: list[Finding] = []
    for v in verifications:
        if v.status != "discrepancy" or not v.discrepancies:
            continue
        ref = ref_by_id.get(v.ref_id)
        for d_i, disc in enumerate(v.discrepancies):
            findings.append(
                Finding(
                    id=f"REF-{v.ref_id}-{d_i + 1}",
                    category=FindingCategory.REFERENCES,
                    severity=Severity.MEDIUM,
                    line_start=ref.line_start if ref else None,
                    line_end=ref.line_end if ref else None,
                    exact_quote=(ref.raw_text[:100] if ref else ""),
                    issue=f"[{v.source.upper()} verified] {disc}",
                    suggested_fix=(
                        f"Check against {v.matched_title} "
                        f"({v.matched_year}; {v.matched_journal}; DOI: {v.matched_doi or 'N/A'}; PMID: {v.matched_pmid or 'N/A'})."
                    ),
                    verification_status=VerificationStatus.VERIFIED_API,
                    source_pass="pubmed_crossref_api",
                )
            )
    return verifications, findings
