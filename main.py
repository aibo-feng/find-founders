import argparse
import json
import re
import time

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

VERBOSE = False
def vprint(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
except Exception as e:
    vprint("WARN: transformers not installed (LLM fallback disabled):", e)
    AutoTokenizer = AutoModelForSeq2SeqLM = pipeline = None

USER_AGENT = "FindFounders/1.0 (https://aibofeng.com/)"
FOUNDER_KEYWORDS = [
    "founder", "founders", "co-founder", "cofounder",
    "founded by", "founded", "founding",
    "co-founding", "co-founded", "co-founders",
]
WIKI_API = "https://en.wikipedia.org/w/api.php"

LLM_MODEL = "google/flan-t5-base"
LLM_PIPELINE = None
LLM_TOKENIZER = None

MAX_PROMPT_CHARS = 4096
MAX_SNIPPET_CHARS = 400
GEN_MAX_NEW_TOKENS = 96
TOKEN_SAFETY_MARGIN = 8

# ---------- Util functions ----------
def read_companies(path):
    out = []
    url_paren_re = re.compile(r"\s*\(\s*https?://[^\)]+\)\s*$", flags=re.I)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if not name:
                continue
            cleaned = url_paren_re.sub("", name).strip()
            cleaned = re.sub(r"\s+https?://\S+\s*$", "", cleaned).strip()
            out.append({"name": cleaned})
    return out


def simple_sentences(text):
    if not text:
        return []
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r'(?<=[\.\?\!])\s+(?=[A-Z0-9"\'\(\[])', text)
    if not parts:
        parts = re.split(r'(?<=[\.\?\!])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def sentence_contains_founder_keyword(sent):
    s = (sent or "").lower()
    return any(k in s for k in FOUNDER_KEYWORDS)


def looks_like_person_name_fragment(s):
    if not s:
        return False
    if s.lower() == s:
        return False
    return bool(re.search(r"\b[A-Z][a-zA-Z'’\-]+\b(?:\s+[A-Z][a-zA-Z'’\-]+\b)?", s))


def build_company_aliases(company_name):
    aliases = set()
    if not company_name:
        return []
    name = company_name.strip()
    aliases.add(name.lower())
    aliases.add(re.sub(r"[^\w\s]", "", name).lower())
    parts = re.split(r"\s+|-", name)
    if parts:
        aliases.add(parts[-1].lower())
    if len(parts) >= 2:
        aliases.add((parts[0] + " " + parts[-1]).lower())
    return [a for a in aliases if a]


def sentence_mentions_company(sent, aliases):
    s = (sent or "").lower()
    for alias in aliases:
        pattern = r"(?:\b" + re.escape(alias) + r"(?:'s)?\b)"
        if re.search(pattern, s):
            return True
    return False


# ---------- Wikipedia functions ----------
def parse_founders_from_td(td):
    """
    Extract founders list from a <td> cell robustly.
    Handles:
      - <ul><li>…</li></ul> lists (with or without <a> tags)
      - a mix of <a> tags and plain text
      - "Patrick and John Collison" style text
      - comma/semicolon/linebreak separated
    """
    names = []

    # if there are <li>, collect their text
    lis = td.find_all("li")
    if lis:
        for li in lis:
            txt = li.get_text(" ", strip=True)
            if txt:
                names.append(txt)

    if not names:
        anchor_names = [a.get_text(" ", strip=True) for a in td.find_all("a") if a.get_text(" ", strip=True)]
        names.extend(anchor_names)

    # check for the shared lastname pattern explicitly on the raw text
    cell_text = td.get_text(" ", strip=True)
    # e.g., "Patrick and John Collison"
    m = re.search(r"\b([A-Z][a-z]+)\s+and\s+([A-Z][a-z]+)\s+([A-Z][a-z]+)\b", cell_text)
    if m:
        names.append(f"{m.group(1)} {m.group(3)}")
        names.append(f"{m.group(2)} {m.group(3)}")

    # if still empty or likely incomplete, split raw text by common separators
    if not names or (len(names) == 1 and " " not in names[0]):
        parts = re.split(r"\s*(?:,|;|\band\b|\n|<br\s*/?>)\s*", cell_text)
        for p in parts:
            p = p.strip()
            if p and len(p) <= 80:
                names.append(p)

    # clean and dedupe
    cleaned = []
    seen = set()
    for n in names:
        n2 = re.sub(r"\s+", " ", re.sub(r"[\[\]†*]", "", n)).strip()
        if not n2 or len(n2) > 100:
            continue
        if n2 not in seen:
            seen.add(n2)
            cleaned.append(n2)
    return cleaned


def get_wikipedia_evidence(company_name):
    """
    Returns:
      {
        "page_url": str|None,
        "infobox": [names]
      }
    """
    try:
        vprint(f"[WIKI] searching wikipedia for: {company_name}")
        params = {
            "action": "query",
            "list": "search",
            "srsearch": company_name,
            "format": "json",
            "srlimit": 3,
        }
        r = requests.get(WIKI_API, params=params, timeout=8, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        res = r.json().get("query", {}).get("search", [])
        if not res:
            vprint(f"[WIKI] no search results for {company_name}")
            return {"page_url": None, "infobox": []}

        title = res[0]["title"]
        page_url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
        vprint(f"[WIKI] candidate page: {title} -> {page_url}")

        params2 = {"action": "parse", "page": title, "prop": "text", "format": "json"}
        r2 = requests.get(WIKI_API, params=params2, timeout=8, headers={"User-Agent": USER_AGENT})
        r2.raise_for_status()
        html = r2.json().get("parse", {}).get("text", {}).get("*", "")
        if not html:
            return {"page_url": page_url, "infobox": []}

        soup = BeautifulSoup(html, "lxml")

        # find founders from infobox
        infobox = soup.find("table", class_=lambda c: c and "infobox" in c)
        founders = []
        if infobox:
            for th in infobox.find_all("th"):
                key = th.get_text(" ", strip=True).lower()
                if any(k in key for k in ("founder", "founders", "founded by")):
                    td = th.find_next_sibling("td")
                    if td:
                        founders = parse_founders_from_td(td)
                    break

        # clean and dedupe
        clean = []
        seen = set()
        for n in founders:
            n2 = re.sub(r"\s+", " ", n).strip()
            if n2 and n2 not in seen:
                seen.add(n2)
                clean.append(n2)

        vprint(f"[WIKI] infobox founders parsed: {clean}")
        return {"page_url": page_url, "infobox": clean}
    except Exception as e:
        vprint(f"[WIKI] error: {e}")
        return {"page_url": None, "infobox": []}


# web search + llm to find founders (fallback if no wikipedia infobox)
def ddg_urls(query, max_results=6):
    vprint(f"[DDG] query: {query}")
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
    except Exception as e:
        vprint(f"[WARN] DuckDuckGo search failed for '{query}': {e}")
        return []
    urls = []
    url_keys = ("href", "url", "link", "a", "uri")
    for r in results or []:
        cand = None
        if isinstance(r, dict):
            for k in url_keys:
                v = r.get(k)
                if isinstance(v, str) and v.startswith("http"):
                    cand = v
                    break
        if cand:
            urls.append(cand)
        if len(urls) >= max_results:
            break
    # dedupe
    out = []
    seen = set()
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    vprint(f"[DDG] -> {len(out)} urls")
    for u in out:
        vprint("  -", u)
    return out[:max_results]


def fetch_text(url, timeout=12):
    headers = {"User-Agent": USER_AGENT}
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
    except Exception as e:
        vprint(f"[FETCH] failed: {url} -> {e}")
        return "", ""
    soup = BeautifulSoup(r.text, "lxml")
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()
    title = ""
    try:
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
    except Exception:
        title = ""
    vprint(f"[FETCH] success: {url} (title: {title[:80]})")
    return soup.get_text(separator="\n"), title


def collect_strict_snippets_for_company(company, max_results=10, max_search=6, sleep=1.0):
    cname = company["name"]
    aliases = build_company_aliases(cname)
    vprint(f"[SNIP] collecting strict snippets for '{cname}' (aliases: {aliases})")
    snippets = []
    queries = [
        f"{cname} founders", f'{cname} "founded by"', f"{cname} co-founders", f"{cname} (company) wikipedia",
    ]
    seen_urls = set()
    for q in queries:
        urls = ddg_urls(q, max_results=max_search)
        for url in urls:
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            vprint(f"[SNIP] fetching url: {url}")
            try:
                time.sleep(sleep)
            except KeyboardInterrupt:
                raise
            text, title = fetch_text(url)
            if not text:
                continue
            title_has_company = sentence_mentions_company(title or "", aliases)
            paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

            if title and sentence_contains_founder_keyword(title) and title_has_company and looks_like_person_name_fragment(title):
                snippets.append(title.strip())
                if len(snippets) >= max_results:
                    return snippets[:max_results]

            for para in paragraphs:
                para_has_company = sentence_mentions_company(para, aliases)
                sents = simple_sentences(para)
                for sent in sents:
                    if not sentence_contains_founder_keyword(sent):
                        continue
                    if not (sentence_mentions_company(sent, aliases) or para_has_company):
                        continue
                    if not looks_like_person_name_fragment(sent):
                        continue
                    snippets.append(sent)
                    if len(snippets) >= max_results:
                        return snippets[:max_results]
    vprint(f"[SNIP] collected {len(snippets)} snippets for {cname}")
    return snippets[:max_results]


def get_llm_pipeline(model_name=LLM_MODEL):
    global LLM_PIPELINE, LLM_TOKENIZER
    if AutoTokenizer is None or AutoModelForSeq2SeqLM is None or pipeline is None:
        raise RuntimeError("LLM pipeline unavailable (install transformers).")
    if LLM_PIPELINE is None:
        vprint(f"[INFO] loading model {model_name} (first run may take a while)...")
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        try:
            import torch
            device = 0 if torch.cuda.is_available() else -1
        except Exception:
            device = -1
        vprint(f"[INFO] pipeline device set to: {device} (0 GPU, -1 CPU)")
        LLM_PIPELINE = pipeline("text2text-generation", model=model, tokenizer=tok, device=device)
        LLM_TOKENIZER = tok
    return LLM_PIPELINE


PROMPT_TEMPLATE = """You are given a numbered list of short factual snippets extracted from pages about {company}.
What are the name(s) of the people who founded {company}?

Context:
{snippets}
"""


def format_snippets_for_prompt(snippets, max_len=MAX_SNIPPET_CHARS):
    out_lines = []
    for i, s in enumerate(snippets):
        if not s:
            continue
        one_line = re.sub(r"\s+", " ", s.replace("\r", " ").replace("\n", " ")).strip()
        if max_len and len(one_line) > max_len:
            one_line = one_line[: max_len - 3].rstrip() + "..."
        safe = one_line.replace("{", "{{").replace("}", "}}")
        out_lines.append(f"{i+1}. {safe}")
    return "\n".join(out_lines)


# -------- Name normalization of LLM outputs --------
NAME = r"[A-Z][a-zA-Z'’\-\.]+"
FIRST = NAME
SUR = NAME

def _expand_shared_surname(seq):
    if len(seq) >= 2 and re.fullmatch(SUR, seq[-1]) and all(re.fullmatch(FIRST, t) for t in seq[:-1]):
        surname = seq[-1]
        return [f"{t} {surname}" for t in seq[:-1]]
    return seq

def normalize_llm_output_to_names(text):
    if not text:
        return []

    # try JSON array
    m = re.search(r"\[[^\]]*\]", text, flags=re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            return [str(x).strip() for x in arr if str(x).strip()]
        except Exception:
            pass

    s = text.strip()
    s = s.strip(" \n\t\"'[]()")
    s = re.sub(r"[\.。]+$", "", s).strip()

    s = re.sub(r"\s*&\s*", " and ", s)
    s = re.sub(r"\s+and\s+", " and ", s)

    # handle "Firstname1 and Firstname2 Surname"
    m2 = re.fullmatch(rf"\s*({FIRST})\s+and\s+({FIRST})\s+({SUR})\s*", s)
    if m2:
        a, b, sur = m2.groups()
        return [f"{a} {sur}", f"{b} {sur}"]

    s_commas = re.sub(r"\s+and\s+", ", ", s)
    raw = [t.strip() for t in s_commas.split(",") if t.strip()]
    if raw:
        raw[-1] = re.sub(r"^\s*and\s+", "", raw[-1])

    expanded = _expand_shared_surname(raw)

    out = []
    for t in expanded:
        t = t.strip(" \"'")
        t = re.sub(r"^\s*and\s+", "", t, flags=re.I).strip()
        if t:
            out.append(t)

    if len(out) == 1 and " and " in out[0]:
        parts = [p.strip() for p in re.split(r"\s+and\s+", out[0])]
        if len(parts) > 1:
            out = parts

    seen = set()
    deduped = []
    for t in out:
        if t and t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def call_llm_on_snippets(snippets, company, model_name=LLM_MODEL, max_new_tokens=GEN_MAX_NEW_TOKENS):
    if not snippets:
        return [], ""

    pipe = get_llm_pipeline(model_name)
    tok = LLM_TOKENIZER
    model_max_len = getattr(tok, "model_max_length", None) or 4096

    working_snips = list(snippets)

    def build_prompt(snips):
        return PROMPT_TEMPLATE.format(company=company, snippets=format_snippets_for_prompt(snips))

    prompt = build_prompt(working_snips)

    if len(prompt) > MAX_PROMPT_CHARS:
        vprint(f"[LLM] initial prompt chars {len(prompt)} > {MAX_PROMPT_CHARS}; will trim.")

    enc_len = len(tok.encode(prompt, add_special_tokens=True))
    while enc_len > (model_max_len - TOKEN_SAFETY_MARGIN) and len(working_snips) > 0:
        dropped = working_snips.pop()
        vprint(f"[LLM] dropping snippet due to length: {dropped[:100]}...")
        prompt = build_prompt(working_snips)
        enc_len = len(tok.encode(prompt, add_special_tokens=True))
        vprint(f"[LLM] -> {len(working_snips)} snippets remain; token length {enc_len}/{model_max_len}")

    if enc_len > (model_max_len - TOKEN_SAFETY_MARGIN) and working_snips:
        vprint("[LLM] prompt still long; aggressive first-snippet truncation.")
        base_snip = re.sub(r"\s+", " ", working_snips[0].replace("\r", " ").replace("\n", " ")).strip()
        max_chars = len(base_snip)
        while enc_len > (model_max_len - TOKEN_SAFETY_MARGIN) and max_chars > 20:
            max_chars -= 100
            working_snips[0] = base_snip[:max_chars].rstrip() + "..."
            prompt = build_prompt(working_snips)
            enc_len = len(tok.encode(prompt, add_special_tokens=True))
        vprint(f"[LLM] after truncation token length {enc_len}/{model_max_len}")

    if len(prompt) > MAX_PROMPT_CHARS:
        prompt = prompt[:MAX_PROMPT_CHARS].rstrip()
        vprint(f"[LLM] final char truncation to {len(prompt)} chars")

    vprint(f"[LLM] final prompt token length: {enc_len} (model max {model_max_len}), snippets used: {len(working_snips)}")
    vprint("[LLM] prompt (head):")
    vprint(prompt[:800].replace("\n", " \\n "))

    res = pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    out = res[0].get("generated_text", "").strip() if isinstance(res, list) and res else str(res).strip()
    vprint("[LLM] raw output (head):", out[:400].replace("\n", " \\n "))
    names = normalize_llm_output_to_names(out)
    return names, out


# ---------- Main flow ----------
def main(args):
    global VERBOSE
    VERBOSE = bool(args.verbose)

    companies = read_companies(args.input)
    results = {}
    provenance = {}

    total = len(companies)
    for i, comp in enumerate(companies, start=1):
        cname = comp["name"]

        # minimal heartbeat even without --verbose
        print(f"[{i}/{total}] {cname} … ", end="", flush=True)

        wiki = get_wikipedia_evidence(cname)
        infobox_founders = wiki.get("infobox") if wiki else []

        # if infobox on company wikipedia page has founders, use those directly
        if infobox_founders:
            results[cname] = infobox_founders
            provenance[cname] = {
                "source": "wikipedia-infobox",
                "page_url": wiki.get("page_url") if wiki else None,
                "infobox_names": infobox_founders,
                "skipped_llm": True,
                "skipped_web": True,
            }
            print(f"OK ({len(results[cname])} name(s))")
            vprint("  -> (infobox) ", results[cname])
            continue

        # else, fallback to snippets from web search + LLM
        snippets = collect_strict_snippets_for_company(
            {"name": cname},
            max_results=args.max_snippets,
            max_search=args.max_search,
            sleep=args.sleep,
        )

        provenance_entry = {
            "source": "web-fallback",
            "page_url": wiki.get("page_url") if wiki else None,
            "snippets": snippets,
            "llm_raw": None,
            "llm_names": [],
            "validated": [],
        }

        if not snippets:
            results[cname] = []
            provenance[cname] = provenance_entry
            print("OK (0 name(s))")
            vprint("  -> No snippets found; returning []")
            continue

        try:
            names, raw = call_llm_on_snippets(snippets, cname)
        except Exception as e:
            vprint("[LLM] fallback unavailable or failed:", e)
            names, raw = [], ""

        provenance_entry["llm_raw"] = raw
        provenance_entry["llm_names"] = names
        # manually validate answer against snippets
        validated = []
        for nm in names:
            nm_clean = nm.strip()
            if not nm_clean:
                continue
            surname = nm_clean.split()[-1]
            found = any(
                re.search(r"\b" + re.escape(nm_clean) + r"\b", s, flags=re.I) or
                re.search(r"\b" + re.escape(surname) + r"\b", s, flags=re.I)
                for s in snippets
            )
            if found and nm_clean not in validated:
                validated.append(nm_clean)

        provenance_entry["validated"] = validated
        results[cname] = validated if validated else names
        provenance[cname] = provenance_entry
        print(f"OK ({len(results[cname])} name(s))")
        vprint("  ->", results[cname])

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    prov_path = args.output.replace(".json", ".provenance.json")
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {args.output} and {prov_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", default="companies.txt")
    p.add_argument("--output", "-o", default="founders.json")
    p.add_argument("--max-search", type=int, default=20, help="max DuckDuckGo results per query (fallback only)")
    p.add_argument("--max-snippets", type=int, default=20, help="max snippets to give the LLM (fallback only)")
    p.add_argument("--sleep", type=float, default=1.0, help="seconds to sleep between fetches (fallback only)")
    p.add_argument("--verbose", "-v", action="store_true", help="print detailed progress logs")
    args = p.parse_args()
    main(args)
