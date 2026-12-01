"""Build anonymised inbound "replicas" from the TezPharm WhatsApp export (source files stay unchanged).

Pipeline (every step is counted in the manifest):
 1. chats: 1:1 chats only (server != g.us) whose archive domain is client/product/commercial;
 2. messages: inbound (direction == IN) only; outgoing employee messages are never used as requests;
 3. noise: greetings/acknowledgements, punctuation/emoji only, file names, the two website-form
    template openers;
 4. replica = consecutive inbound messages of one chat with no outgoing message in between and
    a gap <= 5 minutes (one customer "turn"); replicas > 1000 characters are dropped;
 5. anonymisation (src.real_data.anonymize) with a per-corpus name list;
 6. near-duplicate key: lower case, digits -> 0, punctuation removed (masks stay as plain words); duplicates across chats
    are marked so they cannot sit on both sides of a split;
 7. chat_key = salted SHA-256 of chat_id (salt stays with the data owner), so splits are grouped by chat.

Run (paths outside Git):
  python -m src.real_data.prepare --raw <export>/00_RAW/all_messages.csv \
      --master <export>/01_CUSTOMER_MASTER/customer_master_v1.csv --salt <secret> --out-dir data/real_world
Outputs: replicas.csv (anonymised), prepare_manifest.json (counts only).
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.real_data.anonymize import anonymize, build_name_set

DOMAINS = {"CLIENT_OR_LEAD", "PRODUCT_MEDICAL", "COMMERCIAL_PROCESS"}
GAP_MINUTES = 5
MAX_CHARS = 1000
_ACK = re.compile(
    r"^(?:здравствуйте|здраствуйте|добрый (?:день|вечер|утро)|доброе утро|добрый|привет|салам\w*|саламатсыз\w*|"
    r"сәлеметсіз\w*|ок|окей|ok|хорошо|да|нет|спасибо|спасибо большое|благодарю|рахмет|понял[аи]?|понятно|принято|"
    r"отлично|жду|сейчас|пожалуйста|ия|уа|амин|договорились|ясно|супер|ладно|конечно|да конечно|"
    r"хорошо спасибо|ок спасибо|все хорошо)[\s!.,)]*$", re.I)
_NO_WORDS = re.compile(r"^[\W\d_]*$")
_FILE = re.compile(r"^[^\n]{1,150}\.(?:pdf|jpe?g|png|docx?|xlsx?|pptx?|zip|rar|mp4|opus|ogg|heic|webp)$", re.I)
_SITE_TEMPLATES = (
    "добрый день! я хочу получить консультацию по медицинскому оборудованию!",
    "привет, пишу с сайта tez-pharm.kz, хочу приобрести оборудование!",
)


def noise_reason(text):
    t = text.strip()
    if not t:
        return "empty"
    low = t.lower()
    if low in _SITE_TEMPLATES:
        return "site_template"
    if _FILE.match(t):
        return "file_name"
    if _NO_WORDS.match(t):
        return "no_words"
    if _ACK.match(low):
        return "greeting_ack"
    return ""


def dedup_key(text):
    t = re.sub(r"\d", "0", text.lower())
    t = re.sub(r"[^\w0]+", " ", t)
    return " ".join(t.split())


def chat_key(chat_id, salt):
    return hashlib.sha256(f"{salt}:{chat_id}".encode()).hexdigest()[:16]


def build_replicas(msgs):
    """msgs: one chat's rows sorted by datetime with columns direction, dt, text, keep."""
    out, cur, last = [], [], None
    for row in msgs.itertuples(index=False):
        if row.direction != "IN":
            if cur:
                out.append(cur)
            cur, last = [], None
            continue
        if not row.keep:
            continue
        if cur and last is not None and (row.dt - last).total_seconds() > GAP_MINUTES * 60:
            out.append(cur)
            cur = []
        cur.append(row)
        last = row.dt
    if cur:
        out.append(cur)
    return out


def corpus_names(card_values, inbound_texts, min_cap_share=0.8):
    """Card-name tokens that in the corpus are (almost) always capitalised, i.e. behave like names."""
    candidates = build_name_set(card_values)
    cap, low = Counter(), Counter()
    tok = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]+")
    for text in inbound_texts:
        for w in tok.findall(text):
            lw = w.lower()
            if lw in candidates:
                (cap if w[0].isupper() else low)[lw] += 1
    return {n for n in candidates if cap[n] + low[n] == 0 or cap[n] / (cap[n] + low[n]) >= min_cap_share}


def prepare(raw_csv, master_csv, salt):
    m = pd.read_csv(raw_csv, dtype=str, keep_default_na=False)
    c = pd.read_csv(master_csv, dtype=str, keep_default_na=False)
    man = {"source_messages": len(m), "source_inbound": int((m.direction == "IN").sum()),
           "source_chats": int(m.chat_id.nunique()),
           "source_period": [m.datetime.min()[:10], m.datetime.max()[:10]]}
    chats = set(c[(c.server != "g.us") & c.primary_domain_v2.isin(DOMAINS)].chat_id)
    m = m[m.chat_id.isin(chats) & (m.server != "g.us")].copy()
    man["chats_selected"] = int(m.chat_id.nunique())
    man["inbound_in_selected_chats"] = int((m.direction == "IN").sum())
    m["reason"] = [noise_reason(t) if d == "IN" else "" for t, d in zip(m.text, m.direction)]
    man["inbound_dropped_noise"] = {k: int(v) for k, v in m[m.direction == "IN"].reason.value_counts().items() if k}
    m["keep"] = m.reason == ""
    m["dt"] = pd.to_datetime(m.datetime)
    m = m.sort_values(["chat_id", "dt", "message_id"])
    card_cols = [x for x in ("saved_name", "resolved_name", "self_name") if x in c.columns]
    names = corpus_names(c[card_cols].values.ravel(), m.loc[m.direction == "IN", "text"])
    man["name_list_size"] = len(names)
    rows = []
    for chat_id, g in m.groupby("chat_id", sort=False):
        ck = chat_key(chat_id, salt)
        for i, rep in enumerate(build_replicas(g)):
            text = "\n".join(r.text.strip() for r in rep)
            anon, counts = anonymize(text, names)
            rows.append({"replica_id": f"{ck}-{i:04d}", "chat_key": ck, "turn_index": i,
                         "year": rep[0].dt.year, "start": rep[0].dt.isoformat(),
                         "n_messages": len(rep), "n_chars": len(text), "text_anon": anon,
                         "masks": sum(counts.values())})
    r = pd.DataFrame(rows)
    man["replicas_all"] = len(r)
    r = r[r.n_chars <= MAX_CHARS].copy()
    man["replicas_le_1000_chars"] = len(r)
    r["dedup_key"] = r.text_anon.map(dedup_key)
    by_key = r.groupby("dedup_key").chat_key.nunique()
    r["dup_across_chats"] = r.dedup_key.map(by_key).gt(1)
    man["replicas_dup_across_chats"] = int(r.dup_across_chats.sum())
    man["replicas_per_year"] = {int(k): int(v) for k, v in r.year.value_counts().sort_index().items()}
    return r, man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--salt", required=True)
    ap.add_argument("--out-dir", default="data/real_world")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r, man = prepare(a.raw, a.master, a.salt)
    r.to_csv(out / "replicas.csv", index=False)
    (out / "prepare_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2))
    print(json.dumps(man, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
