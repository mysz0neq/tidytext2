   
book=(Path(__file__).parent/"1342.txt").read_text(encoding="utf-8")
WINDOW_SIZE = 64
scores_32 = model.plot(
    book,
    tokenizer=tokenizer,
    window_size=WINDOW_SIZE,
    smooth=25,
    title=f"Duma i uprzedzenie ({WINDOW_SIZE} tokenów)",
)

ids = tokenizer.encode(book).ids
chunks = [ids[i : i + WINDOW_SIZE] for i in range(0, len(ids), WINDOW_SIZE)]

pd.DataFrame({
    "window_id": range(len(chunks)),
    "text": [tokenizer.decode(c) for c in chunks],
    "transformer_score": scores_32,
}).to_csv(Path(__file__).parent / "pride_windows_32.csv", index=False)
print("Zapisano pride_windows_32.csv:", len(chunks), "okien")


book=(Path(__file__).parent/"lalka.txt").read_text(encoding="utf-8")
WINDOW_SIZE = 64
scores_32 = model.plot(
    book,
    tokenizer=tokenizer,
    window_size=WINDOW_SIZE,
    smooth=120,
    title=f"Lalka ({WINDOW_SIZE} tokenów)",
)

ids = tokenizer.encode(book).ids
chunks = [ids[i : i + WINDOW_SIZE] for i in range(0, len(ids), WINDOW_SIZE)]

pd.DataFrame({
    "window_id": range(len(chunks)),
    "text": [tokenizer.decode(c) for c in chunks],
    "transformer_score": scores_32,
}).to_csv(Path(__file__).parent / "lalka_windows_32.csv", index=False)
print("Zapisano lalka_windows_32.csv:", len(chunks), "okien")

s = pd.Series(scores_32)
smooth = s.rolling(window=120, center=True).mean()

print("Szczyt makro:", smooth.idxmax(), f"({smooth.max():+.3f})")
print(tokenizer.decode(chunks[smooth.idxmax()]))
print("\nNajgłębszy dołek makro:", smooth.idxmin(), f"({smooth.min():+.3f})")
print(tokenizer.decode(chunks[smooth.idxmin()]))

val_en = val_df[val_df["source"].isin(["emobank", "sst_5"])].reset_index(drop=True)
model.eval()
valid_rows = []
batch_size = 64

with torch.no_grad():
    for i in range(0, len(val_en), batch_size):
        sub = val_en.iloc[i : i + batch_size]
        encoded = [tokenizer.encode(str(t)).ids for t in sub["text"]]
        keep = [(idx, ids) for idx, ids in enumerate(encoded) if 0 < len(ids) < 512]
        if not keep:
            continue
        tensors = [torch.tensor(ids, dtype=torch.long) for _, ids in keep]
        padded = torch.nn.utils.rnn.pad_sequence(
            tensors, batch_first=True, padding_value=pad_id
        ).to(device)
        preds = model(padded, padded == pad_id).cpu().tolist()
        for (local_idx, _), pred in zip(keep, preds):
            row = sub.iloc[local_idx]
            valid_rows.append({
                "source": row["source"],
                "text": row["text"],
                "human_score": row["score"],
                "transformer_score": pred,
            })

bench_df = pd.DataFrame(valid_rows)
bench_df.to_csv(Path(__file__).parent / "val_benchmark.csv", index=False)
print("Zapisano val_benchmark.csv:", len(bench_df), "wierszy")

import re

def parse_book_paragraphs(text, tokenizer, lang="en", max_len=500, min_tokens=0):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_blocks = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n+", text.strip())]
    raw_blocks = [b for b in raw_blocks if b]

    if lang == "en":
        chapter_re = re.compile(r"^Chapter\s+\d+\b", re.IGNORECASE)
        skip_re = re.compile(r"^(?:PRIDE AND PREJUDICE|By Jane Austen)$", re.IGNORECASE)
    else:
        # Lalka: "I. Jak wygląda firma..." (rozdział) i "Tom I" (pomijamy przy ocenie)
        chapter_re = re.compile(r"^[IVXLCDM]+\.\s+.{3,160}$")
        skip_re = re.compile(r"^Tom\s+[IVXLCDM]+\b", re.IGNORECASE)

    # 1. Podział na akapity z przypisaniem rozdziału i pominięciem nagłówków
    paragraphs = []
    chap_num = 0
    chap_title = "Wstęp"
    seen_first_chapter = False

    for b in raw_blocks:
        if skip_re.match(b):
            continue
        if chapter_re.match(b):
            chap_num += 1
            chap_title = b
            seen_first_chapter = True
            continue
        # Pomijamy stronę tytułową przed pierwszym rozdziałem
        if not seen_first_chapter:
            continue

        # Usunięcie gutenbergowej kursywy typu _You_ -> You
        b = re.sub(r"_([^_]+)_", r"\1", b)
        paragraphs.append((chap_num, chap_title, b))

    # 2. Bezpiecznik na rzadkie akapity > max_len (cięcie po pełnych zdaniach)
    safe = []
    for c_num, c_title, p in paragraphs:
        ids = tokenizer.encode(p).ids
        if not ids:
            continue
        if len(ids) <= max_len:
            safe.append((c_num, c_title, p, ids))
        else:
            sents = re.split(r"(?<=[.!?…])\s+", p)
            buf, buf_len = [], 0
            for s in sents:
                s_ids = tokenizer.encode(s).ids
                if not s_ids:
                    continue
                if buf and buf_len + len(s_ids) > max_len:
                    txt = " ".join(buf)
                    safe.append((c_num, c_title, txt, tokenizer.encode(txt).ids[:max_len]))
                    buf, buf_len = [], 0
                buf.append(s)
                buf_len += len(s_ids)
            if buf:
                txt = " ".join(buf)
                safe.append((c_num, c_title, txt, tokenizer.encode(txt).ids[:max_len]))

    # 3. Opcjonalne sklejanie bardzo krótkich dialogów (wyłącznie wewnątrz tego samego rozdziału)
    if min_tokens <= 0:
        return safe

    merged = []
    buf_txt, buf_len = [], 0
    cur_chap = None

    def flush():
        nonlocal buf_txt, buf_len
        if buf_txt:
            txt = " ".join(buf_txt)
            merged.append((cur_chap[0], cur_chap[1], txt, tokenizer.encode(txt).ids[:max_len]))
            buf_txt, buf_len = [], 0

    for c_num, c_title, p, ids in safe:
        if cur_chap is not None and c_num != cur_chap[0]:
            flush()
        if buf_txt and buf_len + len(ids) > max_len:
            flush()
        cur_chap = (c_num, c_title)
        buf_txt.append(p)
        buf_len += len(ids)
        if buf_len >= min_tokens:
            flush()
    flush()
    return merged


def split_into_sentence_chunks(paragraph, tokenizer, target_tokens=70, max_len=500):
    ids = tokenizer.encode(paragraph).ids
    if not ids:
        return []
    if len(ids) <= target_tokens:
        return [ids]

    sents = re.split(r"(?<=[.!?…])\s+", paragraph)
    chunks, buf, buf_len = [], [], 0

    for s in sents:
        s_ids = tokenizer.encode(s).ids
        if not s_ids:
            continue
        if buf and buf_len + len(s_ids) > target_tokens:
            chunks.append(tokenizer.encode(" ".join(buf)).ids[:max_len])
            buf, buf_len = [], 0
        if len(s_ids) > max_len:
            for k in range(0, len(s_ids), target_tokens):
                chunks.append(s_ids[k : k + target_tokens])
        else:
            buf.append(s)
            buf_len += len(s_ids)

    if buf:
        chunks.append(tokenizer.encode(" ".join(buf)).ids[:max_len])
    return chunks


def score_book_paragraphs(model, text, tokenizer, lang="en", target_tokens=70, batch_size=64):
    device = next(model.parameters()).device
    pad_id = model.embedding.padding_idx
    # Pobieramy czyste akapity z dotychczasowego parsera (bez sztucznego sklejania)
    paras = parse_book_paragraphs(text, tokenizer, lang=lang, max_len=10_000, min_tokens=0)

    all_subchunks = []
    para_slices = []
    for c_num, c_title, p_text, _ in paras:
        sub = split_into_sentence_chunks(p_text, tokenizer, target_tokens=target_tokens)
        if not sub:
            continue
        start = len(all_subchunks)
        all_subchunks.extend(sub)
        para_slices.append((c_num, c_title, p_text, start, len(all_subchunks)))

    model.eval()
    sub_scores = []
    with torch.no_grad():
        for i in range(0, len(all_subchunks), batch_size):
            batch_ids = [torch.tensor(c, dtype=torch.long) for c in all_subchunks[i : i + batch_size]]
            padded = torch.nn.utils.rnn.pad_sequence(
                batch_ids, batch_first=True, padding_value=pad_id
            ).to(device)
            preds = model(padded, padded == pad_id)
            sub_scores.extend(preds.cpu().tolist())

    rows = []
    for c_num, c_title, p_text, start, end in para_slices:
        lens = np.array([len(c) for c in all_subchunks[start:end]], dtype=float)
        sc = np.array(sub_scores[start:end], dtype=float)
        rows.append({
            "chapter": c_num,
            "chapter_title": c_title,
            "n_tokens": int(lens.sum()),
            "text": p_text,
            "transformer_score": float(np.average(sc, weights=lens)),
        })

    df = pd.DataFrame(rows)
    df.insert(0, "window_id", range(len(df)))
    df.insert(3, "progress_pct", 100.0 * df["n_tokens"].cumsum() / df["n_tokens"].sum())
    return df
    
# 1. Duma i uprzedzenie (61 rozdziałów)
pride_txt = (Path(__file__).parent / "1342.txt").read_text(encoding="utf-8")
pride_df = score_book_paragraphs(model, pride_txt, tokenizer, lang="en")
pride_df.to_csv(Path(__file__).parent / "pride_paragraphs.csv", index=False)
print(
    f"Duma i uprzedzenie | Rozdziały: {pride_df['chapter'].nunique()} | "
    f"Akapity: {len(pride_df)} | Śr. długość: {pride_df['n_tokens'].mean():.1f} tok."
)

# 2. Lalka (38 rozdziałów: 19 w Tomie I + 19 w Tomie II)
lalka_txt = (Path(__file__).parent / "lalka.txt").read_text(encoding="utf-8")
lalka_df = score_book_paragraphs(model, lalka_txt, tokenizer, lang="pl")
lalka_df.to_csv(Path(__file__).parent / "lalka_paragraphs.csv", index=False)
print(
    f"Lalka | Rozdziały: {lalka_df['chapter'].nunique()} | "
    f"Akapity: {len(lalka_df)} | Śr. długość: {lalka_df['n_tokens'].mean():.1f} tok."
)