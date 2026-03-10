import spacy
import re
import json
import os

# FIX 2: Added "parser" to disabled list
nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "textcat", "parser"])
nlp.add_pipe("sentencizer")

MONEY_REGEX = re.compile(r'\$[\d,]+(?:\.\d{2})?|\d+\s*(?:million|billion)\s*dollars', re.IGNORECASE)
JURISDICTION_REGEX = re.compile(r'(?:State of\s+)?(?:Delaware|New York|California|Texas)')
DATE_REGEX = re.compile(r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}')

def clean_sec_filing(text):
    # Remove entire lines that are HTML/CSS (catch style attributes)
    text = re.sub(r'<[^>]+>', ' ', text)  # Remove char limit — catch long style tags
    
    # Remove leftover HTML artifacts after tag removal
    text = re.sub(r'style=\\?"[^"]*\\?"', ' ', text)
    text = re.sub(r'(?:align|margin|padding|font|border|width|height)\s*[:=]\s*\S+', ' ', text)
    
    text = re.sub(r'[A-Za-z0-9+/]{40,}={0,2}', ' ', text)
    text = re.sub(r'<SEC-HEADER>.*?</SEC-HEADER>', ' ', text, flags=re.DOTALL)
    text = re.sub(r'<IMS-HEADER>.*?</IMS-HEADER>', ' ', text, flags=re.DOTALL)
    
    lines = text.split('\n')
    clean_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # NEW: Skip lines that still contain HTML/CSS residue
        if re.search(r'style=|margin|padding|align=|font-|<[a-zA-Z]', line):
            continue
            
        alpha = sum(1 for c in line if c.isalpha())
        if len(line) > 0 and (alpha / len(line)) > 0.60 and ' ' in line:
            clean_lines.append(line)
    
    return '\n'.join(clean_lines)


def is_clean_text(text):
    if len(text) < 10:
        return False
    valid_chars = len(re.findall(r'[a-zA-Z0-9\s.,$\-()"\'/%;:]', text))
    return (valid_chars / len(text)) > 0.80

def extract_heuristic_entities(text):
    entities = []
    for match in MONEY_REGEX.finditer(text):
        entities.append((match.start(), match.end(), "LIABILITY_CAP"))
    for match in JURISDICTION_REGEX.finditer(text):
        entities.append((match.start(), match.end(), "JURISDICTION"))
    for match in DATE_REGEX.finditer(text):
        entities.append((match.start(), match.end(), "DATE"))
    return sorted(entities, key=lambda x: x[0])

# FIX 1: Accept a spaCy Span directly instead of raw text
# No more nlp.make_doc() call — tokens already exist on the span
def align_bio_tags(sent_span, entities):
    tokens = [token.text for token in sent_span]
    tags = ["O"] * len(tokens)
    
    for start_char, end_char, label in entities:
        # FIX 1: Use sent_span.char_span() directly — no re-tokenization
        span = sent_span.char_span(start_char, end_char, alignment_mode="expand")
        if span is None:
            continue
        for i, token in enumerate(span):
            idx = token.i - sent_span.start
            if 0 <= idx < len(tags):  # bounds check
                tags[idx] = f"B-{label}" if i == 0 else f"I-{label}"
                
    return tokens, tags

def process_corpus(output_file="bio_training_data.json"):
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(current_script_dir, "..", "data_collection", "sec_data")
    input_dir = os.path.normpath(input_dir)
    
    if not os.path.exists(input_dir):
        print(f"Directory {input_dir} not found.")
        return

    print("Processing SEC contracts with strict noise filtering...")
    total = 0

    # FIX 3: Stream to disk instead of accumulating in RAM
    with open(output_file, "w", encoding="utf-8") as out:
        out.write("[\n")
        first_entry = True

        for filename in os.listdir(input_dir):
            if not filename.endswith(".txt"):
                continue
            print(f"  → {filename}")
            filepath = os.path.join(input_dir, filename)
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            content = clean_sec_filing(content)  
            paragraphs = [p.strip() for p in content.split('\n') if is_clean_text(p.strip())]
            
            for doc in nlp.pipe(paragraphs, batch_size=500):
                for sent in doc.sents:
                    sent_text = sent.text.strip()
                    if len(sent_text) < 10:
                        continue
                    entities = extract_heuristic_entities(sent_text)
                    if not entities:
                        continue
                    # FIX 1: Pass the span directly, not sent.text
                    tokens, tags = align_bio_tags(sent, entities)
                    entry = json.dumps({"tokens": tokens, "ner_tags": tags})
                    if not first_entry:
                        out.write(",\n")
                    out.write(entry)
                    first_entry = False
                    total += 1

        out.write("\n]")

    print(f"Complete. Generated {total} clean training sequences.")

if __name__ == "__main__":
    process_corpus()