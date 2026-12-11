# Architecture

[Home](../../README.md) / Guide

## The idea

Two halves and a thin face.

| Part | Language | Owns | Never does |
|---|---|---|---|
| **Engine** (`engine/`) | C++14 | Search structures, ranking, the index on disk | Reading documents, learning |
| **Brain** (`brain/`) | Python | Reading, sorting, vectors, tutoring, quizzes, memory | Building a search index |
| **Studio** (`web/`, `brain/studio.py`) | JavaScript, FastAPI | Showing and routing | Deciding anything |

The Engine and the Brain share no code. They meet in two places: versioned files on disk, each with a checksum, and JSON over standard input and output. Either half can be shown on its own.

```mermaid
flowchart TB
    subgraph Face["Studio: the window"]
        UI["web/*.js and three.js"]
    end
    subgraph Brain["Brain: Python"]
        API["studio.py<br/>shelf_api.py, extras.py"]
        IN["intake, parsers, terms,<br/>study_or_not, shelf, carry"]
        TU["judge, quizroom, problems,<br/>desk, path, memory, deck"]
        NN["nn.py<br/>MiniLM vectors"]
    end
    subgraph Engine["Engine: C++"]
        EX["madad_engine.exe<br/>BM25, KD-tree, LSH, HNSW, trie, graph"]
    end
    LM["llama-server<br/>Qwen2.5 1.5B"]
    D[("data folder")]
    UI <-->|"loopback HTTP"| API
    API --> IN & TU
    IN --> NN --> D
    TU <-->|"JSON, stdin and stdout"| EX
    TU <-->|"loopback, with a key"| LM
    D --> EX
```

## What happens when notes are added

```mermaid
sequenceDiagram
    actor S as Student
    participant W as Studio
    participant I as intake.py
    participant G as galaxy.py
    participant D as data folder
    S->>W: chooses folders
    W->>I: scan
    I->>I: walk, unzip, remove duplicates
    I->>I: read a sample, sort into courses and semesters
    I-->>S: proposal
    S->>W: confirms
    W->>I: build, one course at a time
    I->>I: read fully, clean, cut into passages of up to 300 tokens
    I->>D: passages, vectors, word list, registry
    W->>G: place each passage
    G->>D: stars and topics
    W-->>S: the sky
```

Reading the next course's files starts while the current one is being indexed, so reading and indexing overlap.

## What happens when a question is asked

1. **Spell out.** Abbreviations are expanded from the notes themselves.
2. **Route.** The question's vector is compared with every course, and the best three are searched.
3. **Search.** The Engine searches by meaning in each, then runs a hybrid search (words and meaning) in the winner.
4. **Refuse early.** If the best passage is below 0.30 similarity, stop.
5. **Write.** The model writes from the four best passages.
6. **Check.** Each sentence must pass a number check and a strict yes-or-no judgement, with at least 0.95 confidence, against the top three.
7. **Fall back.** If nothing passed but the page is close (0.50), show exact sentences picked by TextRank.

## Built from scratch, and not

| From scratch | Used as a library or pretrained |
|---|---|
| Hash table, linked lists, heap, sorting, trie, AVL, KD-tree, LSH, HNSW, graph search | Python, NumPy, FastAPI |
| BM25, hybrid ranking, index file format, JSON reader, CRC32 | pypdf, python-docx, python-pptx |
| Chunking, cleaning, evaluation metrics, k-means, PCA, TextRank | Tesseract and Windows OCR |
| Course sorter (softmax regression), study-or-not classifier | scikit-learn, for the topic classifier comparison |
| Old `.ppt` and `.doc` reading, ONNX file writing | MiniLM and ONNX Runtime |
| 44 problem generators, FSRS-4.5 scheduling (published weights) | Qwen2.5 1.5B and llama.cpp |
| Interface and star effects | three.js |

## Engine structures

| Structure | Used for | Cost |
|---|---|---|
| Hash table, separate chaining | Word index, duplicates | O(1) on average |
| Inverted index and BM25 | Word search | O(query words x postings) |
| KD-tree | Exact nearest vectors | O(log n) in few dimensions, worse in many |
| LSH, 8 tables of 12 bits | Approximate nearest vectors | O(tables x bucket) |
| HNSW | Approximate nearest vectors | About O(log n) |
| Trie | Autocomplete | O(prefix + suggestions) |
| AVL tree | Vocabulary comparison study | O(log n) |
| Binary heap | Top results, shortest paths | O(log n) |
| Concept graph | BFS, DFS, Dijkstra | O((V + E) log V) |

## The models

| Model | Job | Size | Trained by us? |
|---|---|---|---|
| all-MiniLM-L6-v2 | Text to a 384-number vector | 22.7 million weights | No |
| Qwen2.5 1.5B Instruct, 4-bit | Writing, judging, naming topics | 1.5 billion weights | No |
| Course sorter | Which course a file belongs to | Small | Yes, on each student's own notes |
| Study or not | Is this file study material | Small | Yes, on 128 examples we wrote |

The vector size is read from file headers and is never fixed in code.

## Memory

A topic's chance of being remembered after *t* days, with stability *S*:

$$R = \left(1 + \frac{19}{81}\cdot\frac{t}{S}\right)^{-0.5}$$

So recall is 90% when *t* equals *S*. Quiz answers and reviews update *S*. The plan picks, day by day, the reviews that raise recall on exam day most, assuming 8 minutes each and that each goes well. Stars dim by the same formula, on the graphics chip.

## Where the code is

| Area | Files |
|---|---|
| Read | `parsers` `legacy_office` `cleaning` `chunking` `ingest` |
| Sort | `intake` `terms` `study_or_not` `sorter` `organizer` |
| Look after | `shelf` `carry` `library` `shelf_api` |
| Understand | `nn` `onnx_graph` `features` `topics` `concepts` `galaxy` |
| Teach | `slm` `judge` `desk` `path` `slides` |
| Test | `quizroom` `cloze` `problems` `quizgen` `papers` |
| Remember | `fsrs` `memory` `deck` |
| Keep | `notebook` `extras` `ics` |
| Serve | `studio` `engine_client` `interface_files` |
| Measure | `evaluation` `metrics` `classification` `quiz_eval` `proof_train` `prove_memory` |

## Where the data is

Installed: `%LOCALAPPDATA%\Madad\data`. From source: `data/`.

| Item | Holds | Safe to delete? |
|---|---|---|
| `personal/` | Notes, cards, scores, plans | **No.** This is the student's work |
| `courses/`, `registry.json` | Passages, vectors, indexes | Yes, but notes must be read again |
| `intake_manifest/` | Which file is in which course | Needed to change courses |
| `galaxy/` | Star positions and topics | Yes, rebuilt |
| `quizbank/` | Checked questions | Yes, rebuilt |
| `intake/cache/` | Text already read | Yes, the next reading is slower |

## Choices we made

| We chose | Over | Because |
|---|---|---|
| A small local model, checked | A large cloud one | It must run offline, with no graphics card |
| The model as judge | Our trained checker | 58 of 60 against 47%, on hand-written sentences |
| Questions from notes or computed | Questions written by the model | Only 14 of 40 were good |
| Full-precision vectors | 8-bit vectors | 1.3 times faster, but 8% of nearest results changed |
| NumPy and ONNX | PyTorch in the installer | Hundreds of megabytes smaller |
