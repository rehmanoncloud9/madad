<div align="center">

<img src="docs/guide/images/logo.svg" alt="Madad logo: a four-pointed star on a dark rounded square" width="96" height="96">

# Madad

**Your whole degree, in one sky.**

A private study room for university students. Give it your messy folders; it sorts them into courses, teaches from them, quizzes you on them, and shows what you are about to forget. All on your own laptop, with the Wi-Fi off.

<a href="https://madad-edu.vercel.app"><img src="https://img.shields.io/badge/Website-madad--edu.vercel.app-FF4D94?style=for-the-badge&labelColor=0E0B22" alt="Website: madad-edu.vercel.app"></a>
<a href="https://youtu.be/sEZN0gHaYuI"><img src="https://img.shields.io/badge/Watch-5%20min%20demo-FF4D94?style=for-the-badge&logo=youtube&logoColor=white&labelColor=0E0B22" alt="Watch the 5 minute demo on YouTube"></a>
<br>
<img src="https://img.shields.io/badge/Works-offline-FFF7FA?style=flat-square&labelColor=0E0B22" alt="Works offline">
<img src="https://img.shields.io/badge/Windows-10%20%7C%2011-FFF7FA?style=flat-square&labelColor=0E0B22" alt="Windows 10 and 11">
<img src="https://img.shields.io/badge/Engine-C%2B%2B14-FFF7FA?style=flat-square&labelColor=0E0B22" alt="Engine in C++14">
<img src="https://img.shields.io/badge/Brain-Python-FFF7FA?style=flat-square&labelColor=0E0B22" alt="Brain in Python">
<img src="https://img.shields.io/badge/License-MIT-FFF7FA?style=flat-square&labelColor=0E0B22" alt="MIT license">

[Website](https://madad-edu.vercel.app) &nbsp; [Demo video](https://youtu.be/sEZN0gHaYuI) &nbsp; [Get started](docs/guide/getting-started.md) &nbsp; [Features](docs/guide/features.md) &nbsp; [Screens](docs/guide/screens.md) &nbsp; [User flows](docs/guide/user-flows.md) &nbsp; [How it works](docs/guide/architecture.md) &nbsp; [Results](docs/guide/results.md)

<img src="docs/guide/images/sky.jpg" alt="The Madad sky: eleven courses as coloured clusters of stars, grouped by semester" width="100%">

<sub>One real library: 11 courses, 496 files, 38,959 passages, 101 topics. Every star is one passage.</sub>

<table>
<tr>
<td align="center"><b>58 / 60</b><br><sub>sentences judged right<br>by the answer checker</sub></td>
<td align="center"><b>96%</b><br><sub>unseen files filed<br>to the right course</sub></td>
<td align="center"><b>2 ms</b><br><sub>keyword search over<br>10,000 passages</sub></td>
<td align="center"><b>0</b><br><sub>uploads, accounts<br>or subscriptions</sub></td>
</tr>
</table>

<sub>CS272 Artificial Intelligence, NUST SEECS · Dr. Sohail Iqbal · Abdul Rehman, Muhammad Kaleem Sajjad, Muhammad Affan</sub>

</div>

---

## Why it exists

A student has three semesters of slides in forty folders, an exam in two weeks, and slow internet. The usual tools each solve one piece, and most want the files uploaded first.

| The problem | What Madad does |
|---|---|
| "I can't find that lecture." | Reads any folder, zip or scan, and works out the course and the semester of each file |
| "I can't trust the AI." | Shows an answer sentence only when your own pages support it, with a link to the page. Otherwise it refuses |
| "I don't know where to start." | Puts a course in order, first lecture to last, and says what to do today |
| "I read it and forgot it." | Makes you recall before it shows you, then brings topics back before they fade |

## A look inside

| | |
|---|---|
| <img src="docs/guide/images/ask-answer.jpg" alt="An answer with its source page"> **Ask.** Each sentence links to the page that supports it. | <img src="docs/guide/images/ask-refuse.jpg" alt="Madad refusing a question"> **Refuse.** The notes don't cover it, so Madad won't guess. |
| <img src="docs/guide/images/path.jpg" alt="A course drawn as a path through the stars"> **Study.** A whole course in order, first lecture to last. | <img src="docs/guide/images/desk-missed.jpg" alt="What you remembered and what you left out"> **Recall.** Close the book, write, see what you missed. |
| <img src="docs/guide/images/quiz-answer.jpg" alt="A computed quiz question"> **Quiz.** From your notes, or computed exactly. | <img src="docs/guide/images/remember.jpg" alt="A memory forecast"> **Remember.** Drag to exam day and watch stars fade. |

## Get started

**To use it** (Windows 10 or 11, 64-bit, 8 GB memory, 3 GB disk):

1. Run `Madad_Setup_v3.exe`. No Python, no administrator password, no internet.
2. Press **Add my notes** and choose your folders.
3. Check the course names and press **Build my sky**.

The installer is 1.2 GB because the language model is inside it, so it is shared separately and is not in this repository. Full steps: [Getting started](docs/guide/getting-started.md).

**To run the code:**

```powershell
pip install -r requirements.txt
```

```powershell
engine\build.bat test
```

```powershell
python -m brain.studio
```

This opens `http://127.0.0.1:8765`. The tutor also needs the language model, which is not in the repository; see [Development](docs/guide/development.md).

## How it works

```mermaid
flowchart LR
    N["Your folders<br/>PDF, slides, Word,<br/>scans, zips"] --> I
    subgraph B["Brain, Python"]
      I["Read and sort<br/>into courses"] --> E["Passages and<br/>meaning vectors"]
      T["Tutor and<br/>sentence checker"]
      M["Quiz, memory,<br/>study path"]
    end
    subgraph C["Engine, C++"]
      S["Search index<br/>built from scratch"]
    end
    E -->|versioned files| S
    S -->|JSON| T
    S --> M
    T --> W["Madad Studio<br/>3D interface"]
    M --> W
```

Two halves that never share code. The **Engine** owns search: hash table, inverted index, BM25, KD-tree, LSH, HNSW, trie, AVL tree, heaps and graph, all written from scratch in C++14. The **Brain** owns reading, learning and teaching. They talk only through versioned files and JSON. More in [Architecture](docs/guide/architecture.md).

## What we measured

| Claim | Result | Read it carefully |
|---|---|---|
| Finds courses in ordinary folders | 16 of 16 | 6 of them were never used for tuning |
| Eight messy semesters | 218 of 219 files right | Improved while looking at this test |
| Sentence checker | 58 of 60 judged correctly | Small set, written by us |
| Keyword search at 10,000 passages | 2 ms, 1,102 times faster than a scan | Median |
| Automated tests | 623 Python tests; 11,237 engine checks | Last full Python run: 11 December 2026 |

**And what did not work:** our first trained checker scored 47% on hand-written sentences, so we replaced it. The model's own quiz questions were good 14 times in 40, so it no longer writes them. Our review planner did not beat SM-2. Retrieval recall@5 is 0.48, below our 0.80 target. Nobody has yet measured whether Madad improves marks. All of it is in [Results](docs/guide/results.md).

## Data

- **Source:** Abdul Rehman's own course notes from three semesters at NUST: 16 courses, 5,016 files (PDFs, slides, Word files and scans). They are private and not redistributed. The repository shares code and results, not notes.
- **Size after processing:** 39,580 searchable passages.
- **Preprocessing:** text is extracted from PDF, PPTX and DOCX files, scans go through Tesseract OCR, the text is cleaned and split into passages, and each passage becomes 384 numbers (MiniLM embedding).
- **Test sets, written by us:** 60 hand-written sentences, half of them false, for the checker. 23 questions for search. 54 held-out files with no text in common with training, for the course sorter. These are small, and the [results page](docs/guide/results.md) says what they do not prove.

## Team

| Member | Reg. no. | Contribution |
|---|---|---|
| Abdul Rehman | 576841 | Architecture, search engine, answer checking |
| Muhammad Kaleem Sajjad | 544147 | Learner model, statistics |
| Muhammad Affan | 577327 | Quizzes, interface, test data |

Every member worked through the whole system and can explain it end to end.

## Documentation

| Read this | To learn |
|---|---|
| [Getting started](docs/guide/getting-started.md) | Install, add notes, first day, troubleshooting |
| [Features](docs/guide/features.md) | Everything Madad does, and how each part behaves |
| [Screens](docs/guide/screens.md) | Every screen, with pictures, buttons and states |
| [User flows](docs/guide/user-flows.md) | Each journey, step by step, as diagrams |
| [Edge cases](docs/guide/edge-cases.md) | Odd folders, broken files, interruptions |
| [Architecture](docs/guide/architecture.md) | The parts, the data and the models |
| [API](docs/guide/api.md) | Every local route |
| [Privacy and security](docs/guide/privacy-and-security.md) | What is kept, where, and what is blocked |
| [Results](docs/guide/results.md) | Every number, and its limits |
| [Development](docs/guide/development.md) | Build, test, package, layout |
| [Changelog](docs/guide/changelog.md) | What changed in each version |

## Limits

- One loose pile of files with no folders is only partly sorted; you place the rest.
- Thick textbooks and scans make the first reading slow. Later readings take only what changed.
- Madad does not mark written answers. It shows the page and you mark yourself.
- Real slide pictures need Microsoft Office. Without it, you see the text.
- Windows only. No phone, no cloud, no handwriting.

## Credits

Qwen2.5 1.5B (Alibaba) and MiniLM are pretrained; we run and check them. Also llama.cpp, ONNX Runtime, three.js, FastAPI, pypdf and Tesseract. Licences: [NOTICES.txt](packaging/NOTICES.txt). Madad's own licence: [LICENSE](LICENSE).
