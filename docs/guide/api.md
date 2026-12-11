# Local API

[Home](../../README.md) / Guide

Studio answers only on `127.0.0.1` (port 8765 by default). It is for the app's own pages, so it may change between versions.

**Rules**

- A request whose `Host` is not local gets `403`.
- A `POST` needs the header `X-Madad: 1`, otherwise `403`.
- Errors are JSON: `{"error": "a sentence"}`.
- A *star* is a passage number and a *topic* is a topic number. Both can change when notes change.

## Library

| Route | Does |
|---|---|
| `GET /api/hello` | Says the app is Madad |
| `GET /api/state` | Courses, topics, semesters, what is ready |
| `GET /api/stars` | Every star, 14 bytes each: three `float32`, one `uint16` topic |
| `GET /api/star/{star}` | One passage and where it is from |
| `GET /api/topic/{topic}` | A topic sheet |
| `POST /api/topic/{topic}` | Rename: `{"name"}` |
| `POST /api/open` | Open the original file: `{"star"}` |

## Adding and arranging notes

| Route | Does |
|---|---|
| `GET /api/library` | The current job and its result |
| `POST /api/library/pick` | Opens the Windows folder or file chooser |
| `POST /api/library/drop` | Receives one dropped file |
| `POST /api/library/scan` | Looks through folders and proposes courses |
| `POST /api/library/build` | Builds the confirmed courses |
| `POST /api/library/add` | Adds files to one course |
| `GET /api/library/check` | New, changed, missing, moved, not connected |
| `POST /api/library/refresh` | Reads edited files again |
| `POST /api/library/find` | Looks for missing files in a folder |
| `POST /api/library/cancel`, `/reset` | Stops, or clears, the job |
| `GET /api/shelf`, `/api/shelf/{id}` | All courses, or one with its files |
| `POST /api/shelf/{action}` | At once: `hide` `show` `rename` `term` `now` `arrange` `forgive`. As a job: `remove` `move` `join` `delete` |

One job runs at a time. The page polls `/api/library`.

## Asking

| Route | Does |
|---|---|
| `GET /api/search?q=&course=` | Passages by words and meaning |
| `POST /api/ask` | An answer, as a stream |
| `GET /api/suggestions` | Questions to try |

`POST /api/ask` takes `{"q", "style", "course", "before"}`. `style` is `explain`, `simple` or `hint`. `course` is a course id, `term:Semester 3`, or empty. It replies with one JSON object per line:

| `type` | Carries |
|---|---|
| `sources` | The passages found and the best score |
| `claim` | A supported sentence and its passage |
| `held` | A sentence that failed, and why |
| `hint` | A hint |
| `refuse` | Why Madad will not answer |
| `done` | How many were shown and held |
| `error` | What went wrong |

## Studying

| Route | Does |
|---|---|
| `GET /api/today` | What to do today |
| `GET /api/desk/{topic}`, `/api/stop/{ref}` | A session on a topic, or a stop of a path |
| `GET /api/path?course=&topics=` | The order of a course |
| `GET /api/page/{star}` | One page with its highlights |
| `GET /api/file/{star}` | The PDF or picture |
| `GET /api/pages/{star}` | Real slides, if Office is installed |
| `GET /api/reader/{star}` | A whole file to read |
| `POST /api/desk/{action}` | `settings` `note` `mark` `card` `read` `recall` `finish` `follow` `skip` `earlier` |

## Quizzes, cards and memory

| Route | Does |
|---|---|
| `GET /api/quiz?course=&n=&topics=&mistakes=&stop=` | Questions, without answers |
| `POST /api/quiz/answer` | Marks one: `{"id", "answer"}` |
| `GET /api/progress?course=` | Scores by topic |
| `GET /api/deck`, `/api/cards` | Today's cards, or all of them |
| `GET /api/due` | Topics to review |
| `POST /api/review` | Grades a topic, 1 to 4 |
| `GET /api/memory?demo=` | Memory of every topic |
| `GET /api/plan?days=&minutes=&course=&demo=` | A revision plan and forecast |

## Notebook

| Route | Does |
|---|---|
| `GET /api/notebook`, `/overview`, `/deadlines`, `/files`, `/papers`, `/paper/{id}` | Read the notebook |
| `GET /api/revise?course=&topics=` | A revision sheet |
| `GET /api/notebook.md`, `/notebook.docx`, `/flashcards.txt`, `/calendar.ics`, `/backup.zip` | Downloads |
| `POST /api/restore` | Restores a backup, up to 60 MB |
| `POST /api/do/{action}` | `note` `unmark` `answer` `drop-answer` `deadline` `deadline-done` `deadline-drop` `card-new` `card-edit` `card-drop` `card-back` `card-grade` `card-undo` `paper` `paper-save` `paper-finish` `paper-drop` `answer-key` `flag` `explain` |

## Tidying

| Route | Does |
|---|---|
| `POST /api/organize/plan` | Sorts a folder, changes nothing |
| `POST /api/organize/apply` | Copies the files |
| `POST /api/organize/undo` | Removes those copies |

## Engine

One JSON request per line on standard input, one reply per line:

```json
{"mode": "hybrid", "course": "DBS", "k": 5, "query_text": "third normal form", "query_embedding": [0.01, "..."]}
```

`mode` is `keyword`, `semantic` or `hybrid` (and others for autocomplete and the graph). The Engine never makes vectors, so the caller sends `query_embedding` for the last two.
