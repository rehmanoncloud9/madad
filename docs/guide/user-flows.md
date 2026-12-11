# User flows

[Home](../../README.md) / Guide

How a student moves through Madad. Names in **bold** are the words on the buttons.

| Flow | Starts from |
|---|---|
| [1. First time](#1-first-time) | Opening screen |
| [2. Study session](#2-study-session) | Study |
| [3. A course, start to end](#3-a-course-start-to-end) | Study, or a course |
| [4. Ask a question](#4-ask-a-question) | Ask |
| [5. Take a quiz](#5-take-a-quiz) | Quiz |
| [6. Prepare for an exam](#6-prepare-for-an-exam) | Remember |
| [7. Review cards](#7-review-cards) | Notebook |
| [8. Sit a past paper](#8-sit-a-past-paper) | Notebook |
| [9. Add a new lecture](#9-add-a-new-lecture) | Anywhere |
| [10. Fix a mix-up](#10-fix-a-mix-up) | My courses |
| [11. Tidy a messy folder](#11-tidy-a-messy-folder) | My courses |
| [12. Move to a new laptop](#12-move-to-a-new-laptop) | Settings |

## Map of the app

```mermaid
flowchart TD
    O[Opening] --> S[Sky]
    S --- D[[Dock]]
    D --> ST[Study] & A[Ask] & Q[Quiz] & R[Remember] & N[Notebook]
    S --- H[[Top bar]]
    H --> F[Search, Ctrl K] & L[My courses] & G[Settings]
    S --> C[Course] --> T[Topic] --> P[Passage]
    ST --> DK[Desk]
    C --> DK
    T --> DK
    P --> DK
    N --> N1[Notes] & N2[Cards] & N3[Files] & N4[Past papers] & N5[Revision sheet] & N6[Progress]
    L --> L1[One course] & L2[Add notes] & L3[Tidy a folder]
    G --> G1[How Madad works]
```

**Going back** works the same everywhere: the button that opened it, the X, `Esc`, or the mouse's back button. A press on the empty sky closes a side panel, except during a quiz or while tidying.

## 1. First time

**Goal:** from a messy folder to a working library.

```mermaid
flowchart TD
    A[Open Madad] --> B[Add my notes]
    B --> C[Choose a folder, or drag files in]
    C --> D[Madad reads and sorts]
    D --> E{Anything found?}
    E -- No --> E1[Says what it can read] --> C
    E -- Yes --> F[Check courses and semesters]
    F --> G{Files it could not place?}
    G -- Yes --> H[Choose a course, or leave out] --> I
    G -- No --> I[Build my sky]
    I --> J[First course ready]
    J --> K[Start with what is ready] --> L[Sky]
    J --> M[Wait for the rest] --> L
```

**Ends well:** the student sees their own courses in the sky.
**If it stops:** finished files are kept and the next try is faster.

## 2. Study session

**Goal:** learn one topic properly, in about 25 minutes.

```mermaid
flowchart LR
    A[Study] --> B["Start, the first task"]
    B --> C[Warm up<br/>write a guess]
    C --> D[Read<br/>chosen pages]
    D --> E[Recall<br/>book closed]
    E --> F{Missed ideas?}
    F -- Yes --> G[Teach it back] --> H
    F -- No --> H[Check<br/>five questions]
    H --> I[Well studied<br/>comes back in N days]
    I --> J[See it in your sky]
```

- Any step can be opened out of order.
- The clock pauses by itself after three still minutes, or when the window is hidden.
- Leaving early saves the minutes if there was at least one.

## 3. A course, start to end

```mermaid
flowchart TD
    A[Open a course] --> B[Study from the start]
    B --> C[Path drawn through the stars]
    C --> D{Order looks right?}
    D -- No --> E[Change the order:<br/>Skip, Earlier] --> C
    D -- Yes --> F[Start]
    F --> G[Desk, for this stop] --> H{More stops?}
    H -- Yes --> C
    H -- No --> I[You have reached the end]
```

With an exam date set, the path also says how many stops a day are needed.

## 4. Ask a question

```mermaid
flowchart TD
    A[Type a question] --> B[Find the closest passages]
    B --> C{Close enough?}
    C -- No --> R["Your notes don't cover this,<br/>so Madad won't guess"]
    C -- Yes --> D[The model writes, one sentence at a time]
    D --> E{Numbers in the notes,<br/>and judge agrees?}
    E -- Yes --> F[Show it, with its page]
    E -- No --> G[Hold it back, and say so]
    F --> H{Any sentence shown?}
    G --> H
    H -- Yes --> I[Save, copy, make a card,<br/>Why?, An example]
    H -- No, but the page is close --> J[Show exact sentences from the notes]
    H -- No --> R
```

A new question stops the old one. **Stop** ends it at any time.

## 5. Take a quiz

```mermaid
flowchart TD
    A[Quiz] --> B[Choose a course]
    B --> C{Tick topics?}
    C -- Yes --> D[Start those topics]
    C -- No --> E[Start with the weakest]
    D & E --> F[Question]
    F --> G{Right?}
    G -- Yes --> H[Next]
    G -- No --> I[See the answer and the page] --> H
    H --> J{More?}
    J -- Yes --> F
    J -- No --> K[Result by topic]
    K --> L[Practise the weak ones] --> F
    K --> M[Done]
```

In **Exam**, feedback waits until the end and unanswered questions count as missed when time runs out.

## 6. Prepare for an exam

```mermaid
flowchart LR
    A[Remember] --> B[Choose course, days, minutes]
    B --> C[Drag the slider<br/>to exam day]
    C --> D[Make my plan]
    D --> E[Compare with nothing,<br/>in order, cramming]
    E --> F[Start today] --> G[Review cards]
```

## 7. Review cards

```mermaid
flowchart LR
    A[Notebook, Cards] --> B[Review now]
    B --> C[Say the answer] --> D[Turn the card]
    D --> E{Grade it}
    E -- Forgot --> F[Comes again today]
    E -- Hard, Good, Easy --> G[Comes back later]
    F & G --> H[Next card]
```

## 8. Sit a past paper

```mermaid
flowchart LR
    A[Notebook, Past papers] --> B[Choose a file or paste one]
    B --> C[Madad finds the questions]
    C --> D[Write answers] --> E[Show the page] --> F[Mark yourself]
    F --> G[Finish] --> H[Topics to study next]
```

Answers save as you type, so a paper can be finished later.

## 9. Add a new lecture

```mermaid
flowchart TD
    A[Drop a file on Madad] --> B{A course is open?}
    B -- Yes --> C[Add to that course]
    B -- No --> D[Madad suggests a course] --> E[Confirm] --> C
    C --> F[Keep studying while it works]
    F --> G[Show] --> H[New stars fall into the sky]
```

Dropped files are copied. A file that is already there is not added twice.

## 10. Fix a mix-up

| Problem | Steps |
|---|---|
| File in the wrong course | My courses, course, tick the file, **Move to** |
| Two courses that are one | My courses, course, **Change this course**, **Join with** |
| Wrong semester | My courses, course, **Change this course**, **Semester** |
| A file removed by accident | My courses, **Allow**, then add it again |
| A folder was moved | **Check for changes**, **Find their folder** |
| Wrong topic name | Open the topic, click its name |

## 11. Tidy a messy folder

```mermaid
flowchart LR
    A[Tidy a messy folder] --> B[Choose a folder]
    B --> C[Madad sorts, showing how sure it is]
    C --> D[Copy into folders] --> E[Undo, if you like]
```

## 12. Move to a new laptop

1. Old laptop: Settings, **Back up**.
2. New laptop: install Madad and add the same notes.
3. Settings, **Restore**, and choose the file. What was there is kept in a separate folder.
