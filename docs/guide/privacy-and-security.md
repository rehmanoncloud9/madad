# Privacy and security

[Home](../../README.md) / Guide

**In short:** your notes stay on your laptop. There is no account, no tracking and no cloud.

## What is kept, and where

| What | Where | Leaves the laptop? |
|---|---|---|
| Your files | Where you keep them; only read | No |
| Copies of files you drag in | Madad's data folder | No |
| Text, vectors and stars | Madad's data folder | No |
| Notes, cards, scores | `personal` in the data folder | Only if you press **Back up** and share it |

The installer contains the program and the models, never anybody's notes. The build stops if it finds any.

## How the offline claim was tested

`packaging/offline_test.py` runs the app with every outside connection blocked, and watches the connections of the app and its helpers. The last recorded run saw **no outside connection and no attempt** while searching, asking, quizzing, planning and sorting. In that run the refusal check was recorded as failed; on 11 December 2026 the same question was correctly refused in the running app, but the full offline run has not been repeated since.

## Protections

| Risk | What stops it |
|---|---|
| Another computer connecting | Listens on `127.0.0.1` only |
| Another website using Madad | `POST` needs a header that other sites cannot send; non-local hosts are refused |
| A note with hidden code | Text is only ever shown as text; a content policy blocks outside scripts |
| A note telling the model what to do | Passages are marked as data, and every sentence is checked against them |
| Macros in Office files | Opened as a copy with macros off |
| A zip that expands to fill the disk | Limits on size, count, depth and ratio |
| Another program using the model | It needs a key made fresh each time |
| A cloud-only file | Never downloaded; you are told |
| A damaged index | Checksums; a clear error instead of a crash |

## Your control

- Removing a course from Madad never deletes your files.
- Actions that are hard to take back ask first.
- Restoring a backup keeps what was there in a separate folder.
- Deleting `%LOCALAPPDATA%\Madad` removes everything Madad holds.

## Limits

- The installer is not signed, so Windows warns once.
- The data is not encrypted. Anyone who can use your Windows account can read it.
- The sentence checker is good, not perfect. In our test it let through 2 wrong sentences of 30. Press the link and look.
