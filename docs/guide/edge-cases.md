# Edge cases

[Home](../../README.md) / Guide

What Madad does when things are not tidy. The rule: **never fail silently, never touch your files.**

## Folders

| Situation | What happens |
|---|---|
| No folders at all, one big pile | Sorted by content. On mixes of 2 to 8 courses about 83% of files were placed, 85% of those correctly. You place the rest |
| Semesters named any way | Read and kept with each course |
| Course above semester, or one zip per semester | Understood |
| Semesters not in any folder name | Type it once for all the courses |
| The same course in two semesters | Two courses, never joined by themselves |
| Two courses share a folder name | Kept apart unless you join them |
| Archives inside archives | Opened two levels deep. Suspiciously large ones are refused |
| Empty folders, system folders, `node_modules` | Skipped |

## Files

| Situation | What happens |
|---|---|
| Duplicates | Kept once and listed |
| Photos, bills, CVs, code, installers | Left out and listed; you can bring them back |
| Audio and video | Reported as unsupported |
| Scanned pages | Read with OCR, up to 40 such pages in a PDF |
| Old `.doc`, `.ppt`, `.xls` | Read directly, without Office |
| Damaged, locked or empty | Named, with the reason |
| Larger than 600 MB | Reported, not read |
| A file that exists only in the cloud | Not downloaded |
| Cover pages, copyright notices, running headers | Removed before Madad learns topics |

## Changes

| Situation | What happens |
|---|---|
| Edited | **Check for changes** offers the new version. Highlights follow the sentence if it is still there |
| Renamed or moved | Recognised by its contents |
| Deleted | Reported. Madad keeps what it read until you remove it |
| On a drive that is not plugged in | Said so, and still usable for studying |
| Removed, then found again | Left out until you press **Allow** |
| Two changes at once | The second waits: "Madad is still busy with the last change" |
| Madad is closed mid-change | Finished at the next start, from the last good state |

## Studying

| Situation | What happens |
|---|---|
| Question not covered | Refused |
| Question outside the course | Refused, for example "Who won the 2022 World Cup?" |
| Model unavailable | Exact sentences from your notes are shown instead |
| New question while one is running | The newest wins |
| Topic with no fair questions | Says so and suggests another |
| A bad question | **This question is bad** removes it for good |
| Exam time runs out | Ends; unanswered questions count as missed |
| Nothing studied yet | Says so, instead of showing a made-up number |
| Page text is scrambled by the PDF's fonts | The real page is shown instead |
| Page is gone but the highlight is kept | The highlight stays, without a link |

## The computer

| Situation | What happens |
|---|---|
| Slow graphics | Settings, The sky, **Light** |
| On battery | Background quiz making is held back |
| Reading new notes | Quiz making pauses so the reading is quicker |
| Madad opened twice | The running one is used |
| No internet | Nothing changes |
