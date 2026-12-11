"""Is this file something to study, or the rest of a student's life?

A folder of notes also holds novels, recipes, guest lists and licences. A small
logistic regression, written from scratch, learns the difference from the
example passages below (written for Madad, about 130 of them), over the same
meaning vectors the search uses. Where the file lies and how it is written
then push the answer either way. It is deliberately slow to leave a file out,
and the student is always shown what was left out.
"""

from __future__ import annotations

import re

import numpy as np

STUDY = """
Lecture 4: in this lecture we define the derivative of a function and prove the chain rule.
Definition. A vector space is a set closed under addition and scalar multiplication. Theorem and proof.
Find the eigenvalues and eigenvectors of the given matrix. Show all your working. [10 marks]
Evaluate the following integrals using substitution and integration by parts.
A random variable X is normally distributed with mean mu and variance sigma squared. Find the probability.
Newton's second law states that force equals mass times acceleration. Solve for the acceleration of the block.
The electric field of a point charge is inversely proportional to the square of the distance.
Balance the chemical equation and calculate the number of moles of the product.
Organic reactions: nucleophilic substitution proceeds through a carbocation intermediate.
The cell membrane is a phospholipid bilayer. Mitochondria produce ATP by oxidative phosphorylation.
The left ventricle pumps oxygenated blood into the aorta. Label the diagram of the heart.
Drugs of this class inhibit the enzyme and lower blood pressure. Side effects and contraindications.
An algorithm is a finite sequence of steps. Its time complexity is expressed in big O notation.
Write a C++ program that reads an array and sorts it using bubble sort. Submit the code and output.
A class encapsulates data and methods. Inheritance allows a derived class to reuse the base class.
The primary key uniquely identifies each row of a table. Normalise the relation to third normal form.
A process is a program in execution. Explain deadlock and the conditions necessary for it.
The transport layer provides end to end communication. Compare TCP with UDP.
Simplify the Boolean expression using a Karnaugh map and draw the logic circuit.
Kirchhoff's voltage law: the sum of the voltages around a closed loop is zero.
Supervised learning fits a model to labelled data. Discuss overfitting and cross validation.
Symmetric encryption uses one key for both encryption and decryption. Explain the CIA triad.
Demand curve slopes downward. Elasticity measures how quantity demanded responds to price.
Debit what comes in and credit what goes out. Prepare the trial balance and the income statement.
The marketing mix consists of product, price, place and promotion. Discuss with examples.
Maslow's hierarchy of needs is a theory of motivation in organisational behaviour.
Offer, acceptance and consideration are the essential elements of a valid contract. Discuss the case.
The constitution of 1973 provides for a parliamentary form of government. Discuss its salient features.
The Two Nation Theory and the Lahore Resolution of 1940 in the Pakistan Movement.
The five pillars of Islam. Explain the importance of Tawheed and Salah with references from the Quran.
The Treaty of Hudaibiya and its significance. The life of the Holy Prophet in Madinah.
Parts of speech: a noun names a person or thing. Correct the errors in the following sentences.
Write an essay with an introduction, a thesis statement, body paragraphs and a conclusion.
Paragraph writing, comprehension and precis. Read the passage and answer the questions that follow.
Critical analysis of the poem: theme, imagery and tone. The narrator of the play is unreliable.
Classical conditioning was described by Pavlov. Compare it with operant conditioning.
Social stratification and class: functionalist and Marxist perspectives in sociology.
Plate tectonics explains the formation of mountains. Describe the rock cycle.
Stress is force per unit area and strain is the deformation. Draw the bending moment diagram.
The first law of thermodynamics is the conservation of energy. Derive the efficiency of the Carnot cycle.
The factors of production are land, labour, capital and enterprise.
Photosynthesis takes place in the chloroplast. Write the overall equation.
A proposition is a statement that is true or false. Construct the truth table. Prove by induction.
Sampling, hypotheses and research methodology. Write a literature review and cite your sources.
Assignment 2. Due date Monday. Total marks 20. Answer all questions. Plagiarism will get zero.
Quiz 3, time allowed 15 minutes. Choose the correct option. Name and registration number.
Course outline: learning outcomes, weekly plan, grading policy, recommended textbook, office hours.
Midterm examination, spring semester. Attempt any four questions. All questions carry equal marks.
Lab manual. Objective of the lab, theory, procedure, tasks and the rubric for evaluation.
Chapter summary, key terms and review questions at the end of the chapter. Exercises 1 to 20.
Learning outcomes: after this lecture students will be able to explain and apply the concept.
Figure 3.2 shows the architecture of the system. Table 2 compares the two methods.
Project proposal: problem statement, objectives, literature review, methodology and timeline.
The scheduler selects a process from the ready queue. Round robin uses a time quantum.
A graph consists of vertices and edges. Breadth first search visits nodes level by level.
Let f be continuous on a closed interval. Then f attains its maximum. Example and solution.
The history of computers: first generation machines used vacuum tubes. Input, output and storage devices.
Microeconomics, macroeconomics, GDP, inflation and fiscal policy: lecture notes.
Nursing care plan: assessment, diagnosis, intervention and evaluation for the patient.
Design of reinforced concrete beams. Compute the area of steel required.
The French Revolution of 1789: causes, course and consequences.
Communication skills: the seven Cs, barriers to communication, presentation and interview skills.
Software development life cycle, requirements engineering, use case diagrams and testing.
Financial ratios: current ratio, return on equity. Calculate the net present value of the project.
""".strip().split("\n")

OTHER = """
He closed the door behind him and did not look back. She was already crying when the train left.
Once upon a time a girl lived alone in the forest. The old man smiled and took her hand.
'You should not have come,' said the stranger, and the candle went out. Chapter two.
The detective lit a cigarette and stared at the body. Somebody in this house was lying.
I love you more every day, my darling, and I miss your smile when you are far away.
Yeah baby come on, dance with me tonight, oh oh oh, I can't live without you. Chorus. Verse two.
Ingredients: flour, sugar, butter, two eggs. Mix well and bake in the oven for thirty minutes.
Heat the oil, add onion and garlic, add the meat and spices, simmer, garnish and serve with rice.
Chicken karahi, daal, pulao and kheer: recipes for dinner.
Workout plan: squats, push ups, three sets of twelve. Protein, calories and weight loss diet.
Press X to jump and hold the trigger to shoot. Defeat the boss to unlock the next level.
Game walkthrough, cheats, weapons, quests, loot and best character build.
Installation instructions: run setup.exe, click next, accept the licence, restart your computer.
Permission is hereby granted, free of charge, to any person obtaining a copy of this software.
THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND. Redistributions must retain the copyright notice.
Licensor, contributor, derivative works, grant of patent licence, terms and conditions of use.
Release notes, version 2.1: fixed a crash, added dark mode. npm install, pip install, build from source.
Privacy policy: we collect your data and use cookies. By using this service you agree to the terms.
User manual: plug in the adapter, press the power button, do not expose to water. Warranty one year.
Reset your wifi password. Insert the battery. Troubleshooting and customer support number.
Shopping list: milk, eggs, bread, soap, tomatoes, rice, toothpaste.
Guest list for the wedding. Call the caterer and the photographer. Mehndi, barat and walima dates.
Happy birthday! We would love for you to join us at the party on Saturday evening.
Trip itinerary: flight, hotel booking, check in, places to visit, what to pack.
Your booking is confirmed. Passenger name, seat number, departure time, e-ticket.
Dear diary, today I felt so sad and alone. I do not know what I want.
Things to do: pay the bills, call mom, clean the room, buy a gift.
Monthly budget: rent, groceries, electricity bill, petrol, savings.
Invoice number, amount due, payment received, bank transfer, thank you for your order.
Account statement: opening balance, withdrawal, deposit, closing balance.
Minutes of the meeting: client feedback, sales target, action items, next meeting on Thursday.
Dear Sir, with reference to your email, please find attached the quotation for your approval.
We are pleased to offer you the position. Your salary and joining date are given below.
Company policy on leave, attendance and travel reimbursement for employees.
Quarterly sales report: revenue grew this quarter, customers, leads, campaign budget.
I am writing to apply for the job. Work experience, references, hobbies, date of birth, phone number.
Application form: father's name, CNIC, postal address, signature of the applicant, attach photographs.
Admission notice, hostel rules, fee structure, last date to apply, scholarship form.
For sale: used car, white, second owner, price negotiable, contact on WhatsApp.
Flat for rent, two bedrooms, near the market, advance and monthly rent.
Breaking news: the minister said on Tuesday that prices would rise. Police arrested two men.
The team won the match by six wickets. He scored a century. Tournament squad and fixtures.
Top ten movies to watch this weekend. Season two, episode five, subtitles.
00:01:22 --> 00:01:25 What are you doing here? - Nothing. Let's go!
Yaar kal kahan ho, milte hain, acha theek hai, bhai jaldi ao, hahaha.
[12:30 pm] Ali: where are you? [12:31 pm] Sara: coming in five minutes lol
Horoscope: this week brings luck in love. Lucky number seven.
Daily prayers, dua for protection, wazifa for success, amulets and blessings.
Skin care tips, home remedies for hair fall, glowing face mask.
Believe in yourself. Ten habits of successful people. How to make money online fast.
Bitcoin price prediction, trading signals, buy now, profit guaranteed.
How to flash the custom ROM, root your phone and unlock the bootloader.
Cricket fixtures, player names, entry fee, ground booking and umpire.
Pet care: feeding your cat, vaccination, litter and grooming.
Gardening: plant the seeds in spring, water twice a week, use compost.
Car maintenance: oil change every five thousand kilometres, tyre pressure.
Property transfer deed, stamp paper, witness signature, power of attorney.
Prescription: take one tablet twice a day after meals. Doctor appointment, lab test report of patient name.
Electricity bill, units consumed, due date, reference number, meter reading.
Copyright 2023. All rights reserved. This is a work of fiction. Any resemblance to persons is coincidental.
Love letters, poetry and shayari: your eyes, the moon, the night and my broken heart.
Order summary: size medium, colour black, shipping address, delivery charges, cash on delivery.
Photo album, selfie, holiday pictures, screenshot of chat.
Follow me on Instagram, subscribe to my channel, like and share the video.
""".strip().split("\n")

_TEACH = re.compile(
    r"\b(lecture|lectures|quiz|assignment|midterm|mid[- ]term|sessional|semester|syllabus|course (?:outline|code|title|instructor)|"
    r"learning outcomes?|clo\W?\d|total marks|marks|instructor|credit hours?|definition|theorem|lemma|exercise|"
    r"chapter|example \d|figure \d|table \d|equation|objectives?|reg(?:istration)? no|roll no|department of|university|"
    r"lab (?:manual|report|task|\d)|rubric|textbook|references|summary|question \d|q\.?\s?\d|solution)\b", re.I)
_STUDY_NAME = re.compile(
    r"(?<![a-z])(lec|lect|lecture|lab|quiz|assignment|assign|hw|homework|midterm|mid|final|sessional|chapter|ch|unit|"
    r"week|tutorial|notes|slides|syllabus|outline|past ?paper|solution|exam|worksheet|handout|ohts?)(?![a-z])", re.I)
OTHER_PLACE = re.compile(
    r"^(novels?|fiction|stories|story ?books?|movies?|songs?|music|lyrics|games?|gaming|recipes?|wedding|shaadi|"
    r"invoices?|bills?|receipts?|taxes|bank|insurance|job ?applications?|jobs|office|work|client s?|clients|cvs?|resumes?|"
    r"wallpapers?|memes?|wedding pics|family|vacation|trips?|travel|tickets?|screenshots?|camera( roll)?|dcim|saved pictures|"
    r"whatsapp( images| animated gifs| stickers| profile photos)?|instagram|facebook|snapchat|subtitles|personal|private|"
    r"medical|prescriptions|property|legal docs|forms|certificates|visa|passport|my stuff|random|drivers?|setups?|softwares?|"
    r"installers?|apps|cracks?|mods?|roms?)$", re.I)

_FIT: dict = {}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train(X: np.ndarray, y: np.ndarray, steps: int = 600, lr: float = 0.5, l2: float = 4e-3) -> np.ndarray:
    """Plain gradient descent on the logistic loss."""
    X1 = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X1.shape[1])
    weight = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    for _ in range(steps):
        g = X1.T @ ((_sigmoid(X1 @ w) - y) * weight)
        g[:-1] += l2 * w[:-1]
        w -= lr * 20 * g / 4
    return w


def held_out(X: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    """Accuracy on examples the weights did not see."""
    fold = np.arange(len(y)) % folds
    right = 0
    for k in range(folds):
        w = train(X[fold != k], y[fold != k])
        right += int((((X[fold == k] @ w[:-1] + w[-1]) > 0) == (y[fold == k] == 1)).sum())
    return right / len(y)


def weights(embedder) -> "np.ndarray | None":
    """None when this embedder's vectors cannot tell the two apart; then only
    names and wording count."""
    name = str(getattr(embedder, "model_name", id(embedder)))
    if name not in _FIT:
        X = np.asarray(embedder.embed(STUDY + OTHER), dtype=np.float64)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        y = np.array([1.0] * len(STUDY) + [0.0] * len(OTHER))
        _FIT[name] = train(X, y) if held_out(X, y) >= 0.85 else None
    return _FIT[name]


def read(w: "np.ndarray | None", E: "np.ndarray | None", text: str, name: str, folders) -> float:
    """How much one file looks like study material: above 0 yes, below 0 no."""
    if w is None or E is None or not len(E):
        z = 0.0
    else:
        X = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        z = float(np.median(X @ w[:-1] + w[-1]))
    words = max(40, len(text.split()))
    said = len({m.group(0).lower() for m in _TEACH.finditer(text)})
    z += min(1.4, 0.35 * said * (400 / max(400, words)) ** 0.25)
    if _STUDY_NAME.search(name.rsplit(".", 1)[0].replace("_", " ")):
        z += 0.8
    if any(OTHER_PLACE.match(re.sub(r"[_\-]+", " ", f).strip()) for f in folders):
        z -= 0.7
    return z
