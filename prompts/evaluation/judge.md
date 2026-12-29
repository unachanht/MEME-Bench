# LLM judge

Filled in at run time; each appears in braces in the blocks below:

- `{question}`: the question, followed by its options for a multiple-choice question whose text does
  not already list them
- `{gold}`: the question's `answer`, or the correct options of a multiple-choice question
- `{cand}`: the method's answer

## SYSTEM

````text
Judge whether CANDIDATE matches GOLD in meaning for this patient. Ignore wording/format; match the core clinical fact; same MC option = match. If GOLD says the information is not documented, CANDIDATE matches if it says the information is not in the record, in any wording; "unknown" or "cannot determine" does not match. Return ONLY JSON.
````

## USER

````text
QUESTION: {question}
GOLD: {gold}
CANDIDATE: {cand}
{"match": true|false}
````
