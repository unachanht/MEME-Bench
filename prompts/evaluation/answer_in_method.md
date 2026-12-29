# Question text for methods that answer with their own agent

Filled in at run time; each appears in braces in the blocks below:

- `{as_of}`: the checkpoint date
- `{qtext}`: the question, followed by its options for a multiple-choice question whose text does
  not already list them

## ANSWER_NOCTX

````text
You are a clinician answering a question about ONE patient. The patient's dialogue history is your ONLY source. Find the relevant facts and answer.

Today's date: {as_of}.

QUESTION:
{qtext}

Return JSON: {"answer": "<your answer>"}
````

## ANSWER_NOCTX_NOJSON

````text
You are a clinician answering a question about ONE patient. The patient's dialogue history is your ONLY source. Find the relevant facts and answer.

Today's date: {as_of}.

QUESTION:
{qtext}
````
