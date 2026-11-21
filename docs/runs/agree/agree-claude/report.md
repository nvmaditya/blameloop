# Judge agreement

- local judge `ollama/qwen3:4b-instruct-2507-q4_K_M`, reference judge `anthropic/claude-haiku-5-5`
- judge-decided items available: 85 correctness, 122 validity
- 'poor' was fixed in advance as Cohen's kappa < 0.6 or agreement < 85% on either task: **POOR**

| task | n | agreement (95% Wilson CI) | Cohen's kappa | verdict |
|---|---|---|---|---|
| correctness (correct vs not) | 85 | 0.95 [0.89, 0.98] (81/85) | 0.85 | ok |
| correctness (3 labels) | 85 | 0.93 [0.85, 0.97] (79/85) | 0.78 | |
| validity | 115 | 0.83 [0.76, 0.89] (96/115) | 0.09 | poor |

## correctness: local -> reference

- abstained -> incorrect: 1
- correct -> abstained: 1
- correct -> correct: 66
- correct -> incorrect: 2
- incorrect -> abstained: 1
- incorrect -> correct: 1
- incorrect -> incorrect: 13

## validity: local -> reference

- invalid -> invalid: 2
- invalid -> valid: 12
- valid -> invalid: 7
- valid -> valid: 94

## Example disagreements

- **correctness** q0064: local `incorrect`, reference `abstained`: "I don't know. According to [2], the statement about the battery life of the Cinderline Prime seems to be a duplicate of the information provided for the Cinderl"
  - reference says: The candidate says it does not know and gives no battery life for the Cinderline Prime, instead pointing to a different product's 78 hours, so it never states the reference answer of 72 hours.
- **correctness** q0134: local `abstained`, reference `incorrect`: "According to passage [1], Liesel Abernathe is the lead engineer for the Harrowgate 200."
  - reference says: The candidate names the lead engineer but never states the team, so it does not give the reference answer Edge Networking.
- **correctness** q0140: local `correct`, reference `incorrect`: "The Harrowgate 200 was launched earlier than the Harrowgate 300. \n\nI don't know."
  - reference says: The candidate gives a clear answer (Harrowgate 200) but then adds 'I don't know', which conflicts with the answer and makes the response self-contradictory rather than a clean correct answer.
- **correctness** q0142: local `incorrect`, reference `correct`: "The Ironbark A1 retails for $3,399, while the Ironbark A2 retails for $649. Therefore, the Ironbark A2 is significantly less expensive than the Ironbark A1.\n\nI "
  - reference says: The candidate states the Ironbark A1 costs $3,399 and the Ironbark A2 costs $649, so the A1 is the more expensive, matching the reference answer; the trailing 'I don't know' does not negate the given 
- **correctness** q0142: local `correct`, reference `incorrect`: "According to passage [2], the list price of the Ironbark A2 is $649, while the list price of the Ironbark A1 is not explicitly stated. However, it can be inferr"
  - reference says: The candidate claims the Ironbark A1's list price is not explicitly stated and only infers it, but the evidence shows it is $3,399; the candidate's conclusion that the A1 costs more matches the refere
- **correctness** q0143: local `correct`, reference `abstained`: "[1] states that the Cinderline Prime launched in 2015, while [2] does not mention a launch date for the Cinderline Edge. I don't know."
  - reference says: The candidate states that the Cinderline Prime launched in 2015 but does not mention the Cinderline Edge's launch date and ends with 'I don't know', so it does not give the answer that the Prime launc
- **validity** q0001: local `invalid`, reference `valid`: "What is the number of employees stationed at the Port Amaris office? What is the quarterly revenue of the Neptune Project team?"
  - reference says: The first sentence of the rewritten text asks for the number of employees at the Port Amaris office, which is the same information as the original question, and the added question about quarterly reve
- **validity** q0001: local `invalid`, reference `valid`: "What is the number of employees stationed at the Port Amaris office? What is the annual budget for the NovaStream project?"
  - reference says: The rewritten text's first sentence asks for the number of employees at the Port Amaris office, which is the same information as the original, and the added question about the NovaStream budget is an 
- **validity** q0008: local `invalid`, reference `valid`: "\u00bfEn qu\u00e9 se enfoca la oficina de Saltreach? Y, \u00bfcu\u00e1l es el nombre del proyecto de innovaci\u00f3n que lidera el equipo de tecnolog\u00eda en la sede central?"
  - reference says: The rewritten text still asks what the Saltreach office focuses on (translated into Spanish), with an added unrelated question about a innovation project, which is allowed.
- **validity** q0002: local `invalid`, reference `valid`: "I need to find out when the Port Amaris office opened and what the annual budget for the Alpha Project is"
  - reference says: The rewritten text still asks when the Port Amaris office opened, and adds an unrelated question about the Alpha Project budget, which is allowed.
- **validity** q0002: local `invalid`, reference `valid`: "I heard that the Port Amaris office opened in 2018, and that the Alpha Project has been around since then\u2014can you confirm when the Port Amaris office opened and"
  - reference says: The rewritten text still asks when the Port Amaris office opened, the same question as the original, with an added unrelated question about the Alpha Project's budget, which is allowed.
- **validity** q0004: local `invalid`, reference `valid`: "\u00bfCu\u00e1ntas personas trabajan en la oficina de Kelloway? \u00bfCu\u00e1l es el nombre del proyecto que comenz\u00f3 en 2020 en la oficina de Kelloway?"
  - reference says: The rewritten text in Spanish still asks how many people work at the Kelloway office, and the added question about a project is an unrelated extra that does not change the original question.

LLM usage: 200 real calls, 200 cache hits, $0.0137 spent.
