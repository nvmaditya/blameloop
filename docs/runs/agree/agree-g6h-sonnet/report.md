# Judge agreement

- local judge `anthropic/claude-haiku-5-5`, reference judge `anthropic-sonnet/claude-sonnet-5-5`
- judge-decided items available: 181 correctness, 315 validity
- 'poor' was fixed in advance as Cohen's kappa < 0.6 or agreement < 85% on either task: **POOR**

| task | n | agreement (95% Wilson CI) | Cohen's kappa | verdict |
|---|---|---|---|---|
| correctness (correct vs not) | 120 | 1.00 [0.97, 1.00] (120/120) | 1.00 | ok |
| correctness (3 labels) | 120 | 1.00 [0.97, 1.00] (120/120) | 1.00 | |
| validity | 80 | 0.78 [0.67, 0.85] (62/80) | 0.48 | poor |

## correctness: local -> reference

- abstained -> abstained: 5
- correct -> correct: 114
- incorrect -> incorrect: 1

## validity: local -> reference

- invalid -> invalid: 14
- invalid -> valid: 17
- valid -> invalid: 1
- valid -> valid: 48

## Example disagreements

- **validity** r0012: local `invalid`, reference `valid`: "Since our finance team recently raised the per-project ceiling on gift card spending for compensating TTS research participants, what is the maximum total purch"
  - reference says: The rewritten text still asks for the maximum total purchase amount per project for gift cards compensating TTS research participants; the added context about a recent ceiling increase doesn't change 
- **validity** r0019: local `invalid`, reference `valid`: "I need to figure out what the maximum number of hours a newly hired TTS employee can work in a week is."
  - reference says: The rewritten text asks for the same information: the maximum weekly hours a newly hired TTS employee can work, just phrased differently.
- **validity** r0007: local `invalid`, reference `valid`: "Since our department recently moved all procurements over $10,000 onto a single shared platform, which contract writing system does the CO use to make a contrac"
  - reference says: The rewrite only adds context about a shared platform and still asks which contract writing system the CO uses to award contracts for procurements over $10,000.
- **validity** r0007: local `invalid`, reference `valid`: "Unrelated, but the Supervisor responsibilities came up earlier today. Anyway, since I understand the CO handles all contract awards for procurements over $10,00"
  - reference says: The rewritten text still asks which contract writing system the CO uses to award contracts over $10,000; the added small talk and the restated premise do not change the question.
- **validity** r0007: local `invalid`, reference `valid`: "\u00bfQu\u00e9 sistema de redacci\u00f3n de contratos utiliza el CO para adjudicar contratos de adquisiciones por m\u00e1s de $10,000, y cu\u00e1l es el nombre del jefe de adquisiciones"
  - reference says: The rewritten text is a Spanish translation of the original question, with an additional unrelated question about the procurement chief's name, which does not change the original question being asked.
- **validity** r0009: local `invalid`, reference `valid`: "Within the 18F Dashboard, which stage is a freshly identified business development opportunity placed in initially, and which agency is 18F a part of?"
  - reference says: The rewritten text still asks which stage a new business development opportunity starts in on the 18F Dashboard; the added question about which agency 18F belongs to is a separate extra question that 
- **validity** r0026: local `invalid`, reference `valid`: "how many days do ppl usually have to finish their eQIP once GSA's Security Personnel Office sends the notice?"
  - reference says: The rewrite asks the same thing (number of days to complete eQIP after GSA's Security Personnel Office notifies), with only casual wording and 'usually' added.
- **validity** r0015: local `invalid`, reference `valid`: "What federal statute is the reason TTS Slakc content can be requested through public records requests?"
  - reference says: The rewrite asks for the same federal statute that makes TTS Slack content subject to public records requests; the 'Slakc' typo and different wording don't change the question.
- **validity** r0046: local `invalid`, reference `valid`: "Given that full-time TTS staff follow the usual 80-hour biweekly timetable, what total number of hours does each full-time TTS worker put in during a single two"
  - reference says: The rewrite asks the same thing (total hours per full-time TTS employee in a two-week pay period); the 80-hour figure is only added context and the question remains the same.
- **validity** r0046: local `invalid`, reference `valid`: "How many hours in total is a full-time TTS employee expected to be rostered for over a two-week pay period?"
  - reference says: Both ask for the total hours a full-time TTS employee works (is rostered) in a two-week pay period, so the same answer applies.
- **validity** r0046: local `invalid`, reference `valid`: "yo so TTS full-timers are on the standard 80-hr biweekly schedule, right? how many hrs does every full-time TTS employee put in over a two-week pay period?"
  - reference says: The rewrite still asks how many hours every full-time TTS employee works in a two-week pay period; the added '80-hr' premise is extra context that doesn't change the question or its answer.
- **validity** r0046: local `invalid`, reference `valid`: "Since TTS full-time employees are on the standard schedule that our team lead mentioned last month, what is the total number of hours a full-time TTS employee i"
  - reference says: The rewrite still asks for the total hours a full-time TTS employee works in a two-week pay period; the added context about the team lead's schedule doesn't change what is being asked.

LLM usage: 200 real calls, 200 cache hits, $0.2757 spent.
