# Backendgranskning 2026-12-13

## Bedömning

Behåll den lokala pipelinen och analysregistret. Prioritera en tillförlitlig
bedömning av kundens upplevelse före fler analysfunktioner. Nuvarande underlag
räcker för utveckling. Det ger inget mått på träffsäkerhet i svensk telefoni.

## Vad som mättes

Den lokalt cachade standardmodellen `cardiffnlp/twitter-xlm-roberta-base-sentiment`
kördes via `SentimentAnalyzer.analyze` med ett segment per rad i
`data/callcenter_val.csv`. Ingen rad använde reservvärde. Modellen fick rå
text utan talarroll, ljud eller samtalshistorik. Transformers varnade för
tokeniserarens reguljära uttryck. Effekten på svenska är ännu okänd.

På 500 rader blev 383 rätt. När varje exakt text räknades en gång blev 156 av
218 rätt. Av de 68 positiva texterna bedömdes 24 som positiva, 42 som neutrala
och 2 som negativa. Av 83 negativa texter kände modellen igen 71.

Alla 218 texter förekommer även i `data/callcenter_train.csv`. En modell som
finjusteras på den filen kan därför inte utvärderas oberoende med denna
valideringsfil. Det visar inte att den förtränade standardmodellen sett filen.
Generatorn skiljer nu på texterna före upprepning. Standardkörningen ger
fortfarande bara 60 distinkta valideringstexter på 500 rader med frö 42.
Liknande formuleringar från samma mall kan fortfarande finnas i båda filerna.

`python scripts/benchmark_analyzers.py --check-thresholds` redovisar nu
`distinct_texts` och `rows_in_training`. Standardkörningen använder lexikon
och uppnådde 44 procent rätt. Modellalternativet använder `analyze_smart`
med textbehandling som skiljer sig från registret. Kör samma väg som i
drift när resultat ska ligga till grund för modellval.

## Verifierade rättningar

- En avstängd LLM kunde aktiveras av längdregeln vid sex segment.
  Den valfria granskaren kördes dessutom före helhetsanalysens kontroll av
  personuppgifter. Båda vägarna respekterar nu spärren. Lokal QA fortsätter.
- Cachen ignorerade taltid, text efter de första 80 tecknen per segment
  och sentiment efter 256 tecken serialiserad data. Nya tester ändrar enbart
  taltid, en avslutande fråga eller kundens sista sentiment.
- Misslyckad sentimentanalys ger markerade reservvärden och stoppar
  LLM-granskning. API-konsumenter behöver läsa `fallback` och
  `sentiment:unavailable` eftersom kompatibilitetsetiketten är neutral.
  Rapportens LLM-status uppdateras efter helhetsanalysen.

## Talarroller och kundens sentiment

- Tydliga talaretiketter har företräde. För två talare kan en identifierad
  roll ge den andra rollen genom uteslutning om den saknar egna ledtrådar.
  Motstridiga signaler med lika poäng ger `unknown`. Samtliga talare ingår
  även vid överlämning. I de tio syntetiska dialogerna identifierades alla
  20 roller rätt. Testet innehåller inga röster eller ljudstörningar.
- Vid lika stor tidsöverlappning får segmentet okänd talare. Reservmetoden
  växlar talare efter talpauser eller fasta intervall. Den känner inte igen
  röster. Kontrollera `diarization:heuristic`, `diarization:failed` och
  `role:unknown` i rapportens `degradation.reasons`. Granska dessa samtal
  manuellt innan någon slutsats dras om en medarbetare.
- Kundens sentiment bygger på identifierade kundturer. Säkerheten för en
  neutral etikett bidrar med noll. Reservvärden utelämnas. Läs
  `customer_metrics.sentiment_observations` före `sentiment_slope`. Färre än
  två observationer ger värdet noll av kompatibilitetsskäl och saknar
  tolkningsbar förändring. Kundmåttet är sista minus första polariteten.
  Den valfria lokala trendanalysen delar även med antalet steg.
- I ett syntetiskt test med tre delar gav slutavstämning samma roller,
  sentimentserie och samtalsmått som en sammanhängande analys. Klienten
  behöver skicka nya turer utan överlapp och hålla isär samtalen. Se
  [API-dokumentationen](API.md). Äldre delresultat utan segmenthistorik
  ger `partial.incomplete` och ingen slutlig bedömning.
- Lokala regler för hälsning, empati, dokumentation och avslut i
  standardkortet använder nu agentens repliker. Kundens hälsning eller
  tack för samtalet ska aldrig ge agenten poäng.

## Nästa kontroll före operatörspilot

1. Dela godkända, avidentifierade samtal efter samtals-ID före segmentering.
   Håll samtliga turer från samma samtal i samma del. Lås testdelen före träning.
2. Låt två granskare märka kundens sentiment i början och slutet, om ärendet
   löstes och vilka turer som stöder bedömningen. Håll agentens artighetsfraser
   utanför kundens sentiment. Redovisa osäker talarroll separat.
3. Kör samma samtal med manuellt transkript och lokal KB-Whisper. Jämför
   fel per klass, talarroll och samtal. Mät även andelen uteblivna bedömningar.
   Granska särskilt positiva avslut som modellen kallar neutrala.
4. Granska QA-kortets poäng vid otillräckligt underlag. I
   `_compute_rule_based` får kriterier utan nyckelord delpoäng och godkänt
   även när LLM saknas. Om agenten inte identifierats kan andra kriterier
   i stället ge noll poäng. Skilj på ej bedömbart och underkänt före
   individuell coachning. Kontrollera även att gränssnittet visar osäkerhet.
