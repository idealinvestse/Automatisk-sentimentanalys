# Neon • Implementationsplan för samtalscoachning

Överlämning 2026-12-14 · Granskad bas `7d55e3a` · Förslag för implementation, ej produktionsbeslut

## Startuppdrag

Börja med PR 01. Läs `AGENTS.md`, `docs/LLM_AGENT_GUIDE.md`, `STRATEGY.md`, `README.md`, `docs/ROADMAP.md`, `SECURITY.md`, `docs/PILOT_RUNBOOK.md` och `docs/DECISION_REPORT_2026-07-17.md`. Kontrollera aktuell gren, HEAD och lokala ändringar. Anpassa sökvägar vid drift från basen. Låt orelaterade ändringar ligga kvar. Läs [testfallen](NEON_COACHING_CASES.json) innan du ändrar poänglogik.

**Målbild.** En coach väljer ett verkligt samtal, ser vad som blev löst och vad som återstår, granskar ett konkret beteende i rätt replik, beslutar om en övning och följer upp samma beteende i senare jämförbara samtal för rätt telefonist. Coachen måste kunna underkänna AI-rådet och se hur underlaget påverkar resultatet.

**Första demonstrationen.** Kör syntetfall K01–K03 lokalt. Visa att en för tidig artighetsfras inte räcker för godkänt avslut, att ett bekräftat avslut kan uttryckas med andra ord och att ett öppet ärende med tydlig återkoppling kan avslutas korrekt. Demonstrera utan extern modell. Visa därefter ett verifierat respektive förkastat råd med en testdubbel.

**Avgränsning.** Behåll lokal KB-Whisper, befintlig talaruppdelning, jobbkön och kundpolicy. Ingen ny modellinstallation, CRM-integration, röstprofil, automatisk personalåtgärd eller migrering av befintlig samtalshistorik ingår. Automatisk aktivering på kundsamtal är ett separat beslut. R08 (talarfacit), DATA-01 (oberoende sentimentdata) och R04 (kundläge) har egna beslutspunkter.

## Leveransordning

| PR | Leverans | Beroende | Audit |
|---|---|---|---|
| 01 | Reproduktion, mätbar baslinje och omedelbar cachefix | – | AUD-20 |
| 02 | Gemensamma talarturer och mätbara beteenden | 01 | AUD-16–19 |
| 03 | Säkra avsluts- och lösningssignaler i befintliga vägar | 02 | AUD-14–15 |
| 04 | Validerade LLM-belägg och coachningsråd | 02 | AUD-22–23 |
| 05 | Telefonistkoppling och kronologisk uppföljning | 01, 02 | AUD-20–21, 25 |
| 06 | Leverera verifierade råd till webbgränssnittet | 04 | AUD-24 |
| 07 | Samtalsstyrning och fördjupad avslutsbedömning | 03, 04 | C2 |
| 08 | Versionshanterat bedömningskort och coachgranskning | 05–07 | C3–C5 |
| 09 | Utvecklingsplaner, uppföljning och coachvy | 08 | C6–C7 |
| 10 | Blindtest, kalibrering och kontrollerad lansering | Påbörja facit vid 01, beslut efter 09 | C8 |

PR betyder här en separat granskbar ändring. 01–06 täcker stabiliseringen och de nödvändiga delarna av C1/C4/C5. 07–10 är ny funktionalitet. Genomför 03, 04 och 05 oberoende efter 02. Använd inga hårdkodade nya vikter i befintliga kundkort. Leverera en körbar version efter varje steg. Markera inte ett fynd som stängt enbart för att en ny vy döljer felet.

## Tekniska förutsättningar

- `src/pipeline.py` redigerar personuppgifter före analys. `results.word_turns` byggs efter registerkörningen. En ny registeranalysator får därför inte anta att den nyckeln finns. Använd en gemensam hjälpfunktion efter att `role` har körts. Anropa samma funktion från QA, lokal agentanalys och skuggkörning. Återanvänd `src/core/word_turns.py` och `src/core/turns.py`.
- Bevara ASR-segment, ordning, tidsreferenser och 1:1-koppling till segmentbaserat sentiment. Dela inte upp originalsegmenten för att styra antal LLM-anrop. Testa gränserna 3/4 och 5/6 segment, delanalys kontra slutanalys samt identisk policy och kostnadsbudget före/efter.
- Registeranalysatorer registreras med `@register_analyzer`, riktiga beroenden och schema i `src/analysis/schemas.py`. Kontrollera `src/analysis/ccp.py`, `deep_path.py` och `configs/analyzer_profiles.yaml`. Valfria analyser kan saknas. Hantera uttryckligen `unavailable`, `fallback` och tomma listor.
- `src/pipeline_steps.py` sammanför lokal agentanalys, eventuell holistisk LLM, QA och larm. Lägg inte ett nytt LLM-anrop per registeranalysator. Behåll det explicita LLM-vetot, ärvd policy när inget anges, maskering före modell, ingen extern analys vid maskeringsfel och 422 för oanvändbar ASR. LM Studio hör till labbet.
- `src/api/schemas/models.py` har flera fria resultatordböcker. Utöka med typade valfria fält. Versionsmärk förändrad semantik. Äldre rapporter förblir läsbara men saknar verifierad v2-historik. Spara inte noll som ersättning för saknade värden.
- Ett kund-ID är routing. Nuvarande operatörsnyckel identifierar inte en enskild coach. Begränsa första versionen till lokal operatör. Kräv verifierad användaridentitet och behörighetskontroll före delad coachvy. Ingen automatisk publicering till telefonist eller arbetsgivare.

## PR 01 · Bevisa felen och eliminera felaktig cache

**Filer** `src/caching.py`, `src/api/services/pipeline_cache.py`, `src/pipeline.py`, `webui/src/hooks/use-agent-performance.ts`, `tests/test_caching.py`.

1. Skriv en parametriserad testläsare för den medföljande JSON-filen. Konvertera talarturer till projektets segment. Använd separata testfunktioner för dialog, LLM-dubbel, cache och tidsserier. Spara baslinjens utfall per fall i en lokal rapport utan råtext. Lägg in gröna regressionskrav i respektive rättnings-PR. Lämna inte permanenta xfail-tester.
2. Ersätt nyckeln som endast innehåller agent, fönster och antal rapporter. Hasha kanoniskt JSON för faktisk indata, agent, kundkontext, tidsintervall, metodversion, relevanta konfigurations- och rapportrevisioner. För oidentifierade äldre rapporter krävs innehållshash eller ingen cache. Inga transkript eller personuppgifter i nyckeln. Versionshöj prefixet så att gamla träffar inte återanvänds.
3. Använd samma princip för React Query. Använd stabila server-ID:n och revisioner, annars stäng av återanvändning mellan urval. Invalidera vid omanalys, ändrad tilldelning och radering. Kontrollera även `precompute_hot_topics` som har motsvarande längdnyckel. `reanalyze=true` ska även förnya aggregatet.
4. Testa K09 genom samma cacheinstans och via HTTP. Förväntat 0 → 1 → 1 med miss, miss, träff. Kör med två lika stora urval, annan kundkontext, annan metodversion och raderat samtal. Bevara fullvärdiga nollor.

## PR 02 · Rätt talare, rätt måttenhet, rätt nämnare

**Filer** `src/agent_performance.py`, `src/analysis/active_listening.py`, `src/core/word_turns.py`, `src/compliance_qa.py`, `src/llm/schemas.py`, `src/diarization_shadow.py`, `src/alerting.py`.

1. Inför en intern vy med referenser till redigerade ordturer. Behåll turn_id, segment_indices, word_refs, roll, talarkälla, överlapp och timing_source. Använd segmentreserv endast vid entydig roll. Uteslut omstridda ord ur individbelägg. Överför inte sentimentet från ett blandat segment till båda personerna.
2. Definiera ett gemensamt mätkontrakt med `value: number | null`, `unit`, `status`, `reason`, `opportunities`, `observations`, `evidence_refs` och `method_version`. Mätstatus är `measured | not_applicable | not_evaluable`. QA har separat beslutsstatus. Vid okänd agent saknas individuella värden. Vid verifierat neutralt samtal utan frustration är reaktiv empati ej tillämplig. Om sentimentanalysen fallerat är möjligheten okänd. Ingen poäng 0,4 eller 0,5 som reserv.
3. Samordna alla konsumenter av numeriska fält, inklusive lokala tips, QA-justeringar, larm, agent- och teammedel, API och webb. Vid inkompatibelt gammalt schema utelämna hela otillgängliga v1-måttet och använd v2. Undvik att gamla klienter visar fabricerade värden.
4. Räkna en frågehandling per avgränsad fråga. Slå ihop frågetecken och frågefras i samma sats. Testa även två frågor i samma tur, samt ASR utan interpunktion. Använd ordgränser och kontext för korta lyssnarsvar. Begränsa individuella mått till verifierad agent.
5. Skilj positiv paus, tidsmässigt överlapp och potentiellt störande avbrott. Beräkna överlapp med intervallsnitt. Klassificera inte normal turväxling eller ett kort bekräftande ”mm” som störning utan ytterligare stöd. Redovisa saknad timing. Summera identifierad taltid per roll utan dubblering inom samma roll. Ange hur stor del som saknar roll.

**Klart när** K04–K08 och K15 passerar, inga saknade observationer påverkar betyg eller larm, samma regler gäller i skuggläget och analysvalen vid segmentgränserna är oförändrade.

## PR 03 · Korrekt avslut och lösningsstatus

**Filer** `src/compliance_qa.py`, `configs/qa_scorecards/standard_support_v1.yaml`, `src/agent_performance.py`, `src/analysis/resolution_probability.py`. Bevara viktning i v1 och registrera ändrad bedömningsmetod i resultatet.

- Kontrollera avslutssekvensen efter sista aktiva behovet. Öppnar kunden frågan igen måste den hanteras eller lämnas som öppen. Avslutsfras tidigare i samtalet räcker inte. Beakta semantiskt likvärdiga formuleringar. Enstaka ”tack” är varken lösning eller komplett avslut.
- Matcha längsta fras först och räkna samma innebörd en gång. Hantera negation lokalt per sats, inklusive ”inte”, ”aldrig”, ”fortfarande inte” och kontraster efter ”men”. ”Jag antecknar inte” får aldrig ge dokumentationspoäng. Skilj muntlig uppgift från verifierad registrering i ärendesystemet.
- Separera `closure_status` från `resolution_status`. Tillåt `confirmed_resolved | agent_reported | partially_resolved | pending | unresolved | not_evaluable`. Låt en explicit kvarstående invändning väga tyngre än artighet. Kräv kundens bekräftelse på sakfrågan för `confirmed_resolved`. Ett öppet ärende kan ha korrekt avslut. Redovisa saknad slutdel, bruten linje och vidarekoppling separat.
- Bygg endast kundtrend från giltiga kundobservationer. Ta bort numerisk sannolikhet ur coachvyn tills den är kalibrerad. Behåll eventuell äldre heuristik versionsmärkt som experimentell. Beskriv aldrig en samtalsbaserad bedömning som verifierad FCR.

**Klart när** K01–K03, K12–K14 och K16 passerar genom både `/qa/score` och full pipeline där fälten finns. Testa både med och utan LLM. Ett råd från modellen får inte kringgå bekräftelsekravet.

## PR 04 · LLM-råd som går att kontrollera

**Filer** `src/llm/{schemas,prompts,response_validation,transcript_utils,mistral_analyzer,groq_analyzer}.py`, `src/compliance_qa.py`, `src/pipeline_steps.py`.

1. Ersätt fria rekommendationsobjekt vid ny generering med strikt Pydantic-modell. Kräv kategori, prioritet, observerat beteende, konkret övning, uppföljningsmått och minst ett verifierbart belägg. Skilj faktisk replik från föreslagen alternativ formulering och möjlig konsekvens. Låt servern härleda talarroll, källa och tid från den maskerade repliken. Acceptera inte modellens påstående om identitet som facit.
2. Använd samma validering i holistiska svar, separata QA-domar och vid återläsning av cache. Kontrollera alla leverantörsvägar även när de använder gemensam klient. Versionshöj prompt och cache. Behåll läsadapter för historiska svar utan att kalla dem verifierade.
3. Matcha angivet turn_id mot rätt rapportrevision och normaliserat citat i samma tur. Tillåt enbart avtalad normalisering av blanksteg, Unicode och skiftläge. Vid fel ID, fel roll, tvetydigt citat eller otillräckligt talarstöd ska rådet förkastas. Kundcitat får ge kontext, aldrig ensamt styrka agentens beteende. Vid uteblivet moment krävs granskad sekvens med start/slut och tydlig möjlighet att agera. Fabricera inget citat för frånvaro.
4. Ta bort reservvägen där JSON-svaret blir citat. Ogiltig QA-dom ger lokal bedömning om tillräckligt regelstöd finns, annars `not_evaluable`. Kassera enskilda ogiltiga råd, behåll oberoende giltiga delar och rapportera orsakskod utan citat i logg. En tom lista är rimlig när inget råd har stöd. Ett tomt objekt är ogiltigt.
5. Undvik att skapa ett nytt externt anrop när ett råd underkänns. Mät anrop och kostnad per samtal. Modellråd ska granskas av coach innan de blir mål. Testa att instruktioner i transkriptet behandlas som samtalsdata.

**Exempel på föreslagen utdata** med förkortad tidsreferens. Källan är K14.

~~~json
{
  "category": "ownership",
  "priority": "medium",
  "observation": "Telefonisten tar ansvar men anger ingen tid för återkoppling.",
  "evidence_refs": [{"turn_id": "t2", "role": "agent", "quote": "Jag återkommer."}],
  "reviewed_range": ["t1", "t3"],
  "alternative": "Jag kontrollerar vilken återkopplingstid som gäller och hur vi kontaktar dig.",
  "exercise": "Avsluta öppna ärenden med ansvarig, kontaktväg och verifierad tidsram.",
  "follow_up_metric": "pending_with_verified_timeframe",
  "source": "llm",
  "review_status": "pending"
}
~~~

**Klart när** K11, K14, K15 och K17 passerar med modellstubbar. Validera även ett korrekt svar, ett partiellt ogiltigt svar, upprepade identiska citat, tidslösa turer, felaktig maskering och explicit LLM-avstängning. Verifierat citat bevisar textstöd, inte att modellens tolkning är riktig.

## PR 05 · Rätt telefonist och tidsordning

**Filer** `src/api/{call_store,call_persistence}.py`, `src/api/routers/{calls,pipeline,transcription}.py`, `src/api/services/analysis_jobs.py`, `src/agent_performance.py`, `src/caching.py`, `webui/src/app/transcription/page.tsx`, `webui/src/lib/{real-data,store/calls}.ts`.

- Lagra serverkontrollerade `agent_id`, `assignment_source`, `assignment_status`, `occurred_at` med tidszon, `call_type`, `revision` och vid behov flera agentintervall per call_id. Tillåt verifierad manuell koppling i operatörsläget. Skilj organisation, lokal talaretikett, telefonist och coach. Använd inte namn, ”Okänd”, uppladdningstid eller webbläsarens aktuella tid som historisk identitet eller samtalstid.
- Bevara identiteten vid jobb, omanalys och serveråterläsning. Ett generiskt PUT av en gammal webbkopia får inte skriva över serververifierad tilldelning. Vid två telefonister utan tillförlitliga gränser undantas samtalet från individuell statistik. Okänd identitet blockerar individuell uppföljning men behöver inte blockera anonym fallgranskning.
- Behåll `POST /agent_performance/{agent_id}` för inskickat urval. Ange att urvalet inte är verifierad historik. Lägg till `GET /agents/{agent_id}/performance?from=...&to=...&call_type=...` med serverurval. Filtrera efter tilldelning, kundkontext och verklig samtalstid i UTC, halvöppet intervall [from,to). Sortera på tid och call_id, välj en giltig revision per samtal. Använd inte listvyns standardgräns för att bygga aggregat. Svara med antal inkluderade, exkluderade per orsak, observationer, nämnare och metodversion.
- Historik ska läsa lagrade bedömningar utan ny LLM-körning. Vid saknad tid eller otillräckligt underlag visas orsaken. Sätt inte ”stabil” som reservtrend. Redovisa signaler för jämförbara ärenden separat. Stöd hela tidsperioder med test för sommartidsbyte och periodgräns. Ändrad koppling invaliderar båda telefonisternas aggregat.

**Klart när** K09, K10 och K18 passerar, omvänd indata ger samma trend och agentstatistiken är densamma efter omstart. Kör befintliga tester för AUD-06–13, även radering under pågående jobb.

## PR 06 · En coachningsvy för verifierade råd

**Filer** `src/api/schemas/models.py`, `webui/src/lib/{real-data,api/client}.ts`, `webui/src/app/{analysis,calls/[id]}/page.tsx`, komponenten `CoachingCard` och agentvyn.

- Erbjud ett typat fält `coaching_v2` med separata listor för verifierade modellråd, lokala observationer och begränsningar. Sammanför efter validering i backend. Använd inte en tom eller otillgänglig `actionable_coaching` som skäl att dölja giltiga `agent_assessment.specific_coaching_recommendations`.
- Visa högst två prioriterade träningspunkter först, en konkret styrka när belägg finns, citat med roll, tidslänk eller turankare, övning och uppföljning. Markera regel, LLM respektive mänsklig granskning. Visa motstridiga signaler för granskning. Ingen automatiskt uppfunnen styrka eller rekommendation.
- Testa K11, K14 och K17 i Playwright med två olika samtal, snabba sidbyten, gammal rapport, ogiltig evidens, offline och avstängd LLM. Kontrollera att klicket öppnar rätt replik i rätt samtal. Behåll svenskt gränssnitt.

**Stoppunkt efter PR 06.** Redovisa AUD-14–25 som verifierat, delvis eller öppet med testnamn. Kör samtliga relevanta kontraktstester. Aktivera inte v2 som standard utifrån syntetiska fall.

## PR 07 · Analys av samtalsstyrning och avslut

Skapa registeranalysatorerna `conversation_control` och `call_closure` bakom separat profilval. Återanvänd `src/analysis/multi_turn_journey.py` där fasbegreppen överensstämmer. Behåll ordningsberoende händelser och tillåt återgång till tidigare fas. Koppla behov till åtgärder med lokala ID:n. Fördjupa resonemang i befintlig holistisk modellväg när tillåtet. Kontrollera resultat deterministiskt innan det når QA.

| Dimension | Observerbart stöd | Viktig motkontroll |
|---|---|---|
| Struktur | Telefonisten formulerar huvudbehovet och prioriterar flera frågor | Enkla ärenden kräver sällan en uttalad agenda |
| Behovsanalys | Relevant följdfråga, ny information eller verifiering | En nödvändig ID-kontroll är inte onödig upprepning |
| Progression | Nytt beslut, åtgärd eller förklarad väntan | Lång taltid ensam bevisar inte dålig styrning |
| Lyssnande | Korrekt återgivning och användning av tidigare kundbesked | Överlapp kan vara bekräftelse |
| Invändning | Identifierad invändning, svar och kontroll av kvarstående hinder | Ett ämnesbyte är ingen lösning |
| Ägarskap | Ansvarig, åtgärd, kontaktväg och tidsram där relevant | Kräv aldrig ett löfte utan stöd i verksamheten |
| Avslut | Behov avstämda, förståelse kontrollerad, kvarvarande behov hanterade | Vid överlämning bedöms överlämningen separat |

Spara per behov `need_id`, öppnande tur, berörda turer, status, åtgärd och kvarstående hinder. Alla slutsatser ska kunna följas tillbaka till rätt tur. Helheten får inte markeras bekräftat löst om något väsentligt behov återstår. Vid otydlighet ska operatören kunna se vad som saknas. Pröva K19–K22 och varianter med saknad inledning, delhistorik och misslyckad rollidentifiering.

## PR 08 · Bedömningskort och coachgranskning

Skapa `configs/qa_scorecards/coaching_support_v2.yaml` parallellt med v1. Börja med support. Förslag till kalibrering i procent är öppning 5, behov 15, lyssnande 10, styrning 15, empati 10, tydlighet 10, lösningsarbete 15, ägarskap 10, avslut 10. Varje kriterium har en ansvarig poängdimension. Samma beteende får inte ge dubbla avdrag genom sammanfattande styrningsmått.

- Fyra beslut per kriterium. `passed` och `failed` kräver observerbar möjlighet och tillräckligt stöd. `not_applicable` betyder att situationen inte krävde beteendet. `not_evaluable` betyder otillräckligt underlag. Okänd tillämplighet får inte öka täckningen.
- Poäng = 100 × summa(vikt × poäng 0–1) / bedömd vikt. Täckning = bedömd vikt / (total vikt − bevisat ej tillämplig vikt). Nollnämnare ger null. Exempel med 100 total, 20 ej tillämplig, 30 saknad och 40 intjänad ger 80/100 vid 62,5 % täckning. Visa delresultat utan slutbetyg vid för låg täckning. Föreslagen testgräns är 80 %, ska låsas före blindtest.
- Kritiska skyldigheter hanteras som separat status med regelversion, tillämplighet och belägg. Uteblivet obligatoriskt underlag spärrar godkänt. Varken hög empati eller ett gott avslut får dölja ett verifierat kritiskt fel. Utgå från organisationens faktiska manus. Verifiera inte dokumentation i CRM, hållna löften eller faktisk FCR med enbart transkript.
- Bedömning sparas som oföränderlig revision med call_id, rapportrevision, modell-, prompt-, metod- och kortversion. Coachens granskning läggs ovanpå som separat händelse med orsak, tid, ursprungligt beslut och nytt beslut. Återanvänd aldrig en gammal granskning tyst efter omanalys.

## PR 09 · Utvecklingsplan och uppföljning

Introducera en avgränsad tjänst med lagringsgränssnitt och versionskontroll. Besluta i en kort ADR om lagring av nya coachhändelser. För en lokal operatör kan SQLite med transaktioner utvärderas separat. Flytta inte befintlig CallStore i detta steg. Lagra evidensreferenser hellre än nya kopior av transkript. Lägg aldrig coachanteckningar eller nya råcitat i localStorage. Radering ska omfatta beroende underlag, cache och lokala kopior. Testa omstart, misslyckad skrivning och återupptagen radering utan att raderade uppgifter återskapas.

**Minsta nya API-yta** utöver PR 05. Använd befintlig rapport för faser och avslut i stället för att duplicera beräkningen i flera endpoints.

| Föreslagen route | Kontrakt |
|---|---|
| GET /calls/{call_id}/assessment | Versionsmärkt bedömning, källa, täckning, evidensreferenser och granskning |
| POST /assessments/{id}/reviews | Acceptera, ändra eller avvisa med orsak och förväntad revision |
| POST /coaching/plans | Agent, beteende, urvalsregler, basperiod, måttversion, mål, övning och uppföljningsdatum |
| POST /coaching/plans/{id}/sessions | Genomförd coachning, tidpunkt, överenskommelse och nästa steg |
| GET /coaching/plans/{id}/progress | Före/efter med täljare, nämnare, undantag, datum och länkar till behöriga exempel |
| POST /coaching/plans/{id}/reviews | Fortsätt, ändra eller avsluta målet med motivering |

Definiera strikta request/response-modeller. Skrivningar kräver idempotens och förväntad revision vid uppdatering. Identiskt återförsök returnerar samma resurs, återanvänd nyckel med annan kropp eller föråldrad revision ger 409. Saknad resurs ger 404, orimlig tidsordning 422. Följ projektets autentiseringsmodell, BFF-tillåtelselista och felkontrakt. Inga nya externa meddelanden.

**Exempel som ska gå att demonstrera.** Mål ”ange ansvarig och tidsram vid väntande återkoppling”. Coachen väljer kundsupport, verifierad agent och en relevant policy där tidsram finns. Lås baslinjen vid genomförd session. Räkna högst en observation per jämförbart samtal. Alla relevanta öppna åtgärder måste ha både ansvarig och godtagbar tidsram. Undanta fel ärendetyp, okänd roll, dubbletter och osäkra slut. Visa skälen. Jämför 4/10 före med 8/10 efter som +40 procentenheter. Illustrativt mål 9/10 är ännu inte nått. Vid 3/3 efter och minimiantal 10 ska status vara ”för tidigt att bedöma”. Påstå inget orsakssamband. Vid korrigerat eller raderat underlag, markera tidigare jämförelse inaktuell och beräkna om med spårbar revidering.

Coachvyn visar evidens → egen bedömning → valt mål → genomförd övning → nästa avstämning. Låt coachen jämföra likartade samtal och öppna både ett positivt exempel och ett utvecklingsexempel. Visa inte personlig ranking utifrån otillräckligt underlag.

## PR 10 · Oberoende utvärdering och återställning

1. Börja under PR 01 med skriftliga bedömningsankare. Två coacher bedömer samma urval oberoende och utan modellens svar. Dokumentera oenighet per kriterium. En utsedd expert avgör konflikt eller märker fallet otillräckligt. Separera kalibreringsbedömningar från telefonistens historik. Metodstöd finns i [Amazon Connect om kalibrering](https://docs.aws.amazon.com/connect/latest/adminguide/calibrations-performance-evaluations.html).
2. Dela utveckling och låst test efter samtals-/ärendegrupp. Kontrollera återanrop, kopior och överlapp. Stratifiera på ärendetyp, inspelningskvalitet, avbrott, vidarekoppling, flera behov och oklara slut. Använd endast godkänt lokalt material utanför Git. Syntetfallen, tidigare överlappande sentimentdata och kandidatens egna R08-utkast duger inte för kvalitetsbeslut.
3. Jämför bas och kandidat på samma samtal med fryst transkript, roller och versionsuppgifter. Kör därefter separat ljud-till-rapport-test så att ASR-fel inte döljs. Blindjämför råd i slumpad ordning på korrekthet, konkret övning, relevans, ton och uppföljningsbarhet. Se [OpenAI om utvärderingsmetoder](https://developers.openai.com/api/docs/guides/evaluation-best-practices).
4. Redovisa per kriterium falska godkännanden, falska avdrag, precision, återkallning, täckning och förväxlingsmatris med alla fyra tillstånd. Redovisa också coachernas samstämmighet, andel verifierade citat och rätt roll, kostnad, p95-latens och antal modellanrop. Jämför andelar över samma möjligheter, inklusive avståenden. Använd parade intervall med omsampling på samtalsnivå. Bestäm stickprovsbehov per relevant feltyp utifrån baslinjen före öppning av testet. För få fall ger ”otillräckligt underlag”.
5. **Föreslagna beslutskrav** att låsa innan testet. Noll nya fel i fasta kritiska fall, noll felkopplade telefonister, noll överlevande fabricerade citat i kontrollfallen, inga policyregressioner. För avslut och styrning krävs färre felaktiga bedömningar per 100 relevanta möjligheter med positiv nedre gräns i parat 95-procentsintervall, fler korrekta bedömningar och högst två procentenheters täckningsförlust. För råd krävs att coacher föredrar kandidaten oftare än basen med statistiskt stöd, redovisa även lika. Inga godkännanden om viktig undergrupp försämras utan utredning. Föreslagen p95-gräns +25 % och oförändrad kundbudget. Separera teknisk säkerhetsvinst från visad kvalitetsvinst.
6. Inför val för coachning v2 separat från diariseringsläget. Förvalt av, därefter lokal skuggjämförelse utan extra externa anrop, larm eller ändrade medarbetarresultat. Aktivering kräver dokumenterat beslut för rätt profil. Vid fel, stäng v2, behåll säkra rättningar från 01–06, markera ogiltiga resultat och återgå till läsbar tidigare vy. Testa avstängning mitt i jobb och efter omstart.

## Verifiering och överlämning per ändring

Kör från projektroten i PowerShell med befintlig miljö. Kontrollera exitkod efter varje kommando och stoppa vid fel. Kör inte live-LLM eller kundljud i CI.

~~~powershell
git status -sb
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:ANALYZER_VALIDATION_MODE = "strict"
$env:SENTIMENT_SKIP_AUDIO = "1"
.venv\Scripts\python -m pytest -q tests/test_agent_performance.py tests/test_compliance_qa.py tests/test_word_turns.py tests/test_llm_response_validation.py tests/test_caching.py tests/test_callcenter_golden.py tests/test_call_logic.py
.venv\Scripts\python scripts/verify_pilot_policy.py
.venv\Scripts\ruff check src tests scripts
.venv\Scripts\ruff format --check src tests scripts
.venv\Scripts\python -m mypy src
.venv\Scripts\python scripts/benchmark_analyzers.py --sentiment-backend heuristic --output reports/analyzer_baseline.json --check-thresholds
.venv\Scripts\python -m pytest tests -q -m "not slow and not lmstudio_live and not cloud_stt" --cov=src --cov-fail-under=80
git diff --check
~~~

Kör dessutom nya tester per PR. För API-ändring kör `make test-api` eller motsvarande jobb i `.github/workflows/ci.yml` med minst 90 % API-täckning. Lägg in nya API-tester i jobbets explicita fillista. Vid kontraktsändring kör följande före snapshot-testerna.

~~~powershell
.venv\Scripts\python scripts/export_openapi.py -o webui/openapi.json
Push-Location webui
npm run generate:types
npm run lint
npm run typecheck
npm run build
npm run test:e2e
Pop-Location
.venv\Scripts\python -m pytest tests/contracts -q
~~~

Synka `webui/src/lib/api/client.ts`, genererat schema, `webui/src/lib/api/paths.ts` och BFF-routen. Kontrollera specifikt att nya vägar inte öppnar labbanrop via BFF. Dokumentera beteende i `docs/API.md`, `CHANGELOG.md` och `docs/ROADMAP.md`. Kör regression för tidigare AUD-01–13. Använd inte lägre trösklar eller borttagna förväntningar för att få grönt.

**Rapportmall till uppdragsgivaren** per leverans

- PR/commit och berörda AUD-ID:n, vilka fall som först föll och vad som nu passerar.
- Före/efter per fall, antal testade, undantagna och ännu ej verifierade fall. Ange syntetiskt, manuellt eller live.
- Kontraktsdiff, påverkan på sparade rapporter och vilka värden som nu är okända.
- Kostnad, integritet, kvarstående risk, återställningstest och nästa beroende.

**Beslut som verksamheten äger före aktivering** är obligatoriska moment per ärendetyp, tillåtna återkopplingslöften, godkänd källa för telefonist och tidsstämpel, behörigheter, lagringstid samt slutliga vikter och kvalitetsgränser. Fortsätt utvecklingen med syntetiska data och markerade förslag medan dessa beslut saknas.
