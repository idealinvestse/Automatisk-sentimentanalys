# Kan coachen lita på beslutet?

## Motgranskning och reviderad genomförandeplan · 14 december 2026

**Beslutsförslag för 45dec6d** Behåll ordinarie flöde. Avvakta med bred aktivering av coaching v2 och individuell måluppföljning. Fortsätt med isolerad utvärdering. Tre saker kan i dag se godkända ut trots att deras förutsättningar saknas. Det gäller kvalitetsbevis, aktivering och måluppfyllelse.

Detta är en revidering av [kapacitetsgranskningen](COACHING_CAPABILITY_REVIEW_2026-12-14.md). Den ersätter ordningsföljden F1–F7. [Kalibreringsreglerna](COACHING_CALIBRATION_RUBRIC.md) är utgångspunkt för befintliga beslutsgränser. Nya krav nedan är förslag. Inga produktionsinställningar har ändrats.

## 1. Vad gick att motbevisa?

Jag körde sex testmoduler med syntetiska data och prövade därefter enskilda funktioner med avsiktligt bristfälliga indata. 60 tester passerade med 244 varningar. Det säger inget om precision på riktiga svenska samtal. Jag har varken granskat externa kalibreringsarkiv eller mätt driftkostnad, skarp API-trafik eller effekten av coachning.

| Prov | Ändring jämfört med kontrollen | Observerat | Krav på nästa version |
|---|---|---|---|
| A1 | Alla tolv fall sattes till syntetiska, olåsta utkast i dev. Krav på låst test var aktivt. | accepted = true | Avvisa som beslutsunderlag även om samtliga svar är perfekta. |
| A2 | Bytte till tolv vinnarröster för två främmande samtals-ID:n, upprepade sex gånger. Blindkrav aktivt. | accepted = true | Avvisa främmande och upprepade röster före beräkning. |
| A3 | Tog bort röster med funktionens normala frivilliga blindkrav. | accepted = true | Tillåt diagnostik men kräv giltig blindjämförelse för aktivering av råd. |
| A4 | Lade första baslinjesvaret före kandidatsvaren för samma samtal och steg. | accepted = true | Avvisa dubbletter oavsett ordning. |
| A5 | Begärde explicit v2 med mode off utan aktiverad nödstoppflagga. | v2_active = true | Samma beslut för direktval och ordinarie väg i drift. |
| A6 | En miss före, tjugo träffar efter baslinjen, inga sessioner, mål 90 %. | target_reached, +100 procentenheter | Visa endast baslinje och att session saknas. |
| A7 | Samma som A6 med comparison_stale satt till true. | Samma målstatus och förändring | Inaktuell jämförelse ska ha företräde. Testa även med giltig session. |

A1–A4 testade utvärderingsfunktionen. De visar att rapportens godkännande kan bli missvisande. De visar inte att rapporten automatiskt aktiverar en profil. A5 är ett separat konfigurationsbeslut. A6–A7 gäller beräkningsfunktionen bakom API:t. Panelen har en varning men kan samtidigt visa positiv målstatus. Ingen webbläsarkörning gjordes.

### Reproduktion för nästa utvecklare

- [Utvärdering](../src/benchmarks/coaching_eval.py#L795) och [testdata](../tests/test_coaching_eval_and_rollback.py#L312). Anropa _valid_test_suite(12) på nytt per prov. Skicka cases, base, cand och blind_votes till compare_coaching_runs med require_locked_human_test=True och require_blind_preferences=True utom i A3. Kontrollkörningen gav accepted utan separata ljudresultat, coachbetyg eller skiljedomar. För A1 valideras varje ändrad modell på nytt med split=dev, source_type=synthetic, annotation_status=draft och locked=False. För A2 använd _make_votes(["foreign1","foreign2"]*6, cand_win_count=12). För A4 använd [base[0]] + cand. Upprepa omvänt och med identiska kopior.
- [Profilbeslut](../src/coaching_rollout.py#L123). Anropa resolve_coaching_v2_decision med CoachingV2RolloutConfig(mode="off"), profile="coaching_support_v2" och explicit_v2_profile=True. Kontrollera även [val av bedömningskort](../src/pipeline.py#L120) separat.
- [Planberäkning](../src/core/coaching_plans.py#L221) och [samtalsfixtur](../tests/test_coaching_plans_api.py#L98). Låt _seed_call returnera dokumenten med unika id och fingerprint. Använd agent_sara, UTC, baslinje 1 mars till 1 april 2026, uppföljning 3 april. Ett samtal 5 mars med owner=False, tjugo 4 april med owner=True, övriga standardvärden. Anropa compute_plan_progress med sessions=[] och växla comparison_stale. Uppföljningsdagen avgränsar inte urvalet i dag. Verksamheten behöver skilja mötesdatum från mätperiodens slut.
- Testkommandot kördes med HF_HUB_OFFLINE=1 och TRANSFORMERS_OFFLINE=1.

~~~powershell
.venv\Scripts\python -m pytest -q --tb=line --disable-warnings tests/test_coaching_v2.py tests/test_conversation_control_closure.py tests/test_coaching_plans_api.py tests/test_coaching_eval_and_rollback.py tests/test_coaching_scorecard_v2.py tests/test_neon_coaching_cases.py
~~~

## 2. Invändningar och ändringar för varje tidigare fynd

### COACH-01 · P0 · Ett godkänt resultat kan bygga på fel underlag

**Invändning.** Mer insamling löser inte A1–A4. [Splitkontrollen](../src/benchmarks/coaching_eval.py#L207) granskar testdelen medan jämförelsen kan räkna alla parade fall. Uppslag per ID skriver över tidigare svar. [Kommandoraden](../scripts/evaluate_coaching_v2.py#L96) skickar röster men kräver inte blindpreferens i jämförelsen. Filers frånvaro i Git säger heller inget säkert om vilka externa data som finns.

**Ändring.** Separera utforskning från aktiveringsbeslut. Lås en lista över exakt förväntade fall, steg, transkript, roller, bedömningsmall och körningsversioner. Avvisa okända, saknade och dubbla nycklar före indexering. Använd samma validerade mängd för varje mått. Knyt blindröst till slumpat par, visningsordning, granskare och version. Räkna flera bedömare av samma samtal som beroende observationer. Kräv två oberoende bedömningar per relevant kriterium och dokumenterad lösning vid oenighet. Kontrollera att facit överensstämmer med dessa beslut.

**Klart när** A1–A4 och tomt test, saknat ljudsteg för ljuddrift, ofullständigt ljudpar, fel version och självröst aldrig kan ge aktiveringsbeslut. En komplett positiv kontroll måste fortfarande passera. En lyckad processkod för diagnostik får inte räcka för aktivering.

### COACH-02 · P0 för uppföljning, P2 för bredd · Ett enda mått kan vara en bra pilot

**Invändning.** Det stora felet är att baslinjens slut får ersätta genomförd coachning. [Beräkningen](../src/core/coaching_plans.py#L238) använder första sessionen i listan och räknar målstatus före aktualitetskontrollen. Fler beteenden skulle sprida felet.

**Ändring.** Bind planrevisionen till en genomförd, tidsvaliderad session. Lås ett separat mätfönster, mål, minsta underlag på båda sidor, urvalsregler och version. Visa i turordning inaktuell, väntar på session, för litet underlag, pågående eller mål uppnått. Dölj aktuell förändring när jämförelsen är ogiltig. Skilj historisk ögonblicksbild från aktuell status. Jämför orundade kvoter. Ändra [API](../src/api/routers/coaching.py#L332), [typad klient](../webui/src/lib/api/client.ts#L1596) och [panel](../webui/src/components/coaching-plans-panel.tsx#L47) tillsammans.

**Klart när** A6–A7, omkastade sessioner, framtida möte, återöppnad plan, sena samtal, radering samt ett värde precis under målet ger rätt resultat i beräkning, API och vy. Behåll pending_owner_and_timeframe tills nästa mått har eget facit.

### COACH-03 · P0 före fleranvändning · En delad nyckel identifierar ingen coach

**Invändning.** Ett nytt fritextfält eller två olika namn bevisar inte oberoende. En lokal enoperatörspilot kan fortfarande användas för övning.

**Ändring.** Härled aktör från verifierad serversession. Begränsa läsning, granskning, ändring och godkännande per uppdrag. Skilj aktör från den telefonist som bedöms. Låt historiska självdeklarationer förbli märkta som sådana. Kräv oberoende skiljedomare vid konflikt. Ingen certifierad kalibrering med delad identitet.

**Klart när** manipulerat reviewer_id, coach_id eller created_by inte byter aktör, samma person inte räknas två gånger och gränser gäller via både direkt API och webbens mellanlager. Telefonisten ska inte få råa kalibreringsbetyg via detaljsvar eller export.

### COACH-04 · P1 · Fraslistor och språkmodeller kan göra samma fel

**Invändning.** Att hitta ett korrekt citat bevisar varken slutsatsen eller frånvaron av en åtgärd. En modell som får se regelns slutsats kan förstärka felet. Talandel är inte ett facit för samtalsstyrning.

**Ändring.** Märk behov, kontrollfråga, bekräftelse, övergång och avslut per delärende. Pröva först regler på minimala kontrastpar. Jämför sedan en självständig semantisk kandidat på samma maskerade repliker. Kräv rätt talare, relevant tur, sammanhang och stöd för slutsatsen. Flagga konflikt för granskning. Vid saknat slut ska systemet avstå från att hävda att en summering saknades.

**Klart när** fallen i avsnitt 3 skiljs åt och kandidaten ger mätbar förbättring på oanvända samtal. Enbart bättre resultat på utvecklingsexemplen motiverar ingen modellkostnad.

### COACH-05 · P1 · Fler poängsteg kan skapa falsk precision

**Invändning.** Fyra beslutstillstånd finns redan. Det är uppfyllelsen inom bedömbara fall som ofta är binär. Ett godtyckligt halvt poängsteg försvårar kalibrering.

**Ändring.** Visa observerbara delar som ansvarig, tid, nästa steg och kundens bekräftelse var för sig. Behåll den befintliga totalpoängen under jämförelsen. Skilj ej tillämpligt från ej bedömbart. Ett och samma fel får inte dra ned flera vikter utan uttryckligt beslut. Kritiska skyldigheter bedöms separat.

**Klart när** två coacher kan särskilja delarna på blindade fall, ett enda missat löfte inte ger dubbla avdrag och osäkert slut varken belönas eller straffas. Lägg bara till poängsteg om coacherna reproducerbart skiljer dem åt och råden blir bättre.

### COACH-06 · P0 · Stäng publiceringsvägarna först

**Invändning.** Explicit profilval är ett medvetet undantag i nuvarande kod. Nödstoppet har företräde i beslutsfunktionen. Det är ändå olämpligt att samma undantag kan ge aktivt resultat i drift. En ifylld beslutsreferens intygar inte innehållet.

**Ändring.** Centralisera tillstånd för profil, direkt kortval och publicering. Tillåt experiment i isolerat läge utan ordinarie historik, export eller planpåverkan. Verifiera godkänt beslutsunderlag med innehållshash, behörig godkännare, profil, giltighetstid och versionsbindning. Ompröva före lagring och vid återanvändning av cache. Nödstopp ska också omfatta redan startade jobb.

**Klart när** A5 samt matrisen off, shadow, active och nödstopp korsad med profil, kortval, cacheträff och omstart är testad. Ogiltigt eller återkallat beslut får aldrig publicera v2. Kontrollera att ordinarie analys fortfarande fungerar. Cache- och samtidighetsfallen är testkrav, inte påvisade incidenter.

### COACH-07 · P1 · Korrekt talarroll och korrekt person är olika frågor

**Invändning.** [Analys av ett samtal](../src/coaching_v2.py#L229) kan vara användbar utan anställnings-ID. Ett verifierat ID garanterar i sin tur inte att varje replik kommer från den personen, särskilt vid överkoppling.

**Ändring.** Separera roll per tur, telefonist per tidsintervall och behörig koppling till plan. Redovisa antal mottagna, användbart transkriberade, rollbestämda, personkopplade och bedömbara samtal per ärendetyp. Följ bortfall och korrigeringar. Tillåt avidentifierad samtalsgranskning när rollen är känd. Blockera individmått vid konflikt. Filnamn får inte ensamt verifiera person.

**Klart när** en överkoppling inte flyttar första telefonistens löfte till nästa, okänd roll inte blir en anmärkning och ändrad tilldelning ogiltigförklarar berörda jämförelser för båda personerna.

### COACH-08 · P0 före bestående personhistorik · Radering måste tåla avbrott

**Invändning.** Fyndet saknade egen leverans i F1–F7. Separata lager är en risk, inte bevis på dataförlust. [Befintlig lagringskod](../src/core/coaching_store.py#L632) har redan stöd för raderingsmarkeringar. Ett fullständigt databasbyte är inte motiverat utan ett reproducerat fel.

**Ändring.** Bryt processen mellan varje skrivning i samtalslager, planlager och härledda kopior. Mät vad som återstår efter omstart. Om luckor finns, registrera först en beständig raderingsbegäran, spärra läsning, upprepa delstegen säkert och stäm av tills samtliga kvitterat. Bevara enbart tillåten minimal revisionsinformation.

**Klart när** dubbla anrop, samtidiga analyser och omstart inte återinför raderade exempel, gamla målbesked eller citat i API, cache och export. Förhindra återpublicering vid återställning.

### COACH-09 · P2 · Återkontakt behöver inte betyda misslyckande

**Invändning.** En utlovad återkoppling kan vara precis rätt åtgärd. En oregistrerad återkontakt kan bero på kanalbyte. En före–efter-skillnad visar inte att coachningen orsakade förändringen.

**Ändring.** Börja med andelen verifierbart hållna löften bland förfallna, spårbara löften. Särredovisa okänt utfall, ännu inte förfallna löften och planerad kontakt. Lås ärendekoppling, mättid, källa och behörighet före CRM-anslutning. Använd sekundärt på gruppnivå. För effektpåståenden krävs separat jämförelsedesign med likvärdig kontrollgrupp.

**Klart när** en planerad återringning, ett nytt ärende, saknad uppföljning och sen registrering ger olika utfall. Avstå från integration om säker koppling eller tillåten lagring saknas.

### COACH-10 · P1 före skuggdrift · Mät merkostnaden där den faktiskt uppstår

**Invändning.** [Skuggkörningen](../src/coaching_rollout.py#L341) analyserar segment igen. Det innebär inte dubblerad taligenkänning eller bevisad dubblering av total kostnad. Skillnaden mellan totalsummor med olika kriterier är svårtolkad.

**Ändring.** Mät helhetens svarstid, kötid, minne och kostnad med och utan skugga på samma last. Sampla deterministiskt över samtalslängd och typ. Jämför bara kompatibla kriterier och spara aggregerade avvikelser utan råtext. Begränsa samtidighet och koppla bort skuggan vid överskriden budget.

**Klart när** bortkopplad, långsam eller kraschad skugga lämnar ordinarie resultat oförändrat, inga extra externa anrop sker utan policybeslut och lastprovet håller avsnitt 4.

## 3. Vad en coach ska kunna göra

Använd följande **syntetiska utvecklingsfall**. Variera talare, negation, ordföljd, ASR-fel och inspelningens slut. Håll dem utanför det låsta testet.

| Samtal | Förväntad bedömning | Fel som ska stoppas |
|---|---|---|
| ”Jag ringer dig i morgon” jämfört med ”Jag kan inte lova att jag ringer i morgon” | Första är ett konkret åtagande om rollen har mandat. Andra är inget löfte. | Samma träff på tid och verb. |
| Kunden säger ”Jag ringer i morgon” | Kundens nästa steg, inget belägg för telefonistens löfte. | Fel ansvarig trots ordagrant citat. |
| ”Jag behöver både ny faktura och adressändring.” Bara fakturan hanteras. | Visa kvarstående behov om hela samtalet är tillgängligt. | Ett löst delärende räknas som full lösning. |
| Kunden förklarar länge. Telefonisten återger problemet, får bekräftelse och föreslår nästa steg. | Belägg för styrning genom avstämning och övergång. | Låg talandel blir automatiskt bristande styrning. |
| ”Då avslutar vi” följs av ”Vänta, beloppet är fortfarande fel.” | Ompröva avslutet från sista öppna behovet. | Första avskedsfrasen avgör. |
| Inspelningen bryts mitt i sammanfattningen jämfört med ett komplett, direkt löst ärende. | Första slutet kan inte bedömas. Andra behöver inte ha tidsatt återkoppling. | Båda ger samma negativa avdrag. |

**Exempel på granskningsbart råd** Vid en verifierad, kvarstående uppgift där telefonisten säger ”Vi hör av oss” ska coachen kunna öppna rätt replik, se vad som fortfarande är oklart och pröva formuleringen ”Vem tar nästa steg och när kan kunden vänta sig besked?” Modellen får inte hitta på en tidsfrist. Nästa mätning gäller bara ärenden där återkoppling faktiskt krävs.

Varje råd ska visa observation, belägg, osäkerhet, en övning och mätbart uppföljningsvillkor. Coachen ska kunna acceptera, korrigera eller avvisa med orsak. Logga originalversion och ändring separat. En korrigering får inte bli oberoende facit för samma jämförelse. Testa också att ett sant citat följt av en felaktig slutsats underkänns och att avstängd LLM ger tydligt märkta lokala observationer.

## 4. Vad räknas som en tydlig förbättring?

1. **Förregistrera försöket.** Välj en primär fråga per förändring, minsta verksamhetsnytta och tolererad risk innan testet öppnas. Dimensionera efter baslinjefel och antal oberoende samtal med relevant möjlighet. Tio par och tjugo möjligheter är tekniska standardvärden, ingen garanti för statistisk styrka.
2. **Lås urvalet.** Håll samma ärende, återkontakter och duplicerat ljud i en och samma delmängd. Separera utveckling, kalibrering och orörd testmängd. Testa nya telefonister eller uppdrag separat om slutsatsen ska omfatta dem. Lagra känsligt material utanför Git. Frys versioner och pseudonyma nycklar. Byt testmängd om resultat använts för trimning.
3. **Pröva facit.** Två coacher bedömer självständigt före modellvisning. Redovisa förväxlingsmatris över fyra tillstånd, rå överensstämmelse, kappa när definierad, antal sällsynta fall och skiljedomar per kriterium. Vid låg samsyn revideras ankarna på kalibreringsdata. En skiljedom döljer inte den ursprungliga oenigheten.
4. **Separera felkällorna.** Jämför först på identiska transkript och roller. Kör därefter samma förregistrerade ljudurval genom lokal ASR och talaruppdelning. Redovisa fel per steg och stoppa ljudaktivering vid otillräckligt ljudunderlag. Tom ASR ska fortsatt ge 422. Maskering och uttryckligt avstängd LLM gäller även i experiment.
5. **Behåll gränserna i rubrikens §5.3.** Noll nya kritiska kontrollfel, felkopplade telefonister, kvarvarande fabricerade citat och policyregressioner. Färre fel per 100 relevanta möjligheter med positiv nedre gräns i parat 95-procentigt intervall, fler korrekta per 100, högst två procentenheters täckningsförlust, inga oförklarade undergruppstapp, statistiskt stödd blindpreferens för råd, p95 högst 1,25 gånger baslinjen och oförändrad kundbudget.
6. **Skydda mot missvisande medelvärden.** Räkna avståenden i samma nämnare och särredovisa felaktig kritik, missade brister och korrekta avståenden. Redovisa vinster, lika och förluster. Gör en känslighetsanalys med grupperade återurval per ärende eller telefonist. Om slutsatsen faller eller en kritisk grupp är för liten, begränsa beslutets omfattning eller samla mer data. Noll observerade fel betyder inte noll risk.
7. **Avgör efter ändringstyp.** En rättad spärr godkänns när motexemplet stoppas och giltiga kontrollfall bevaras. En ny analys kräver även dokumenterad praktisk vinst och kvalitetsgränserna ovan. En ny integration kräver separat nytta och godkänd databehandling. Oklart resultat innebär att befintlig version behålls.

## 5. Leveransordning för Neon

| Leverans | Ansvar och beroende | Konkret leverans och beslut |
|---|---|---|
| 01 · Beviskedja | Backend och test, start direkt | Lägg A1–A4 som röda tester, validera indata och separera diagnostik från aktiveringsrapport. Kontrollera både funktion och CLI. COACH-01. |
| 02 · Driftspärr | Backend och drift, parallellt med 01 | Lägg A5 och beslutsmatrisen först. Blockera driftundantag direkt. Koppla godkännande till 01 innan aktivering. COACH-06. |
| 03 · Måluppföljning | Backend och webb, start direkt | Lägg A6–A7, inför statusordning och kontraktstester. Migrera äldre planer utan att skapa fiktiva sessioner. COACH-02. |
| 04 · Personhistorik | API, lagring och verksamhet, före delad pilot | Prova aktörsbyte, omfördelning och avbrott under radering. Leverera bortfallsrapport och rätta verifierade luckor. COACH-03, 07, 08. |
| 05 · Kalibrering | Coachansvarig och utvärderare, förbered direkt | Besluta §7, förregistrera urval och samla oberoende facit. Kör 01 på baslinjen. Svag samsyn leder tillbaka till ankarna. COACH-01, 04, 05. |
| 06 · En förändring åt gången | Analys och coach, efter 05 | Prova först avslut med kvarstående uppgift, därefter styrning vid flera behov. Jämför regler, semantisk bedömning och råd var för sig. Utöka planregistret först efter godkänd separat mätning. COACH-02, 04, 05. |
| 07 · Begränsad pilot | Drift och beslutsägare, efter 01–06 | Börja med lastprov och skugga. Aktivera bara godkänd profil efter dokumenterat beslut. Öva återgång och kontrollera historiken före utvidgning. COACH-06, 10. |
| 08 · Verkliga utfall | CRM-ägare och coach efter stabil pilot | Testa hållna löften som sekundärt mått. Avsluta spåret om kopplingen till ärende eller nyttan inte håller. COACH-09. |

**Beslut som verksamheten äger** Dokumentera obligatoriska moment per ärendetyp, tillåtna löften, auktoritativ person- och tidskälla, behörigheter, gallring samt vikter och kvalitetsgränser enligt [§7](COACHING_CALIBRATION_RUBRIC.md#7-beslut-som-verksamheten-äger-före-aktivering). Bestäm även minsta praktiska förbättring, mätperiod och vem som får stoppa piloten. Dessa beslut behöver inte försena 01–03.

**Återgång** Vid fel person, fabricerat belägg, policybrott eller återkallat beslut stoppas ny publicering omedelbart. Återgå till senast godkända profil, markera berörda jämförelser inaktuella, kontrollera pågående jobb, cache och exporter och verifiera efter omstart. Återöppna först efter dokumenterad orsaksanalys, nytt regressionstest och nytt beslut. Vid otillräckligt kvalitetsbevis stannar kandidaten i isolerad utvärdering.

## 6. Genomfört (2026-12-14)

- **Fas 01 · Beviskedja (A1–A4)** i [`src/benchmarks/coaching_eval.py`](../src/benchmarks/coaching_eval.py): indexering avvisar dubbla `(call_id, stage)`-nycklar och svar för okända samtal; låst utvärdering räknar uteslutande test-splitten (`non_test_cases_in_locked_eval`, `no_test_cases`); ofullständiga ljudpar ger `unpaired_audio_calls`; blindröster valideras mot parade testfall (främmande/upprepade per coach → `invalid_blind_votes`). CLI ([`scripts/evaluate_coaching_v2.py`](../scripts/evaluate_coaching_v2.py)) kräver blindpreferenser när `--require-locked-test` används (ny flagga `--require-blind-preferences`). Regressionstester `test_red_team_a1_*`, `test_red_team_a2_*`, `test_red_team_a4_*`.
- **Fas 02 · Driftspärr (A5)** i [`src/coaching_rollout.py`](../src/coaching_rollout.py): explicit profilval följer samma grind som ordinarie väg — `off` förblir av, `shadow` ger skuggning utan publicering, `active` kräver godkänd profil + beslutsreferens. Regressionstest `test_red_team_a5_explicit_profile_follows_rollout_gate`. Befintliga opt-in-tester kör nu med godkänd aktiv konfiguration.
- **Fas 03 · Måluppföljning (A6–A7)** i [`src/core/coaching_plans.py`](../src/core/coaching_plans.py): efter-fönstret börjar vid tidigaste giltiga sessionen i `[baseline_end, follow_up_date]` (aldrig `sessions[0]`, aldrig baseline-slut som ankare); utan giltig session visas `waiting_for_session` utan efter-rate/delta; samtal efter `follow_up_date` utesluts (`after_follow_up_window`); statusordning inaktuell > väntar på session > för tidigt > mål/pågående med dold förändring vid inaktuell jämförelse; målprövning på orundade kvoter. Regressionstest `test_red_team_a6_a7_session_required_and_stale_precedence`.

- **Fas 04 · Personhistorik, identitet och radering (COACH-03/07/08)**: ny [`src/api/operator_actor.py`](../src/api/operator_actor.py) + `SENTIMENT_OPERATOR_ID` i [`src/api/settings.py`](../src/api/settings.py). Är identiteten konfigurerad stämplas alltid den på granskningar (`actor_source` på `CoachReviewEvent`), planer, sessioner, planbeslut och tilldelningar; självgranskning, självplan, egen session och eget planbeslut blockeras med 422. Okonfigurerad miljö behåller klientdeklarerat läge men markeras öppet `client_declared`. Verklig omtilldelning anropar `mark_agent_plans_stale` för båda agenterna (`agent_reassigned`). Radering skriver tombstone först ([`src/api/routers/calls.py`](../src/api/routers/calls.py)): bedömningsendpointen döljer tombstonade samtal även när samtalsfilen ännu finns kvar efter ett avbrott, och upprepad radering är idempotent. Regressionstester `test_fas04_*` i [`tests/test_coaching_plans_api.py`](../tests/test_coaching_plans_api.py). Begränsning: utan verklig användarsession (en operatörsnyckel) är rollbehörighet per person fortsatt beroende av att driftsättaren konfigurerar `SENTIMENT_OPERATOR_ID`; flera samtidiga coacher kräver senare autentiserade sessioner.

Kvarstår enligt planen: fas 05 (kalibrering mot verkliga coacher), 06 (en förändring åt gången), 07 (begränsad pilot/lastprov), 08 (verkliga utfall).
