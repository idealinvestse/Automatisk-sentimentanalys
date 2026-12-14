# Granskning av coachkapaciteterna — underlag för förbättringsplan

**Datum:** 2026-12-14 · **Bas:** `main` efter PR 10 (`45dec6d`) · **Status:** Granskningsrapport, inga kodändringar

Syftet är att ge ett beslutsunderlag för nästa förbättringsplan för coachning:
bedömningskort, coachrekommendationer, utvecklingsplaner, kalibrering och
utrullning. Rapporten skiljer genomgående på **teknisk säkerhet** (systemet
kan inte tillskriva fel person, fabricera citat eller ge reservpoäng) och
**bevisad coachkvalitet** (bedömningarna stämmer med erfarna coacher på
verkliga samtal). Det första är i huvudsak verifierat. Det andra är inte
visat ännu.

## 1. Metod och verifierat underlag

Granskningen bygger på kodläsning av hela coachkedjan samt körda kontroller:

| Kontroll | Resultat vid granskningen |
|---|---|
| Neon-baslinje (`scripts/neon_coaching_baseline.py`) | 22/22 godkända, 0 öppna gap, 0 ej implementerade |
| Riktade coachtester (`test_coaching_v2`, `test_conversation_control_closure`, `test_coaching_plans_api`, `test_coaching_eval_and_rollback`) | 19 godkända, 0 fel |
| Tidigare full verifiering (PR 07–PR 10) | Full snabb svit, api-test ≥ 90 %, WebUI/E2E gröna enligt leveransrapporter |

Alla 22 baslinjefall (K01–K22) är **syntetiska**. Det finns fortfarande inget
låst, mänskligt verifierat telefonikorpus i repot (DATA-01 saknas), och
R08-utkastet är kandidatgenererat. Varje slutsats om verklig precision i
denna rapport är därför markerad som obevisad.

## 2. Coachkedjan i dag

```text
Transkript + ordturer (verifierade talare)
        │
        ├── conversation_control  (behov, fasordning, frågeloop, 7 dimensioner)
        ├── call_closure          (lösningsstatus, ägarskap/tidsram, överlämning)
        ├── active_listening m.fl. (lokala signaler)
        ▼
QA-bedömningskort coaching_support_v2 (9 kriterier, 100 p, täckningsspärr 80 %)
        │  + separata kritiska skyldigheter (dokumentation m.fl.)
        ▼
coaching_v2 (max 2 prioriterade råd, styrkor, hänvisning eller otillgängligt)
        │
        ├── Bedömningsrevisioner + coachgranskning (overlay, oföränderlig)
        ├── Utvecklingsplaner i SQLite (före/efter, 1 beteende)
        └── Agenthistorik (endast verifierad telefonistkoppling)
Utrullning: UserConfig.coaching_v2 off/shadow/active, skuggdiff, rollback
Kalibrering: två coacher, Cohens kappa, expertbeslut, blind A/B, låst testgrind
```

## 3. Kapacitetsinventering

| Kapacitet | Läge | Kommentar |
|---|---|---|
| Tre-läges QA (godkänd/underkänd/ej bedömbart) | Fungerar | Täckning rapporteras separat; v2-kortet spärrar godkännande under 80 % täckning |
| Ordtur-baserade belägg | Fungerar | Kundens ord kan inte ge agenten poäng; belägg binds till tur-ID |
| Samtalsstyrning (`conversation_control`) | Fungerar, smal | 7 dimensioner, men behovstaxonomi på 7 fraslistor och binära beslut |
| Avslut (`call_closure`) | Fungerar, smal | Sekvensberoende ägarskap/tidsram; fraslistor för löften och bekräftelser |
| Coachrekommendationer (`coaching_v2`) | Fungerar, avgränsad | Max 2 råd, endast från v2-kriterier + empati-reserv; per samtal, ingen trendinmatning |
| Kritiska skyldigheter | Fungerar | Separat spår utanför totalpoängen, avsett för verksamhetsregler |
| Coachgranskning av bedömning | Fungerar, svag identitet | Overlay med revisioner; granskar-ID är fritext med standard `"coach"` |
| Utvecklingsplaner | Fungerar, ett beteende | Endast `pending_owner_and_timeframe` kan följas upp före/efter |
| Agenthistorik/trender | Fungerar, gated | Kräver verifierad agentkoppling; okänd agent ger inga mått |
| Kalibrering (kappa, blind A/B) | Maskineri klart, oanvänt på riktig data | Ingen verklig dubbelbedömning har körts |
| Utrullning/skugga/rollback | Fungerar | Standard `off`; skugga utan LLM/larm; rollback ogiltigförklarar revisioner |
| Aktivering i produktion | Blockerad | Kräver låst test + beslutspost; 6 verksamhetsbeslut öppna (rubrik §7) |

## 4. Styrkor att behålla

1. **Ingen falsk precision.** `not_evaluable`, täckning och spärrar är
   genomgående; systemet avstår hellre än gissar (`src/compliance_qa.py`,
   `src/core/conversation_control.py`, `src/agent_performance.py`).
2. **Belägg före poäng.** Rekommendationer kräver verifierade citat med rätt
   talare och turankare (`src/coaching_v2.py::_verified_evidence_refs`);
   overifierade LLM-förslag degraderas öppet till `unverified_legacy`.
3. **Ingen dubbelbestraffning.** Varje beteende ägs av exakt ett kriterium
   (`claimed_behaviors` i `src/compliance_qa.py::_evaluate_v2_criterion`).
4. **Separation av ansvar.** Kalibreringsbetyg kan strukturellt inte hamna i
   agenthistorik (`CoachRating.calibration_only`), och skuggkörning kan inte
   ändra operatörsresultat (`src/coaching_rollout.py`).
5. **Återställbarhet.** Bedömningar är revisionerade och kan ogiltigförklaras
   utan att skriva om historik (`src/core/assessment_review.py`).

## 5. Fynd (prioriterade)

### COACH-01 🔴 Ingen bevisad giltighet på verkliga samtal
All verifiering är syntetisk. Kappa-/blindverktygen i
`src/benchmarks/coaching_eval.py` har aldrig matats med verkliga
dubbelbedömningar, trösklarna i bedömningskortet är platshållare
(rubrik §7), och urvalsberäkningen (`required_sample_size_for_error_rate`)
är inte kopplad som grind till blindgrinden (som nöjer sig med
`min_pairs=10`). **Risk:** systemet kan vara internt konsistent men
systematiskt fel mot erfarna coacher, och ingen märker det.

### COACH-02 🔴 Utvecklingsplaner stödjer bara ett beteende
`CreateCoachingPlanInput.behavior` är bokstavligen låst till
`pending_owner_and_timeframe` (`src/core/coaching_plans.py:48`), och
uppföljningsmåttet är hårdkodat till detsamma
(`_evaluate_pending_owner_timeframe`). En coach kan alltså inte planera och
följa upp empati, behovsanalys, avslut eller dokumentation — trots att
bedömningskortet mäter dem. Detta är den största funktionella luckan.

### COACH-03 🔴 Granskaridentitet är självdeklarerad
`reviewer_id`/`coach_id`/`created_by` är fritext med standardvärdet
`"coach"` (`src/api/routers/coaching.py:60`), bakom en enda delad
API-nyckel. Det går inte att visa vem som ändrade en bedömning, hindra en
agent från att granska sig själv, eller spärra behörigheter per roll.
Planen pekade själv ut detta som svagaste länken för K18/K25-flödet.

### COACH-04 🟠 Deterministiska kärnan är fraslistor
Behov identifieras med sju svenska ämneslistor plus nyckelord
(`_TOPIC_PATTERNS` i `src/core/conversation_control.py`), avslut med
fraslistor för löften/bekräftelser (`src/analysis/call_closure.py` via
`src/core/conversation_control.py`). Omformuleringar, dialekt och
ASR-felstavningar faller utanför; utan LLM (skuggläge, pilotpolicy) finns
ingen semantisk reserv. Precisionen mot verkligt tal är helt omätt.

### COACH-05 🟠 Binära kriteriebeslut ger grov coachsignal
v2-kriterierna returnerar nästan alltid 1.0 eller 0.0 per kriterium
(`src/compliance_qa.py::_evaluate_v2_criterion`). Det finns ingen
delpoäng för delvis genomfört beteende, så två mycket olika samtal får
samma kriterieutfall och råd. Bra för reproducerbarhet, svagt som
coachunderlag — och det driver de binära före/eftermåtten i planerna.

### COACH-06 🟠 Explicit profilval kringgår utrullningsgrinden
`resolve_coaching_v2_decision` aktiverar v2 fullt ut så snart anroparen
explicit väljer profilen `coaching_support_v2`, oavsett `mode`,
godkända profiler eller beslutspost (`src/coaching_rollout.py:144`).
Det är dokumenterat som opt-in, men varje API-anropare som kan sätta
profil kan därmed publicera v2-bedömningar som operatörsresultat utan
det godkännande som `active`-läget kräver.

### COACH-07 🟠 Allt står och faller med manuell agentkoppling
Rekommendationer, historik och planer kräver verifierad
agenttilldelning; okänd agent ger `not_evaluable` överallt. Kopplingen
sker manuellt via `PATCH /calls/{call_id}/assignment`. I verklig drift
är täckningsgraden för kopplingen okänd — risken är att coachkedjan är
korrekt men nästan aldrig aktiv på riktiga samtal.

### COACH-08 🟡 Dubbla lagringsspår utan gemensam transaktion
Bedömningsrevisioner ligger i CallStore (JSON), planer i SQLite
(`src/core/coaching_store.py`), skuggdiffar i egen katalog. Kaskadradering
är hanterad, men det finns ingen transaktion eller avstämning mellan
spåren; en krasch mellan skrivningar kan lämna planer som pekar på
revisioner som inte finns (de markeras då inaktuella i efterhand).

### COACH-09 🟡 Ingen koppling till verkligt utfall
Inget i coachkedjan valideras mot ärendets faktiska utfall (CRM-status,
återkontakt, CSAT). `resolution_probability` och planmåttet är interna
textmått. Utan utfallskoppling kan förbättringsplanen inte visa att
coachning ändrar resultat, bara att textmönster ändras.

### COACH-10 🟡 Skuggkörning duplicerar hela analysen
Skuggan kör en andra full pipeline per samtal och lagrar bara aggregerade
mått (`run_coaching_v2_shadow_comparison`). Latens mäts men ingen
kostnads-/latensbudget spärrar fortsatt skuggning, och diffarna saknar
kriteriedetaljer — så skuggdata räcker inte för att förklara *varför*
v1 och v2 skiljer sig per kriterium.

## 6. Vad som INTE är problem (verifierade icke-fynd)

- Kundord ger inte agentpoäng; överlapp och bestridda turer spärrar i
  stället för att gissa (K04, K15, K19–K22 i baslinjen).
- LLM-förslag utan verifierbart citat blir aldrig godkända råd (K11, K17).
- Avbrutna/raderade samtal kan inte återuppstå via sena jobbresultat
  (AUD-07/AUD-08, tidigare etapp).
- Skugglläget gör noll LLM-anrop och avger noll larm (PR 10-tester).

## 7. Rekommenderad inriktning för förbättringsplanen

| Fas | Innehåll | Motiveras av |
|---|---|---|
| F1 | Bygg låst verkligt korpus (DATA-01): dubbelblind coachbedömning, kappa per kriterium, expertbeslut om oenighet | COACH-01 |
| F2 | Generalisera planbeteenden: låt planer välja kriterium/mått från bedömningskortet med samma före/efter-hygien | COACH-02 |
| F3 | Verifierad coachidentitet och rollbehörighet för granskning/planer (ersätt fritext-ID) | COACH-03 |
| F4 | Mät och höj agentkopplingens täckning i drift; rapportera andel bedömbara samtal som KPI | COACH-07 |
| F5 | Skärp eller ersätt fraslistor där F1 visar fel: delpoäng per kriterium, semantisk reserv bakom flagg | COACH-04, COACH-05 |
| F6 | Koppla planutfall till minst ett verkligt utfallsmått (återkontakt/ärendestatus) som sekundärt mått | COACH-09 |
| F7 | Stäng profilkringgången (COACH-06) och kriteriedetalja skuggdiffar inom integritetsramen (COACH-10) | COACH-06, COACH-10 |

F1 är förutsättningen för allt annat: utan uppmätt överensstämmelse med
coacher är F2–F7 optimering av ett ovaliderat mått. De sex öppna
verksamhetsbesluten i `docs/COACHING_CALIBRATION_RUBRIC.md` §7 måste
fattas av uppdragsgivaren innan F1 kan låsas.

## 8. Öppna frågor till verksamheten

1. Vilka ärenden ska ha obligatoriska moment (dokumentation, identitet,
   samtycke) — och vilka är bara rekommendationer?
2. Vem får granska/ändra bedömningar, och får agenten se råa coachbetyg
   från kalibrering? (Nej enligt nuvarande design — bekräfta.)
3. Vilken agentkälla är auktoritativ (telefonisystem, schema, manuell)?
4. Vilket utfallsmått får lagras och kopplas (CRM, återkontakt, CSAT)?
5. Hur länge sparas kalibreringsbetyg och skuggdiffar?

## 9. Samlad bedömning

Coachkapaciteten är **tekniskt välbyggd men empiriskt obevisad**.
Skydden mot felaktig coachning (fel person, fabricerade belägg,
reservpoäng, historikförorening) är starkare än i de flesta jämförbara
system. Svagheterna ligger i bredd (ett planbeteende, sju ämnen,
binära beslut), identitet (självdeklarerade granskare) och framför
allt i avsaknaden av verkligt valideringsunderlag. Nästa plan bör
därför börja med mätning mot människor, inte med fler analysatorer.
