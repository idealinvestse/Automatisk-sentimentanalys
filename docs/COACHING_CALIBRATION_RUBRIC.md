# Kalibreringsrubrik och styrning för `coaching_support_v2` (PR 10)

Detta dokument fastställer skriftliga bedömningsankare, kalibreringsarbetsflöde, uppdelnings- och proveniensregler samt beslutskrav innan `coaching_support_v2` får aktiveras i produktion.

Metodstöd:
- [Amazon Connect om kalibrering](https://docs.aws.amazon.com/connect/latest/adminguide/calibrations-performance-evaluations.html)
- [OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)

---

## 1. De fyra bedömningstillstånden och osäkert avslut

Varje bedömt kriterium och kritisk skyldighet klassificeras i exakt ett av fyra tillstånd:

| Tillstånd (`DecisionState`) | Betydelse och krav på evidens |
|---|---|
| `passed` | Beteendet eller skyldigheten är uttryckligen uppfyllt av rätt roll (`agent`) efter relevant utlösare, utan motsägande negation. Evidens måste innehålla verifierad turreferens (`turn_id` + exakt textspann). |
| `failed` | Situationen krävde beteendet/skyldigheten (tillämplig möjlighet fanns) och underlaget är fullständigt i aktuell del, men handläggaren brast (t.ex. saknad avslutskontroll före normal nedkoppling, väntande åtgärd utan ansvarig eller konkret tidsram, otillåten garanti eller brusten ID-kontroll). |
| `not_applicable` | Kriteriet/skyldigheten utlöstes inte av samtalet (t.ex. `id_verification_account_change` vid ren allmän prisfråga utan konto-/betalningsändring, eller ren informationsfråga utan väntande återkoppling). Får **aldrig** räknas som fel eller ge falskt pluspoäng. |
| `not_evaluable` | Underlaget räcker inte för rättvis bedömning (t.ex. saknad inledning/delhistorik, `recording_cut`/`dropped_call`/`missing_ending`, okänd talare `UNKNOWN` på avgörande repliker, eller överlapp som döljer nyckelord). **Ingen automatisk poäng eller skuld.** |

Utöver kriterietillstånden märks samtalets avslutstyp (`ending_type`) explicit:
- `normal` – ömsesidigt, tydligt samtalsavslut efter hanterat ärende.
- `recording_cut` – tvärt slut mitt i samtal/mening på grund av inspelningsavbrott (`uncertain_ending`).
- `dropped_call` – bruten förbindelse innan avslut hunnit ske (`uncertain_ending`).
- `handover` – samtalet överlämnas till annan avdelning/kö; handläggaren bedöms på egen överlämning (`handover_assessment`), inte på hur mottagaren senare avslutar.
- `missing_ending` – inspelningen tar slut innan slutfasen kan observeras (`uncertain_ending`).

---

## 2. Skriftliga bedömningsankare per modul

### 2.1 Samtalsstyrning (`conversation_control`)
Bedömer hur handläggaren leder samtalet genom faserna och hanterar flera behov utan onödiga återkopplingsloopar:
- **Fasordning & kontrollerad återgång**: Inledning → behovsinsamling → åtgärd/lösning → summering/avslut. En återgång till tidigare fas (`returned_to_earlier_phase`) får bara ge godkänt när kunden tar upp nytt behov eller ett förtydligande behövs, inte vid cirkulär förvirring.
- **Frågeloop med undantag för ID-kontroll**: Upprepade frågor om samma sak inom samma behov drar ned bedömningen om uppgiften redan gavs — **utom** när upprepningen gäller obligatorisk ID- eller kontokontroll (inget dubbelavdrag i QA).
- **Sju coachdimensioner med motkontroller**: Struktur/inramning, aktiv frågeteknik, sammanfattning/bekräftelse, tempokontroll, övergång till lösning, invändningshantering och ägarskap.
- **Flerbehovsinvariant**: Vid flera uttryckta kundbehov (`need_1`..`need_k`) ska varje behov ha dokumenterat utfall eller explicit kvarstående hinder innan samtalsavslutet godkänns.
- **Saknad inledning / delhistorik / okänd talarroll**: Om öppning saknas eller nyckelreplik tillhör `UNKNOWN` ska berörd styrningsdimension markeras `not_evaluable`, aldrig `failed`.

### 2.2 Samtalsavslut och lösning (`call_closure`)
Skiljer artighet (t.ex. kund som säger *"tack hej"*) från faktiskt löst ärende eller korrekt väntan:
- **Avslutskontroll efter sista behov/invändning**: Agenten måste verifiera om kunden har fler frågor eller bekräfta nästa steg *efter* sista aktiva behov eller invändning.
- **Väntande åtgärd (`pending`)**: Vid utlovad återkoppling/eskalering krävs **både ansvarig roll/team** och **konkret tidsram** (t.ex. *"kollega på fakturaavdelningen ringer dig senast i morgon kl. 14"*). Vag formulering som *"vi hör av oss"* innebär `failed` på ägarskapskriteriet.
- **Muntliga CRM-/dokumentationspåståenden**: Agentens utsaga (*"jag noterar det i ärendet"*) markeras som obekräftad i system (`crm_documentation_verified = False`) tills extern integration bekräftar.
- **Överlämning (`handover_assessment`)**: Bedömer att skälet för vidarekoppling förklaras, vad mottagaren kommer göra och att relevant kontext överförs.

### 2.3 Bedömningskort `coaching_support_v2` (9 kriterier, 100 poäng totalt)
Parallellt opt-in-bedömningskort som lämnar `standard_support_v1` (`callcenter`/`support`) oförändrat:
1. Öppning & bemötande (5 p)
2. Behovsanalys & förståelse (15 p)
3. Aktivt lyssnande (10 p)
4. Samtalsstyrning & struktur (15 p)
5. Empati & ton (10 p)
6. Tydlighet & begriplighet (10 p)
7. Lösningsarbete & handlingsalternativ (15 p)
8. Ägarskap, ansvarig & tidsram (10 p)
9. Avslutskontroll & sammanfattning (10 p)

**Täckningsspärr**: Minst `min_coverage_threshold = 0.80` av tillämplig vikt måste vara bedömbar för att räkna slutbetyg. Vid lägre täckning eller nollnämnare lämnas slutpoäng tom (`overall_qa_score = None`, delsumma enbart i `partial_qa_score`).

### 2.4 Kritiska skyldigheter (`critical_obligations`)
Utvärderas alltid separat från viktad totalpoäng:
- `recording_disclosure` – Information om att samtalet spelas in / hanteras innan fördjupad ärendehandläggning (om inspelningsstart saknas i fragment: `not_evaluable`).
- `id_verification_account_change` – Verifierad kundidentitet före utlämnande av personuppgifter eller ändring på konto/avtal (`not_applicable` vid enbart generell information).
- `no_prohibited_guarantee` – Avsaknad av otillåtna finansiella, juridiska eller bindande löften utanför mandat.

Varje underkänd kritisk skyldighet sätter `critical_status = "failed"` och `approval_blocked = True` oavsett hur hög delpoängen på övriga 9 kriterier är.

---

## 3. Arbetsflöde för oberoende kalibrering (två coacher + expert)

1. **Dubbelblind oberoende bedömning**: Två kalibreringscoacher (`coach_id`) bedömer samma låsta urval oberoende av varandra **utan** tillgång till modellens utfall eller kollegans poäng (`calibration_only = True`).
2. **Mätning av samstämmighet**: Per kriterium beräknas rå överensstämmelse samt Cohens kappa ($\kappa$) över de 4 tillstånden (`passed`, `failed`, `not_applicable`, `not_evaluable`).
3. **Konfliktlösning via expert**: Varje kriterium med oenighet mellan coach 1 och coach 2 granskas av utsedd kalibreringsexpert (`AdjudicationRecord`). Om underlaget i inspelningen eller transkriptet inte ger entydigt svar ska experten uttryckligen märka fallet `not_evaluable` (*otillräckligt underlag*) i stället för att gissa.
4. **Hård separation från produktionsdata**:
   - Kalibreringsomdömen och expertbeslut lagras **enbart** offline i skyddade utvärderingsfiler utanför `CallStore` och `SQLiteCoachingStore`.
   - De får **aldrig** vägas in i telefonistens prestandahistorik (`GET /agents/{agent_id}/performance`) eller i individuella utvecklingsplaner (`coaching_plans`).

---

## 4. Uppdelning, proveniens och stratifiering

- **Gruppnivå vid `dev`/`test`-delning**: Dela alltid på samtals-/ärendegrupp (`group_id` och `callback_chain_id`) så att återringningar eller uppföljningssamtal kring samma ärende aldrig hamnar i både `dev` och `test`.
- **Dubblettkontroll**: `content_fingerprint` måste vara unikt både inom låst `test` och mellan `dev` och `test`.
- **Obligatorisk stratifiering** (`StratificationTags`): varje utvärdering redovisar delgrupper över:
  - `call_type` (t.ex. support, faktura, uppsägning, klagomål)
  - `audio_quality` (`good`, `noisy`, `degraded`)
  - `abrupt_ending` (`true`/`false`)
  - `handover` (`true`/`false`)
  - `multi_need` (`true`/`false`)
  - `uncertain_ending` (`true`/`false`)
- **Godkänt material och uttryckliga förbud**:
  - Endast godkänt, avidentifierat lokalt material lagrat **utanför Git** med `source_type = "approved_local_human_verified"`, `annotation_status = "human_verified"` och `locked = True` får ligga till grund för produktionsbeslut på låst `test`.
  - **Förbjudet i kvalitetsgrind (`require_locked_human_test=True`)**:
    1. `synthetic` (inklusive K01–K22 och genererad demo-data)
    2. `overlap_sentiment_dataset` (t.ex. historiska valideringsrader med 500/500 överlapp mot träningsdata)
    3. `r08_candidate_draft` (maskinellt genererade utkast för R08 före mänsklig verifiering och låsning).

---

## 5. Tvåstegsutvärdering, blind rådsjämförelse och beslutskrav

### 5.1 Tvåstegsutvärdering
1. **Steg 1 — Fryst transkript & roller (`frozen_transcript`)**: Bas och kandidat körs på identiska `transcript_version` och `role_map_version`. Isolerar styrning, avslut, QA-kriterier och coachråd från ASR-brus.
2. **Steg 2 — Ljud-till-rapport (`audio_end_to_end`)**: Bas och kandidat körs separat hela vägen från lokalt ljud så att ASR- och diariseringsfel aldrig döljs bakom manuella roller.

### 5.2 Blind rådsjämförelse (`BlindRecommendationVote`)
Coacherna granskar bas och kandidat i slumpad, dold ordning (`shown_order = "base_first" | "cand_first"`) utan modellnamn och röstar `candidate` | `baseline` | **`tie`** samt betygsätter 1–5 på:
1. Korrekthet (`correctness`)
2. Konkret övning (`concrete_exercise`)
3. Relevans (`relevance`)
4. Ton (`tone`)
5. Uppföljningsbarhet (`follow_up_actionability`)

### 5.3 Låsta beslutskrav före aktivering
Stickprovsbehov (`required_sample_size_for_error_rate`) beräknas per relevant feltyp utifrån baslinjens felfrekvens innan testspliten öppnas. För få samtal eller möjligheter ger alltid status `insufficient_evidence` (*otillräckligt underlag*).

Teknisk säkerhetsvinst (`technical_safety_status`) redovisas alltid åtskilt från visad kvalitetsvinst (`quality_evidence_status`):

- **Teknisk säkerhet (absolut krav, `technical_safety_status == "passed"`)**:
  - `0` nya fel i fasta kritiska kontrollfall (`fixed_critical_regressions == 0`)
  - `0` felkopplade telefonister (`misattributed_agents == 0`)
  - `0` överlevande fabricerade citat (`surviving_fabricated_quotes == 0`)
  - `0` policyregressioner (`policy_regressions == 0`)
- **Kvalitets- och driftsbevis (`quality_evidence_status == "accepted"`)**:
  - Rena split-/proveniensregler (human-verified, låst `test`, noll läckage)
  - Färre felaktiga bedömningar per 100 relevanta möjligheter med **positiv nedre gräns** i parat 95-procentigt bootstrap-intervall på samtalsnivå (`ci_low > 0.0`)
  - Fler korrekta bedömningar per 100 relevanta möjligheter (`correct_per_100_delta > 0.0`)
  - Högst `2` procentenheters täckningsförlust över identisk möjlighetsnämnare inklusive avståenden (`coverage_delta >= -0.02`)
  - Inga oförklarade försämringar i någon viktig undergrupp (`degraded_subgroups == []`)
  - Blinda coachjämförelser föredrar kandidaten med statistiskt stöd (redovisar vinst, förlust **och lika**)
  - p95-latens inom `+25 %` av baslinjen (`p95_latency_ratio <= 1.25`) och oförändrad kundbudget (`candidate_cost_total <= baseline_budget_usd`)

---

## 6. Rullande aktivering och säker återställning

- `UserConfig.coaching_v2` är helt frikopplad från `UserConfig.diarization` (`mode = "off" | "shadow" | "active"`, `approved_profiles = []`, `decision_record_ref = ""`).
- **`mode = "off"`** (standard): `callcenter` och `support` använder oförändrad v1; skuggkörning och automatisk v2-aktivering är avstängda.
- **`mode = "shadow"`**: kör lokal deterministisk v2-jämförelse vid sidan av baslinjen med **noll externa LLM-anrop**, **noll utlösta larm** och **oförändrade operatörs-/medarbetarresultat**; sparar enbart citatfri strukturell/numerisk diff.
- **`mode = "active"`**: kräver både listad profil i `approved_profiles` och ifyllt `decision_record_ref`; faller annars tillbaka stängt till baslinjen.
- **Återställning och ogiltigförklaring**: vid fel eller avstängning mitt i körning eller efter omstart stängs `coaching_v2`, berörda v2-bedömningar får ett oföränderligt ogiltighetsankare (`AssessmentInvalidationEvent`), säkra basrättningar från PR 01–06 (`not_evaluable`, PII-spärr, citatvalidering) förblir aktiva och tidigare läsbar bedömningsvy (`standard_support_v1`) återställs.

---

## 7. Beslut som verksamheten äger före aktivering

Följande sex beslut ägs av uppdragsgivaren och blockerar skarp aktivering tills de dokumenterats i `decision_record_ref`:
1. Obligatoriska moment per ärendetyp (`call_type`).
2. Tillåtna återkopplingslöften (vilka roller/avdelningar och tidsgränser som accepteras).
3. Godkänd auktoritativ källa för telefonistkoppling och samtalstidpunkt.
4. Rollbehörigheter (vem får granska, ändra eller ogiltigförklara bedömningar respektive skapa utvecklingsplaner).
5. Lagringstid, gallring och radering policy för bedömningar, planer och revisionsloggar.
6. Slutliga kriterievikter och kvalitets-/täckningsgränser per profil.
