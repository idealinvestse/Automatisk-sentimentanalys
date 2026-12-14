# Vem sa vad? Reviderad plan för svensk samtalsanalys

Beslutsunderlag 2026-12-13. Planen gäller lokal efteranalys. Inga nya motorer
är aktiverade. Målet är färre felaktigt tillskrivna kund- och agentrepliker
vid användbar täckning. En säkrare reservväg får införas separat som
skyddsåtgärd utan att beskrivas som bättre talarigenkänning.

## Vad som ändrar den gamla planen

| Antagande | Motexempel och beslut |
|---|---|
| Två kanaler ger två kända roller | Vidarekoppling, konferens, eko och dubblerad mono förekommer. [Twilio](https://www.twilio.com/docs/voice/api/recording) beskriver hur flera deltagare kan blandas på en kanal. Behåll kanal, talaridentitet inom samtalet och roll som tre olika uppgifter. |
| En exklusiv tidslinje löser överlapp | [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) ger en användbar enkel tidslinje men mixar själv flerkanalsljud till mono. Bevara även samtidiga talare. En ensam transkriberad röst kan inte avslöja orden från en andra röst som ASR missat. |
| Byt alla modeller samtidigt | Lokalt finns WhisperX 3.7.4, pyannote.audio 3.4.0 och Torch/Torchaudio 2.8.0+cu128. Paketmetadata för WhisperX kräver pyannote-audio under 4. Kör version 4 separat. Lokal GPU rapporterade 12 227 MiB. Minnesbehovet under last är omätt. |
| Svensk ordjustering måste läggas till | Installerad WhisperX har redan VoxRex för svenska. KB-alias byts däremot mot large-v3 i både installation och körning. [KBLab](https://huggingface.co/KBLab/kb-whisper-large) visar en fungerande modellkombination. [WhisperX](https://github.com/m-bain/whisperX) beskriver begränsningar vid överlapp och ord utan tidsmarkering. Mät modellval och tidsjustering separat. |
| ONNX innebär fri distribution och drift offline | [Sherpa-ONNX](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html) visar separata artefakter för segmentering och röstrepresentation. [Originalvikterna](https://huggingface.co/pyannote/segmentation-3.0) har egna åtkomstvillkor. Dokumentera ursprung, version, kontrollsumma, licens och villkor för varje vald fil. Prova ny process utan nät efter provisionering. |
| Lägre DER eller tcpWER bevisar rätt roll | Med genomgående ombytta agent- och kundetiketter kan bästa permutation ändå bli perfekt. [MeetEval](https://github.com/fgnt/meeteval) används för cpWER/tcpWER. Utvärdera fasta roller med en egen, separat kontroll. |

Tidigare siffror för separation, WER-vinst, minnesmarginal och trösklar
för korrelation, ordgränser och konfidens är hypoteser. De får inte
användas som utlovad prestanda eller förvalda produktionsvärden.

## Beslutsregel för varje kandidat

1. Frys versioner, ljudurval, normalisering, jämförelsemetod, belastning
   och gränser innan låst test öppnas. Kör samma samtal genom båda vägarna.
   Jämför först med nuvarande version och därefter med senast godkända steg.
2. En referensenhet är en manuellt markerad meningsbärande replik med start,
   slut, roll och flaggor för överlapp samt kritiska besked. Två granskare
   märker oberoende ett delurval och löser oenighet före test. Lägg alla
   varianter av ett samtal i samma del. Separera om möjligt även agenter
   och inspelningskällor. Kanalspår är stöd för annotering, aldrig ensamt facit.
3. Matcha ord tidsbegränsat och i ordning utan att använda förutsagd roll.
   Spara kopplingen till referensreplik. En blandad replik med fel roll på
   ett avgörande ord räknas fel även om majoriteten är rätt. Markera
   avgörande ord före modellkörningen. I övrigt krävs att fler än hälften
   av referensorden har samma tilldelade roll. Den rollen avgör rätt eller
   fel. Utan majoritet eller med saknat avgörande ord är repliken obesvarad.
   Rapportera fel på enskilda ord separat. Markera
   otydligt facit separat. Saknade svar, avbrutna jobb och UNKNOWN
   ligger kvar i nämnaren för täckning. Räkna extra och dubblerade ord i WER.
4. Redovisa rätt, fel och obesvarade per 100 bedömbara repliker. Felandel
   bland besvarade = fel / (rätt + fel). Täckning = (rätt + fel) / alla.
   Noll besvarade ger odefinierad felandel. Rapportera per roll, inspelningstyp,
   överlapp och överlämning. Mät även andelen QA-beslut med rätt talare och
   rätt textbelägg, samt falska avdrag, uteblivna bedömningar och gratispoäng.
5. Föreslagen första kvalitetsgräns för talartilldelning är minst 20 procent
   relativ minskning av fel per 100 repliker, högst två procentenheters
   tapp i täckning och högst en procentenhets ökning av WER. Kräv att
   andelen rätt av alla bedömbara repliker ökar och att ett parat
   95-procentigt bootstrapintervall för felminskningen utesluter noll.
   Sampla hela samtal, aldrig enskilda ord. Vid noll baslinjefel prövas
   i stället förregistrerad täckningsvinst utan nya fel. Om baslinjen
   avstår helt används den äldre mätvägen som separat jämförelse.
   Exempelvis underkänns en kandidat som går från 95 rätt och 5 fel
   till 95 rätt, 4 fel och 1 okänd. Ingen ytterligare replik blev rätt.
6. Förändringar som endast avser hastighet ska i stället sänka p95-tiden
   med minst 20 procent vid oförändrat analysresultat. För kvalitetssteg
   föreslås högst 25 procent högre p95 på samma värd. Redovisa kall/varm
   start, realtidsfaktor, minnestopp, fel och samtidig last. Inga nya
   okontrollerade modellbyten, datautsläpp, minnesfel eller felaktiga
   kritiska besked i verifieringsfallen. Blockera försämrade delgrupper
   från aktivering. Små eller osäkra underlag ger fortsatt skuggläge.

Gränserna ovan är förslag att låsa med pilotägaren. Fem ljudfiler räcker
för funktionstest. Dimensionera kvalitetstestet utifrån observerad variation
mellan samtal och minsta relevanta effekt. Välj mellan kandidater på
utvecklingsdelen. Använd ny låst testdel efter ändringar som styrts av testutfallet.

## Arbetsordning och leveranser

Varje rad kan genomföras som separat PR. P0 och P1 kan påbörjas direkt.
P2 kräver P0. P3 och P4 kräver P1 och P2 och prövas oberoende.
P5 kräver en verifierad talartidslinje. P6 kräver en godkänd kandidat.

| Steg | Leverans och berörd kod | Godkänt när |
|---|---|---|
| P0. Skydda data | Testa en syntetisk markör i text, ord, egenskaper, maskeringshändelser, delresultat, API, loggar och fångade modellförfrågningar. Granska `src/llm/pii_redactor.py`, `src/llm/schemas.py`, `src/pipeline_steps.py`. Separera lokalt råunderlag enligt pilotpolicy från maskerade resultat. | Ingen markör lämnas i maskerade objekt. Vid fel stoppas extern analys. Kontrollera även uppgifter som delas över två ord eller turer. |
| P1. Mät först | Utöka `src/benchmarks/audio_runner.py` med fast rollutvärdering och utfall per samtal. Bevara misslyckanden. Frys dagens lokala KB-Whisper och en referens som avstår vid osäkerhet. | Testfallen perfekt, omkastade roller, alla okända, tom ASR och dubblerad kanal får förväntat utfall. Spara lokal jämförelserapport utan råtext. |
| P2. Säkert grundläge | Ersätt alternering i `src/diarization.py` med UNKNOWN utan akustiskt stöd. Behåll VAD för talaktivitet. För vidare källa, överlapp, rått stöd och orsak via `src/core/models.py`, `src/transcription/base.py` och API. Skilj ASR-säkerhet från talarstöd och rollstöd. | Metadata överlever serialisering. En paus byter aldrig talare av sig själv. Ej bedömbart ger varken godkänt, underkänt eller larm. Testa QA, API, CLI och webui tillsammans. Tom ASR ger fortfarande 422. |
| P3. Kanalväg om materialet motiverar det | Inventera format före nedmixning i lokala `AsrRouter`. Prova separat kanal-ASR endast när källa och signal stödjer det. Behåll gemensam tidsaxel. Jämför först utan filtrering. | Omvänd kanalordning, fördröjd kopia, tyst kanal, musik, överhörning och konferens ingår. Oklar kanal går till monovägen. Inga dubbla besked. Inför överhörningsfilter endast efter separat vinst. |
| P4. Monoväg | Jämför befintlig pyannote 3.1 när tillgänglig, en fixerad Sherpa-ONNX-kombination och Community-1 i isolerad miljö. Samma ASR och ordtider. Prova automatisk talarräkning mot tvång till två i en separat körning. | Välj enklaste motor som klarar beslutsregeln. En vinnare per relevant ljudtyp räcker. Mät Windows offline, minnesbrist, saknade vikter och misslyckad initiering. Undvik flera samtidiga GPU-modeller som standard. |
| P5. Ord till turer | Använd befintliga ordtider och spara originalsegment oförändrade. Skapa separat turvy med ordindex. Vid lika stöd, överlapp eller saknad tid tillåts okänd. Testa därefter KB-alias i både `src/install/asr_assets.py` och `src/transcription/whisperx.py`. | Samma text, ordordning och stabila referenser vid ren tilldelning. Ingen dubblering. Testa särskilt korta ja/nej, belopp, negationer och sena besked. Jämför ordtider med handmärkta gränser. |
| P6. Lokal skuggkörning | Kör kandidaten utan effekt på operatörsresultat, externa anrop, larm eller ordinarie CallStore. Separera modell- och konfigurationsfingeravtryck. Aktivera endast för godkänd ljudtyp med lokal funktionsflagga. | Låst test godkänt, skillnader granskade, återgång testad med pågående jobb. Vid fel återgå till verifierad motor eller UNKNOWN. Aldrig automatisk molnväxling. |

### Körbara första kontroller

Första ändringen blir ett reproducerande test i `tests/test_pii_redactor.py`.
Lägg samma påhittade adress i segmenttext och tidsstämplat ord. Stäng av
NER med en testdubbel. Kör tidig maskering och kontrollera den serialiserade
rapporten, inklusive händelser och ord. Bekräfta först att testet fallerar.
Behåll sedan tidsintervallen med maskerad ordtext eller utelämna ordtexten
när säker mappning saknas. Exponera bara typ, position och ersättning
i vanliga maskeringshändelser. Kontrollera återläsning av äldre rapporter.

Kör från projektroten i befintlig PowerShell-miljö. Kommandona kontrollerar
dagens funktioner. P1 kan nu testas lokalt enligt nedan.

```powershell
.venv\Scripts\python -m pip check
.venv\Scripts\python scripts/verify_pilot_policy.py
.venv\Scripts\python -m pytest -q tests/test_pii_redactor.py tests/test_call_logic.py tests/test_customer_turns.py tests/test_diarization.py tests/test_audio_benchmarks.py tests/test_compliance_qa.py tests/contracts
```

### Risker att testa vid integration

- I ett lokalt syntetiskt test maskerade `apply_early_pii_redaction` texten men
  ordlistan och den serialiserade maskeringsloggen innehöll originalvärdet.
  Det visar en risk i representationen. Ingen extern överföring har påvisats.
- En rundtur med `Segment.from_dict(...).to_dict()` tappade `speaker_confidence`.
  Överlappskvoten är ingen kalibrerad sannolikhet. Kräv separat mätning av
  precision vid olika nivåer av täckning innan trösklar används.
- Ny segmentering kan passera gränserna vid fyra och sex segment i
  `src/analysis/ccp.py` och `src/pipeline_steps.py`. Kontrollera oförändrad
  LLM-behörighet, analysval, kostnad och QA-underlag vid oförändrade ord.
- Bevara kundupplösning från originalfilen. Undvik dubbla anrop när WhisperX
  redan har tilldelat talare. En kanal som misslyckas får inte döljas som
  ett komplett samtal. Rensa kanalernas temporärfiler även vid avbrott.

### Utanför första leveransen

Ingen lagring av agenters röstprofiler, LLM-omskrivning av talaretiketter,
automatisk flytt vid skiljetecken eller bortfiltrering av korta svar. Ett
”ja” kan vara samtalets viktigaste besked. Överväg varje teknik separat först
när felanalysen visar ett kvarstående problem som den kan lösa.


## Genomförande 2026-12-13

P0–P2 har en första implementation med syntetiska tester. P0 omfattar
maskering av ord och loggposter. P2 behåller UNKNOWN utan talarstöd.
Vid utebliven talaktivitet skapas inga fiktiva tidsintervall. Ej bedömbara
kriterier undantas från QA-poäng. Granska alltid viktad täckning.

P1 jämför två lokala körningar med samma ljud. Använd anonymiserade id:n
och förvara referensfilen utanför Git. Exempel på syntetiskt format

~~~yaml
calls:
  - call_id: demo01
    audio_path: demo.wav
    audio_duration_s: 3
    split: dev
    turns:
      - {turn_id: t1, speaker: A, start: 0, end: 1, role: agent, text: Hej}
      - {turn_id: t2, speaker: B, start: 1.2, end: 3, role: customer, text: Min faktura}
~~~

~~~powershell
python -m src.evaluate audio diarize-eval referens.yaml --baseline abstain --candidate pyannote --output rapport.json
~~~

Byt ut exemplet mot lokalt ljud och manuellt tidsatta turer. Ange unika
talar-id:n inom samtalet för DER. Rollerna bedöms separat utan omkastning.
Referensen abstain avstår från talaretiketter men kör ASR. Heuristic avstår
också numera och återskapar inte den gamla alterneringen. För historisk
jämförelse behövs sparade utfall eller tidigare kodversion. Ett byte till
reservmetod under pyannote räknas som fel. Minnesmåttet avser Python,
inte GPU. Ingen automatisk aktivering sker.

Alla sex lokalt inventerade WAV-filer var mono. P3 avvaktar verifierade
separata kanaler. P4 och senare kräver ett manuellt annoterat underlag.
Ingen kvalitetsvinst på riktiga samtal har fastställts.

### P4. Monokandidat Sherpa-ONNX och första lokala proben (2026-12-13)

- **Paket och miljö**: `sherpa-onnx 2.0.4` tillagt som valfritt beroende (`diarize-onnx` i `pyproject.toml`) utan att röra `torch 2.8.0+cu128`, `torchaudio 2.8.0+cu128`, `whisperx 3.7.4` eller `pyannote.audio 3.4.0`.
- **Fixerade och verifierade ONNX-artefakter** (`src/install/diarization_assets.py`, lokal cache under `cache/diarization/sherpa-onnx/` + `manifest.json`):
  - Segmentering: `speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0` (uppströms `pyannote/segmentation-3.0`, **MIT** med uppströms attribuering/villkorsnotis), arkiv SHA-256 `24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488`, extraherad `model.onnx` SHA-256 `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079`.
  - Röstinbäddning: `speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k` (uppströms `iic/speech_campplus_sv_en_voxceleb_16k`, **Apache-2.0**), SHA-256 `98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5`.
- **Ren offlineverifiering i ny process** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, blockerad `socket.socket`): `090932.wav` (`118,88 s`, mono 8 kHz `pcm_alaw`) diarize-kördes lokalt utan nätverk på `8,35 s` (`RTF ~0,070`, `init_error=None`).
- **Lokal 5-fils monoprob på RTX 5070** (`python -m src.evaluate audio diarize-probe --pack sv_callcenter --device cuda`, samma `KBLab/kb-whisper-large` + ordtider på CUDA med `1 069,49 MiB` ASR-VRAM-topp och `1 087,33 MiB` delad lokal CUDA-topp; `sherpa_onnx` körd på CPU för enkelmodellmarginal; `smoke_sv_billing.wav` hoppades över via `skip_ml: true`; noll råtext i `reports/audio_diarize_probe_local.json`):

| Förval | OK / Filer | Kall (s) | Varm medel (s) | Medel-RTF | Python-topp (MiB) | Tilldelade % | QA-bedömbara |
|---|---:|---:|---:|---:|---:|---:|---:|
| `heuristic:auto` | 5 / 5 | 0,654 | 0,430 | 0,017 | 48,76 | 0,0 % | 0 / 5 |
| `sherpa_onnx:auto` (`threshold=0,5`) | 5 / 5 | 9,670 | 2,176 | 0,080 | 18,74 | 100,0 % | 5 / 5 |
| `sherpa_onnx:2` (tvång till 2) | 5 / 5 | 9,623 | 2,139 | 0,079 | 18,20 | 100,0 % | 5 / 5 |
| `pyannote:auto` | 0 / 5 | 1,347 | 0,436 | - | 28,17 | - | 0 / 5 |
| `pyannote:2` | 0 / 5 | 0,597 | 0,433 | - | 23,66 | - | 0 / 5 |

- **Viktiga observationer från proben**:
  - `sherpa_onnx:auto` vid obearbetat `threshold=0,5` på 8 kHz telefoni (`pcm_alaw`) översplittade `090932.wav` till 7 talare och `103330.wav` till 3 talare samt slog ihop `091922.wav` till 1 talare; med tvång `num_speakers=2` hittades 2 talare och både agent- och kundroller på alla 5 filer.
  - Samtidigt flaggades `overlap_segments` inom befintliga långa ASR-segment på 4 av 5 filer under `sherpa_onnx:2`, vilket bekräftar att **P5 (ord-till-turer)** krävs innan roll- eller QA-kvalitet kan bedömas.
  - `pyannote` misslyckades kontrollerat på alla 5 filer utan tyst kreditering (`huggingface-hub 1.23.0` avvisade `use_auth_token` från `pyannote.audio 3.4.0`, och dessutom gav HF-kontot `403 GatedRepoError` på `pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0` och `pyannote/speaker-diarization-community-1`).
- **Spärr mot aktivering**: Standardläget förblir `"heuristic"` (`UNKNOWN` utan akustiskt stöd). P4-beslut kräver fortfarande manuellt annoterade `ReferenceCall`-turer utanför Git (R08) samt jämförelse efter P5 (och med HF-godkänd pyannote / isolerad 4.x-miljö om aktuellt).

### P5. Ord till turer och KB-Whisper i WhisperX

- **Ord-till-talare & spårbar vy (`src/core/models.py`, `src/core/word_turns.py`, `src/diarization.py`, `src/pipeline.py`)**:
  - `Word` bär nu valfria tidsstämplar (`start: float | None`, `end: float | None`) samt ordnivå-metadata (`speaker`, `speaker_confidence`, `speaker_source`, `speaker_reason`, `overlap`, `overlap_speakers`). `cloud_deepgram.py` skyddar `start`/`end` mot `None`.
  - `assign_speakers_to_word_dicts` kopplar ord till diariseringsintervall, håller saknade tidsstämplar som `UNKNOWN` (`speaker_reason="missing_word_timestamp"`), fångar överlappning (`"simultaneous_overlap"`, `"equal_overlap"`) och bevarar korta svar (`"Ja"`, `"Nej"`).
  - `build_word_turns` bygger en ren, sekundär turvy (`results["word_turns"]`, schema `word_turns_v1`) **efter** PII-maskering så att originalets ASR-segmentantal för `ccp.py` (`< 4`) och LLM-routning (`>= 6`) förblir oförändrat.
- **Riktig `KBLab/kb-whisper-large` i WhisperX (`src/transcription/whisperx.py`, `src/install/asr_assets.py`)**:
  - Tog bort tyst nedgradering av `kb-whisper`/`kblab` till generisk `large-v3`; `_resolve_for_whisperx` och `_download_whisperx` laddar nu `KBLab/kb-whisper-large` tillsammans med `KBLab/wav2vec2-large-voxrex-swedish` för ordjustering.
  - `_segments_from_whisperx_raw` bevarar saknade ordtidsstämplar som `None`, och `wmodel.transcribe` filtrerar kwargs mot faktisk signatur samt swappar `wmodel.options` med `dataclasses.replace` + återställning i `finally`.
- **Verifierad P5-probe offline på RTX 5070 (`sv_callcenter`, 5 mono 8 kHz `pcm_alaw` WAV-filer, `HF_HUB_OFFLINE=1`, 0 textläckor, `source_segment_count_preserved_all=True`)**:

  | ASR-motor + modell | Diarisering | Mean word assigned | Mean word UNKNOWN | Overlap-ord | Saknade ord-ts | Mean ordturer | QA-bedömbara | Diar warm latency / RTF | Peak GPU (VRAM) |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `faster` (`kb-whisper-large`) | `heuristic:auto` | 0,0 % | 100,0 % | 0 | 0 | 1,0 | 0/5 | 0,474 s / 0,0187 | 1 087 MiB |
  | `faster` (`kb-whisper-large`) | `sherpa_onnx:auto` | 94,5 % | 5,5 % | 16 | 0 | 9,8 | 5/5 | 2,667 s / 0,0972 | 1 087 MiB |
  | `faster` (`kb-whisper-large`) | `sherpa_onnx:2` | 93,2 % | 6,8 % | 18 | 0 | 10,0 | 5/5 | 2,666 s / 0,0972 | 1 087 MiB |
  | `whisperx` (`kb-whisper-large` + `voxrex`) | `heuristic:auto` | 0,0 % | 100,0 % | 0 | 0 | 1,0 | 0/5 | 0,539 s / 0,0200 | 2 290 MiB |
  | `whisperx` (`kb-whisper-large` + `voxrex`) | `sherpa_onnx:auto` | 93,6 % | 6,4 % | 27 | 0 | 12,8 | 5/5 | 3,194 s / 0,1125 | 2 290 MiB |
  | `whisperx` (`kb-whisper-large` + `voxrex`) | `sherpa_onnx:2` | 92,2 % | 7,8 % | 29 | 0 | 12,8 | 5/5 | 2,978 s / 0,1105 | 2 290 MiB |

  Per fil med `sherpa_onnx:2` ökade `whisperx` (`kb-whisper-large` + `voxrex`) granuläriteten jämfört med `faster` (`090932.wav`: 28 → 35 ordturer, `104207.wav`: 5 → 12 ordturer) och fångade fler överlappande ord som `UNKNOWN` (29 vs 18 totalt), till priset av ~2,5–2,9 GB ASR-VRAM (`asr_peak_gpu_mb` per fil upp till 2 925 MiB vs ~1 069 MiB för `faster`).
- **Spärr före P6 och aktivering**: Standardlägena förblir `"heuristic"` och `"faster"`. Övergång till P6 (parallell skuggkörning och slutligt motorval) är fortsatt blockerad av **R08** tills en manuellt annoterad `ReferenceCall`-korpus utanför Git finns på plats för mätning av verklig talar-DER och roll-F1.

### P6. Lokal skuggkörning, funktionsflagga och R08-underlag

- **Skugg- och utrullningsmotor (`src/diarization_shadow.py`, `src/install/config_schema.py`, `src/pipeline.py`, `src/transcription/base.py`, `scripts/verify_pilot_policy.py`)**:
  - `UserConfig.diarization` (`DiarizationRolloutConfig`) och `ShadowDiarizationConfig` startar **fail-closed**: `mode="off"`, `primary_backend="heuristic"`, `candidate_backend="sherpa_onnx"`, `candidate_num_speakers=2`, `approved_audio_types=[]` (tom lista — ingen ljudtyp aktiveras automatiskt) och avvisar icke-lokala/moln-backends.
  - `resolve_effective_diarization_decision` tar en låst ögonblicksbild per jobb före ASR (`primary_fingerprint` vs `candidate_fingerprint` med SHA-256 över modell + konfig + `sherpa-onnx/manifest.json`), så en rollback (`SENTIMENT_DIARIZATION_MODE=off`) under pågående körning aldrig bryter pågående jobb medan efterföljande jobb omedelbart faller tillbaka till `heuristic` (`UNKNOWN`).
  - Vid skuggläge (`mode="shadow"`) körs `run_shadow_comparison` efter operatörens rapport utan att ändra `CallAnalysisReport`, utan externa LLM-anrop, utan moln-ASR, utan larm och helt isolerat från `{state_dir}/calls/`. Avvikelser utan råtext sparas via `ShadowDiffStore` under `{state_dir}/shadow_diarization/` (`schema: "diarization_shadow_diff_v1"`).
  - I `src/transcription/base.py` bevarar misslyckad icke-heuristisk diarisering `UNKNOWN` samt explicit reservmetadata (`fallback_backend="heuristic"`, `fallback_from`, `speaker_assigned=False`) utan tyst molnväxling.
- **Verifierad live-skuggkörning offline på RTX 5070 (`sv_callcenter`, 5 mono 8 kHz WAV-filer, `HF_HUB_OFFLINE=1`, `faster` + `kb-whisper-large` → `sherpa_onnx:2`)**:
  - Resultat från `python -m src.evaluate audio diarize-shadow`: `total_records=5`, `candidate_ok_count=5`, `candidate_error_count=0`, `qa_status_changed_count=5` (`not_evaluable` → `failed`), `mean_delta_assigned_word_ratio=+0,9324` (`+93,24` procentenheter), `mean_delta_word_turns=+9,0`, `source_segment_count_preserved=True` på 5/5 filer, separata fingeravtryck (`12d281432907781b` vs `c9004171e39088b3`) och `0` text- eller PII-läckor i `ShadowDiffStore`-filerna.

  | Fil | Ljudtyp | OK | Skugg-tid (s) | Tilldelade ord (Primär → Kand) | Ordturer (Primär → Kand) | QA-status (Primär → Kand, poäng) |
  |---|---|---|---:|---:|---:|---|
  | `090932.wav` | `mono` | OK | 18,848 | 0,0 % → 84,9 % | 1 → 28 | `not_evaluable` → `failed` (24,8) |
  | `091922.wav` | `mono` | OK | 2,894 | 0,0 % → 93,9 % | 1 → 5 | `not_evaluable` → `failed` (24,8) |
  | `100545.wav` | `mono` | OK | 6,033 | 0,0 % → 93,1 % | 1 → 8 | `not_evaluable` → `failed` (24,8) |
  | `103330.wav` | `mono` | OK | 5,233 | 0,0 % → 100,0 % | 1 → 4 | `not_evaluable` → `failed` (24,8) |
  | `104207.wav` | `mono` | OK | 6,538 | 0,0 % → 94,3 % | 1 → 5 | `not_evaluable` → `failed` (20,0) |

- **Nästa steg för R08 & aktiveringsbeslut (`audio diarize-init-ref`)**: Skapa ett lokalt, ej incheckat `ReferenceCall`-utkast med `build_reference_call_skeletons` (som vägrar skriva i spårade mappar som `docs/` eller `samples/`), granska roll/tidsgränser manuellt i `data/import/` och kör sedan fast rollutvärdering:

  ```powershell
  python -m src.evaluate audio diarize-init-ref --pack sv_callcenter --output data/import/r08_reference_draft.yaml
  # Granska och justera talarroller/överlapp manuellt i data/import/r08_reference_draft.yaml, kör därefter:
  python -m src.evaluate audio diarize-eval data/import/r08_reference_draft.yaml --baseline heuristic --candidate sherpa_onnx --candidate-num-speakers 2
  ```

#### R08-utkast genererat lokalt, cirkulär genomgångskörning (2026-12-14)

- Utkastet genererades offline till gitignorerade `data/import/r08_reference_draft.yaml` (absoluta lokala sökvägar och råtext — får aldrig checkas in): 5 samtal, 51 turer (29/5/8/4/5), roller agent/kund/unknown per samtal 9/8/12, 2/2/1, 4/2/2, 2/2/0 respektive 2/2/1.
- `audio diarize-eval` kördes mot utkastet (`heuristic` mot `sherpa_onnx:2`, samma `kb-whisper-large` offline): baslinjen avstår från alla 35 bedömbara turer (0 rätt, 0 fel, täckning 0,000); kandidaten återgav 34 av 35 turer (97,14 rätt/100, 0 fel, täckning 0,971, 1 obesvarad), WER oförändrad (0,2058), cpWER 0,843 → 0,222 och inga nya kritiska fel. Rapportens `accepted=True` gäller **endast** denna cirkulära genomgångskörning — utkastet genererades av kandidaten själv och uppfyller inte beslutregelns krav på manuellt annoterat facit. Ingen aktivering sker.
- Kandidatens `mean_der=0,6933` trots turmatchning förklaras av utkastets form: turnerna `UNKNOWN` räknas som tredje referenstalare som hypotesen aldrig producerar, och referensens ordtursspann utesluter pauser som diariseringssegmenten täcker (hypotesens falsklarm). Manuell R08-annotering ska därför sätta verkliga talar-id:n på alla turer (ingen `UNKNOWN`-talare) och helst segmentomfång i stället för ordomfång, annars överskattas DER systematiskt.
- Nästa steg kvarstår: mänsklig genomlyssning av utkastet (roller, överlapp, oklara turer flaggas som `ambiguous`), därefter låst test på ny delmängd innan `mode="active"` ens övervägs.

#### Stabilisering efter review AUD-01–AUD-05 (2026-12-14)

- **AUD-01 (QA-belägg)**: `QAScorer` poängsätter regelkriterier mot ordturer från `build_word_turns` (`src/compliance_qa.py::_qa_turns`) i stället för segmentets dominanta talare; LLM-transkriptet märks per ordtur. Regressionstester bevisar att kundens ”beklagar” i ett delat segment inte ger agenten empatipoäng, medan agentens egna ord fortfarande gör det.
- **AUD-02 (QA-audit)**: `_audit_qa_outcome` kräver att förväntad roll och alla förväntade substrings finns i samma `evidence_span`; lösa `evidence`-strängar utan talare räcker aldrig.
- **AUD-03 (PII)**: `_redact_cross_segment_boundaries` prövar kompakt sammanfogning utan teckenbegränsning och körs som förpass på originaltexterna före per-segmentmaskering (annars kunde svansen av ett personnummer ätas som telefonnummer). Testet delar e-post och personnummer vid varje teckenposition.
- **AUD-04/AUD-05 (grind)**: `compare_diarization_runs` underkänner `<5` parade samtal, `<15` bedömbara turer, latens `<=0`/ogiltig WER och saknad p95-latens med explicita orsaker. `ReferenceCall` bär `annotation_status` (`draft` som standard) och `locked`; `compare_diarization_baselines(..., production=True)` kräver dessutom `human_verified` + låst + test-split. Fem ljudfiler räcker fortsatt bara för funktionstest — trösklarna är golv, inte styrkebevis, och pilotägaren bör höja dem inför aktivering.
