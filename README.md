# Ladder Telemetry & Replay Studio (v0.0.3)

Helyben futtatható, interaktív webalkalmazás és asztali alkalmazás (`.exe` / `.dmg`) egér-létrateszt videók elemzéséhez, szinkronizált 2D „digitális iker” animálásához, kézi félrelépés- és kapu-validáláshoz, valamint H.264 MP4 és CSV/JSON exportáláshoz.

## Főbb funkciók
- **Bemenetek:** Kalibrált `ladder_model.json`, videófájl (`.mp4`, `.mts`, `.mov`, `.avi` — automatikus H.264 MP4 preview transzkódolás FFmpeg-gel), valamint opcionális külső `tracking_data.json` (YOLO-pose / DeepLabCut kulcspontok is) vagy beépített elemző pipeline.
- **Kameramódok (`tracker.py`):**
  - **Statikus kamera:** 4 referenciapontból számított egyszeri homográfia.
  - **Mozgatott kamera (ArUco):** Képkockánkénti homográfia `cv2.aruco.ArucoDetector`-ral és optikai áramlás tartalékkal.
  - **Mozgatott kamera (Marker nélküli):** Lucas-Kanade optikai áramlás + `ladder_model.json` fokpozícióihoz igazított 1D élprofil-korrelációs sodródás-korrekció.
- **Modell-alapú félrelépés-detektálás (`slip_detector.py`):** Szomszédos létrafokok közötti résekben (`rung[i].x_mm` .. `rung[i+1].x_mm`) vizsgálja a végtag-elmozdulást / rés-protrúziót legalább $N$ képkockán át.
- **3 sávos szinkronizált telemetria UI (`static/`):**
  1. **Valóság:** `<video>` + átlátszó overlay Canvas (ki/bekapcsolható létramodell, egér/mancsok, félrelépés-kiemelés).
  2. **Digitális Iker:** Torzításmentes 2D létra, Start/Cél kapu, `camera_fov_mm` kiemelés, animált egér + mancsok + mozgáspálya és kattintható hibatérkép-pinek.
  3. **Telemetria HUD & Idővonal:** Digitális stopper (`0.000 s`), sebességadatok, élőben rajzolódó sebességgrafikon, `Space` / `0.1x–1x` / `←` `→` vezérlés, kapu-finomhangolás és félrelépés-szerkesztő (`S` gyorsbillentyűvel).
- **Export (`renderer.py`, `models.py`):** Osztott képernyős vagy Digitális Iker + HUD H.264 MP4 export (`1x` / `0.5x`), valamint Excel / OriginPro kompatibilis UTF-8 BOM CSV és JSON export.

## Futások és mérés
- Egy felvétel több átfutást is tartalmazhat: a program automatikusan **futásokra bontja** (`models.detect_runs`). Egy futás akkor kezdődik, amikor az egér teste végleg elhagyja a start zónát (testközép > startvonal + 40 mm), és akkor ér véget, amikor az orra eléri a célvonalat. 0,5 s-nál hosszabb követés-kiesés (pl. az egeret visszaviszik) megszakítja a futást.
- Ha a kamera nem látja a célkaput (pl. oldalnézet, csak a létra egy része látszik), a mérés a **látható szakasz végéig** tart (képszél − 15 mm); ezt a `Goal_Gate_Visible = False` jelzi a CSV-ben.
- A félrelépés-jelöltek csak a futások alatt számítanak; a felületen a *Futás* választóval lehet a futások között váltani, a CSV külön „Futások (Runs)” táblát tartalmaz.
- A beépített OpenCV-detektor csak a fokvonal **alá** nyúló, a test alatti résekben látható kitüremkedést tekinti félrelépésnek (a farok, felemelt mancs, ágaskodás, start-doboz nem számít).

## Architektúra
- `launcher.py` — Asztali `.exe` / `.dmg` belépési pont (helyi szerver indítása + böngésző megnyitása + leállító ablak)
- `app.py` — FastAPI backend (`0.0.0.0:8001`), háttérfeladatok (`BackgroundTasks`) és munkamenet-kezelés
- `tracker.py` — Kameraregisztráció és cserélhető egér-detektor (`BaseMouseDetector`, `OpenCVMouseDetector`, `ExternalPoseDetector`)
- `slip_detector.py` — Félrelépés-detektor (`ModelBasedSlipDetector`)
- `renderer.py` — Képkockánkénti MP4 telemetria-renderelő (OpenCV + Pillow + FFmpeg)
- `video_utils.py` — Videó-probing, H.264 transzkódolás és `FFmpegVideoWriter`
- `models.py` — Sémanormalizálás, metrikák és CSV/JSON export
- `static/` — Tiszta HTML5, CSS3 és Vanilla JS + HTML5 Canvas felület (build lépés nélkül)

## Telepítés és indítás forrásból
```bash
pip install -r requirements.txt
python3 app.py
```
Indítás után nyisd meg a böngészőben: `http://localhost:8001`

## Asztali kiadás (.exe és .dmg)
A `.github/workflows/build.yml` workflow minden `v*` tag (`v0.0.3`, stb.) pusholásakor automatikusan lefordítja a teszteket követően:
- **Windows x64:** `LadderReplayStudio.exe`
- **macOS:** `LadderReplayStudio_macOS.dmg`

## Tesztek futtatása
```bash
python3 -m unittest discover -s tests -v
```

## Változásnapló

Lásd [`CHANGELOG.md`](CHANGELOG.md).
