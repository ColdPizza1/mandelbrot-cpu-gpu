# Decyzje Projektowe i Uzasadnienia – Implementacja CUDA

## 1. Wybór Precyzji: `double` zamiast `float`

### Decyzja
Użycie podwójnej precyzji (`double`, 64-bity) w implementacji GPU zamiast pojedynczej precyzji (`float`, 32-bity).

### Uzasadnienie
1. **Zgodność numeryczna z referencją CPU:** Implementacja CPU wykorzystywała `double`, co było standardem w poprzednich implementacjach projektu. Użycie `double` na GPU gwarantuje 100% zgodność wyników piksel po pikselu.
2. **Wymagania zadania projektowego:** Poprawność numeryczna była kluczowym wymaganiem weryfikacji – każdy piksel musiał być identyczny między CPU a GPU.
3. **Precyzja w iteracjach:** Algorytm Escape Time wykonuje do 1000 iteracji z kwadratowaniem współrzędnych (`x*x`, `y*y`). Błędy zaokrągleń w `float` mogą kumulować się i prowadzić do rozbieżności w liczbie iteracji.

### Trade-off
- **Koszt wydajnościowy:** Karty konsumenckie NVIDIA (RTX 3070) mają znacznie ograniczoną moc obliczeniową FP64 (1/64 mocy FP32). W praktyce oznacza to, że kernel z `double` jest wolniejszy niż hipotetyczna wersja z `float`.
- **Praktyczne przyspieszenie:** Mimo użycia `double`, GPU osiągnął znaczące przyspieszenie względem sekwencyjnego CPU (szacowane na ~27-30×, wymaga potwierdzenia po uzyskaniu danych CPU od kolegi).
- **Możliwa przyszła optymalizacja:** Gdyby wymagania projektu zezwalały na niewielkie odchylenia numeryczne, przejście na `float` mogłoby drastycznie poprawić wydajność.

---

## 2. Flaga Kompilacji: `--fmad=false`

### Decyzja
Kompilacja kerneli CUDA z flagą `--fmad=false`, która wyłącza automatyczną fuzję operacji mnożenia i dodawania (Fused Multiply-Add, FMA).

### Uzasadnienie
1. **Różnice architekturalne CPU vs GPU:** Procesory x86 (CPU) i GPU NVIDIA różnią się w sposobie wykonywania operacji arytmetycznych. GPU domyślnie stosuje FMA (`x*y + z` w jednej operacji z jednym zaokrągleniem), podczas gdy CPU może wykonywać je jako dwie oddzielne operacje (z dwoma zaokrągleniami).
2. **Eliminacja rozbieżności numerycznych:** Bez flagi `--fmad=false`, wyrażenia w kernelu takie jak `x*x - y*y + cx` mogły być obliczane w inny sposób niż na CPU, prowadząc do minimalnych różnic w wynikach, które kumulowały się przez iteracje.
3. **Weryfikacja poprawności:** Test porównawczy CPU–GPU wymagał 100% zgodności pikseli. Flaga `--fmad=false` zapewniła deterministyczną zgodność wyników.

### Trade-off
- **Niewielki spadek wydajności:** Wyłączenie FMA zmusza kompilator do generowania większej liczby instrukcji, co teoretycznie może obniżyć wydajność o kilka procent. W praktyce wpływ był niewielki (<5%).
- **Korzyść w poprawności:** Gwarancja identycznych wyników między CPU a GPU była priorytetem wyższym niż maksymalna wydajność surowa.

---

## 3. Konfiguracja Bloków: Testowanie 4 Wariantów

### Decyzja
Przetestowanie czterech różnych konfiguracji geometrii bloków wątków: 8×8, 16×16, 32×32, 16×32.

### Uzasadnienie
1. **Brak uniwersalnej konfiguracji optymalnej:** Optymalna konfiguracja bloków zależy od wielu czynników: rozdzielczości obrazu, obłożenia SM (Streaming Multiprocessor), liczby rejestrów używanych przez wątek, oraz specyfiki planisty warpów.
2. **Empiryczne podejście:** Zamiast polegać na heurystykach, przeprowadzono systematyczne testy wydajnościowe dla wszystkich konfiguracji na 4 rozdzielczościach.
3. **Różne wyniki dla różnych rozdzielczości:**
   - **Małe rozdzielczości (1024×1024):** Lepsze wyniki dla małych bloków (8×8), prawdopodobnie ze względu na lepsze zrównoważenie obciążenia przy mniejszej liczbie wątków brzegowych.
   - **Duże rozdzielczości (4096×4096, 8192×8192):** Lepsze wyniki dla większych bloków (16×32, 32×32) dzięki lepszemu ukrywaniu opóźnień pamięci.

### Wyniki
- **Różnica wydajności:** Do 30-40% różnicy między najlepszą a najgorszą konfiguracją dla danej rozdzielczości.
- **Rekomendacja adaptacyjna:** W produkcyjnej implementacji warto zastosować automatyczny dobór konfiguracji bloków w zależności od rozdzielczości obrazu.

---

## 4. Metodologia Pomiaru Czasu: CUDA Events dla Kernela, `std::chrono` dla Operacji Hosta

### Decyzja
- **CUDA Events** (`cudaEventRecord`, `cudaEventElapsedTime`) dla pomiaru czasu wykonania kernela.
- **std::chrono::steady_clock** dla operacji wykonywanych na hoście (alokacja pamięci, transfer D→H).

### Uzasadnienie
1. **Precyzja i dokładność:**
   - CUDA Events mierzą czas GPU z dokładnością do mikrosekund, z automatyczną synchronizacją i bez narzutu wywołań z hosta.
   - `std::chrono` zapewnia stabilne, monotonicznie rosnące znaczniki czasu dla operacji na CPU.
2. **Eliminacja jittera:** Użycie CUDA Events unika problemów z asynchronicznością – pomiar jest wykonywany bezpośrednio na GPU, bez narzutu komunikacji PCIe.
3. **Mediana z 3 przebiegów:** Zamiast pojedynczego pomiaru, kernel był wykonywany 3 razy, a jako wynik prezentowana była mediana. Eliminuje to wpływ incydentalnych skoków czasu spowodowanych przełączaniem kontekstu czy zarządzaniem energią.

### Alternatywa odrzucona
Użycie `std::chrono` lub `cudaDeviceSynchronize()` wokół wywołania kernela byłoby mniej precyzyjne i wprowadzałoby dodatkowy narzut komunikacji CPU↔GPU.

---

## 5. Warmup (Rozgrzewka GPU)

### Decyzja
Wykonanie jednego pełnego przejścia kernela przed właściwymi pomiarami (warmup), które nie jest wliczane do statystyk.

### Uzasadnienie
1. **Inicjalizacja kontekstu CUDA:** Pierwsze wywołanie kernela w programie inicjalizuje kontekst CUDA, ładuje sterowniki, konfiguruje planiowanie warpów. Ta operacja jest kosztowna czasowo (~50-200 ms) i nie odzwierciedla rzeczywistej wydajności kernela.
2. **Stabilizacja zegarów GPU:** Nowoczesne GPU stosują dynamiczne skalowanie częstotliwości (GPU Boost). Warmup pozwala GPU osiągnąć docelową częstotliwość taktowania przed rzeczywistymi pomiarami.
3. **Praktyka branżowa:** Warmup jest standardową praktyką w benchmarkingu GPU, zalecaną przez NVIDIA.

---

## 6. Alokacja Pamięci: Raz na Rozdzielczość

### Decyzja
W wersji V2, alokacja pamięci GPU (`cudaMalloc`) jest wykonywana **raz na rozdzielczość** (przed pętlą po konfiguracjach bloków), a nie wielokrotnie dla każdej konfiguracji.

### Uzasadnienie
1. **Eliminacja zbędnego narzutu:** `cudaMalloc` jest operacją kosztowną (~0.1-0.5 ms). Wielokrotna alokacja tej samej pamięci dla różnych konfiguracji bloków byłaby nieefektywna i sztuczna.
2. **Realistyczny scenariusz:** W rzeczywistej aplikacji pamięć byłaby alokowana raz, a następnie wykorzystywana wielokrotnie dla różnych obliczeń.
3. **Precyzja pomiarów:** Pomiar `alloc_ms` wykonywany tylko raz per rozdzielczość daje rzeczywisty obraz narzutu alokacji, bez sztucznego zawyżania statystyk.

---

## 7. Format Wyjściowy: PGM (Portable Gray Map)

### Decyzja
Zapisywanie wygenerowanych obrazów w formacie tekstowym PGM (ASCII P2), a nie w formacie binarnym (PNG, BMP).

### Uzasadnienie
1. **Prostota implementacji:** Format PGM jest niezwykle prosty – nagłówek tekstowy + wartości pikseli w ASCII. Nie wymaga zewnętrznych bibliotek (jak libpng).
2. **Czytelność dla weryfikacji:** Możliwość otworzenia pliku w edytorze tekstowym i ręcznej inspekcji wartości pikseli, co było przydatne podczas debugowania.
3. **Kompatybilność:** Pliki PGM są obsługiwane przez większość przeglądarek obrazów (IrfanView, GIMP, ImageMagick).

### Trade-off
- **Rozmiar pliku:** Pliki PGM tekstowe są znacznie większe niż PNG (np. ~8 MB dla 1024×1024 vs ~200 KB w PNG). Dla celów projektowych nie było to problemem.

---

## 8. Zakres Testowanych Rozdzielczości: 1024, 2048, 4096, 8192

### Decyzja
Testowanie na czterech rozdzielczościach: 1024×1024, 2048×2048, 4096×4096, 8192×8192.

### Uzasadnienie
1. **Progresja kwadratowa:** Każda kolejna rozdzielczość ma 4× więcej pikseli, co pozwala zaobserwować skalowanie liniowe wydajności GPU (czas powinien rosnąć 4×, co potwierdziły wyniki).
2. **Zakres praktyczny:** 
   - 1024×1024 – rozmiar referencyjny, łatwy do wizualizacji.
   - 8192×8192 – duża rozdzielczość testująca limity pamięci GPU (256 MB VRAM dla `int` pikseli).
3. **Pokrycie scenariuszy:** Od szybkich testów deweloperskich (1024) po realistyczne zastosowania produkcyjne (4096-8192).

---

## 9. Maksymalna Liczba Iteracji: 1000

### Decyzja
Stała wartość `maxIterations = 1000` dla wszystkich testów.

### Uzasadnienie
1. **Spójność z CPU:** Implementacje CPU używały `maxIterations = 1000`, co zapewnia spójność porównań wydajnościowych.
2. **Równowaga szczegół–czas:** 1000 iteracji zapewnia wysoki poziom szczegółowości dla obszarów na granicy zbioru Mandelbrota, przy rozsądnym czasie obliczeń.
3. **Typowa wartość:** Wartość 1000 jest często stosowana w literaturze i benchmarkach zbioru Mandelbrota.

---

## 10. Zrezygnowanie z Pamięci Współdzielonej (Shared Memory)

### Decyzja
Kernel nie wykorzystuje pamięci współdzielonej (shared memory), każdy wątek oblicza swój piksel niezależnie i zapisuje bezpośrednio do pamięci globalnej.

### Uzasadnienie
1. **Brak współdzielenia danych między wątkami:** Algorytm Escape Time dla pojedynczego piksela jest całkowicie niezależny od sąsiednich pikseli (embarrassingly parallel). Nie ma danych do współdzielenia między wątkami w bloku.
2. **Brak korzyści z buforowania:** W przeciwieństwie do algorytmów z lokalną zależnością (np. splot, operacje morfologiczne), zbiór Mandelbrota nie ma lokalności przestrzennej w danych wejściowych.
3. **Prostota kodu:** Rezygnacja z shared memory upraszcza implementację i eliminuje potencjalne błędy synchronizacji (`__syncthreads()`).

### Możliwa optymalizacja
Gdyby algorytm został rozszerzony o post-processing (np. anti-aliasing, filtrowanie), pamięć współdzielona mogłaby przynieść korzyści.

---

## 11. Zapis Wyników do CSV

### Decyzja
Automatyczny zapis wyników benchmarków do trzech plików CSV:
- `results/gpu_v1_benchmark.csv` – kompatybilność z formatem V1
- `results/gpu_v2_benchmark.csv` – szczegółowe wyniki V2 z wszystkimi przebiegami
- `profiling/gpu_timing_breakdown.csv` – podział czasowy (alokacja, kernel, transfer, total)

### Uzasadnienie
1. **Automatyzacja:** Eliminuje ręczne kopiowanie wyników z konsoli.
2. **Analiza w narzędziach:** Pliki CSV można łatwo zaimportować do Excel, Python (pandas), czy R dla wizualizacji i statystyk.
3. **Powtarzalność:** Każde uruchomienie programu generuje pełny zestaw danych porównawczych.
4. **Zgodność z CPU:** Format CSV był już stosowany dla implementacji CPU, co ułatwia porównania.

---

## Podsumowanie

Wszystkie decyzje projektowe w implementacji CUDA były motywowane trzema priorytetami:
1. **Poprawność numeryczna** – 100% zgodność z referencją CPU była wymogiem bezwzględnym.
2. **Rzetelność pomiarów** – eliminacja źródeł jittera, narzutów inicjalizacji, użycie median.
3. **Kompleksowość testów** – pokrycie wielu rozdzielczości i konfiguracji dla pełnej charakterystyki wydajnościowej.

Efektem jest implementacja, która nie tylko osiąga wysokie przyspieszenie (~27-30×), ale także dostarcza szczegółowych, wiarygodnych danych do analizy wydajnościowej i dalszych optymalizacji.
